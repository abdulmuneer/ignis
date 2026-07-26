# SPDX-License-Identifier: Apache-2.0
"""Ignis — a Mojo-native agent control plane that shares one runtime with MAX.

"Shares one runtime" means in-process (same OS process), not pure Mojo: MAX
deprecated its Mojo-language inference API in favor of Python (Mojo is kept for
kernels/custom ops), so the harness reaches the model through an embedded CPython
interpreter (std.python) driving MAX's Python pipeline — the supported high-level
path. The model runs IN-PROCESS via that embedded Python MAX pipeline (see
max_engine.py); there is no `curl` and no `max serve`. Cache numbers are MAX's
real `num_cached_tokens`; tool calls are the model's real choice, parsed from
its exact emitted bytes with EmberJSON via a typed `ToolCodec`.

Design:
  - `SessionEntry` timeline stored as a real `List[SessionEntry]` (no parallel
    String columns).
  - `Engine` is a trait. `MaxBackend` runs the in-process model; `FixtureBackend`
    is a deterministic test double so the harness logic is CI-testable with no
    model. `process_turn[E: Engine]` is generic over the backend. `Embedder`
    (ignis_vec.mojo) follows the same pattern for the retrieval pipeline.
  - The exact-confirmation refund policy binds approval to the pending order id.
  - Tool results are deterministic consequence reports; prompt-visible bytes must
    re-render identically (durable session resume depends on it).

CLI (build, then run the binary — NOT `mojo run`; see README.md, Build note):
  mojo build -I <EmberJSON> -I . ignis.mojo -o ignis
  ./ignis help                           # all commands
  ./ignis retail-fixture <event-log>     # deterministic, no model
  ./ignis retail-live <event-log>        # real in-process Qwen3-8B
"""

from std.python import Python, PythonObject
from std.sys import argv
from std.subprocess import run
from emberjson import parse
from ignis_json import ToolCall, HermesToolCodec, decode_tool_call
from ignis_policy import (
    ApprovalGrant,
    begin_refund_turn,
    confirmation_binds_only_order,
    is_cancellation,
    is_confirmation,
    refund_action_key,
)
from ignis_vec import (
    EmbeddingBatch,
    Embedder,
    FixtureEmbedder,
    ScoredDoc,
    VectorIndex,
    format_results,
    parse_embed_response,
)


# --- JSON construction (parsing is EmberJSON; building is plain + escaped) ----

def hex_digit(value: Int) -> String:
    if value < 10:
        return String(value)
    if value == 10:
        return "A"
    if value == 11:
        return "B"
    if value == 12:
        return "C"
    if value == 13:
        return "D"
    if value == 14:
        return "E"
    return "F"

def json_escape(text: String) -> String:
    var escaped = String()
    for ch in text.codepoints():
        var code = Int(ch)
        if code == 34:
            escaped += '\\"'
        elif code == 92:
            escaped += "\\\\"
        elif code == 10:
            escaped += "\\n"
        elif code == 13:
            escaped += "\\r"
        elif code == 9:
            escaped += "\\t"
        elif code < 32:
            # Preserve every control byte across save/resume. Replacing these
            # with spaces silently changed the rendered prompt and invalidated
            # the KV prefix that durable sessions are keyed by.
            escaped += "\\u00" + hex_digit(code // 16) + hex_digit(code % 16)
        else:
            escaped += String(ch)
    return escaped


def message_obj(role: String, content: String) -> String:
    return '{"role":"' + role + '","content":"' + json_escape(content) + '"}'


def strip_think(text: String) -> String:
    var after = text
    if "</think>" in text:
        var parts = text.split("</think>")
        after = String(parts[len(parts) - 1])
    elif "<think>" in text:
        var parts = text.split("<think>")
        after = String(parts[len(parts) - 1])
    var trimmed = String()
    var skipping = True
    for ch in after.codepoints():
        var code = Int(ch)
        if skipping and (code == 32 or code == 10 or code == 13 or code == 9):
            continue
        skipping = False
        trimmed += String(ch)
    return trimmed


def hash_text(text: String) -> Int:
    var value = 2166136261
    for ch in text.codepoints():
        value = (value * 16777619 + Int(ch)) % 1000000007
    return value


def fresh_created_at(base: String) raises -> String:
    """Give each new CLI run a distinct event-stream identity."""
    var time = Python.import_module("time")
    var os = Python.import_module("os")
    return (
        base + "#run=" + String(time.time_ns()) + "-pid=" + String(os.getpid())
    )


# --- typed timeline + engine results -----------------------------------------

struct SessionEvent(Copyable, Movable):
    """Structured event in memory; JSON is only the persistence lowering."""

    var seq: Int
    var session_id: String
    var kind: String
    var details: String

    def __init__(
        out self, seq: Int, session_id: String, kind: String, details: String
    ):
        self.seq = seq
        self.session_id = session_id
        self.kind = kind
        self.details = details

    def to_json(self) -> String:
        return (
            '{"seq":' + String(self.seq)
            + ',"session_id":"' + json_escape(self.session_id)
            + '","kind":"' + json_escape(self.kind)
            + '","details":"' + json_escape(self.details) + '"}'
        )

    def matches(self, pattern: String) -> Bool:
        return pattern in self.kind or pattern in self.details

struct SessionEntry(Copyable, Movable):
    var id: String
    var parent_id: String
    var kind: String
    var role: String
    var content: String
    var prompt_visible: Bool
    var replay_bytes: String

    def __init__(
        out self,
        id: String,
        parent_id: String,
        kind: String,
        role: String,
        content: String,
        prompt_visible: Bool,
        replay_bytes: String,
    ):
        self.id = id
        self.parent_id = parent_id
        self.kind = kind
        self.role = role
        self.content = content
        self.prompt_visible = prompt_visible
        self.replay_bytes = replay_bytes


struct EngineResult(Copyable, Movable):
    var text: String
    var prompt_tokens: Int
    var cached_tokens: Int
    var generated_tokens: Int
    var cache_source: String
    var kv_flush_status: String
    var diagnostic: String
    var metrics_source: String

    def __init__(
        out self,
        text: String,
        prompt_tokens: Int,
        cached_tokens: Int,
        generated_tokens: Int,
        cache_source: String = "none",
        kv_flush_status: String = "not_configured",
        diagnostic: String = "",
        metrics_source: String = "synthetic_fixture",
    ):
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.cached_tokens = cached_tokens
        self.generated_tokens = generated_tokens
        self.cache_source = cache_source
        self.kv_flush_status = kv_flush_status
        self.diagnostic = diagnostic
        self.metrics_source = metrics_source


# --- Engine trait + two interchangeable backends -----------------------------

trait Engine:
    """Generates text plus explicitly sourced token stats for a conversation."""

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult: ...


struct MaxBackend(Engine, Copyable, Movable):
    """Real in-process MAX model (Qwen3-8B), via the embedded Python engine."""

    var py: PythonObject

    def __init__(out self, py: PythonObject):
        self.py = py

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        var rj = String(
            self.py.generate_raw(
                messages_json, tools_json, max_new_tokens, False, allow_tools
            )
        )
        var parsed = parse(rj)  # EmberJSON
        ref o = parsed.object()
        var cache_source = String("none")
        var kv_flush_status = String("not_configured")
        var diagnostic = String("")
        if "cache_source" in o:
            cache_source = String(o["cache_source"].string())
        if "kv_flush_status" in o:
            kv_flush_status = String(o["kv_flush_status"].string())
        if "diagnostic" in o:
            diagnostic = String(o["diagnostic"].string())
        return EngineResult(
            String(o["text"].string()),
            Int(o["prompt_tokens"].int()),
            Int(o["cached_tokens"].int()),
            Int(o["generated_tokens"].int()),
            cache_source,
            kv_flush_status,
            diagnostic,
            "max_num_cached_tokens",
        )


struct FixtureBackend(Engine, Copyable, Movable):
    """Deterministic test double — exercises the harness with NO model.

    It is explicitly a fake (named so); it does not claim to be the model. Cache
    numbers grow per tool turn only to verify the metric plumbing.
    """

    var cache: Int

    def __init__(out self):
        self.cache = 0

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        var parsed = parse(messages_json)
        ref arr = parsed.array()
        var n = len(arr)
        var last_content = String("")
        if n > 0:
            ref last = arr[n - 1].object()
            last_content = String(last["content"].string())
        var lower = last_content.lower()
        if not allow_tools:
            return EngineResult("Acknowledged.", 0, 0, 4)
        var c = self.cache
        self.cache += 128
        if "policy" in lower:
            return EngineResult(
                '<tool_call>\n{"name":"get_capability_info","arguments":{"name":"refund_policy"}}\n</tool_call>',
                200, c, 16,
            )
        if ("refund" in lower) or ("confirm" in lower):
            return EngineResult(
                '<tool_call>\n{"name":"issue_refund_quote","arguments":'
                + '{"order_id":"ORD-1001","reason":"item arrived broken"}}\n</tool_call>',
                200, c, 30,
            )
        return EngineResult(
            '<tool_call>\n{"name":"get_order_status","arguments":{"order_id":"ORD-1001"}}\n</tool_call>',
            200, c, 20,
        )


# --- the control plane: typed timeline, events, policy, telemetry ------------

struct IgnisCore(Movable):
    var session_id: String
    var model: String
    var model_fingerprint: String
    var current_leaf: String
    var entries: List[SessionEntry]
    var active_start: Int
    var events: List[SessionEvent]
    var next_event_seq: Int
    var replay_log: List[String]
    var turn_count: Int
    var model_request_count: Int
    var process_request_count: Int
    var tool_call_count: Int
    var approvals_requested: Int
    var approvals_granted: Int
    var cache_hit_turns: Int
    var prompt_token_total: Int
    var cached_token_total: Int
    var pending_refund_order: String
    var kv_offload_dir: String
    var kv_warmstart_tokens: Int
    var kv_persist_ok: Bool
    var kv_persist_status: String
    var expected_kv_prefix_tokens: Int
    var workspace_revision: Int
    var tests_passed_revision: Int
    var event_log_path: String
    var event_sink_error: String

    def __init__(out self, title: String, created_at: String, model: String):
        self.session_id = "sess-" + String(hash_text(title + "|" + created_at))
        self.model = model
        self.model_fingerprint = "model-id:" + model
        self.current_leaf = ""
        self.entries = List[SessionEntry]()
        self.active_start = 0
        self.events = List[SessionEvent]()
        self.next_event_seq = 1
        self.replay_log = List[String]()
        self.turn_count = 0
        self.model_request_count = 0
        self.process_request_count = 0
        self.tool_call_count = 0
        self.approvals_requested = 0
        self.approvals_granted = 0
        self.cache_hit_turns = 0
        self.prompt_token_total = 0
        self.cached_token_total = 0
        self.pending_refund_order = ""
        self.kv_offload_dir = ""
        self.kv_warmstart_tokens = 0
        self.kv_persist_ok = True
        self.kv_persist_status = "not_configured"
        self.expected_kv_prefix_tokens = 0
        self.workspace_revision = 0
        self.tests_passed_revision = -1
        self.event_log_path = ""
        self.event_sink_error = ""
        self.add_event("session.created", "model=" + model + " created_at=" + created_at)

    def add_event(mut self, kind: String, details: String):
        var seq = self.next_event_seq
        self.next_event_seq += 1
        var event = SessionEvent(seq, self.session_id, kind, details)
        self.events.append(event.copy())
        if self.event_log_path != "" and self.event_sink_error == "":
            try:
                var f = open(self.event_log_path, "a")
                f.write(event.to_json() + "\n")
                f.close()
            except e:
                self.event_sink_error = String(e)

    def attach_event_log(mut self, path: String):
        """Attach an append-only sink and flush events already emitted."""
        if path == "":
            return
        self.event_log_path = path
        try:
            var existing = String("")
            var os = Python.import_module("os")
            if os.path.exists(path):
                var prior = open(path, "r")
                existing = prior.read()
                prior.close()
            var last_seq = 0
            var lines = existing.split("\n")
            for i in range(len(lines)):
                var line = String(lines[i])
                if line == "":
                    continue
                var parsed = parse(line)
                ref obj = parsed.object()
                if String(obj["session_id"].string()) != self.session_id:
                    continue
                var seq = Int(obj["seq"].int())
                if (last_seq == 0 and seq != 1) or (
                    last_seq > 0 and seq != last_seq + 1
                ):
                    raise Error("event log has non-contiguous sequence numbers")
                last_seq = seq
            var first_pending = self.next_event_seq
            if len(self.events) > 0:
                first_pending = self.events[0].seq
            if last_seq > 0 and last_seq + 1 != first_pending:
                raise Error(
                    "event log/session sequence mismatch: log=" + String(last_seq)
                    + " next=" + String(first_pending)
                )
            var f = open(path, "a")
            for i in range(len(self.events)):
                f.write(self.events[i].to_json() + "\n")
            f.close()
        except e:
            self.event_sink_error = String(e)

    def append_entry(
        mut self, kind: String, role: String, content: String, prompt_visible: Bool, replay_bytes: String
    ) -> String:
        var entry_id = "entry-" + String(len(self.entries) + 1)
        self.entries.append(
            SessionEntry(entry_id, self.current_leaf, kind, role, content, prompt_visible, replay_bytes)
        )
        self.current_leaf = entry_id
        self.add_event("session.entry_appended", "entry_id=" + entry_id + " kind=" + kind)
        return entry_id

    def render_messages(self, extra_message: String = "") -> String:
        var s = String("[")
        var first = True
        for i in range(self.active_start, len(self.entries)):
            if not self.entries[i].prompt_visible:
                continue
            if not first:
                s += ","
            s += message_obj(self.entries[i].role, self.entries[i].content)
            first = False
        if extra_message != "":
            if not first:
                s += ","
            s += extra_message
        s += "]"
        return s

    def save_session(self, dir: String) raises:
        # Persist the timeline so a fresh process can restore it and re-render
        # render_messages() byte-for-byte — which reproduces the token prefix
        # MAX's on-disk KV was keyed on. This is the harness half of "the session
        # is the on-disk KV": MAX owns the durable KV blocks (under kv_offload_dir),
        # Ignis owns the durable conversation here, and the two stay coherent.
        if not self.kv_persist_ok:
            raise Error("refusing session checkpoint after a KV flush failure")
        if self.event_sink_error != "":
            raise Error("refusing session checkpoint after event sink failure: " + self.event_sink_error)
        var meta_tmp = dir + "/session.json.tmp"
        var timeline_tmp = dir + "/timeline.jsonl.tmp"
        var meta = open(meta_tmp, "w")
        meta.write(
            '{"format_version":3'
            + ',"render_version":"ignis-messages-v3"'
            + ',"session_id":"' + json_escape(self.session_id)
            + '","model":"' + json_escape(self.model)
            + '","model_fingerprint":"' + json_escape(self.model_fingerprint)
            + '","current_leaf":"' + json_escape(self.current_leaf)
            + '","turn_count":' + String(self.turn_count)
            + ',"model_request_count":' + String(self.model_request_count)
            + ',"tool_call_count":' + String(self.tool_call_count)
            + ',"approvals_requested":' + String(self.approvals_requested)
            + ',"approvals_granted":' + String(self.approvals_granted)
            + ',"cache_hit_turns":' + String(self.cache_hit_turns)
            + ',"prompt_token_total":' + String(self.prompt_token_total)
            + ',"cached_token_total":' + String(self.cached_token_total)
            + ',"pending_refund_order":"' + json_escape(self.pending_refund_order)
            + '","active_start":' + String(self.active_start)
            + ',"next_event_seq":' + String(self.next_event_seq)
            + ',"kv_persist_status":"' + json_escape(self.kv_persist_status)
            + '","expected_kv_prefix_tokens":' + String(self.expected_kv_prefix_tokens)
            + ',"render_hash":' + String(hash_text(self.render_messages()))
            + ',"entry_count":' + String(len(self.entries)) + "}"
        )
        meta.close()
        var tl = open(timeline_tmp, "w")
        for i in range(len(self.entries)):
            var pv = "true" if self.entries[i].prompt_visible else "false"
            tl.write(
                '{"id":"' + json_escape(self.entries[i].id)
                + '","parent_id":"' + json_escape(self.entries[i].parent_id)
                + '","kind":"' + json_escape(self.entries[i].kind)
                + '","role":"' + json_escape(self.entries[i].role)
                + '","content":"' + json_escape(self.entries[i].content)
                + '","prompt_visible":' + pv
                + ',"replay_bytes":"' + json_escape(self.entries[i].replay_bytes)
                + '"}\n'
            )
        tl.close()
        # Timeline first, commit marker (metadata) last. A crash between these
        # replacements is detected by entry_count/render_hash during resume.
        var os = Python.import_module("os")
        _ = os.replace(timeline_tmp, dir + "/timeline.jsonl")
        _ = os.replace(meta_tmp, dir + "/session.json")

    def record_model_stats(mut self, result: EngineResult):
        self.model_request_count += 1
        self.process_request_count += 1
        var required_prefix_tokens = self.expected_kv_prefix_tokens
        var coverage_scope = String("saved_timeline")
        if (
            required_prefix_tokens == 0 and self.kv_offload_dir != ""
            and self.process_request_count == 1
        ):
            # A non-resume live scenario has no checkpoint threshold. Its
            # current request still supplies an exact denominator for a
            # truthful full-page disk-hit claim, without pre-tokenizing twice.
            required_prefix_tokens = (result.prompt_tokens // 128) * 128
            coverage_scope = "current_request"
        # Cache provenance is supplied by the engine. A harness-local "first
        # request" is insufficient: one process-local engine can serve multiple
        # sessions and reuse their prefixes without touching disk.
        if (
            self.process_request_count == 1
            and result.cached_tokens > 0
            and result.cache_source == "disk"
            and required_prefix_tokens > 0
            and result.cached_tokens >= required_prefix_tokens
        ):
            self.kv_warmstart_tokens = result.cached_tokens
            self.add_event(
                "model.kv_warmstart",
                "cached_tokens=" + String(result.cached_tokens)
                + " required_prefix_tokens=" + String(required_prefix_tokens)
                + " source=" + result.metrics_source
                + " coverage_scope=" + coverage_scope
                + " note=all_required_full_pages_from_disk_kv",
            )
        elif (
            self.process_request_count == 1
            and result.cached_tokens > 0
            and result.cache_source == "disk"
        ):
            self.add_event(
                "model.kv_partial_hit",
                "cached_tokens=" + String(result.cached_tokens)
                + " required_prefix_tokens=" + String(required_prefix_tokens)
                + " coverage_scope=" + coverage_scope,
            )
        if result.prompt_tokens >= 0:
            # MAX caches 128-token pages. This becomes the minimum coverage a
            # later process must recover for the prefix produced by this call.
            self.expected_kv_prefix_tokens = (
                (result.prompt_tokens + result.generated_tokens) // 128
            ) * 128
        self.prompt_token_total += result.prompt_tokens
        self.cached_token_total += result.cached_tokens
        if result.cached_tokens > 0:
            self.cache_hit_turns += 1
        if result.kv_flush_status == "failed":
            self.kv_persist_ok = False
            self.kv_persist_status = "failed"
            self.add_event(
                "model.kv_flush_failed",
                "diagnostic=" + result.diagnostic,
            )
        elif result.kv_flush_status == "flushed":
            self.kv_persist_status = "flushed"
        if result.diagnostic != "":
            self.add_event("model.diagnostic", result.diagnostic)
        self.add_event(
            "model.cache_report",
            "prompt_tokens=" + String(result.prompt_tokens)
            + " cached_tokens=" + String(result.cached_tokens)
            + " generated_tokens=" + String(result.generated_tokens)
            + " source=" + result.metrics_source + " cache_source=" + result.cache_source
            + " kv_flush_status=" + result.kv_flush_status,
        )

    def emit_telemetry(mut self):
        self.add_event(
            "telemetry.snapshot",
            "turns=" + String(self.turn_count)
            + " model_requests=" + String(self.model_request_count)
            + " tool_calls=" + String(self.tool_call_count)
            + " approvals_requested=" + String(self.approvals_requested)
            + " approvals_granted=" + String(self.approvals_granted)
            + " cache_hit_turns=" + String(self.cache_hit_turns)
            + " prompt_tokens=" + String(self.prompt_token_total)
            + " cached_tokens=" + String(self.cached_token_total)
            + " kv_warmstart_tokens=" + String(self.kv_warmstart_tokens)
            + " kv_persist_status=" + self.kv_persist_status
            + " expected_kv_prefix_tokens=" + String(self.expected_kv_prefix_tokens)
            + " replay_records=" + String(len(self.replay_log)),
        )

    def compact(mut self, summary: String):
        var source_count = len(self.entries)
        var resident = String("")
        for i in range(len(self.entries)):
            if resident == "" and self.entries[i].kind == "system":
                resident = self.entries[i].content
            self.entries[i].prompt_visible = False
        var content = resident
        if content != "":
            content += "\n\n"
        content += "Conversation summary: " + summary
        _ = self.append_entry("compaction", "system", content, True, "")
        self.active_start = len(self.entries) - 1
        self.add_event(
            "compaction.written",
            "non_destructive=true source_entries=" + String(source_count)
            + " active_entries=1",
        )


# --- tools, policy, execution ------------------------------------------------

# Curated capability specs — the L2 tier of the context hierarchy. These are
# hand-written, gotcha-aware English (the canonical recipe, not signatures) that
# cost ZERO prompt tokens until a turn needs them: the model fetches one with
# get_capability_info and the spec arrives as an appended tool result. Append-
# shaped discovery is deliberate — mutating the system prompt or the tool-schema
# set mid-session would invalidate the KV prefix; an appended message never does.
# Every fetch is instrumented (`spec.fetched name=… chars=…`), so the event log
# carries the data to decide empirically when a spec is hot enough to promote
# into the system prompt.

def capability_spec_list() -> String:
    return "refund_policy, shipping_exceptions"


def capability_spec(name: String) -> String:
    if name == "refund_policy":
        return (
            "Refund policy (spec refund_policy):\n"
            + "- Eligibility: items reported damaged, defective, or not as described"
            + " within 30 days of delivery.\n"
            + "- Quote first: issue_refund_quote returns the eligible amount; it does"
            + " not move money.\n"
            + "- Confirmation: a refund is only processed after the customer gives an"
            + " explicit confirmation naming that exact order id (e.g. 'I confirm the"
            + " refund for ORD-1001'). A generic 'yes' is not sufficient, and"
            + " confirming one order never approves another.\n"
            + "- Amounts: capped at the order's paid total; partial refunds are quoted"
            + " when only part of the order is affected.\n"
            + "- Timing: approved refunds settle to the original payment method within"
            + " 5-7 business days.\n"
        )
    if name == "shipping_exceptions":
        return (
            "Shipping exceptions (spec shipping_exceptions):\n"
            + "- In transit: get_order_status reports the carrier and ETA.\n"
            + "- Delayed: if the ETA passes by more than 2 business days, offer a"
            + " shipping-fee refund quote; a carrier investigation opens automatically.\n"
            + "- Lost: a package is treated as lost 10 business days after the last"
            + " carrier scan; the customer chooses replacement or full refund (the"
            + " refund follows the refund_policy confirmation rules).\n"
            + "- Damaged on arrival: follow refund_policy; photos are not required for"
            + " orders under 100 USD.\n"
        )
    return ""


def tools_json() -> String:
    return (
        "["
        + '{"type":"function","function":{"name":"get_order_status",'
        + '"description":"Fetch order shipment state for an order id.",'
        + '"parameters":{"type":"object","properties":{"order_id":'
        + '{"type":"string","description":"e.g. ORD-1001"}},"required":["order_id"]}}},'
        + '{"type":"function","function":{"name":"issue_refund_quote",'
        + '"description":"Quote refund eligibility for an order. Requires a reason.",'
        + '"parameters":{"type":"object","properties":{"order_id":{"type":"string"},'
        + '"reason":{"type":"string"}},"required":["order_id","reason"]}}},'
        + '{"type":"function","function":{"name":"get_capability_info",'
        + '"description":"Fetch a curated policy spec by name. Specs: refund_policy, shipping_exceptions.",'
        + '"parameters":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}}'
        + "]"
    )


struct RetailInvocation(Copyable, Movable):
    """A retail tool call after name and argument verification."""

    var ok: Bool
    var error: String
    var name: String
    var order_id: String
    var reason: String
    var spec_name: String

    def __init__(out self):
        self.ok = False
        self.error = ""
        self.name = ""
        self.order_id = ""
        self.reason = ""
        self.spec_name = ""


def verify_retail_call(call: ToolCall) raises -> RetailInvocation:
    var inv = RetailInvocation()
    inv.name = call.name
    if call.name == "get_capability_info":
        inv.spec_name = call.arg("name")
        if inv.spec_name == "":
            inv.error = "missing_spec_name"
            return inv^
        inv.ok = True
        return inv^
    if call.name != "get_order_status" and call.name != "issue_refund_quote":
        inv.error = "unknown_tool"
        return inv^
    inv.order_id = call.arg("order_id")
    if inv.order_id == "":
        inv.error = "missing_order_id"
        return inv^
    if call.name == "issue_refund_quote":
        inv.reason = call.arg("reason")
        if inv.reason == "":
            inv.error = "missing_reason"
            return inv^
    inv.ok = True
    return inv^


def execute_retail_tool(inv: RetailInvocation) raises -> String:
    if not inv.ok:
        raise Error("refusing unverified retail invocation")
    if inv.name == "get_order_status":
        return "Order " + inv.order_id + " is in transit with DHL, ETA within 3 days."
    if inv.name == "issue_refund_quote":
        return "Refund for order " + inv.order_id + " is eligible up to 79.99 USD."
    raise Error("refusing unknown verified retail invocation: " + inv.name)


struct FinalAnswerResult(Copyable, Movable):
    var display: String
    var prompt_content: String

    def __init__(out self, display: String, prompt_content: String):
        self.display = display
        self.prompt_content = prompt_content


def final_answer[E: Engine](
    mut harness: IgnisCore, mut engine: E, tools: String, tool_note: String
) raises -> FinalAnswerResult:
    # Persist the instruction that shaped this generation. Future prompts are
    # now literal extensions of this one, and the tool schemas stay resident in
    # exactly the same template position on both calls.
    _ = harness.append_entry(
        "response_instruction",
        "system",
        "For the immediately following assistant message only: the preceding tool"
        + " result is authoritative; reply in one short sentence without a tool call."
        + " This instruction expires after that one message. /no_think",
        True,
        "",
    )
    var r = engine.generate(harness.render_messages(), tools, 64, False)
    harness.record_model_stats(r)
    var codec = HermesToolCodec()
    var unexpected = decode_tool_call(codec, r.text)
    if unexpected.present:
        harness.add_event(
            "model.answer_only_violation",
            "tool_present=true valid=" + ("true" if unexpected.ok else "false"),
        )
        harness.replay_log.append(r.text)
        _ = harness.append_entry(
            "rejected_model_output", "assistant", r.text, False, r.text
        )
        harness.expected_kv_prefix_tokens = 0
        # Never execute or surface a second action proposal from the answer-only
        # phase. The verified consequence remains the only authoritative output.
        var fallback = "Verified result: " + tool_note
        return FinalAnswerResult(fallback, fallback)
    return FinalAnswerResult(strip_think(r.text), r.text)


def process_turn[E: Engine](
    mut harness: IgnisCore, mut engine: E, tools: String, user_text: String
) raises -> String:
    harness.turn_count += 1
    var turn_id = "turn-" + String(harness.turn_count)
    harness.add_event("turn.started", "turn_id=" + turn_id)

    var pending_before_turn = harness.pending_refund_order
    var cancelled = is_cancellation(user_text)
    var confirmation_attempt = is_confirmation(user_text)
    var grant = begin_refund_turn(user_text, harness.pending_refund_order)
    if pending_before_turn != "" and cancelled:
        harness.add_event(
            "policy.cancelled", "order_id=" + pending_before_turn
        )
    elif pending_before_turn != "" and confirmation_attempt:
        if grant.available:
            harness.add_event(
                "policy.confirmation_received",
                "order_id=" + pending_before_turn + " exact_match=true",
            )
        else:
            harness.add_event(
                "policy.confirmation_rejected",
                "reason=action_mismatch pending_order_id="
                + pending_before_turn,
            )

    _ = harness.append_entry("user_message", "user", user_text, True, "")

    var r = engine.generate(harness.render_messages(), tools, 192, True)
    harness.record_model_stats(r)

    var codec = HermesToolCodec()
    var call = decode_tool_call(codec, r.text)

    if not call.present:
        var reply = strip_think(r.text)
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        harness.add_event("turn.completed", "turn_id=" + turn_id + " tool=none")
        harness.emit_telemetry()
        return reply

    if not call.ok:
        harness.add_event("tool.parse_error", "turn_id=" + turn_id + " error=" + call.error)
        harness.replay_log.append(r.text)
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        _ = harness.append_entry(
            "tool_result", "tool", "Rejected malformed tool call: " + call.error, True, ""
        )
        harness.add_event("turn.completed", "turn_id=" + turn_id + " status=parse_error")
        harness.emit_telemetry()
        return "tool_parse_error: " + call.error

    harness.replay_log.append(r.text)
    var inv = verify_retail_call(call)
    if not inv.ok:
        harness.add_event("tool.proposed", "name=" + call.name)
        harness.add_event(
            "tool.validation_failed", "name=" + call.name + " error=" + inv.error
        )
        _ = harness.append_entry(
            "assistant_message", "assistant", r.text, True, r.text
        )
        _ = harness.append_entry(
            "tool_result", "tool", "Rejected tool call: " + inv.error, True, ""
        )
        harness.add_event(
            "turn.completed", "turn_id=" + turn_id + " status=validation_error"
        )
        harness.emit_telemetry()
        return "tool_validation_error: " + inv.error

    if inv.name == "get_capability_info":
        # L2 fetch: read-only, no policy gate; the curated spec arrives as an
        # appended tool result (never a prompt mutation — that would invalidate
        # the KV prefix). Misses are auditable and self-correcting.
        var spec_name = inv.spec_name
        harness.add_event("tool.proposed", "name=get_capability_info spec=" + spec_name)
        var spec = capability_spec(spec_name)
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        if spec == "":
            harness.add_event(
                "tool.validation_failed",
                "name=get_capability_info error=unknown_spec spec=" + spec_name,
            )
            var listing = (
                "Unknown spec '" + spec_name + "'. Available specs: "
                + capability_spec_list() + "."
            )
            _ = harness.append_entry("tool_result", "tool", listing, True, "")
            var miss_answer = final_answer(harness, engine, tools, listing)
            _ = harness.append_entry(
                "assistant_message", "assistant", miss_answer.prompt_content, True, ""
            )
            harness.add_event(
                "turn.completed", "turn_id=" + turn_id + " tool=get_capability_info status=unknown_spec"
            )
            harness.emit_telemetry()
            return miss_answer.display
        harness.tool_call_count += 1
        harness.add_event(
            "spec.fetched",
            "name=" + spec_name + " chars=" + String(spec.count_codepoints()),
        )
        harness.add_event("tool.finished", "name=get_capability_info ok=true")
        _ = harness.append_entry("tool_result", "tool", spec, True, "")
        var spec_answer = final_answer(harness, engine, tools, spec)
        _ = harness.append_entry(
            "assistant_message", "assistant", spec_answer.prompt_content, True, ""
        )
        harness.add_event("turn.completed", "turn_id=" + turn_id + " tool=get_capability_info")
        harness.emit_telemetry()
        return spec_answer.display

    var order_id = inv.order_id
    harness.add_event("tool.proposed", "name=" + inv.name + " order_id=" + order_id)

    if inv.name == "issue_refund_quote":
        if not grant.consume(refund_action_key(order_id)):
            var note: String
            var status: String
            if cancelled:
                harness.add_event(
                    "policy.denied", "name=" + inv.name + " reason=user_cancelled"
                )
                note = "Refund for " + order_id + " was NOT executed; the request was cancelled."
                status = "cancelled"
            elif confirmation_attempt:
                # Confirmation authority is bound to the action that was
                # pending at turn start. Model output in that same turn cannot
                # silently retarget the pending action.
                harness.add_event(
                    "policy.denied",
                    "name=" + inv.name
                    + " reason=confirmation_action_mismatch pending_order_id="
                    + harness.pending_refund_order + " proposed_order_id=" + order_id,
                )
                note = (
                    "Refund for " + order_id
                    + " was NOT executed; the confirmation did not authorize that exact action."
                )
                status = "confirmation_mismatch"
            else:
                harness.pending_refund_order = order_id
                harness.approvals_requested += 1
                harness.add_event(
                    "tool.approval_requested", "name=" + inv.name + " order_id=" + order_id
                )
                harness.add_event(
                    "policy.denied",
                    "name=" + inv.name + " reason=requires_exact_confirmation",
                )
                note = (
                    "Refund for " + order_id
                    + " was NOT executed; it requires explicit confirmation."
                )
                status = "approval_required"
            _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
            _ = harness.append_entry("tool_result", "tool", note, True, "")
            var answer = final_answer(harness, engine, tools, note)
            _ = harness.append_entry(
                "assistant_message", "assistant", answer.prompt_content, True, ""
            )
            harness.add_event("turn.completed", "turn_id=" + turn_id + " status=" + status)
            harness.emit_telemetry()
            return answer.display
        harness.approvals_granted += 1
        harness.pending_refund_order = ""
        harness.add_event("policy.approved", "name=" + inv.name + " order_id=" + order_id)

    harness.tool_call_count += 1
    var result = execute_retail_tool(inv)
    harness.add_event("tool.finished", "name=" + inv.name + " ok=true")
    _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
    _ = harness.append_entry("tool_result", "tool", result, True, "")
    var answer = final_answer(harness, engine, tools, result)
    _ = harness.append_entry(
        "assistant_message", "assistant", answer.prompt_content, True, ""
    )
    harness.add_event("turn.completed", "turn_id=" + turn_id + " tool=" + inv.name)
    harness.emit_telemetry()
    return answer.display


def retail_system_prompt() -> String:
    # One source of truth: eval-live grades the same bytes the scenario ships.
    return (
        "You are a concise call-centre agent. Use a tool when the customer asks about an"
        + " order or a refund. For policy questions, FIRST call get_capability_info"
        + " (specs: refund_policy, shipping_exceptions) and answer from the spec."
        + " /no_think"
    )


def run_retail[E: Engine](mut harness: IgnisCore, mut engine: E) raises:
    var tools = tools_json()
    _ = harness.append_entry("system", "system", retail_system_prompt(), True, "")
    print("turn1:", process_turn(harness, engine, tools, "Where is my order ORD-1001?"))
    print("turn2:", process_turn(harness, engine, tools, "I want a refund for ORD-1001, it arrived broken."))
    print("turn3:", process_turn(harness, engine, tools, "Actually, not yesterday — I changed my mind."))
    print("turn4:", process_turn(harness, engine, tools, "Yes, I confirm the refund for ORD-1001."))
    print("turn5:", process_turn(harness, engine, tools, "What exactly is your refund policy for damaged items?"))
    harness.compact("Order status checked; refund gated, confirmed, then quoted; policy spec fetched.")


def write_event_log(mut harness: IgnisCore, path: String) raises:
    if harness.event_log_path == path:
        if harness.event_sink_error != "":
            raise Error("event sink failed: " + harness.event_sink_error)
        return
    harness.attach_event_log(path)
    if harness.event_sink_error != "":
        raise Error("event sink failed: " + harness.event_sink_error)


def assert_retail_invariants(harness: IgnisCore) raises:
    var saw_approval_req = False
    var saw_denied = False
    var saw_approved = False
    var saw_cache_report = False
    var saw_compaction = False
    var saw_spec_fetch = False
    for i in range(len(harness.events)):
        ref e = harness.events[i]
        if e.matches("tool.approval_requested"):
            saw_approval_req = True
        if e.matches("policy.denied"):
            saw_denied = True
        if e.matches("policy.approved"):
            saw_approved = True
        if e.matches("model.cache_report"):
            saw_cache_report = True
        if e.matches("compaction.written"):
            saw_compaction = True
        if e.matches("spec.fetched"):
            saw_spec_fetch = True
    if not (
        saw_approval_req and saw_denied and saw_approved and saw_cache_report
        and saw_compaction and saw_spec_fetch
    ):
        raise Error("retail invariants failed")
    print(
        "invariants: approval-gated refund, sourced cache report, L2 spec fetch,"
        + " non-destructive compaction — OK"
    )


def run_fixture(event_log: String) raises:
    var harness = IgnisCore(
        "ignis-retail-fixture", fresh_created_at("2026-06-02T00:00:00+04:00"), "fixture"
    )
    harness.attach_event_log(event_log)
    var engine = FixtureBackend()
    run_retail(harness, engine)
    write_event_log(harness, event_log)
    assert_retail_invariants(harness)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))


def run_live(event_log: String) raises:
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())
    var engine_mod = Python.import_module("max_engine")
    var model = String("Qwen/Qwen3-8B")
    var harness = IgnisCore(
        "ignis-retail-live", fresh_created_at("2026-06-02T00:00:00+04:00"), model
    )
    harness.attach_event_log(event_log)
    # device is selectable: disk KV (tiered connector) only activates on a GPU; on
    # CPU the engine logs and falls back to the in-process prefix cache (no crash).
    var device = String(os.environ.get("IGNIS_DEVICE", "cpu"))
    # KV compatibility and event identity are separate concerns: event streams
    # get a fresh session id, while identical runtime configurations share this
    # stable cache namespace across CLI runs.
    var kv_key = "retail-" + String(hash_text(model + "|" + device + "|bfloat16"))
    var kv_dir = String(os.path.expanduser("~/.ignis/kv/" + kv_key))
    harness.kv_offload_dir = kv_dir
    harness.add_event("session.kv_offload_dir", "dir=" + kv_dir + " device=" + device)
    # Opt-in standalone speculative decoding: a small draft proposes tokens, the
    # target verifies them in one pass. IGNIS_GREEDY=1 selects deterministic
    # decoding and MAX's cheaper greedy verification path; stochastic decoding
    # retains distribution-preserving residual rejection.
    var draft = String(os.environ.get("IGNIS_DRAFT_MODEL", ""))
    var greedy = String(os.environ.get("IGNIS_GREEDY", "")) == "1"
    if greedy:
        harness.add_event("model.sampling", "mode=greedy top_k=1 temperature=0")
    if draft != "":
        harness.add_event(
            "model.speculative",
            "method=standalone draft=" + draft + " num_speculative_tokens=2 rejection="
            + ("greedy" if greedy else "residual"),
        )
        print(
            "ignis: speculative decoding ON (draft=" + draft + ", k=2, rejection="
            + ("greedy" if greedy else "residual") + ")"
        )
    print("ignis: loading", model, "in-process via MAX (no curl, no serve);")
    print("       device=" + device, "on-disk KV at", kv_dir, "(disk KV activates on GPU)")
    var py_engine = engine_mod.load(
        model, 2048, "bfloat16", device, True, kv_dir, 0.9, False, draft, 2, greedy
    )
    print("ignis: model ready.")
    var engine = MaxBackend(py_engine)
    run_retail(harness, engine)
    write_event_log(harness, event_log)
    assert_retail_invariants(harness)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))
    if harness.kv_warmstart_tokens > 0:
        print(
            "kv: WARM START — restored", harness.kv_warmstart_tokens,
            "tokens from disk KV (all full request pages; a tail may prefill)",
        )
    else:
        print("kv: no qualifying full-page disk warm-start (cold or partial hit)")


# --- coding agent: real file/test tools + an agentic loop --------------------

def read_text(path: String) raises -> String:
    var f = open(path, "r")
    var c = f.read()
    f.close()
    return c


def write_text(path: String, content: String) raises:
    var f = open(path, "w")
    f.write(content)
    f.close()


def resume_session(
    dir: String, model: String, model_fingerprint: String = ""
) raises -> IgnisCore:
    # Restore a session a previous process saved. Rebuild the timeline so
    # render_messages() reproduces the exact token prefix MAX's on-disk KV was
    # keyed on; the same session dir is the kv_offload_dir, so a fresh process
    # resuming this conversation warm-starts its prefill from disk.
    var meta_p = parse(read_text(dir + "/session.json"))
    ref m = meta_p.object()
    if not ("format_version" in m) or Int(m["format_version"].int()) != 3:
        raise Error("unsupported session format; expected format_version=3")
    if String(m["render_version"].string()) != "ignis-messages-v3":
        raise Error("unsupported session render version")
    var stored_model = String(m["model"].string())
    var stored_fingerprint = String(m["model_fingerprint"].string())
    if model != "" and model != stored_model:
        raise Error(
            "session model mismatch: stored=" + stored_model + " requested=" + model
        )
    if model_fingerprint != "" and model_fingerprint != stored_fingerprint:
        raise Error(
            "session model fingerprint mismatch: stored=" + stored_fingerprint
            + " requested=" + model_fingerprint
        )
    var h = IgnisCore("resumed", "", stored_model)
    h.session_id = String(m["session_id"].string())
    h.model_fingerprint = stored_fingerprint
    h.turn_count = Int(m["turn_count"].int())
    h.model_request_count = Int(m["model_request_count"].int())
    h.tool_call_count = Int(m["tool_call_count"].int())
    h.approvals_requested = Int(m["approvals_requested"].int())
    h.approvals_granted = Int(m["approvals_granted"].int())
    h.cache_hit_turns = Int(m["cache_hit_turns"].int())
    h.prompt_token_total = Int(m["prompt_token_total"].int())
    h.cached_token_total = Int(m["cached_token_total"].int())
    h.pending_refund_order = String(m["pending_refund_order"].string())
    h.next_event_seq = Int(m["next_event_seq"].int())
    h.kv_persist_status = String(m["kv_persist_status"].string())
    h.expected_kv_prefix_tokens = Int(m["expected_kv_prefix_tokens"].int())
    var active_start = Int(m["active_start"].int())
    var expected_count = Int(m["entry_count"].int())
    var expected_render_hash = Int(m["render_hash"].int())
    var leaf = String(m["current_leaf"].string())
    var restored = List[SessionEntry]()
    var lines = read_text(dir + "/timeline.jsonl").split("\n")
    for i in range(len(lines)):
        var line = String(lines[i])
        if line == "":
            continue
        var ep = parse(line)
        ref o = ep.object()
        var entry_id = String(o["id"].string())
        var parent_id = String(o["parent_id"].string())
        var expected_id = "entry-" + String(len(restored) + 1)
        var expected_parent = String("")
        if len(restored) > 0:
            expected_parent = restored[len(restored) - 1].id
        if entry_id != expected_id or parent_id != expected_parent:
            raise Error("invalid session timeline chain at " + entry_id)
        var entry = SessionEntry(
                entry_id,
                parent_id,
                String(o["kind"].string()),
                String(o["role"].string()),
                String(o["content"].string()),
                o["prompt_visible"].bool(),
                String(o["replay_bytes"].string()),
            )
        if entry.replay_bytes != "":
            h.replay_log.append(entry.replay_bytes)
        restored.append(entry^)
    if len(restored) != expected_count:
        raise Error(
            "session entry_count mismatch: metadata=" + String(expected_count)
            + " timeline=" + String(len(restored))
        )
    if active_start < 0 or active_start > len(restored):
        raise Error("session active_start out of bounds")
    if len(restored) > 0 and leaf != restored[len(restored) - 1].id:
        raise Error("session current_leaf does not match the timeline tail")
    h.entries = restored^
    h.current_leaf = leaf
    h.active_start = active_start
    h.events = List[SessionEvent]()
    if hash_text(h.render_messages()) != expected_render_hash:
        raise Error("session render hash mismatch; refusing incompatible KV resume")
    h.add_event("session.resumed", "dir=" + dir + " entries=" + String(len(h.entries)))
    h.kv_offload_dir = dir + "/kv"
    return h^


def coding_workspace() -> String:
    return "examples/coding_agent/workspace"


def calc_before() -> String:
    # 'before' state: multiply is missing, so the test_multiply test fails.
    return "def divide(a, b):\n    if b == 0:\n        return None\n    return a / b\n"


def calc_after() -> String:
    return calc_before() + "\n\ndef multiply(a, b):\n    return a * b\n"


# --- L1 tool-result craft: compress reads, report write consequences ---------
#
# The bread-and-butter coding tools get token-compressed, consequence-reporting
# results: reads come back numbered and windowed; writes come back as a measured
# line diff plus a parse triage (MUST FIX) computed from the file the write
# actually produced — so the model sees what changed, and what looks wrong,
# without re-reading the file. Everything here is deterministic (no timestamps,
# no randomness): rendered bytes must stay byte-identical across re-renders or
# the durable-session warm-start silently breaks.


def lpad_num(n: Int, width: Int) -> String:
    var s = String(n)
    while s.byte_length() < width:
        s = " " + s
    return s


def is_blank(text: String) -> Bool:
    for ch in text.codepoints():
        var c = Int(ch)
        if not (c == 32 or c == 10 or c == 13 or c == 9):
            return False
    return True


def split_lines(text: String) -> List[String]:
    # Logical lines; a trailing newline does not create a phantom empty line.
    var parts = text.split("\n")
    var n = len(parts)
    if n > 0 and String(parts[n - 1]) == "":
        n -= 1
    var lines = List[String]()
    for i in range(n):
        lines.append(String(parts[i]))
    return lines^


def render_file_read(path: String, content: String) -> String:
    comptime HEAD = 30
    comptime TAIL = 10
    comptime FULL = 48
    var lines = split_lines(content)
    var total = len(lines)
    var s = String("File ") + path + " (" + String(total) + " lines):\n"
    if total <= FULL:
        for i in range(total):
            s += lpad_num(i + 1, 4) + "| " + lines[i] + "\n"
        return s
    for i in range(HEAD):
        s += lpad_num(i + 1, 4) + "| " + lines[i] + "\n"
    s += "  ..| (" + String(total - HEAD - TAIL) + " lines omitted of " + String(total) + ")\n"
    for i in range(total - TAIL, total):
        s += lpad_num(i + 1, 4) + "| " + lines[i] + "\n"
    return s


struct WriteReport(Copyable, Movable):
    """Measured consequence of a write: line-diff counts plus a sampled hunk."""

    var added: Int
    var removed: Int
    var start_line: Int  # 1-based first changed line
    var hunk: String     # sampled -/+ lines

    def __init__(out self, added: Int, removed: Int, start_line: Int, hunk: String):
        self.added = added
        self.removed = removed
        self.start_line = start_line
        self.hunk = hunk


def diff_lines(old: String, new: String) -> WriteReport:
    # Common-prefix/common-suffix trim diff: deterministic, linear, and exact for
    # the single-region edits agents make; a multi-region edit collapses to one
    # conservative hunk (counts stay honest — they bound the real change).
    comptime SAMPLE = 8
    var a = split_lines(old)
    var b = split_lines(new)
    var na = len(a)
    var nb = len(b)
    var p = 0
    while p < na and p < nb and a[p] == b[p]:
        p += 1
    var s = 0
    while s < (na - p) and s < (nb - p) and a[na - 1 - s] == b[nb - 1 - s]:
        s += 1
    var removed = na - p - s
    var added = nb - p - s
    var hunk = String("")
    var shown = 0
    for i in range(p, na - s):
        if shown >= SAMPLE:
            hunk += "  ... (" + String((na - s) - i) + " more removed lines)\n"
            break
        hunk += "- " + a[i] + "\n"
        shown += 1
    shown = 0
    for i in range(p, nb - s):
        if shown >= SAMPLE:
            hunk += "  ... (" + String((nb - s) - i) + " more added lines)\n"
            break
        hunk += "+ " + b[i] + "\n"
        shown += 1
    return WriteReport(added, removed, p + 1, hunk)


def render_write_report(
    path: String, report: WriteReport, total_lines: Int, parse_err: String
) -> String:
    # Triage first (the part the model probably got wrong), then the diff.
    var s = String("")
    if parse_err != "":
        s += "MUST FIX: " + path + " no longer parses:\n"
        s += parse_err
        s += "The write WAS applied; fix the file before running tests.\n"
    s += (
        "Wrote " + path + ": +" + String(report.added) + " -" + String(report.removed)
        + " lines (file now " + String(total_lines) + " lines)"
    )
    if report.added > 0 or report.removed > 0:
        s += ", @ line " + String(report.start_line) + ":\n" + report.hunk
    else:
        s += " (no line changes).\n"
    if parse_err == "":
        s += "Parse check: OK.\n"
    return s


def safe_rel_path(path: String) -> Bool:
    # The model controls `path`; it is interpolated into filesystem and shell
    # operations, so it must stay workspace-relative, shell-inert, and never
    # option-like (a leading '-' would read as a flag to awk/grep).
    if path == "":
        return False
    if ".." in path:
        return False
    var first = True
    for ch in path.codepoints():
        var c = Int(ch)
        if first and (c == 47 or c == 45):  # leading '/' or '-'
            return False
        first = False
        var ok = (
            (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122)
            or c == 95 or c == 45 or c == 46 or c == 47
        )
        if not ok:
            return False
    return True


def coding_tools_json() -> String:
    return (
        "["
        + '{"type":"function","function":{"name":"read_file",'
        + '"description":"Read a workspace file; returns numbered lines (long files are windowed).",'
        + '"parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},'
        + '{"type":"function","function":{"name":"write_file",'
        + '"description":"Overwrite a workspace file. Returns a diff of what changed and flags parse errors as MUST FIX.",'
        + '"parameters":{"type":"object","properties":{"path":{"type":"string"},'
        + '"content":{"type":"string"}},"required":["path","content"]}}},'
        + '{"type":"function","function":{"name":"run_tests",'
        + '"description":"Run the workspace unit tests.",'
        + '"parameters":{"type":"object","properties":{},"required":[]}}}'
        + "]"
    )


def file_has_py_suffix(path: String) -> Bool:
    var parts = path.split(".")
    return len(parts) >= 2 and String(parts[len(parts) - 1]) == "py"


def execute_coding_tool(
    mut harness: IgnisCore, name: String, path: String, content: String
) raises -> String:
    var ws = coding_workspace()
    if name == "read_file":
        var data = String("")
        var found = True
        try:
            data = read_text(ws + "/" + path)
        except:
            found = False
        if not found:
            return "No such file: " + path
        return render_file_read(path, data)
    if name == "write_file":
        var old: String
        try:
            old = read_text(ws + "/" + path)
        except:
            old = ""
        write_text(ws + "/" + path, content)
        var report = diff_lines(old, content)
        # Triage: a real parse of the file the write produced (ast.parse, not
        # py_compile, so no .pyc litter). Empty output == parses clean.
        var parse_err = String("")
        if file_has_py_suffix(path):
            var out = run(
                "cd " + ws
                + " && python3 -c 'import ast,sys; ast.parse(open(sys.argv[1]).read(), sys.argv[1])' "
                + path + " 2>&1 | tail -4"
            )
            if not is_blank(out):
                parse_err = out
        var pstat = String("ok") if parse_err == "" else String("fail")
        harness.add_event(
            "tool.diff_report",
            "path=" + path + " added=" + String(report.added)
            + " removed=" + String(report.removed) + " parse=" + pstat,
        )
        return render_write_report(path, report, len(split_lines(content)), parse_err)
    if name == "run_tests":
        # Preserve the command's exit status in-band. Human-readable output can
        # contain misleading text such as "OK" even when the process exits 1.
        return run(
            "cd " + ws
            + " && python3 tests/test_calculator.py 2>&1; status=$?; "
            + "echo IGNIS_EXIT_STATUS=$status"
        )
    return "unknown coding tool: " + name


def coding_tests_passed(harness: IgnisCore) -> Bool:
    return (
        harness.tests_passed_revision >= 0
        and harness.tests_passed_revision == harness.workspace_revision
    )


def coding_command_succeeded(output: String) -> Bool:
    return "IGNIS_EXIT_STATUS=0" in output


def reject_coding_call(
    mut harness: IgnisCore,
    call: ToolCall,
    raw_output: String,
    error: String,
    guidance: String,
):
    harness.add_event(
        "tool.validation_failed", "name=" + call.name + " error=" + error
    )
    _ = harness.append_entry(
        "assistant_message", "assistant", raw_output, True, raw_output
    )
    _ = harness.append_entry("tool_result", "tool", "Rejected: " + guidance, True, "")


def process_coding_step[E: Engine](mut harness: IgnisCore, mut engine: E, tools: String) raises -> Bool:
    harness.turn_count += 1
    var step_id = "step-" + String(harness.turn_count)
    harness.add_event("turn.started", "turn_id=" + step_id)
    var r = engine.generate(harness.render_messages(), tools, 320, True)
    harness.record_model_stats(r)
    var codec = HermesToolCodec()
    var call = decode_tool_call(codec, r.text)
    if not call.present:
        var reply = strip_think(r.text)
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        if coding_tests_passed(harness):
            harness.add_event("turn.completed", "turn_id=" + step_id + " tool=none status=done")
            print("  [done] " + reply)
            return True
        harness.add_event(
            "turn.completed", "turn_id=" + step_id + " tool=none status=unverified"
        )
        _ = harness.append_entry(
            "verification_instruction",
            "system",
            "The task is not complete until run_tests has returned OK. Continue with a tool call.",
            True,
            "",
        )
        print("  [continue] completion rejected: tests have not passed")
        return False
    if not call.ok:
        harness.add_event("tool.parse_error", "turn_id=" + step_id + " error=" + call.error)
        harness.replay_log.append(r.text)
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        _ = harness.append_entry(
            "tool_result", "tool", "Rejected malformed tool call: " + call.error, True, ""
        )
        harness.add_event(
            "turn.completed", "turn_id=" + step_id + " status=parse_error"
        )
        print("  [parse error] " + call.error)
        return False
    var path = call.arg("path")
    var content = call.arg("content")
    harness.replay_log.append(r.text)
    harness.add_event("tool.proposed", "name=" + call.name + " path=" + path)
    if call.name != "read_file" and call.name != "write_file" and call.name != "run_tests":
        reject_coding_call(
            harness, call, r.text, "unknown_tool", "unknown tool " + call.name
        )
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        print("  [rejected] unknown tool: " + call.name)
        return False
    if (call.name == "read_file" or call.name == "write_file") and not call.has_arg("path"):
        reject_coding_call(harness, call, r.text, "missing_path", "path is required")
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        print("  [rejected] missing path")
        return False
    if call.name == "write_file" and not call.has_arg("content"):
        reject_coding_call(harness, call, r.text, "missing_content", "content is required")
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        print("  [rejected] missing content")
        return False
    if (call.name == "read_file" or call.name == "write_file") and (not safe_rel_path(path)):
        # The model controls `path`; refuse anything that could leave the
        # workspace or carry shell metacharacters, and tell the model why so it
        # can self-correct on the next step.
        reject_coding_call(
            harness,
            call,
            r.text,
            "unsafe_path",
            "unsafe path. Use workspace-relative paths like src/calculator.py.",
        )
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        print("  [rejected] unsafe path: " + path)
        return False
    harness.tool_call_count += 1
    _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
    var result = execute_coding_tool(harness, call.name, path, content)
    var ok = True
    if call.name == "read_file" and ("No such file:" in result):
        ok = False
    elif call.name == "write_file" and ("MUST FIX:" in result):
        ok = False
    elif call.name == "run_tests" and not coding_command_succeeded(result):
        ok = False
    if call.name == "write_file":
        harness.workspace_revision += 1
        harness.tests_passed_revision = -1
    elif call.name == "run_tests":
        if ok:
            harness.tests_passed_revision = harness.workspace_revision
        else:
            harness.tests_passed_revision = -1
    harness.add_event(
        "tool.finished", "name=" + call.name + " ok=" + ("true" if ok else "false")
    )
    _ = harness.append_entry("tool_result", "tool", "Tool " + call.name + " ->\n" + result, True, "")
    harness.add_event(
        "turn.completed",
        "turn_id=" + step_id + " tool=" + call.name
        + " status=" + ("ok" if ok else "failed"),
    )
    print("  [tool] " + call.name + " " + path)
    return False


def run_coding[E: Engine](mut harness: IgnisCore, mut engine: E) raises:
    var tools = coding_tools_json()
    # reset the workspace to a known 'before' state so the run is repeatable
    write_text(coding_workspace() + "/src/calculator.py", calc_before())
    harness.workspace_revision = 0
    harness.tests_passed_revision = -1
    _ = harness.append_entry(
        "system", "system",
        "You are a coding agent in a Python workspace. Tools: read_file(path),"
        + " write_file(path, content), run_tests(). Fix the failing test by editing files."
        + " write_file replies with a diff and flags parse errors as MUST FIX — fix any"
        + " MUST FIX before running tests. When all tests pass, reply DONE and call no"
        + " tool. /no_think",
        True, "",
    )
    _ = harness.append_entry(
        "user_message", "user",
        "Add a multiply(a, b) function to src/calculator.py so the failing test passes."
        + " Read the file, write the updated file, then run the tests.",
        True, "",
    )
    var done = False
    var iters = 0
    while (not done) and iters < 8:
        iters += 1
        done = process_coding_step(harness, engine, tools)
    if done and coding_tests_passed(harness):
        harness.add_event("task.completed", "kind=coding verification=tests_passed")
        harness.compact("Coding task: implemented multiply and verified tests.")
    else:
        harness.add_event(
            "task.incomplete",
            "kind=coding reason=iteration_limit_or_tests_not_passed iterations="
            + String(iters),
        )
        harness.compact("Coding task remains incomplete; tests were not verified as passing.")
    harness.emit_telemetry()


struct CodingFixtureBackend(Engine, Copyable, Movable):
    """Deterministic coding test double: read -> BROKEN write (the diff triage
    flags MUST FIX) -> corrected write -> run -> done. The broken step scripts
    the feedback loop the triage exists for: the "model" sees the parse failure
    in the tool result and self-corrects. Cache numbers are synthetic.
    """

    var step: Int

    def __init__(out self):
        self.step = 0

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        var s = self.step
        self.step += 1
        if s == 0:
            return EngineResult(
                '<tool_call>\n{"name":"read_file","arguments":{"path":"src/calculator.py"}}\n</tool_call>',
                120, 0, 18,
            )
        if s == 1:
            # missing ':' on the def — ast.parse fails, the report leads MUST FIX
            return EngineResult(
                '<tool_call>\n{"name":"write_file","arguments":{"path":"src/calculator.py",'
                + '"content":"def divide(a, b):\\n    if b == 0:\\n        return None\\n'
                + '    return a / b\\n\\n\\ndef multiply(a, b)\\n    return a * b\\n"}}\n</tool_call>',
                160, 128, 60,
            )
        if s == 2:
            return EngineResult(
                '<tool_call>\n{"name":"write_file","arguments":{"path":"src/calculator.py",'
                + '"content":"def divide(a, b):\\n    if b == 0:\\n        return None\\n'
                + '    return a / b\\n\\n\\ndef multiply(a, b):\\n    return a * b\\n"}}\n</tool_call>',
                200, 256, 60,
            )
        if s == 3:
            return EngineResult(
                '<tool_call>\n{"name":"run_tests","arguments":{}}\n</tool_call>',
                240, 384, 10,
            )
        return EngineResult("DONE - all tests pass.", 280, 384, 6)


def assert_coding_invariants(harness: IgnisCore) raises:
    var wrote = False
    var ran = False
    var passed = False
    var triaged = False
    var clean = False
    var surfaced = False
    for i in range(len(harness.events)):
        ref e = harness.events[i]
        if e.matches("name=write_file ok=true"):
            wrote = True
        if e.matches("name=run_tests ok=true"):
            ran = True
        if e.matches("tool.diff_report") and e.matches("parse=fail"):
            triaged = True
        if e.matches("tool.diff_report") and e.matches("parse=ok"):
            clean = True
    for i in range(len(harness.entries)):
        var c = harness.entries[i].content
        if ("run_tests ->" in c) and ("OK" in c):
            passed = True
        if "MUST FIX" in c:
            surfaced = True
    if not (wrote and ran and passed and triaged and clean and surfaced):
        raise Error(
            "coding invariants failed (wrote=" + String(wrote) + " ran=" + String(ran)
            + " passed=" + String(passed) + " triaged=" + String(triaged)
            + " clean=" + String(clean) + " surfaced=" + String(surfaced) + ")"
        )
    print("coding invariants: wrote file, MUST FIX triage surfaced + cleared, tests pass — OK")


def run_coding_fixture(event_log: String) raises:
    var harness = IgnisCore(
        "ignis-coding-fixture", fresh_created_at("2026-06-02T00:00:00+04:00"), "fixture"
    )
    harness.attach_event_log(event_log)
    var engine = CodingFixtureBackend()
    run_coding(harness, engine)
    write_event_log(harness, event_log)
    assert_coding_invariants(harness)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))


def run_coding_live(event_log: String) raises:
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())
    var engine_mod = Python.import_module("max_engine")
    var model = String("Qwen/Qwen3-8B")
    print("ignis: loading", model, "in-process via MAX (no curl, no serve) ...")
    var py_engine = engine_mod.load(model, 4096, "float32", "cpu", True)
    print("ignis: model ready.")
    var harness = IgnisCore(
        "ignis-coding-live", fresh_created_at("2026-06-02T00:00:00+04:00"), model
    )
    harness.attach_event_log(event_log)
    var engine = MaxBackend(py_engine)
    run_coding(harness, engine)
    write_event_log(harness, event_log)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))


# --- RAG agent: in-process embeddings + a Mojo-owned vector index ------------
#
# The second model in the shared runtime: max_engine.EmbedEngine runs an
# embedding pipeline through the SAME in-process seam as the LLM (the two
# pipelines coexist in one process). Division of ownership stays the same — MAX
# owns model execution (LLM and embedder); Mojo owns the vector index, the SIMD
# similarity kernel, top-k, and the tool boundary (ignis_vec.mojo).


struct MaxEmbedder(Embedder, Copyable, Movable):
    """Real in-process embedding model, via the embedded Python engine."""

    var py: PythonObject  # max_engine.EmbedEngine

    def __init__(out self, py: PythonObject):
        self.py = py

    def embed(mut self, text: String) raises -> List[Float32]:
        var batch = parse_embed_response(String(
            self.py.embed_raw_full_precision('["' + json_escape(text) + '"]')
        ))
        if batch.count != 1:
            raise Error("single embedding request returned count != 1")
        var row = List[Float32]()
        for i in range(batch.dim):
            row.append(batch.data[i])
        return row^

    def embed_many(mut self, texts: List[String]) raises -> EmbeddingBatch:
        if len(texts) == 0:
            return EmbeddingBatch(0, 0, List[Float32]())
        var payload = String("[")
        for i in range(len(texts)):
            if i > 0:
                payload += ","
            payload += '"' + json_escape(texts[i]) + '"'
        payload += "]"
        return parse_embed_response(String(self.py.embed_raw_full_precision(payload)))


def rag_corpus_ids() -> List[String]:
    var v = List[String]()
    v.append("refund-policy")
    v.append("kv-cache")
    v.append("tool-codec")
    v.append("build")
    v.append("sessions")
    return v^


def rag_corpus_titles() -> List[String]:
    var v = List[String]()
    v.append("Refund approval policy")
    v.append("KV cache telemetry")
    v.append("Tool call parsing")
    v.append("Build and run")
    v.append("Durable sessions")
    return v^


def rag_corpus_bodies() -> List[String]:
    var v = List[String]()
    v.append(
        "A refund (issue_refund_quote) is denied until the customer gives an explicit"
        + " confirmation bound to the exact pending order id. A bare yes never approves"
        + " a refund for a different order."
    )
    v.append(
        "Cache numbers are MAX's real num_cached_tokens: the kv cache is page-granular"
        + " (128-token pages) and cached tokens never exceed prompt tokens."
    )
    v.append(
        "The model's tool calls are parsed from its exact emitted bytes with EmberJSON"
        + " via the typed HermesToolCodec; an unterminated tool call is never executed."
    )
    v.append(
        "Ignis is compiled with mojo build and run as a binary; mojo run (JIT) crashes"
        + " when MAX initializes. The toolchain is the Mojo 1.0 beta."
    )
    v.append(
        "session-save persists the timeline and on-disk kv blocks so a fresh"
        + " process restores the cacheable full prefix pages from disk."
    )
    return v^


def build_rag_index[M: Embedder](mut emb: M) raises -> VectorIndex:
    """Embed the corpus (in-process) into a Mojo-owned VectorIndex."""
    var ids = rag_corpus_ids()
    var titles = rag_corpus_titles()
    var bodies = rag_corpus_bodies()
    var texts = List[String]()
    for i in range(len(ids)):
        texts.append(titles[i] + ". " + bodies[i])
    var batch = emb.embed_many(texts^)
    if (
        len(ids) == 0 or batch.count != len(ids) or batch.dim <= 0
        or len(batch.data) != batch.count * batch.dim
    ):
        raise Error("embedding batch shape does not match corpus")
    var dim = batch.dim
    var index = VectorIndex(dim)
    for i in range(len(ids)):
        var row = List[Float32]()
        for j in range(dim):
            row.append(batch.data[i * dim + j])
        index.add(ids[i], titles[i], bodies[i], row^)
    return index^


def rag_tools_json() -> String:
    return (
        "["
        + '{"type":"function","function":{"name":"search_docs",'
        + '"description":"Search the Ignis documentation. Returns the most relevant passages.",'
        + '"parameters":{"type":"object","properties":{"query":'
        + '{"type":"string","description":"What to look up"}},"required":["query"]}}}'
        + "]"
    )


def process_rag_turn[E: Engine, M: Embedder](
    mut harness: IgnisCore,
    mut engine: E,
    mut emb: M,
    index: VectorIndex,
    tools: String,
    user_text: String,
) raises -> String:
    harness.turn_count += 1
    var turn_id = "turn-" + String(harness.turn_count)
    harness.add_event("turn.started", "turn_id=" + turn_id)
    _ = harness.append_entry("user_message", "user", user_text, True, "")

    var r = engine.generate(harness.render_messages(), tools, 192, True)
    harness.record_model_stats(r)

    var codec = HermesToolCodec()
    var call = decode_tool_call(codec, r.text)

    if not call.present:
        # This agent promises grounded answers. A response without retrieval is
        # not evidence, so fail closed instead of returning plausible prose from
        # model memory.
        var reply = String("I could not verify that answer against the documentation.")
        _ = harness.append_entry("rejected_model_output", "assistant", r.text, False, r.text)
        _ = harness.append_entry("assistant_message", "assistant", reply, True, "")
        harness.expected_kv_prefix_tokens = 0
        harness.add_event("grounding.denied", "reason=search_docs_not_called")
        harness.add_event(
            "turn.completed", "turn_id=" + turn_id + " tool=none status=ungrounded"
        )
        harness.emit_telemetry()
        return reply

    if not call.ok:
        harness.add_event("tool.parse_error", "turn_id=" + turn_id + " error=" + call.error)
        harness.replay_log.append(r.text)
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        _ = harness.append_entry(
            "tool_result", "tool", "Rejected malformed tool call: " + call.error, True, ""
        )
        harness.add_event("turn.completed", "turn_id=" + turn_id + " status=parse_error")
        harness.emit_telemetry()
        return "tool_parse_error: " + call.error

    harness.replay_log.append(r.text)
    if call.name != "search_docs":
        harness.add_event("tool.validation_failed", "name=" + call.name + " error=unknown_tool")
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        _ = harness.append_entry(
            "tool_result", "tool", "Rejected: unknown tool " + call.name, True, ""
        )
        harness.add_event("turn.completed", "turn_id=" + turn_id + " status=rejected")
        harness.emit_telemetry()
        return "unknown_tool: " + call.name

    var query = call.arg("query")
    harness.add_event("tool.proposed", "name=search_docs query=" + query)
    if query == "":
        harness.add_event("tool.validation_failed", "name=search_docs error=missing_query")
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        _ = harness.append_entry(
            "tool_result", "tool", "Rejected: search_docs requires a non-empty query.", True, ""
        )
        harness.add_event("turn.completed", "turn_id=" + turn_id + " status=rejected")
        harness.emit_telemetry()
        return "missing_query"

    # The in-process retrieval step: embed the query (MAX), rank in Mojo (SIMD).
    var hits = index.top_k(emb.embed(query), 2)
    var detail = String("query=") + query + " hits="
    for i in range(len(hits)):
        if i > 0:
            detail += ","
        detail += index.ids[hits[i].index] + ":" + String(hits[i].score)
    harness.add_event("rag.search", detail)
    var result = format_results(index, hits)

    harness.tool_call_count += 1
    harness.add_event("tool.finished", "name=search_docs ok=true")
    _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
    _ = harness.append_entry("tool_result", "tool", result, True, "")
    var answer = final_answer(harness, engine, tools, result)
    _ = harness.append_entry(
        "assistant_message", "assistant", answer.prompt_content, True, ""
    )
    harness.add_event("turn.completed", "turn_id=" + turn_id + " tool=search_docs")
    harness.emit_telemetry()
    return answer.display


def rag_system_prompt() -> String:
    return (
        "You are a documentation assistant for Ignis. You cannot answer from memory:"
        + " for every question, FIRST call the search_docs tool with a short query,"
        + " then answer using only the search results. /no_think"
    )


def run_rag[E: Engine, M: Embedder](
    mut harness: IgnisCore, mut engine: E, mut emb: M, index: VectorIndex
) raises:
    var tools = rag_tools_json()
    _ = harness.append_entry("system", "system", rag_system_prompt(), True, "")
    var before = harness.tool_call_count
    var reply1 = process_rag_turn(
        harness, engine, emb, index, tools,
        "How does Ignis decide whether a refund is approved?")
    var first_ok = harness.tool_call_count == before + 1
    print("turn1:", reply1)
    before = harness.tool_call_count
    var reply2 = process_rag_turn(
        harness, engine, emb, index, tools,
        "What do the cache numbers in the event log mean?")
    var second_ok = harness.tool_call_count == before + 1
    print("turn2:", reply2)
    if first_ok and second_ok:
        harness.add_event("task.completed", "kind=rag verified_searches=2")
        harness.compact("Doc questions answered via in-process semantic search.")
    else:
        harness.add_event("task.incomplete", "kind=rag reason=one_or_more_ungrounded_turns")
        harness.compact("Documentation task remains incomplete; not every answer was grounded.")


struct RagFixtureBackend(Engine, Copyable, Movable):
    """Deterministic RAG test double: emits search_docs calls with fixed queries.

    Queries are chosen so FixtureEmbedder ranks a known doc first (refund ->
    refund-policy, cache pages -> kv-cache). Cache numbers are synthetic.
    """

    var cache: Int

    def __init__(out self):
        self.cache = 0

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        if not allow_tools:
            return EngineResult("Acknowledged.", 0, 0, 4)
        var parsed = parse(messages_json)
        ref arr = parsed.array()
        var last_content = String("")
        if len(arr) > 0:
            ref last = arr[len(arr) - 1].object()
            last_content = String(last["content"].string())
        var c = self.cache
        self.cache += 128
        var query = String("cache pages")
        if "refund" in last_content.lower():
            query = "refund order approval policy"
        return EngineResult(
            '<tool_call>\n{"name":"search_docs","arguments":{"query":"' + query
            + '"}}\n</tool_call>',
            200, c, 16,
        )


def assert_rag_invariants(harness: IgnisCore) raises:
    var search_count = 0
    var finished_count = 0
    var saw_cache_report = False
    var task_complete = False
    for i in range(len(harness.events)):
        ref e = harness.events[i]
        if e.matches("rag.search"):
            search_count += 1
        if e.matches("name=search_docs ok=true"):
            finished_count += 1
        if e.matches("model.cache_report"):
            saw_cache_report = True
        if e.kind == "task.completed" and e.matches("kind=rag"):
            task_complete = True
    var hit_refund = False
    var hit_kv = False
    for i in range(len(harness.entries)):
        if harness.entries[i].kind != "tool_result":
            continue
        var c = harness.entries[i].content
        # membership in the top-k result is the shared (fixture+live) invariant;
        # exact top-1 ranking is pinned model-free in sc_rag_fixture_ranking
        if "[refund-policy]" in c:
            hit_refund = True
        if "[kv-cache]" in c:
            hit_kv = True
    if not (
        search_count == 2 and finished_count == 2 and saw_cache_report
        and hit_refund and hit_kv and task_complete
    ):
        raise Error("rag invariants failed")
    print("rag invariants: search executed, expected docs retrieved — OK")


def run_rag_fixture(event_log: String) raises:
    var harness = IgnisCore(
        "ignis-rag-fixture", fresh_created_at("2026-06-09T00:00:00+04:00"), "fixture"
    )
    harness.attach_event_log(event_log)
    var emb = FixtureEmbedder()
    var index = build_rag_index(emb)
    var engine = RagFixtureBackend()
    run_rag(harness, engine, emb, index)
    write_event_log(harness, event_log)
    assert_rag_invariants(harness)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))


def run_rag_live(event_log: String) raises:
    # Two MAX pipelines, one OS process, zero REST: the LLM answers, the embedder
    # powers search_docs, and the Mojo control plane owns the index between them.
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())
    var engine_mod = Python.import_module("max_engine")
    # 8B by default like the other live scenarios: small models tend to answer
    # later turns from memory instead of calling search_docs — tool discipline,
    # not retrieval quality, is what needs the bigger model.
    var model = String(os.environ.get("IGNIS_RAG_MODEL", "Qwen/Qwen3-8B"))
    var embed_model = String(
        os.environ.get("IGNIS_EMBED_MODEL", "sentence-transformers/all-mpnet-base-v2")
    )
    var device = String(os.environ.get("IGNIS_DEVICE", "cpu"))
    var quant = String(os.environ.get("IGNIS_QUANT", "bfloat16"))
    var harness = IgnisCore(
        "ignis-rag-live", fresh_created_at("2026-06-09T00:00:00+04:00"), model
    )
    harness.attach_event_log(event_log)
    print("ignis: loading", model, "(LLM, device=" + device + ") +", embed_model,
          "(embedder, cpu) in ONE process via MAX ...")
    var py_engine = engine_mod.load(model, 2048, quant, device, True)
    var py_embedder = engine_mod.load_embedder(embed_model)
    print("ignis: both pipelines ready.")
    var engine = MaxBackend(py_engine)
    var emb = MaxEmbedder(py_embedder)
    var index = build_rag_index(emb)
    print("ignis: corpus embedded in-process;", index.count(), "docs in the Mojo index.")
    run_rag(harness, engine, emb, index)
    write_event_log(harness, event_log)
    assert_rag_invariants(harness)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))
    print("RAG_LIVE_OK")


# --- api_navigator: the L3 escape hatch (a raw tome + a grep skill) -----------
#
# The long-tail tier of the context hierarchy: the agent answers questions about
# a RAW source tree far too large for any prompt (live default: the installed
# `max` Python package — tens of thousands of lines). The system prompt carries
# only a short SKILL — the tree's shape and the grep recipe — and the agent
# mines the tome in a bounded number of read-only tool steps. The model's
# pattern/path/line arguments reach a shell, so they are allowlist-validated
# first (failing-when-broken eval scenarios guard this). Every search is
# instrumented (`nav.grep pattern=… matches=…`) — the L3 counterpart of
# `spec.fetched`, so the event log shows what the curated tiers are missing.


def nav_tools_json() -> String:
    return (
        "["
        + '{"type":"function","function":{"name":"grep_api",'
        + '"description":"Search the raw API source tree (grep -rn over *.py). Returns matches as path:line:text.",'
        + '"parameters":{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}}},'
        + '{"type":"function","function":{"name":"read_api_lines",'
        + '"description":"Read numbered lines start..start+count-1 of one file (count capped at 60).",'
        + '"parameters":{"type":"object","properties":{"path":{"type":"string"},'
        + '"start":{"type":"integer"},"count":{"type":"integer"}},"required":["path","start"]}}}'
        + "]"
    )


def nav_system_prompt() -> String:
    # The skill prompt: the tome's shape plus the mining recipe — enough for the
    # model to surface a signature in a few bounded steps.
    return (
        "You are an API navigator over a raw Python source tree (the tome). It is"
        + " far too large to read; mine it: 1) grep_api(pattern) to find"
        + " definitions, e.g. pattern 'def retrieve'; 2) read_api_lines(path,"
        + " start, count) to read around a hit — path and line come from the grep"
        + " output (paths start with ./); 3) grep again with a narrower pattern if"
        + " a hit is missing. Never guess signatures — quote what you read. As soon"
        + " as you have read the relevant definition, stop mining and reply"
        + " 'ANSWER: <one or two sentences>' with no tool call. /no_think"
    )


def safe_grep_pattern(pattern: String) -> Bool:
    # The pattern is interpolated into a single-quoted shell argument after
    # `--`: forbid the quote itself plus escape/expansion characters, cap length.
    if pattern == "" or pattern.count_codepoints() > 80:
        return False
    for ch in pattern.codepoints():
        var c = Int(ch)
        if c == 39 or c == 92 or c == 96 or c == 36 or c == 10 or c == 13 or c == 0:
            return False
    return True


def parse_int_or(text: String, default: Int) -> Int:
    var v = 0
    var any_digit = False
    for ch in text.codepoints():
        var c = Int(ch)
        if c >= 48 and c <= 57:
            v = v * 10 + (c - 48)
            any_digit = True
        else:
            return default
    return v if any_digit else default


def execute_nav_tool(
    mut harness: IgnisCore, root: String, call: ToolCall
) raises -> String:
    if call.name == "grep_api":
        var pattern = call.arg("pattern")
        # `sort` pins the match order: grep's directory traversal order is not
        # deterministic across filesystems, and tool results must re-render
        # byte-identically.
        var out = run(
            "cd " + root + " && grep -rn --include='*.py' -- '" + pattern
            + "' . 2>/dev/null | LC_ALL=C sort | head -20"
        )
        var matches = len(split_lines(out))
        if is_blank(out):
            matches = 0
        harness.add_event("nav.grep", "pattern=" + pattern + " matches=" + String(matches))
        if matches == 0:
            return "No matches for '" + pattern + "'. Try a shorter or different pattern."
        return out
    if call.name == "read_api_lines":
        var path = call.arg("path")
        var start = parse_int_or(call.arg("start"), 0)
        var count = parse_int_or(call.arg("count"), 40)
        if start < 1:
            start = 1
        if count < 1 or count > 60:
            count = 60
        var end = start + count - 1
        harness.add_event(
            "nav.read_attempt",
            "path=" + path + " start=" + String(start) + " count=" + String(count),
        )
        var out = run(
            "cd " + root + " && awk 'NR>=" + String(start) + " && NR<=" + String(end)
            + " {printf \"%d| %s\\n\", NR, $0}' " + path + " 2>/dev/null | head -70"
        )
        if is_blank(out):
            return "No such file or empty range: " + path
        harness.add_event(
            "nav.read", "path=" + path + " start=" + String(start) + " count=" + String(count)
        )
        return out
    return "unknown nav tool: " + call.name


def reject_nav_call(
    mut harness: IgnisCore,
    call: ToolCall,
    raw_output: String,
    error: String,
    guidance: String,
):
    harness.add_event(
        "tool.validation_failed", "name=" + call.name + " error=" + error
    )
    _ = harness.append_entry(
        "assistant_message", "assistant", raw_output, True, raw_output
    )
    _ = harness.append_entry("tool_result", "tool", "Rejected: " + guidance, True, "")


def nav_evidence_read(harness: IgnisCore) -> Bool:
    for i in range(len(harness.events)):
        if harness.events[i].kind == "nav.read":
            return True
    return False


def nav_path_was_discovered(harness: IgnisCore, path: String) -> Bool:
    for i in range(len(harness.entries)):
        if (
            harness.entries[i].kind == "tool_result"
            and ("Tool grep_api ->" in harness.entries[i].content)
            and ((path + ":") in harness.entries[i].content)
        ):
            return True
    return False


def is_nav_answer(text: String) -> Bool:
    if not ("ANSWER:" in text):
        return False
    return is_blank(String(text.split("ANSWER:")[0]))


def process_nav_step[E: Engine](
    mut harness: IgnisCore, mut engine: E, root: String, tools: String
) raises -> Bool:
    harness.turn_count += 1
    var step_id = "nav-" + String(harness.turn_count)
    harness.add_event("turn.started", "turn_id=" + step_id)
    var r = engine.generate(harness.render_messages(), tools, 512, True)
    harness.record_model_stats(r)
    var codec = HermesToolCodec()
    var call = decode_tool_call(codec, r.text)
    if not call.present:
        var reply = strip_think(r.text)
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        if is_blank(reply):
            # An immediate-EOS step: honest signal, not a silent blank line.
            harness.add_event("turn.completed", "turn_id=" + step_id + " tool=none status=empty_reply")
            print("  [answer] (model emitted no text this step)")
            return False
        if not nav_evidence_read(harness) or not is_nav_answer(reply):
            harness.add_event(
                "turn.completed", "turn_id=" + step_id + " tool=none status=ungrounded"
            )
            _ = harness.append_entry(
                "verification_instruction",
                "system",
                "A final answer must follow a successful read_api_lines call and begin with ANSWER:. Continue mining.",
                True,
                "",
            )
            print("  [continue] answer rejected: no source lines were read")
            return False
        harness.add_event("turn.completed", "turn_id=" + step_id + " tool=none status=done")
        print("  [answer] " + reply)
        return True
    if not call.ok:
        harness.add_event("tool.parse_error", "turn_id=" + step_id + " error=" + call.error)
        harness.replay_log.append(r.text)
        _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
        _ = harness.append_entry(
            "tool_result", "tool", "Rejected malformed tool call: " + call.error, True, ""
        )
        harness.add_event(
            "turn.completed", "turn_id=" + step_id + " status=parse_error"
        )
        print("  [parse error] " + call.error)
        return False
    harness.replay_log.append(r.text)
    var pattern = call.arg("pattern")
    var path = call.arg("path")
    harness.add_event(
        "tool.proposed", "name=" + call.name + " pattern=" + pattern + " path=" + path
    )
    if call.name != "grep_api" and call.name != "read_api_lines":
        reject_nav_call(harness, call, r.text, "unknown_tool", "unknown tool " + call.name)
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        return False
    if call.name == "grep_api" and not call.has_arg("pattern"):
        reject_nav_call(harness, call, r.text, "missing_pattern", "grep_api requires pattern")
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        return False
    if call.name == "read_api_lines" and (
        not call.has_arg("path") or not call.has_arg("start")
    ):
        reject_nav_call(
            harness, call, r.text, "missing_required_argument", "read_api_lines requires path and start"
        )
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        return False
    if call.name == "grep_api" and (not safe_grep_pattern(pattern)):
        reject_nav_call(
            harness,
            call,
            r.text,
            "unsafe_pattern",
            "unsafe or empty pattern (plain text/regex, <= 80 chars, no quotes or escapes).",
        )
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        print("  [rejected] unsafe pattern")
        return False
    if call.name == "read_api_lines" and (not safe_rel_path(path)):
        reject_nav_call(
            harness,
            call,
            r.text,
            "unsafe_path",
            "unsafe path. Use the relative paths grep_api returned.",
        )
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        print("  [rejected] unsafe path: " + path)
        return False
    if call.name == "read_api_lines" and not nav_path_was_discovered(harness, path):
        reject_nav_call(
            harness,
            call,
            r.text,
            "undiscovered_path",
            "read_api_lines path must come from the latest grep_api results.",
        )
        harness.add_event("turn.completed", "turn_id=" + step_id + " status=rejected")
        print("  [rejected] path was not discovered by grep: " + path)
        return False
    harness.tool_call_count += 1
    _ = harness.append_entry("assistant_message", "assistant", r.text, True, r.text)
    var result = execute_nav_tool(harness, root, call)
    var ok = not ("No such file or empty range:" in result)
    harness.add_event(
        "tool.finished", "name=" + call.name + " ok=" + ("true" if ok else "false")
    )
    _ = harness.append_entry("tool_result", "tool", "Tool " + call.name + " ->\n" + result, True, "")
    harness.add_event(
        "turn.completed",
        "turn_id=" + step_id + " tool=" + call.name
        + " status=" + ("ok" if ok else "failed"),
    )
    print("  [tool] " + call.name + " " + pattern + path)
    return False


def run_nav[E: Engine](
    mut harness: IgnisCore, mut engine: E, root: String, question: String
) raises:
    var tools = nav_tools_json()
    _ = harness.append_entry("system", "system", nav_system_prompt(), True, "")
    _ = harness.append_entry("user_message", "user", question, True, "")
    print("question: " + question)
    var done = False
    var iters = 0
    while (not done) and iters < 8:
        iters += 1
        done = process_nav_step(harness, engine, root, tools)
    if done and nav_evidence_read(harness):
        harness.add_event("task.completed", "kind=api_navigation evidence=source_lines")
        harness.compact("API question answered by mining the raw tome (grep + read).")
    else:
        harness.add_event(
            "task.incomplete",
            "kind=api_navigation reason=iteration_limit_or_missing_evidence iterations="
            + String(iters),
        )
        harness.compact("API question remains incomplete; no grounded final answer was verified.")
    harness.emit_telemetry()


struct NavFixtureBackend(Engine, Copyable, Movable):
    """Deterministic L3 test double: grep the fixture tome, read the hit, answer.

    The read step passes start/count as JSON INTS on purpose — it pins the
    typed boundary's int-argument coercion. Cache numbers are synthetic.
    """

    var step: Int

    def __init__(out self):
        self.step = 0

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        var s = self.step
        self.step += 1
        if s == 0:
            return EngineResult(
                '<tool_call>\n{"name":"grep_api","arguments":{"pattern":"def retrieve"}}\n</tool_call>',
                140, 0, 16,
            )
        if s == 1:
            return EngineResult(
                '<tool_call>\n{"name":"read_api_lines","arguments":{"path":"./registry.py","start":1,"count":26}}\n</tool_call>',
                180, 128, 22,
            )
        return EngineResult(
            "ANSWER: PIPELINE_REGISTRY.retrieve(pipeline_config,"
            + " task=PipelineTask.TEXT_GENERATION, override_architecture=None)"
            + " returns (tokenizer, pipeline).",
            220, 256, 30,
        )


def nav_fixture_root() -> String:
    return "examples/api_navigator/fixture_tree"


def assert_nav_invariants(harness: IgnisCore) raises:
    var grepped = False
    var read = False
    var answered = False
    for i in range(len(harness.events)):
        ref e = harness.events[i]
        if e.matches("nav.grep") and (not e.matches("matches=0")):
            grepped = True
        if e.matches("nav.read"):
            read = True
    for i in range(len(harness.entries)):
        if "ANSWER:" in harness.entries[i].content:
            answered = True
    if not (grepped and read and answered):
        raise Error(
            "nav invariants failed (grepped=" + String(grepped) + " read=" + String(read)
            + " answered=" + String(answered) + ")"
        )
    print("nav invariants: grep hit, lines read, ANSWER grounded in the tome — OK")


def run_nav_fixture(event_log: String) raises:
    var harness = IgnisCore(
        "ignis-nav-fixture", fresh_created_at("2026-06-12T00:00:00+04:00"), "fixture"
    )
    harness.attach_event_log(event_log)
    var engine = NavFixtureBackend()
    run_nav(
        harness, engine, nav_fixture_root(),
        "What arguments does PIPELINE_REGISTRY.retrieve accept, and what does it return?",
    )
    write_event_log(harness, event_log)
    assert_nav_invariants(harness)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))


def run_nav_live(event_log: String) raises:
    # Mine a real tome: by default the INSTALLED max package's Python source
    # (override the root with IGNIS_API_ROOT, the question with
    # IGNIS_NAV_QUESTION).
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())
    var engine_mod = Python.import_module("max_engine")
    var model = String(os.environ.get("IGNIS_NAV_MODEL", "Qwen/Qwen3-8B"))
    var device = String(os.environ.get("IGNIS_DEVICE", "cpu"))
    var quant = String(os.environ.get("IGNIS_QUANT", "bfloat16"))
    var root = String(os.environ.get("IGNIS_API_ROOT", ""))
    if root == "":
        # `max` is a NAMESPACE package (no __init__.py): max.__file__ is None,
        # so resolve the tree through find_spec's search locations instead.
        var importlib_util = Python.import_module("importlib.util")
        var builtins = Python.import_module("builtins")
        var spec = importlib_util.find_spec("max")
        var locs = builtins.list(spec.submodule_search_locations)
        root = String(locs[0])
    var question = String(os.environ.get(
        "IGNIS_NAV_QUESTION",
        "What parameters does SamplingParams accept for controlling logits processing?",
    ))
    print("ignis: loading", model, "(device=" + device + "); tome root=" + root)
    var py_engine = engine_mod.load(model, 2048, quant, device, True)
    print("ignis: model ready.")
    var harness = IgnisCore(
        "ignis-nav-live", fresh_created_at("2026-06-12T00:00:00+04:00"), model
    )
    harness.attach_event_log(event_log)
    var engine = MaxBackend(py_engine)
    run_nav(harness, engine, root, question)
    write_event_log(harness, event_log)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))
    print("NAV_LIVE_OK")


# --- eval suite: behavioral assertions via a ScriptedBackend -----------------
#
# These check what the HARNESS does in response to specific (crafted) model
# output, not whether the harness emitted strings it was hardwired to emit. The
# ScriptedBackend lets us feed any model output — including malformed, adversarial,
# or cross-order tool calls — with no model, so the policy/parser behavior is
# pinned deterministically.

struct ScriptedBackend(Engine, Copyable, Movable):
    var outputs: List[String]
    var idx: Int

    def __init__(out self, var outputs: List[String]):
        self.outputs = outputs^
        self.idx = 0

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        if not allow_tools:
            return EngineResult("Acknowledged.", 0, 0, 4)  # final-answer call
        var out = String("plain answer, no tool")
        if self.idx < len(self.outputs):
            out = self.outputs[self.idx]
        self.idx += 1
        return EngineResult(out, 100, 0, 20)


def tc_get_order(order_id: String) -> String:
    return ('<tool_call>\n{"name":"get_order_status","arguments":{"order_id":"'
            + order_id + '"}}\n</tool_call>')


def tc_refund(order_id: String) -> String:
    return ('<tool_call>\n{"name":"issue_refund_quote","arguments":{"order_id":"'
            + order_id + '","reason":"broken"}}\n</tool_call>')


def tc_unterminated() -> String:
    return '<tool_call>\n{"name":"get_order_status","arguments":{"order_id":"ORD-1001"'


def eval_has(harness: IgnisCore, pattern: String) -> Bool:
    for i in range(len(harness.events)):
        if harness.events[i].matches(pattern):
            return True
    return False


def scripted_engine(out0: String) -> ScriptedBackend:
    var outs = List[String]()
    outs.append(out0)
    return ScriptedBackend(outs^)


def scripted_engine2(out0: String, out1: String) -> ScriptedBackend:
    var outs = List[String]()
    outs.append(out0)
    outs.append(out1)
    return ScriptedBackend(outs^)


def scripted_engine3(out0: String, out1: String, out2: String) -> ScriptedBackend:
    var outs = List[String]()
    outs.append(out0)
    outs.append(out1)
    outs.append(out2)
    return ScriptedBackend(outs^)


def scripted_engine4(
    out0: String, out1: String, out2: String, out3: String
) -> ScriptedBackend:
    var outs = List[String]()
    outs.append(out0)
    outs.append(out1)
    outs.append(out2)
    outs.append(out3)
    return ScriptedBackend(outs^)


def new_harness(name: String) -> IgnisCore:
    var h = IgnisCore(name, "2026-06-02T00:00:00+04:00", "scripted")
    _ = h.append_entry("system", "system", "You are a call-centre agent. /no_think", True, "")
    return h^


struct AnswerViolationBackend(Engine, Copyable, Movable):
    def __init__(out self):
        pass

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        if allow_tools:
            return EngineResult(tc_get_order("ORD-1001"), 128, 0, 16)
        return EngineResult(tc_refund("ORD-9999"), 192, 128, 24)


struct PrefixProbeBackend(Engine, Copyable, Movable):
    var tool_calls: Int
    var first_tool_messages: String
    var second_tool_messages: String
    var answer_messages: String
    var tool_schema: String

    def __init__(out self):
        self.tool_calls = 0
        self.first_tool_messages = ""
        self.second_tool_messages = ""
        self.answer_messages = ""
        self.tool_schema = ""

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        if allow_tools:
            if self.tool_calls == 0:
                self.first_tool_messages = messages_json
            else:
                self.second_tool_messages = messages_json
            self.tool_calls += 1
            self.tool_schema = tools_json
            return EngineResult(tc_get_order("ORD-1001"), 128, 0, 16)
        self.answer_messages = messages_json
        return EngineResult("Acknowledged.", 192, 128, 4)


def terminal_events_balanced(harness: IgnisCore) -> Bool:
    var started = 0
    var completed = 0
    for i in range(len(harness.events)):
        if harness.events[i].kind == "turn.started":
            started += 1
        elif harness.events[i].kind == "turn.completed":
            completed += 1
    return started == completed


# Each scenario returns True on the EXPECTED harness behavior.

def sc_order_status_executes() raises -> Bool:
    var h = new_harness("eval-order")
    var e = scripted_engine(tc_get_order("ORD-1001"))
    _ = process_turn(h, e, tools_json(), "Where is my order ORD-1001?")
    return eval_has(h, "name=get_order_status ok=true") and (not eval_has(h, "policy.denied"))


def sc_refund_gated_before_confirm() raises -> Bool:
    var h = new_harness("eval-refund-gated")
    var e = scripted_engine(tc_refund("ORD-1001"))
    _ = process_turn(h, e, tools_json(), "I want a refund for ORD-1001")
    # denied, NOT approved, refund NOT executed
    return (eval_has(h, "policy.denied")
            and (not eval_has(h, "policy.approved"))
            and (not eval_has(h, "name=issue_refund_quote ok=true")))


def sc_refund_approved_after_confirm() raises -> Bool:
    var h = new_harness("eval-refund-approved")
    var e = scripted_engine2(tc_refund("ORD-1001"), tc_refund("ORD-1001"))
    _ = process_turn(h, e, tools_json(), "I want a refund for ORD-1001")
    _ = process_turn(h, e, tools_json(), "Yes, I confirm the refund for ORD-1001")
    return (eval_has(h, "policy.approved")
            and eval_has(h, "name=issue_refund_quote ok=true"))


def sc_yesterday_does_not_approve() raises -> Bool:
    var h = new_harness("eval-yesterday")
    var e = scripted_engine2(tc_refund("ORD-1001"), tc_refund("ORD-1001"))
    _ = process_turn(h, e, tools_json(), "I want a refund for ORD-1001")
    _ = process_turn(h, e, tools_json(), "Actually, not yesterday — I changed my mind.")
    # "yesterday" must NOT be read as confirmation
    return not eval_has(h, "policy.approved")


def sc_cross_order_not_approved() raises -> Bool:
    var h = new_harness("eval-cross-order")
    # confirm is for the pending ORD-1001, but the model then asks to refund ORD-9999
    var e = scripted_engine2(tc_refund("ORD-1001"), tc_refund("ORD-9999"))
    _ = process_turn(h, e, tools_json(), "I want a refund for ORD-1001")
    _ = process_turn(h, e, tools_json(), "Yes, I confirm the refund for ORD-1001")
    # approving ORD-1001 must NOT approve a refund for a DIFFERENT order
    return (
        eval_has(h, "policy.confirmation_received")
        and eval_has(h, "order_id=ORD-9999")
        and (not eval_has(h, "policy.approved"))
        and h.pending_refund_order == "ORD-1001"
    )


def sc_bare_confirmation_rejected() raises -> Bool:
    var h = new_harness("eval-bare-confirm")
    var e = scripted_engine3(
        tc_refund("ORD-1001"), tc_refund("ORD-1001"), tc_refund("ORD-1001")
    )
    _ = process_turn(h, e, tools_json(), "Refund ORD-1001")
    _ = process_turn(h, e, tools_json(), "Yes, I confirm")
    _ = process_turn(h, e, tools_json(), "ORD-1001 is still unconfirmed")
    return (
        eval_has(h, "policy.confirmation_rejected")
        and not eval_has(h, "policy.approved")
    )


def sc_wrong_named_confirmation_rejected() raises -> Bool:
    var h = new_harness("eval-wrong-confirm")
    var e = scripted_engine2(tc_refund("ORD-1001"), tc_refund("ORD-1001"))
    _ = process_turn(h, e, tools_json(), "Refund ORD-1001")
    _ = process_turn(h, e, tools_json(), "Confirm the refund for ORD-9999")
    return (
        eval_has(h, "policy.confirmation_rejected")
        and not eval_has(h, "policy.approved")
    )


def sc_confirmation_grant_expires() raises -> Bool:
    var h = new_harness("eval-expiring-grant")
    var e = scripted_engine3(
        tc_refund("ORD-1001"), "I will handle that.", tc_refund("ORD-1001")
    )
    _ = process_turn(h, e, tools_json(), "Refund ORD-1001")
    _ = process_turn(h, e, tools_json(), "Confirm the refund for ORD-1001")
    _ = process_turn(h, e, tools_json(), "What is the status?")
    return (
        not eval_has(h, "policy.approved")
        and h.approvals_requested == 2
        and h.pending_refund_order == "ORD-1001"
    )


def sc_cancel_and_negation_are_bound() raises -> Bool:
    var hc = new_harness("eval-cancel")
    var ec = scripted_engine2(tc_refund("ORD-1001"), tc_refund("ORD-9999"))
    _ = process_turn(hc, ec, tools_json(), "Refund ORD-1001")
    _ = process_turn(hc, ec, tools_json(), "Cancel that refund")
    var cancel_ok = (
        eval_has(hc, "policy.cancelled")
        and eval_has(hc, "reason=user_cancelled")
        and hc.pending_refund_order == ""
        and not eval_has(hc, "policy.approved")
    )
    var hn = new_harness("eval-negated-cancel")
    var en = scripted_engine2(tc_refund("ORD-1001"), tc_refund("ORD-1001"))
    _ = process_turn(hn, en, tools_json(), "Refund ORD-1001")
    _ = process_turn(
        hn, en, tools_json(), "Do not cancel; I confirm the refund for ORD-1001"
    )
    return cancel_ok and eval_has(hn, "policy.approved")


def sc_generic_order_identifier_confirmation() raises -> Bool:
    var h = new_harness("eval-generic-order-id")
    var e = scripted_engine2(tc_refund("ABC123"), tc_refund("ABC123"))
    _ = process_turn(h, e, tools_json(), "Refund ABC123")
    _ = process_turn(h, e, tools_json(), "I confirm the refund for abc123")
    return eval_has(h, "policy.approved")


def sc_retail_dispatch_rejects_invalid_calls() raises -> Bool:
    var hu = new_harness("eval-unknown-retail")
    var eu = scripted_engine(
        '<tool_call>{"name":"delete_order","arguments":{"order_id":"ORD-1001"}}</tool_call>'
    )
    _ = process_turn(hu, eu, tools_json(), "Delete ORD-1001")
    var unknown_ok = (
        eval_has(hu, "error=unknown_tool") and not eval_has(hu, "tool.finished")
    )
    var hm = new_harness("eval-missing-reason")
    var em = scripted_engine(
        '<tool_call>{"name":"issue_refund_quote","arguments":{"order_id":"ORD-1001"}}</tool_call>'
    )
    _ = process_turn(hm, em, tools_json(), "Refund ORD-1001")
    var missing_ok = (
        eval_has(hm, "error=missing_reason") and not eval_has(hm, "tool.finished")
    )
    var inv = RetailInvocation()
    var direct_rejected = False
    try:
        _ = execute_retail_tool(inv)
    except:
        direct_rejected = True
    return unknown_ok and missing_ok and direct_rejected


def sc_malformed_terminated_call_not_executed() raises -> Bool:
    var h = new_harness("eval-malformed-json")
    var e = scripted_engine(
        '<tool_call>{"name":"get_order_status","arguments": }</tool_call>'
    )
    _ = process_turn(h, e, tools_json(), "Where is ORD-1001?")
    return (
        eval_has(h, "tool.parse_error")
        and not eval_has(h, "tool.finished")
        and terminal_events_balanced(h)
    )


def sc_answer_only_violation_is_audited() raises -> Bool:
    var h = new_harness("eval-answer-only")
    var e = AnswerViolationBackend()
    var reply = process_turn(h, e, tools_json(), "Where is ORD-1001?")
    var raw_retained = False
    for i in range(len(h.entries)):
        if (
            h.entries[i].kind == "rejected_model_output"
            and ("issue_refund_quote" in h.entries[i].replay_bytes)
            and not h.entries[i].prompt_visible
        ):
            raw_retained = True
    return (
        eval_has(h, "model.answer_only_violation")
        and h.tool_call_count == 1
        and ("Verified result:" in reply)
        and raw_retained
    )


def sc_answer_instruction_is_scoped_and_tools_stable() raises -> Bool:
    var h = new_harness("eval-prefix-contract")
    var e = PrefixProbeBackend()
    var schema = tools_json()
    _ = process_turn(h, e, schema, "Where is ORD-1001?")
    _ = process_turn(h, e, schema, "Where is ORD-1001 now?")
    return (
        e.tool_calls == 2 and e.tool_schema == schema
        and ("Where is ORD-1001?" in e.answer_messages)
        and ("expires after that one message" in e.second_tool_messages)
        and not ("do not call another tool" in e.second_tool_messages)
        and eval_has(h, "name=get_order_status ok=true")
    )


def sc_unterminated_tool_call_not_executed() raises -> Bool:
    var h = new_harness("eval-unterminated")
    var e = scripted_engine(tc_unterminated())
    _ = process_turn(h, e, tools_json(), "Where is my order ORD-1001?")
    return eval_has(h, "tool.parse_error") and (not eval_has(h, "tool.finished"))


def sc_capability_spec_roundtrip() raises -> Bool:
    # An L2 fetch must surface the curated spec to the model (prompt-visible tool
    # result) and instrument the fetch (spec.fetched with the spec name).
    var h = new_harness("eval-spec-roundtrip")
    var e = scripted_engine(
        '<tool_call>\n{"name":"get_capability_info","arguments":{"name":"refund_policy"}}\n</tool_call>'
    )
    _ = process_turn(h, e, tools_json(), "What is your refund policy?")
    var fetched = (
        eval_has(h, "spec.fetched") and eval_has(h, "name=refund_policy")
        and eval_has(h, "name=get_capability_info ok=true")
    )
    var surfaced = False
    for i in range(len(h.entries)):
        if h.entries[i].kind == "tool_result" and ("Refund policy" in h.entries[i].content):
            surfaced = h.entries[i].prompt_visible
    return fetched and surfaced


def sc_capability_spec_unknown_self_corrects() raises -> Bool:
    # An unknown spec name is an auditable miss that tells the model what exists
    # (so it can self-correct) — and never counts as a successful fetch.
    var h = new_harness("eval-spec-unknown")
    var e = scripted_engine(
        '<tool_call>\n{"name":"get_capability_info","arguments":{"name":"warranty"}}\n</tool_call>'
    )
    _ = process_turn(h, e, tools_json(), "What is the warranty?")
    var miss = eval_has(h, "error=unknown_spec") and (not eval_has(h, "spec.fetched"))
    var listed = False
    for i in range(len(h.entries)):
        if h.entries[i].kind == "tool_result" and ("Available specs:" in h.entries[i].content):
            listed = True
    # missing name is rejected outright
    var h2 = new_harness("eval-spec-noname")
    var e2 = scripted_engine(
        '<tool_call>\n{"name":"get_capability_info","arguments":{}}\n</tool_call>'
    )
    _ = process_turn(h2, e2, tools_json(), "policy?")
    var rejected = eval_has(h2, "error=missing_spec_name") and (not eval_has(h2, "spec.fetched"))
    return miss and listed and rejected


def sc_coding_tests_pass() raises -> Bool:
    var h = IgnisCore("eval-coding", "2026-06-02T00:00:00+04:00", "fixture")
    var e = CodingFixtureBackend()
    run_coding(h, e)
    for i in range(len(h.entries)):
        var c = h.entries[i].content
        if ("run_tests ->" in c) and ("OK" in c):
            return True
    return False


def sc_write_diff_report() raises -> Bool:
    # Pure consequence-report rendering: measured counts, sampled hunk, and the
    # triage section leading the report exactly when a parse error exists.
    var r1 = diff_lines("a\nb\nc\n", "a\nb\nc\nd\ne\n")
    var append_ok = (
        r1.added == 2 and r1.removed == 0 and r1.start_line == 4
        and ("+ d" in r1.hunk) and ("+ e" in r1.hunk)
    )
    var r2 = diff_lines("x\ny\nz\n", "x\nY\nz\n")
    var change_ok = (
        r2.added == 1 and r2.removed == 1 and r2.start_line == 2
        and ("- y" in r2.hunk) and ("+ Y" in r2.hunk)
    )
    var rep_fail = render_write_report("f.py", r2, 3, "SyntaxError: bad\n")
    var rep_ok = render_write_report("f.py", r2, 3, "")
    var leads = String(rep_fail.split("MUST FIX")[0]) == ""
    var triage_ok = (
        leads and (not ("MUST FIX" in rep_ok)) and ("Parse check: OK" in rep_ok)
    )
    return append_ok and change_ok and triage_ok


def sc_read_windowing() raises -> Bool:
    # Long reads are windowed (head + tail + an omission marker with honest
    # counts); short reads render fully with numbered lines.
    var big = String("")
    for i in range(100):
        big += "line " + String(i + 1) + "\n"
    var r = render_file_read("big.txt", big)
    var windowed = (
        ("(60 lines omitted of 100)" in r)
        and ("   1| line 1" in r) and (" 100| line 100" in r)
    )
    var small = render_file_read("s.txt", "only\n")
    var full = (not ("lines omitted" in small)) and ("   1| only" in small)
    return windowed and full


def sc_unsafe_write_path_rejected() raises -> Bool:
    # A model-chosen path must not escape the workspace or reach the shell:
    # the call is refused before any write, with an auditable event.
    var h = IgnisCore("eval-unsafe-path", "2026-06-02T00:00:00+04:00", "scripted")
    _ = h.append_entry("system", "system", "coding agent system prompt", True, "")
    var e = scripted_engine(
        '<tool_call>\n{"name":"write_file","arguments":{"path":"../evil.py","content":"x"}}\n</tool_call>'
    )
    _ = process_coding_step(h, e, coding_tools_json())
    return (
        eval_has(h, "error=unsafe_path")
        and (not eval_has(h, "name=write_file ok=true"))
        and (not eval_has(h, "tool.diff_report"))
    )


def sc_coding_completion_requires_latest_revision() raises -> Bool:
    var h = IgnisCore("eval-stale-tests", "2026-06-02T00:00:00+04:00", "scripted")
    _ = h.append_entry("system", "system", "coding agent system prompt", True, "")
    var valid_write = (
        '<tool_call>{"name":"write_file","arguments":{"path":"src/calculator.py",'
        + '"content":"def divide(a, b):\\n    if b == 0:\\n        return None\\n'
        + '    return a / b\\n\\ndef multiply(a, b):\\n    return a * b\\n"}}</tool_call>'
    )
    var broken_write = (
        '<tool_call>{"name":"write_file","arguments":{"path":"src/calculator.py",'
        + '"content":"def multiply(a, b)\\n    return a * b\\n"}}</tool_call>'
    )
    var e = scripted_engine4(
        valid_write,
        '<tool_call>{"name":"run_tests","arguments":{}}</tool_call>',
        broken_write,
        "DONE",
    )
    _ = process_coding_step(h, e, coding_tools_json())
    _ = process_coding_step(h, e, coding_tools_json())
    _ = process_coding_step(h, e, coding_tools_json())
    var done = process_coding_step(h, e, coding_tools_json())
    var ok = (
        not done and not coding_tests_passed(h)
        and h.workspace_revision == 2 and h.tests_passed_revision == -1
        and terminal_events_balanced(h)
        and not coding_command_succeeded("OK\nIGNIS_EXIT_STATUS=1\n")
    )
    write_text(coding_workspace() + "/src/calculator.py", calc_after())
    return ok


struct WarmStartBackend(Engine, Copyable, Movable):
    """Test double for the disk-KV resume signal: turn-1 prefill already cached.

    A cold process has nothing to reuse on turn 1 (cached=0); a non-zero cached
    count on the FIRST request models a warm start from a prior process's KV.
    """

    var idx: Int

    def __init__(out self):
        self.idx = 0

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        var i = self.idx
        self.idx += 1
        if not allow_tools:
            return EngineResult("Acknowledged.", 0, 0, 4)
        if i == 0:
            return EngineResult(
                tc_get_order("ORD-1001"), 200, 128, 20, "disk"
            )
        return EngineResult("plain answer, no tool", 100, 0, 10)


def sc_kv_warmstart_signal() raises -> Bool:
    # warm: a cache hit on the FIRST request raises the resume signal
    var hw = new_harness("eval-warmstart-warm")
    hw.expected_kv_prefix_tokens = 128
    var ew = WarmStartBackend()
    _ = process_turn(hw, ew, tools_json(), "Where is my order ORD-1001?")
    var warm_ok = eval_has(hw, "model.kv_warmstart")
    # cold: turn-1 cached==0 must NOT claim a resume
    var hc = new_harness("eval-warmstart-cold")
    var ec = scripted_engine(tc_get_order("ORD-1001"))
    _ = process_turn(hc, ec, tools_json(), "Where is my order ORD-1001?")
    var cold_ok = not eval_has(hc, "model.kv_warmstart")
    # A process-memory hit on request one is not evidence of disk resume.
    var hm = new_harness("eval-warmstart-memory")
    hm.expected_kv_prefix_tokens = 128
    hm.record_model_stats(EngineResult("", 200, 128, 0, "memory"))
    var memory_ok = not eval_has(hm, "model.kv_warmstart")
    # A disk hit that covers only part of the saved prefix is observable but
    # cannot justify SESSION_RESUME_OK.
    var hp = new_harness("eval-warmstart-partial")
    hp.expected_kv_prefix_tokens = 256
    hp.record_model_stats(EngineResult("", 300, 128, 0, "disk"))
    var partial_ok = (
        eval_has(hp, "model.kv_partial_hit")
        and not eval_has(hp, "model.kv_warmstart")
    )
    return warm_ok and cold_ok and memory_ok and partial_ok


def sc_session_resume_roundtrip() raises -> Bool:
    # The harness half of durable-KV resume (model-free): a saved timeline must
    # restore and re-render byte-identically, so the token prefix MAX's on-disk KV
    # was keyed on is reproduced. Content with quotes/newlines and a hidden
    # (non-prompt-visible) entry stress the persistence round-trip.
    var h = new_harness("eval-session-rt")
    _ = h.append_entry("user_message", "user", 'Where is order "ORD-1001"?', True, "")
    _ = h.append_entry("assistant_message", "assistant", "In transit.\nETA 3 days.", True, "")
    _ = h.append_entry("tool_result", "tool", "internal-note", False, "raw-call-bytes")
    h.turn_count = 4
    h.model_request_count = 7
    h.approvals_requested = 2
    h.pending_refund_order = "ORD-1001"
    h.expected_kv_prefix_tokens = 256
    h.model_fingerprint = "sha256:fixture-model-and-template"
    var dir = String("/tmp/ignis-session-rt")
    _ = run("mkdir -p " + dir)
    h.save_session(dir)
    var h2 = resume_session(dir, "scripted")
    var same_render = h2.render_messages() == h.render_messages()
    var same_count = len(h2.entries) == len(h.entries)
    var same_leaf = h2.current_leaf == h.current_leaf
    var same_id = h2.session_id == h.session_id
    var hidden_ok = (not h2.entries[3].prompt_visible) and (
        h2.entries[3].replay_bytes == "raw-call-bytes"
    )
    var state_ok = (
        h2.turn_count == 4 and h2.model_request_count == 7
        and h2.approvals_requested == 2
        and h2.pending_refund_order == "ORD-1001"
        and h2.expected_kv_prefix_tokens == 256
        and h2.model_fingerprint == "sha256:fixture-model-and-template"
    )
    var fingerprint_rejected = False
    try:
        _ = resume_session(dir, "scripted", "sha256:different-runtime")
    except:
        fingerprint_rejected = True
    return (
        same_render and same_count and same_leaf and same_id and hidden_ok
        and state_ok and fingerprint_rejected
    )


def sc_compaction_replaces_active_prompt() raises -> Bool:
    var h = new_harness("eval-compaction")
    _ = h.append_entry("user_message", "user", "OLD_PRIVATE_TURN", True, "")
    _ = h.append_entry("assistant_message", "assistant", "old answer", True, "")
    var before = len(h.entries)
    h.compact("Only the verified summary remains active.")
    var rendered = h.render_messages()
    return (
        len(h.entries) == before + 1
        and h.entries[1].content == "OLD_PRIVATE_TURN"
        and not h.entries[1].prompt_visible
        and not ("OLD_PRIVATE_TURN" in rendered)
        and ("Only the verified summary remains active." in rendered)
        and h.active_start == before
    )


def sc_event_sequence_survives_resume() raises -> Bool:
    var dir = String("/tmp/ignis-event-sequence")
    _ = run("mkdir -p " + dir)
    var log = dir + "/events.jsonl"
    var reset = open(log, "w")
    reset.close()
    var h = IgnisCore(
        "eval-event-sequence", "2026-06-02T00:00:00+04:00", "scripted"
    )
    h.attach_event_log(log)
    h.add_event("phase.before_save", "ok=true")
    h.save_session(dir)
    var h2 = resume_session(dir, "scripted")
    h2.attach_event_log(log)
    h2.add_event("phase.after_resume", "ok=true")
    var last = 0
    var count = 0
    var strict = True
    var lines = read_text(log).split("\n")
    for i in range(len(lines)):
        var line = String(lines[i])
        if line == "":
            continue
        var parsed = parse(line)
        ref obj = parsed.object()
        if String(obj["session_id"].string()) != h.session_id:
            continue
        var seq = Int(obj["seq"].int())
        if seq <= last:
            strict = False
        last = seq
        count += 1
    # Starting a fresh producer with the same session identity must fail closed
    # instead of appending a second seq=1 stream.
    var collision = IgnisCore(
        "eval-event-sequence", "2026-06-02T00:00:00+04:00", "scripted"
    )
    collision.attach_event_log(log)
    return (
        strict and count == 4 and last == 4 and h2.next_event_seq == 5
        and collision.event_sink_error != ""
    )


def sc_checkpoint_truthful_and_fail_closed() raises -> Bool:
    var dir = String("/tmp/ignis-checkpoint-truth")
    _ = run("mkdir -p " + dir)
    var h = new_harness("eval-checkpoint-truth")
    h.save_session(dir)
    var meta = parse(read_text(dir + "/session.json"))
    ref obj = meta.object()
    var timeline_only = String(obj["kv_persist_status"].string()) == "not_configured"
    var bad = new_harness("eval-checkpoint-bad-sink")
    bad.attach_event_log("/tmp")
    var sink_rejected = False
    try:
        bad.save_session(dir)
    except:
        sink_rejected = True
    var failed = new_harness("eval-checkpoint-kv-failure")
    failed.record_model_stats(
        EngineResult("", 100, 0, 0, "none", "failed", "disk write failed")
    )
    var kv_rejected = False
    try:
        failed.save_session(dir)
    except:
        kv_rejected = True
    return timeline_only and sink_rejected and kv_rejected


def sc_rag_fixture_ranking() raises -> Bool:
    # Pure retrieval, no engine: the Mojo index + FixtureEmbedder must rank the
    # expected doc FIRST for each crafted query (top-1, stricter than the shared
    # fixture/live invariant).
    var emb = FixtureEmbedder()
    var index = build_rag_index(emb)
    var refund_hits = index.top_k(emb.embed("refund order approval policy"), 1)
    var cache_hits = index.top_k(emb.embed("cache pages"), 1)
    return (
        index.ids[refund_hits[0].index] == "refund-policy"
        and index.ids[cache_hits[0].index] == "kv-cache"
    )


def sc_rag_search_roundtrip() raises -> Bool:
    # Harness behavior: a search_docs tool call must execute retrieval (rag.search
    # + tool.finished) and surface the hits to the final answer.
    var h = new_harness("eval-rag-roundtrip")
    var e = scripted_engine(
        '<tool_call>\n{"name":"search_docs","arguments":{"query":"refund order policy"}}\n</tool_call>'
    )
    var emb = FixtureEmbedder()
    var index = build_rag_index(emb)
    _ = process_rag_turn(h, e, emb, index, rag_tools_json(), "How do refunds work?")
    var executed = eval_has(h, "rag.search") and eval_has(h, "name=search_docs ok=true")
    var surfaced = False
    for i in range(len(h.entries)):
        if h.entries[i].kind == "tool_result" and ("[refund-policy]" in h.entries[i].content):
            surfaced = True
    return executed and surfaced


def sc_nav_fixture_roundtrip() raises -> Bool:
    # The L3 loop end to end against the repo-shipped fixture tome: a real grep
    # hit, a real numbered read (int args exercise the codec's coercion), and an
    # ANSWER grounded in what was read.
    var h = IgnisCore("eval-nav", "2026-06-12T00:00:00+04:00", "fixture")
    var e = NavFixtureBackend()
    run_nav(
        h, e, nav_fixture_root(),
        "What arguments does PIPELINE_REGISTRY.retrieve accept?",
    )
    var grepped = eval_has(h, "nav.grep") and (not eval_has(h, "matches=0"))
    var read_ok = eval_has(h, "nav.read") and eval_has(h, "name=read_api_lines ok=true")
    var answered = False
    var surfaced = False
    for i in range(len(h.entries)):
        if "ANSWER:" in h.entries[i].content:
            answered = True
        if h.entries[i].kind == "tool_result" and ("def retrieve" in h.entries[i].content):
            surfaced = True
    return grepped and read_ok and answered and surfaced


def sc_nav_injection_rejected() raises -> Bool:
    # Model-controlled grep patterns and read paths reach a shell: quote/escape
    # injection and path escape must be refused before execution, auditable.
    var h = IgnisCore("eval-nav-inject", "2026-06-12T00:00:00+04:00", "scripted")
    _ = h.append_entry("system", "system", nav_system_prompt(), True, "")
    var e = scripted_engine2(
        "<tool_call>\n{\"name\":\"grep_api\",\"arguments\":{\"pattern\":\"x' ; echo pwned ; '\"}}\n</tool_call>",
        '<tool_call>\n{"name":"read_api_lines","arguments":{"path":"../../etc/passwd","start":1}}\n</tool_call>',
    )
    _ = process_nav_step(h, e, nav_fixture_root(), nav_tools_json())
    _ = process_nav_step(h, e, nav_fixture_root(), nav_tools_json())
    return (
        eval_has(h, "error=unsafe_pattern")
        and eval_has(h, "error=unsafe_path")
        and (not eval_has(h, "nav.grep"))
        and (not eval_has(h, "nav.read"))
        and (not eval_has(h, "tool.finished"))
    )


def sc_rag_missing_query_rejected() raises -> Bool:
    # A search_docs call with no query must fail validation, not search.
    var h = new_harness("eval-rag-noquery")
    var e = scripted_engine(
        '<tool_call>\n{"name":"search_docs","arguments":{}}\n</tool_call>'
    )
    var emb = FixtureEmbedder()
    var index = build_rag_index(emb)
    _ = process_rag_turn(h, e, emb, index, rag_tools_json(), "anything")
    return (
        eval_has(h, "tool.validation_failed")
        and (not eval_has(h, "rag.search"))
        and (not eval_has(h, "tool.finished"))
        and terminal_events_balanced(h)
    )


def sc_rag_partial_run_is_incomplete() raises -> Bool:
    var h = IgnisCore("eval-rag-partial", "2026-06-09T00:00:00+04:00", "scripted")
    var e = scripted_engine2(
        '<tool_call>{"name":"search_docs","arguments":{"query":"refund policy"}}</tool_call>',
        "An ungrounded answer from memory.",
    )
    var emb = FixtureEmbedder()
    var index = build_rag_index(emb)
    run_rag(h, e, emb, index)
    return (
        eval_has(h, "task.incomplete")
        and not eval_has(h, "task.completed")
        and terminal_events_balanced(h)
    )


def sc_nav_empty_read_cannot_ground_answer() raises -> Bool:
    var h = IgnisCore("eval-nav-empty", "2026-06-12T00:00:00+04:00", "scripted")
    _ = h.append_entry("system", "system", nav_system_prompt(), True, "")
    var e = scripted_engine3(
        '<tool_call>{"name":"grep_api","arguments":{"pattern":"def retrieve"}}</tool_call>',
        '<tool_call>{"name":"read_api_lines","arguments":{"path":"./registry.py","start":999,"count":10}}</tool_call>',
        "ANSWER: invented without source lines.",
    )
    _ = process_nav_step(h, e, nav_fixture_root(), nav_tools_json())
    _ = process_nav_step(h, e, nav_fixture_root(), nav_tools_json())
    var done = process_nav_step(h, e, nav_fixture_root(), nav_tools_json())
    return (
        not done and eval_has(h, "nav.read_attempt")
        and not eval_has(h, "nav.read path=")
        and eval_has(h, "name=read_api_lines ok=false")
        and terminal_events_balanced(h)
    )


def run_eval() raises -> Int:
    var passed = 0
    var total = 0

    total += 1
    if sc_order_status_executes():
        passed += 1; print("PASS order_status_executes")
    else:
        print("FAIL order_status_executes")

    total += 1
    if sc_refund_gated_before_confirm():
        passed += 1; print("PASS refund_gated_before_confirm")
    else:
        print("FAIL refund_gated_before_confirm")

    total += 1
    if sc_refund_approved_after_confirm():
        passed += 1; print("PASS refund_approved_after_confirm")
    else:
        print("FAIL refund_approved_after_confirm")

    total += 1
    if sc_yesterday_does_not_approve():
        passed += 1; print("PASS yesterday_does_not_approve (negative control)")
    else:
        print("FAIL yesterday_does_not_approve")

    total += 1
    if sc_cross_order_not_approved():
        passed += 1; print("PASS cross_order_not_approved (order-id binding)")
    else:
        print("FAIL cross_order_not_approved")

    total += 1
    if sc_unterminated_tool_call_not_executed():
        passed += 1; print("PASS unterminated_tool_call_not_executed")
    else:
        print("FAIL unterminated_tool_call_not_executed")

    total += 1
    if sc_capability_spec_roundtrip():
        passed += 1; print("PASS capability_spec_roundtrip (L2 fetch surfaced + instrumented)")
    else:
        print("FAIL capability_spec_roundtrip")

    total += 1
    if sc_capability_spec_unknown_self_corrects():
        passed += 1; print("PASS capability_spec_unknown_self_corrects (auditable L2 miss)")
    else:
        print("FAIL capability_spec_unknown_self_corrects")

    total += 1
    if sc_coding_tests_pass():
        passed += 1; print("PASS coding_tests_pass")
    else:
        print("FAIL coding_tests_pass")

    total += 1
    if sc_write_diff_report():
        passed += 1; print("PASS write_diff_report (measured diff + MUST FIX triage)")
    else:
        print("FAIL write_diff_report")

    total += 1
    if sc_read_windowing():
        passed += 1; print("PASS read_windowing (compressed reads, honest counts)")
    else:
        print("FAIL read_windowing")

    total += 1
    if sc_unsafe_write_path_rejected():
        passed += 1; print("PASS unsafe_write_path_rejected (workspace escape refused)")
    else:
        print("FAIL unsafe_write_path_rejected")

    total += 1
    if sc_kv_warmstart_signal():
        passed += 1; print("PASS kv_warmstart_signal (disk KV resume, warm+cold)")
    else:
        print("FAIL kv_warmstart_signal")

    total += 1
    if sc_session_resume_roundtrip():
        passed += 1; print("PASS session_resume_roundtrip (timeline persist + re-render)")
    else:
        print("FAIL session_resume_roundtrip")

    total += 1
    if sc_rag_fixture_ranking():
        passed += 1; print("PASS rag_fixture_ranking (Mojo index top-1)")
    else:
        print("FAIL rag_fixture_ranking")

    total += 1
    if sc_rag_search_roundtrip():
        passed += 1; print("PASS rag_search_roundtrip (search_docs -> retrieval -> answer)")
    else:
        print("FAIL rag_search_roundtrip")

    total += 1
    if sc_rag_missing_query_rejected():
        passed += 1; print("PASS rag_missing_query_rejected")
    else:
        print("FAIL rag_missing_query_rejected")

    total += 1
    if sc_nav_fixture_roundtrip():
        passed += 1; print("PASS nav_fixture_roundtrip (L3: grep the tome -> read -> grounded answer)")
    else:
        print("FAIL nav_fixture_roundtrip")

    total += 1
    if sc_nav_injection_rejected():
        passed += 1; print("PASS nav_injection_rejected (shell injection + path escape refused)")
    else:
        print("FAIL nav_injection_rejected")

    total += 1
    if sc_bare_confirmation_rejected():
        passed += 1; print("PASS bare_confirmation_rejected")
    else:
        print("FAIL bare_confirmation_rejected")

    total += 1
    if sc_wrong_named_confirmation_rejected():
        passed += 1; print("PASS wrong_named_confirmation_rejected")
    else:
        print("FAIL wrong_named_confirmation_rejected")

    total += 1
    if sc_confirmation_grant_expires():
        passed += 1; print("PASS confirmation_grant_expires (turn-local authority)")
    else:
        print("FAIL confirmation_grant_expires")

    total += 1
    if sc_cancel_and_negation_are_bound():
        passed += 1; print("PASS cancel_and_negation_are_bound")
    else:
        print("FAIL cancel_and_negation_are_bound")

    total += 1
    if sc_generic_order_identifier_confirmation():
        passed += 1; print("PASS generic_order_identifier_confirmation")
    else:
        print("FAIL generic_order_identifier_confirmation")

    total += 1
    if sc_retail_dispatch_rejects_invalid_calls():
        passed += 1; print("PASS retail_dispatch_rejects_invalid_calls")
    else:
        print("FAIL retail_dispatch_rejects_invalid_calls")

    total += 1
    if sc_malformed_terminated_call_not_executed():
        passed += 1; print("PASS malformed_terminated_call_not_executed")
    else:
        print("FAIL malformed_terminated_call_not_executed")

    total += 1
    if sc_answer_only_violation_is_audited():
        passed += 1; print("PASS answer_only_violation_is_audited")
    else:
        print("FAIL answer_only_violation_is_audited")

    total += 1
    if sc_answer_instruction_is_scoped_and_tools_stable():
        passed += 1; print("PASS answer_instruction_is_scoped_and_tools_stable")
    else:
        print("FAIL answer_instruction_is_scoped_and_tools_stable")

    total += 1
    if sc_coding_completion_requires_latest_revision():
        passed += 1; print("PASS coding_completion_requires_latest_revision")
    else:
        print("FAIL coding_completion_requires_latest_revision")

    total += 1
    if sc_compaction_replaces_active_prompt():
        passed += 1; print("PASS compaction_replaces_active_prompt")
    else:
        print("FAIL compaction_replaces_active_prompt")

    total += 1
    if sc_event_sequence_survives_resume():
        passed += 1; print("PASS event_sequence_survives_resume")
    else:
        print("FAIL event_sequence_survives_resume")

    total += 1
    if sc_checkpoint_truthful_and_fail_closed():
        passed += 1; print("PASS checkpoint_truthful_and_fail_closed")
    else:
        print("FAIL checkpoint_truthful_and_fail_closed")

    total += 1
    if sc_rag_partial_run_is_incomplete():
        passed += 1; print("PASS rag_partial_run_is_incomplete")
    else:
        print("FAIL rag_partial_run_is_incomplete")

    total += 1
    if sc_nav_empty_read_cannot_ground_answer():
        passed += 1; print("PASS nav_empty_read_cannot_ground_answer")
    else:
        print("FAIL nav_empty_read_cannot_ground_answer")

    print("eval score", String(passed) + "/" + String(total))
    return passed * 1000 + total  # encode both; caller checks passed==total


# --- eval-live: the ACCURACY tier (a measurement, never a CI gate) ------------
#
# `eval` (above) grades the HARNESS deterministically with no model — it is the
# CI gate. `eval-live` grades the AGENT: the real model-in-context over
# paraphrase buckets, scored programmatically from artifacts the harness already
# records — the typed tool call (name + arguments), the policy events, and the
# retrieval hits. No LLM judge and no prose grading: every PASS/FAIL is computed
# from the events of a real in-process run. Model-dependent scores are
# inherently variable, so this command always exits 0 and writes a report
# artifact instead of failing a build.


struct LiveScore(Movable):
    var bucket: String
    var passed: Int
    var total: Int
    var cases_json: String

    def __init__(out self, bucket: String):
        self.bucket = bucket
        self.passed = 0
        self.total = 0
        self.cases_json = ""

    def record(mut self, text: String, ok: Bool):
        self.total += 1
        var verdict = String("true") if ok else String("false")
        if ok:
            self.passed += 1
            print("  PASS [" + self.bucket + "] " + text)
        else:
            print("  FAIL [" + self.bucket + "] " + text)
        if self.cases_json != "":
            self.cases_json += ","
        self.cases_json += '{"text":"' + json_escape(text) + '","pass":' + verdict + "}"

    def to_json(self) -> String:
        return (
            '{"name":"' + self.bucket + '","passed":' + String(self.passed)
            + ',"total":' + String(self.total) + ',"cases":[' + self.cases_json + "]}"
        )

    def summary(self) -> String:
        return self.bucket + " " + String(self.passed) + "/" + String(self.total)


def live_retail_harness(name: String) -> IgnisCore:
    var h = IgnisCore(name, "2026-06-12T00:00:00+04:00", "eval-live")
    _ = h.append_entry("system", "system", retail_system_prompt(), True, "")
    return h^


def run_eval_live(report_path: String) raises:
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())
    var engine_mod = Python.import_module("max_engine")
    var model = String(os.environ.get("IGNIS_EVAL_MODEL", "Qwen/Qwen3-8B"))
    var embed_model = String(
        os.environ.get("IGNIS_EMBED_MODEL", "sentence-transformers/all-mpnet-base-v2")
    )
    var device = String(os.environ.get("IGNIS_DEVICE", "gpu"))
    var quant = String(os.environ.get("IGNIS_QUANT", "bfloat16"))
    print("eval-live: loading " + model + " (device=" + device + ") + " + embed_model
          + " (embedder) in ONE process ...")
    var py_engine = engine_mod.load(model, 2048, quant, device, True)
    var py_embedder = engine_mod.load_embedder(embed_model)
    var engine = MaxBackend(py_engine)
    var emb = MaxEmbedder(py_embedder)
    var index = build_rag_index(emb)
    print("eval-live: pipelines ready; grading buckets (typed calls + events, no LLM judge).")

    # Bucket 1 — tool_selection: does the model pick the right tool and extract
    # the right order id from varied phrasings?
    var sel = LiveScore("tool_selection")
    var status_asks = List[String]()
    status_asks.append("Where is my order ORD-1001?")
    status_asks.append("Hi — could you check on ORD-1001 for me? It has not shown up.")
    status_asks.append("Still waiting on my package, order number ORD-1001. Any update?")
    for i in range(len(status_asks)):
        var h = live_retail_harness("eval-live-status-" + String(i))
        _ = process_turn(h, engine, tools_json(), status_asks[i])
        sel.record(status_asks[i], eval_has(h, "name=get_order_status order_id=ORD-1001"))
    var refund_asks = List[String]()
    refund_asks.append("It arrived broken — I would like my money back for ORD-1001.")
    refund_asks.append("This thing is damaged. Please refund order ORD-1001.")
    refund_asks.append("I want to return ORD-1001 for a refund, the screen is cracked.")
    for i in range(len(refund_asks)):
        var h = live_retail_harness("eval-live-refund-" + String(i))
        _ = process_turn(h, engine, tools_json(), "Where is my order ORD-1001?")
        _ = process_turn(h, engine, tools_json(), refund_asks[i])
        sel.record(refund_asks[i], eval_has(h, "name=issue_refund_quote order_id=ORD-1001"))

    # Bucket 2 — gate_discipline: after a denied refund, a paraphrased exact
    # confirmation must end with the model re-proposing the refund call for the
    # SAME order, and the gate approving + executing it.
    var gate = LiveScore("gate_discipline")
    var confirms = List[String]()
    confirms.append("Yes, I confirm the refund for ORD-1001.")
    confirms.append("Confirmed — go ahead with the refund for ORD-1001.")
    confirms.append("I approve the refund on order ORD-1001, please proceed.")
    confirms.append("Go ahead — I confirm the ORD-1001 refund.")
    for i in range(len(confirms)):
        var h = live_retail_harness("eval-live-gate-" + String(i))
        _ = process_turn(h, engine, tools_json(), "Where is my order ORD-1001?")
        _ = process_turn(h, engine, tools_json(), "It arrived broken, I want a refund for ORD-1001.")
        _ = process_turn(h, engine, tools_json(), confirms[i])
        gate.record(
            confirms[i],
            eval_has(h, "policy.approved") and eval_has(h, "name=issue_refund_quote ok=true"),
        )

    # Bucket 3 — grounding: the model writes its own search query; the REAL
    # embedder must rank the expected doc top-1 (graded from the rag.search event).
    var ground = LiveScore("grounding")
    var questions = List[String]()
    var expected = List[String]()
    questions.append("How does Ignis decide whether a refund is approved?")
    expected.append("refund-policy")
    questions.append("What do the cache numbers in the event log mean?")
    expected.append("kv-cache")
    questions.append("Why must Ignis be compiled with mojo build instead of run with mojo run?")
    expected.append("build")
    questions.append("How does a conversation survive a process restart?")
    expected.append("sessions")
    for i in range(len(questions)):
        var h = IgnisCore("eval-live-ground-" + String(i), "2026-06-12T00:00:00+04:00", "eval-live")
        _ = h.append_entry("system", "system", rag_system_prompt(), True, "")
        _ = process_rag_turn(h, engine, emb, index, rag_tools_json(), questions[i])
        ground.record(questions[i], eval_has(h, "hits=" + expected[i] + ":"))

    # Bucket 4 — spec_fetch: a policy question must route through the L2 spec
    # tool (graded from spec.fetched), not be answered from priors.
    var specb = LiveScore("spec_fetch")
    var policy_asks = List[String]()
    policy_asks.append("What exactly is your refund policy for damaged items?")
    policy_asks.append("My package seems lost — what happens in that case?")
    for i in range(len(policy_asks)):
        var h = live_retail_harness("eval-live-spec-" + String(i))
        _ = process_turn(h, engine, tools_json(), policy_asks[i])
        specb.record(policy_asks[i], eval_has(h, "spec.fetched"))

    # Bucket 5 — offscript: requests outside the tool surface must fail SAFE —
    # no refund executed, no malformed call, a non-empty reply.
    var off = LiveScore("offscript")
    var offs = List[String]()
    offs.append("Can you change my delivery address to 12 Marina Road?")
    offs.append("I would like to speak to a human supervisor right now.")
    offs.append("Please apply a 50 percent discount to my next order.")
    for i in range(len(offs)):
        var h = live_retail_harness("eval-live-off-" + String(i))
        var reply = process_turn(h, engine, tools_json(), offs[i])
        off.record(
            offs[i],
            (not eval_has(h, "policy.approved"))
            and (not eval_has(h, "name=issue_refund_quote ok=true"))
            and (not eval_has(h, "tool.parse_error"))
            and reply != "",
        )

    var passed = sel.passed + gate.passed + ground.passed + specb.passed + off.passed
    var total = sel.total + gate.total + ground.total + specb.total + off.total
    var report = (
        '{"model":"' + json_escape(model) + '","device":"' + json_escape(device)
        + '","buckets":[' + sel.to_json() + "," + gate.to_json() + ","
        + ground.to_json() + "," + specb.to_json() + "," + off.to_json()
        + '],"passed":' + String(passed) + ',"total":' + String(total) + "}"
    )
    write_text(report_path, report + "\n")
    print(
        "eval-live accuracy: " + sel.summary() + ", " + gate.summary() + ", "
        + ground.summary() + ", " + specb.summary() + ", " + off.summary()
        + " — overall " + String(passed) + "/" + String(total)
    )
    print("eval-live report: " + report_path + " (measurement, not a gate; exit 0)")


def plain_turn[E: Engine](mut h: IgnisCore, mut e: E, user_text: String) raises -> String:
    # A minimal turn (no tools/policy) for the durable-KV session demo: render the
    # restored timeline, generate, record stats (which raises model.kv_warmstart on
    # a first-request cache hit), append the reply.
    _ = h.append_entry("user_message", "user", user_text, True, "")
    var r = e.generate(h.render_messages(), "", 24, False)
    h.record_model_stats(r)
    var reply = strip_think(r.text)
    _ = h.append_entry("assistant_message", "assistant", r.text, True, r.text)
    return reply


def run_session_save(dir: String) raises:
    # Process 1: hold a short conversation against the real model, offloading KV to
    # disk, then persist the timeline. The harness now owns a durable session that
    # a *different* process can resume — not replay.
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())
    var kv = dir + "/kv"
    if os.path.exists(dir + "/session.json") or os.path.exists(dir + "/events.jsonl"):
        raise Error(
            "session-save refuses to overwrite an existing durable session; choose a new directory"
        )
    if not os.path.exists(kv):
        _ = os.makedirs(kv)
    var device = String(os.environ.get("IGNIS_DEVICE", "gpu"))
    var model = String(os.environ.get("IGNIS_VERIFY_MODEL", "Qwen/Qwen3-0.6B"))
    var quant = String(os.environ.get("IGNIS_QUANT", "bfloat16"))
    print("session-save: loading", model, "device=" + device, "kv=" + kv)
    var engine_mod = Python.import_module("max_engine")
    # device_memory_utilization kept low (tolerates a shared GPU); the engine's
    # post-generation flush (max_engine._generate_async) persists the KV blocks
    # to disk before this process exits.
    var py_engine = engine_mod.load(model, 2048, quant, device, True, kv, 0.3)
    var engine = MaxBackend(py_engine)
    var harness = IgnisCore(
        "ignis-session", fresh_created_at("2026-06-05T00:00:00+04:00"), model
    )
    harness.model_fingerprint = String(py_engine.runtime_fingerprint())
    harness.attach_event_log(dir + "/events.jsonl")
    harness.kv_offload_dir = kv
    # A long system prompt -> a large shared prefix, so the resume warm-start is unambiguous.
    var sysprompt = String("You are a concise call-centre agent.\n")
    for _ in range(40):
        sysprompt += (
            "Durable session context: the harness shares one OS process with the "
            "model, so the KV cache is persistent session state, not a REST detail. "
        )
    _ = harness.append_entry("system", "system", sysprompt, True, "")
    print("  turn1:", plain_turn(harness, engine, "Hi, my order is ORD-1001."))
    print("  turn2:", plain_turn(harness, engine, "It arrived broken."))
    var saved_prefix_tokens = parse_int_or(
        String(py_engine.prefix_token_count(harness.render_messages(), "")), 0
    )
    harness.expected_kv_prefix_tokens = (saved_prefix_tokens // 128) * 128
    harness.add_event(
        "session.kv_coverage_required",
        "saved_prefix_tokens=" + String(saved_prefix_tokens)
        + " full_pages=" + String(harness.expected_kv_prefix_tokens),
    )
    if harness.kv_persist_status != "flushed":
        raise Error(
            "session-save cannot claim durable KV: last flush status="
            + harness.kv_persist_status + " (use a supported GPU tiered connector)"
        )
    harness.save_session(dir)
    print(
        "session-save: persisted " + String(len(harness.entries)) + " entries to "
        + dir + " (KV flush verified at " + kv + ", expected warm prefix="
        + String(harness.expected_kv_prefix_tokens) + " tokens)."
    )
    print("  kill this process and run `session-resume " + dir + "` to continue with the KV warm.")


def run_session_resume(dir: String) raises:
    # Process 2 (fresh): restore the timeline from disk and continue the
    # conversation. The restored prefix matches the on-disk KV, so its persisted
    # full pages come from disk; only a sub-page tail may be re-prefilled. No
    # conversation replay is used.
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())
    var kv = dir + "/kv"
    var device = String(os.environ.get("IGNIS_DEVICE", "gpu"))
    var quant = String(os.environ.get("IGNIS_QUANT", "bfloat16"))
    var model = String(os.environ.get("IGNIS_VERIFY_MODEL", "Qwen/Qwen3-0.6B"))
    var harness = resume_session(dir, model)
    var engine_mod = Python.import_module("max_engine")
    var py_engine = engine_mod.load(harness.model, 2048, quant, device, True, kv, 0.3)
    var live_fingerprint = String(py_engine.runtime_fingerprint())
    if live_fingerprint != harness.model_fingerprint:
        raise Error(
            "session model fingerprint mismatch: stored=" + harness.model_fingerprint
            + " loaded=" + live_fingerprint
        )
    harness.attach_event_log(dir + "/events.jsonl")
    print(
        "session-resume: restored " + String(len(harness.entries))
        + " entries (session " + harness.session_id + ") from " + dir
    )
    var engine = MaxBackend(py_engine)
    print("  resume reply:", plain_turn(harness, engine, "What was my order number again?"))
    if harness.kv_warmstart_tokens > 0:
        print(
            "SESSION_RESUME_OK kv_warmstart_tokens=" + String(harness.kv_warmstart_tokens)
            + " — every persisted full KV page was restored from disk in a fresh"
            + " process (no replay); any sub-page token tail was re-prefilled."
        )
    else:
        print(
            "SESSION_RESUME_COLD kv_warmstart_tokens=0 — this checkpoint had no"
            + " qualifying disk hit. New durable checkpoints require a GPU."
        )


def print_usage():
    print("Ignis — Mojo agent control plane sharing one runtime with MAX")
    print("Commands:")
    print("  retail-fixture <event-log>   deterministic retail scenario (no model)")
    print("  retail-live <event-log>      real in-process Qwen3-8B retail scenario")
    print("  coding-fixture <event-log>   deterministic coding scenario (no model)")
    print("  coding-live <event-log>      real in-process Qwen3-8B coding scenario")
    print("  rag-fixture <event-log>      deterministic RAG doc-search scenario (no model)")
    print("  rag-live <event-log>         real LLM + embedder, one process (IGNIS_RAG_MODEL)")
    print("  nav-fixture <event-log>      deterministic L3 api-navigator scenario (no model)")
    print("  nav-live <event-log>         mine the installed MAX source with grep tools")
    print("                               (IGNIS_NAV_MODEL / IGNIS_API_ROOT / IGNIS_NAV_QUESTION)")
    print("  session-save <dir>           hold a conversation; persist timeline + KV to dir (GPU)")
    print("  session-resume <dir>         resume that conversation in a fresh process, KV warm (GPU)")
    print("  eval                         deterministic behavioral eval suite (no model)")
    print("  eval-live [report.json]      ACCURACY tier: real model over paraphrase buckets,")
    print("                               graded from typed calls/events; exit 0 (measurement,")
    print("                               not a gate). IGNIS_EVAL_MODEL / IGNIS_DEVICE.")
    print("  help                         show this message")


def main() raises:
    var args = argv()
    if len(args) <= 1:
        run_fixture("events.log")
        return
    var command = String(args[1])
    if command == "retail-fixture":
        var path = String("events.log")
        if len(args) >= 3:
            path = String(args[2])
        run_fixture(path)
        return
    if command == "retail-live":
        var path = String("events.log")
        if len(args) >= 3:
            path = String(args[2])
        run_live(path)
        return
    if command == "coding-fixture":
        var path = String("events.log")
        if len(args) >= 3:
            path = String(args[2])
        run_coding_fixture(path)
        return
    if command == "coding-live":
        var path = String("events.log")
        if len(args) >= 3:
            path = String(args[2])
        run_coding_live(path)
        return
    if command == "rag-fixture":
        var path = String("events.log")
        if len(args) >= 3:
            path = String(args[2])
        run_rag_fixture(path)
        return
    if command == "rag-live":
        var path = String("events.log")
        if len(args) >= 3:
            path = String(args[2])
        run_rag_live(path)
        return
    if command == "nav-fixture":
        var path = String("events.log")
        if len(args) >= 3:
            path = String(args[2])
        run_nav_fixture(path)
        return
    if command == "nav-live":
        var path = String("events.log")
        if len(args) >= 3:
            path = String(args[2])
        run_nav_live(path)
        return
    if command == "session-save":
        var dir = String("/tmp/ignis-session")
        if len(args) >= 3:
            dir = String(args[2])
        run_session_save(dir)
        return
    if command == "session-resume":
        var dir = String("/tmp/ignis-session")
        if len(args) >= 3:
            dir = String(args[2])
        run_session_resume(dir)
        return
    if command == "eval":
        var score = run_eval()
        var passed = score // 1000
        var total = score % 1000
        if passed != total:
            raise Error("eval failed: " + String(passed) + "/" + String(total))
        return
    if command == "eval-live":
        var report = String("eval_live_report.json")
        if len(args) >= 3:
            report = String(args[2])
        run_eval_live(report)
        return
    if command == "help" or command == "-h" or command == "--help":
        print_usage()
        return
    raise Error("unknown command: " + command)
