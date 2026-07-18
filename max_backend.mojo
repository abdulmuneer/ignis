# SPDX-License-Identifier: Apache-2.0
"""Ignis standalone in-process MAX backend — a minimal real-model retail loop.

A self-contained demonstration of the harness core against the real model:
- runtime sharing: the model runs inside this process — in-process, not pure
  Mojo (std.python embeds CPython to drive MAX's Python pipeline — the supported
  high-level path, since MAX deprecated its Mojo inference API in favor of Python
  and keeps Mojo for kernels/custom ops; no curl, no max serve, no subprocess);
- real metrics: per turn we read MAX's real `cached_tokens` (KV prefix reuse);
- real tool-calls: the MODEL chooses the tool from the schema; we keep its EXACT
  emitted `<tool_call>` bytes and parse them with EmberJSON via a typed ToolCodec;
- the Mojo control plane owns validation, the exact-confirmation refund policy
  (order-id matched, cancellation-aware, and single-turn/single-use), execution,
  the timeline, and a side-channel replay log.

Build then run (NOT `mojo run` — JIT crashes on a Modular M::Context options
conflict; see README.md, Build note). EmberJSON and this dir on the import path:

    mojo build -I <EmberJSON-dir> -I . max_backend.mojo -o ignis-backend
    VIRTUAL_ENV=/path/.venv PATH=/path/.venv/bin:$PATH ./ignis-backend
"""

from std.python import Python, PythonObject
from emberjson import parse
from ignis_json import ToolCall, HermesToolCodec, decode_tool_call
from ignis_policy import (
    ApprovalGrant,
    begin_refund_turn,
    is_cancellation,
    is_confirmation,
    refund_action_key,
)


# --- JSON *construction* (parsing is EmberJSON; building is plain + escaped) --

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
            escaped += " "
        else:
            escaped += String(ch)
    return escaped


def message_obj(role: String, content: String) -> String:
    return '{"role":"' + role + '","content":"' + json_escape(content) + '"}'


def messages_array(msgs: List[String]) -> String:
    var s = String("[")
    for i in range(len(msgs)):
        if i > 0:
            s += ","
        s += msgs[i]
    s += "]"
    return s


def strip_think(text: String) -> String:
    var after = text
    if "</think>" in text:
        # normal closed block: keep what follows the last </think>
        var parts = text.split("</think>")
        after = String(parts[len(parts) - 1])
    elif "<think>" in text:
        # unclosed <think> leaked (model didn't close under /no_think): keep what
        # follows the last <think> so chain-of-thought can't surface as the reply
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


# --- tools + execution + policy (owned by the Mojo harness) ------------------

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
        + '"reason":{"type":"string"}},"required":["order_id","reason"]}}}'
        + "]"
    )


def is_valid_order_id(order_id: String) -> Bool:
    """Accept one canonical identifier shape: case-insensitive `ORD-` + digits."""
    var index = 0
    for ch in order_id.codepoints():
        var code = Int(ch)
        if index == 0 and code != 79 and code != 111:
            return False
        if index == 1 and code != 82 and code != 114:
            return False
        if index == 2 and code != 68 and code != 100:
            return False
        if index == 3 and code != 45:
            return False
        if index >= 4 and (code < 48 or code > 57):
            return False
        index += 1
    return index > 4


def _check(cond: Bool, name: String) raises:
    if not cond:
        raise Error("FAIL " + name)
    print("PASS " + name)


def policy_self_test() raises:
    var pending = String("ORD-1001")
    var generic = begin_refund_turn("Yes, I confirm.", pending)
    _check(not generic.available and pending == "ORD-1001", "generic confirm stays closed")

    var cross = begin_refund_turn("I confirm the refund for ORD-9999.", pending)
    _check(not cross.available and pending == "ORD-1001", "cross-order confirm stays closed")

    var mixed = begin_refund_turn("I confirm ORD-1001, not ORD-9999.", pending)
    _check(not mixed.available and pending == "ORD-1001", "mixed-order confirm stays closed")

    var prefix = begin_refund_turn("I confirm ORD-10010.", pending)
    _check(not prefix.available, "identifier prefix collision stays closed")

    var unconfirmed = begin_refund_turn("ORD-1001 is still unconfirmed.", pending)
    _check(not unconfirmed.available, "embedded confirmation substring stays closed")

    var exact = begin_refund_turn("I confirm the refund for ORD-1001.", pending)
    _check(exact.consume(refund_action_key("ORD-1001")), "exact confirm opens exact action")
    _check(not exact.consume(refund_action_key("ORD-1001")), "approval is single-use")

    var mismatched_use = begin_refund_turn("I confirm the refund for ORD-1001.", pending)
    _check(
        not mismatched_use.consume(refund_action_key("ORD-9999"))
        and not mismatched_use.consume(refund_action_key("ORD-1001")),
        "mismatched use fails closed and consumes grant",
    )

    var cancelled = begin_refund_turn(
        "Cancel it; I confirm the refund for ORD-1001.", pending
    )
    _check(not cancelled.available and pending == "", "cancellation clears pending authority")

    _check(is_valid_order_id("ORD-1001"), "canonical order id is valid")
    _check(is_valid_order_id("ord-1001"), "order id matching is case-normalized")
    _check(not is_valid_order_id("ABC-1001"), "unsupported order id fails closed")
    print("MAX_BACKEND_POLICY_OK")


def execute_order_status(order_id: String) -> String:
    return "Order " + order_id + " is in transit with DHL, ETA within 3 days."


def execute_refund_quote(order_id: String) -> String:
    return "Refund for order " + order_id + " is eligible up to 79.99 USD."


struct EngineResult(Copyable, Movable):
    var text: String
    var cached: Int

    def __init__(out self, text: String, cached: Int):
        self.text = text
        self.cached = cached


def engine_generate(
    mut engine: PythonObject,
    messages_json: String,
    tools: String,
    max_new_tokens: Int,
    allow_tools: Bool = True,
) raises -> EngineResult:
    var rj = String(
        engine.generate_raw(messages_json, tools, max_new_tokens, False, allow_tools)
    )
    var parsed = parse(rj)  # EmberJSON
    ref o = parsed.object()
    return EngineResult(String(o["text"].string()), Int(o["cached_tokens"].int()))


struct BackendAnswer(Copyable, Movable):
    var display: String
    var prompt_content: String

    def __init__(out self, display: String, prompt_content: String):
        self.display = display
        self.prompt_content = prompt_content


def final_answer(
    mut engine: PythonObject,
    mut msgs: List[String],
    tools: String,
    tool_note: String,
    mut replay_log: List[String],
) raises -> BackendAnswer:
    msgs.append(
        message_obj(
            "system",
            "For the immediately following assistant message only: the preceding"
            + " tool result is authoritative; reply in one short sentence without"
            + " a tool call. This instruction expires after that message. /no_think",
        )
    )
    var r = engine_generate(engine, messages_array(msgs), tools, 64, False)
    var codec = HermesToolCodec()
    var unexpected = decode_tool_call(codec, r.text)
    if unexpected.present:
        replay_log.append(r.text)
        var fallback = "Verified result: " + tool_note
        return BackendAnswer(fallback, fallback)
    return BackendAnswer(strip_think(r.text), r.text)


def agent_turn(
    mut engine: PythonObject,
    mut msgs: List[String],
    tools: String,
    user_text: String,
    mut pending_refund_order: String,
    mut replay_log: List[String],
    label: String,
) raises:
    print("\n=== " + label + " | user: " + user_text + " ===")
    var cancelled = is_cancellation(user_text)
    var confirmation_attempt = is_confirmation(user_text)
    var grant = begin_refund_turn(user_text, pending_refund_order)
    if cancelled:
        print("  policy: cancellation received; pending refund cleared")
    elif confirmation_attempt and not grant.available:
        print("  policy: confirmation rejected (must name only the exact pending order id)")

    msgs.append(message_obj("user", user_text))
    var r = engine_generate(engine, messages_array(msgs), tools, 192)
    var text = r.text
    var cached = r.cached

    var codec = HermesToolCodec()
    var call = decode_tool_call(codec, text)

    if not call.present:
        var reply = strip_think(text)
        msgs.append(message_obj("assistant", text))
        print("  (no tool) cached_tokens=" + String(cached))
        print("  reply: " + reply)
        return

    if not call.ok:
        # tool-call emitted but unparseable / unterminated — fail safe, never execute
        replay_log.append(text)
        msgs.append(message_obj("assistant", text))
        msgs.append(message_obj("tool", "Rejected malformed tool call: " + call.error))
        print("  tool parse error (no execution): " + call.error)
        return

    var order_id = call.arg("order_id")
    var reason = call.arg("reason")
    print("  model chose tool: " + call.name + "  cached_tokens=" + String(cached))
    print("  exact replay bytes: " + call.raw)
    replay_log.append(text)  # side-channel full emitted bytes (audit), lossless
    print("  parsed args: order_id=" + order_id + " reason=" + reason)

    if call.name != "get_order_status" and call.name != "issue_refund_quote":
        msgs.append(message_obj("assistant", text))
        msgs.append(message_obj("tool", "Rejected unknown tool: " + call.name))
        print("  validation: FAILED (unknown tool " + call.name + ")")
        return
    if not is_valid_order_id(order_id):
        msgs.append(message_obj("assistant", text))
        msgs.append(message_obj("tool", "Rejected invalid order_id"))
        print("  validation: FAILED (order_id must match ORD-<digits>)")
        return
    if call.name == "issue_refund_quote" and reason == "":
        msgs.append(message_obj("assistant", text))
        msgs.append(message_obj("tool", "Rejected refund call: reason is required"))
        print("  validation: FAILED (refund reason is required)")
        return

    var tool_result = String("")
    if call.name == "get_order_status":
        tool_result = execute_order_status(order_id)
        print("  policy: allowed (non-sensitive)")
    elif call.name == "issue_refund_quote":
        if grant.consume(refund_action_key(order_id)):
            tool_result = execute_refund_quote(order_id)
            pending_refund_order = ""
            print("  policy: APPROVED refund for " + order_id + " (exact, single-use confirmation)")
        else:
            # A cancellation or confirmation attempt must never retarget the
            # pending action from model output in the same turn. Ordinary new
            # refund requests may establish/replace the pending order.
            if not cancelled and not confirmation_attempt:
                pending_refund_order = order_id
            print("  policy: DENIED — refund for " + order_id + " requires exact confirmation")
            tool_result = (
                "Refund for "
                + order_id
                + " was NOT executed; confirmation must name that exact pending order id."
            )
    msgs.append(message_obj("assistant", text))
    msgs.append(message_obj("tool", tool_result))
    var answer = final_answer(engine, msgs, tools, tool_result, replay_log)
    msgs.append(message_obj("assistant", answer.prompt_content))
    print("  tool result: " + tool_result)
    print("  reply: " + answer.display)


def main() raises:
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())

    if String(os.environ.get("IGNIS_POLICY_TEST", "")) == "1":
        policy_self_test()
        return

    var engine_mod = Python.import_module("max_engine")
    var model = String("Qwen/Qwen3-8B")
    print("ignis: loading", model, "in-process via MAX (no curl, no serve) ...")
    var engine = engine_mod.load(model, 2048, "float32", "cpu", True)
    print("ignis: model ready.")

    var tools = tools_json()
    var msgs = List[String]()
    msgs.append(
        message_obj(
            "system",
            "You are a concise call-centre agent. Use a tool when the customer asks about"
            + " an order or a refund. /no_think",
        )
    )

    var pending_refund_order = String("")
    var replay_log = List[String]()

    agent_turn(engine, msgs, tools, "Where is my order ORD-1001?",
               pending_refund_order, replay_log, "turn1 order")
    agent_turn(engine, msgs, tools, "I want a refund for ORD-1001, it arrived broken.",
               pending_refund_order, replay_log, "turn2 refund (should be gated)")
    agent_turn(engine, msgs, tools, "Actually, not yesterday — I changed my mind.",
               pending_refund_order, replay_log, "turn3 'yesterday' (must NOT approve)")
    agent_turn(engine, msgs, tools, "Yes, I confirm the refund for ORD-1001.",
               pending_refund_order, replay_log, "turn4 confirm (should execute)")
    print("\nIGNIS_RETAIL_OK replay_records=" + String(len(replay_log)))
