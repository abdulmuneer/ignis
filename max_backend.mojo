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
  (order-id matched), execution, the timeline, and a side-channel replay log.

Build then run (NOT `mojo run` — JIT crashes on a Modular M::Context options
conflict; see README.md, Build note). EmberJSON and this dir on the import path:

    mojo build -I <EmberJSON-dir> -I . max_backend.mojo -o ignis-backend
    VIRTUAL_ENV=/path/.venv PATH=/path/.venv/bin:$PATH ./ignis-backend
"""

from std.python import Python, PythonObject
from emberjson import parse
from ignis_json import ToolCall, HermesToolCodec, decode_tool_call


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


def is_confirmation(text: String) -> Bool:
    # Money-moving gate: require an explicit affirmative keyword (NOT a bare
    # "yes", which matches "yesterday"/"eyes"), and reject on negation. The real
    # safety is that approval is bound to the exact pending order id below; this
    # is the coarse intent signal. (A model/classifier confirmation is future work.)
    var lower = text.lower()
    var negated = (
        ("don't" in lower)
        or ("do not" in lower)
        or ("cannot" in lower)
        or ("can't" in lower)
        or ("won't" in lower)
        or ("not confirm" in lower)
        or ("cancel" in lower)
    )
    if negated:
        return False
    return (
        ("confirm" in lower)
        or ("i approve" in lower)
        or ("go ahead" in lower)
        or ("yes, proceed" in lower)
        or ("yes proceed" in lower)
    )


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
    mut engine: PythonObject, messages_json: String, tools: String, max_new_tokens: Int
) raises -> EngineResult:
    var rj = String(engine.generate_raw(messages_json, tools, max_new_tokens))
    var parsed = parse(rj)  # EmberJSON
    ref o = parsed.object()
    return EngineResult(String(o["text"].string()), Int(o["cached_tokens"].int()))


def final_answer(
    mut engine: PythonObject, base_msgs: List[String], tool_note: String
) raises -> String:
    var msgs = base_msgs.copy()
    msgs.append(
        message_obj(
            "system",
            "Tool result: " + tool_note + " Reply to the customer in one short sentence. /no_think",
        )
    )
    var r = engine_generate(engine, messages_array(msgs), "", 64)
    return strip_think(r.text)


def agent_turn(
    mut engine: PythonObject,
    mut msgs: List[String],
    tools: String,
    user_text: String,
    mut pending_refund_order: String,
    mut approved_refund_order: String,
    mut replay_log: List[String],
    label: String,
) raises:
    print("\n=== " + label + " | user: " + user_text + " ===")
    if is_confirmation(user_text) and pending_refund_order != "":
        approved_refund_order = pending_refund_order

    msgs.append(message_obj("user", user_text))
    var r = engine_generate(engine, messages_array(msgs), tools, 192)
    var text = r.text
    var cached = r.cached

    var codec = HermesToolCodec()
    var call = decode_tool_call(codec, text)

    if not call.present:
        var reply = strip_think(text)
        msgs.append(message_obj("assistant", reply))
        print("  (no tool) cached_tokens=" + String(cached))
        print("  reply: " + reply)
        return

    if not call.ok:
        # tool-call emitted but unparseable / unterminated — fail safe, never execute
        print("  tool parse error (no execution): " + call.error)
        return

    var order_id = call.arg("order_id")
    var reason = call.arg("reason")
    print("  model chose tool: " + call.name + "  cached_tokens=" + String(cached))
    print("  exact replay bytes: " + call.raw)
    replay_log.append(call.raw)  # side-channel true-replay record (audit), lossless
    print("  parsed args: order_id=" + order_id + " reason=" + reason)

    if order_id == "":
        print("  validation: FAILED (missing order_id)")
        return

    var tool_result = String("")
    if call.name == "get_order_status":
        tool_result = execute_order_status(order_id)
        print("  policy: allowed (non-sensitive)")
    elif call.name == "issue_refund_quote":
        if approved_refund_order == order_id:
            tool_result = execute_refund_quote(order_id)
            approved_refund_order = ""
            pending_refund_order = ""
            print("  policy: APPROVED refund for " + order_id + " (explicit confirmation, order matched)")
        else:
            pending_refund_order = order_id
            print("  policy: DENIED — refund for " + order_id + " requires explicit confirmation")
            tool_result = (
                "Refund for "
                + order_id
                + " was NOT executed; it requires the customer's explicit confirmation."
            )
    else:
        print("  validation: FAILED (unknown tool " + call.name + ")")
        return

    msgs.append(message_obj("assistant", call.raw))
    var reply = final_answer(engine, msgs, tool_result)
    msgs.append(message_obj("assistant", reply))
    print("  tool result: " + tool_result)
    print("  reply: " + reply)


def main() raises:
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())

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
    var approved_refund_order = String("")
    var replay_log = List[String]()

    agent_turn(engine, msgs, tools, "Where is my order ORD-1001?",
               pending_refund_order, approved_refund_order, replay_log, "turn1 order")
    agent_turn(engine, msgs, tools, "I want a refund for ORD-1001, it arrived broken.",
               pending_refund_order, approved_refund_order, replay_log, "turn2 refund (should be gated)")
    agent_turn(engine, msgs, tools, "Actually, not yesterday — I changed my mind.",
               pending_refund_order, approved_refund_order, replay_log, "turn3 'yesterday' (must NOT approve)")
    agent_turn(engine, msgs, tools, "Yes, I confirm the refund for ORD-1001.",
               pending_refund_order, approved_refund_order, replay_log, "turn4 confirm (should execute)")
    print("\nIGNIS_RETAIL_OK replay_records=" + String(len(replay_log)))
