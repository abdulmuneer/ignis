# SPDX-License-Identifier: Apache-2.0
"""Typed tool-call boundary for Ignis, backed by EmberJSON.

JSON parsing uses the EmberJSON library (https://github.com/bgreni/EmberJSON),
a real parser — it handles nested objects/arrays and all string escapes incl.
`\\uXXXX`, and a look-alike key buried in a free-text value can never be
mistaken for a real field (the failure mode of substring scanning).

This module adds the typed layer the harness consumes: a `ToolCall` struct, a
`ToolCodec` trait, and a Hermes/Qwen `<tool_call>` codec, used through the
generic `decode_tool_call[C: ToolCodec]`. To support a different tool-call wire
format, implement `ToolCodec` and pass your codec — the harness keeps working
off the typed `ToolCall`.

Build the self-tests with EmberJSON on the import path:
    mojo build -I <EmberJSON-dir> ignis_json.mojo -o /tmp/ignis-json && /tmp/ignis-json
"""

from emberjson import parse


struct ToolCall(Copyable, Movable):
    var ok: Bool
    var present: Bool       # a <tool_call> region was emitted (even if unparseable)
    var name: String
    var inner_json: String  # the full tool-call object {"name":...,"arguments":{...}}
    var raw: String         # the model's exact emitted bytes (for true replay)
    var error: String

    def __init__(out self):
        self.ok = False
        self.present = False
        self.name = ""
        self.inner_json = "{}"
        self.raw = ""
        self.error = ""

    def arg(self, key: String) raises -> String:
        """Typed argument access via EmberJSON (re-parses the tool-call JSON).

        Models emit numeric parameters as JSON ints (e.g. {"start": 12}), so
        integer values are coerced to their decimal string; everything else must
        be a JSON string.
        """
        var parsed = parse(self.inner_json)
        ref root = parsed.object()
        if not ("arguments" in root):
            return ""
        ref args = root["arguments"].object()
        if key in args:
            if args[key].is_int():
                return String(args[key].int())
            return args[key].string()
        return ""


trait ToolCodec:
    """Decodes a model's raw output into a typed ToolCall."""

    def decode(self, model_output: String) raises -> ToolCall: ...


struct HermesToolCodec(ToolCodec):
    """Qwen3/Hermes `<tool_call>\\n{json}\\n</tool_call>` format."""

    def __init__(out self):
        pass

    def decode(self, model_output: String) raises -> ToolCall:
        var call = ToolCall()
        var open_tag = "<tool_call>"
        var close_tag = "</tool_call>"
        if not (open_tag in model_output):
            return call^  # no tool call: ok=False, present=False
        call.present = True
        var after = String(model_output.split(open_tag)[1])
        if not (close_tag in after):
            # Unterminated (e.g. the token budget cut the call). Surface it —
            # do NOT silently downgrade to "no tool call".
            call.raw = open_tag + after
            call.error = "unterminated tool_call"
            return call^
        var inner = String(after.split(close_tag)[0])
        call.raw = open_tag + inner + close_tag
        var parsed = parse(inner)
        if not parsed.is_object():
            call.error = "tool_call inner is not a JSON object"
            return call^
        ref obj = parsed.object()
        if "name" in obj:
            call.name = obj["name"].string()
        call.inner_json = inner
        if call.name == "":
            call.error = "tool_call missing name"
            return call^
        call.ok = True
        return call^


def decode_tool_call[C: ToolCodec](codec: C, model_output: String) raises -> ToolCall:
    return codec.decode(model_output)


# --- self-tests --------------------------------------------------------------

def _check(cond: Bool, name: String) raises:
    if not cond:
        raise Error("FAIL " + name)
    print("PASS " + name)


def main() raises:
    var codec = HermesToolCodec()

    # real Qwen3 output: terminated tool call with escaped quotes in an argument
    var model_out = (
        '<think>\n\n</think>\n\n<tool_call>\n'
        + '{"name": "issue_refund_quote", "arguments": {"order_id": "ORD-1001",'
        + ' "reason": "arrived broken"}}\n'
        + "</tool_call>"
    )
    var call = decode_tool_call(codec, model_out)
    _check(call.ok and call.present, "tool call decoded")
    _check(call.name == "issue_refund_quote", "tool name")
    _check(call.arg("order_id") == "ORD-1001", "arg order_id")
    _check(call.arg("reason") == "arrived broken", "arg reason")
    _check("<tool_call>" in call.raw and "</tool_call>" in call.raw, "exact bytes captured")

    # unterminated must be surfaced, not silently dropped
    var partial = decode_tool_call(codec, '<tool_call>\n{"name":"get_order_status"')
    _check(partial.present and not partial.ok, "unterminated surfaced")
    _check(partial.error == "unterminated tool_call", "unterminated error set")

    # no tool call
    var none = decode_tool_call(codec, "Just a plain answer, no tools.")
    _check((not none.present) and (not none.ok), "no tool call")

    # a look-alike key inside a free-text value must not shadow the real field
    var tricky_json = parse('{"reply":"order_id is ORD-9","order_id":"ORD-1001"}')
    ref tricky = tricky_json.object()
    _check(tricky["order_id"].string() == "ORD-1001", "no first-match key collision")

    # numeric arguments arrive as JSON ints; arg() coerces them to decimal strings
    var int_call = decode_tool_call(
        codec,
        '<tool_call>\n{"name":"read_api_lines","arguments":{"path":"./registry.py","start":12,"count":40}}\n</tool_call>',
    )
    _check(int_call.ok and int_call.arg("start") == "12", "int arg coerced")
    _check(int_call.arg("count") == "40", "int arg coerced (second)")

    print("ignis_json: all tests passed")
