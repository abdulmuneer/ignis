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

from emberjson import Value, parse


struct ToolCall(Copyable, Movable):
    """Caller-compatible decoded tool-call outcome.

    The public `present` / `ok` fields are retained for existing harness callers,
    but the codec only constructs these three states:

    - absent:  present=False, ok=False, error=""
    - invalid: present=True,  ok=False, error!=""
    - valid:   present=True,  ok=True,  error="", name!=""

    `invariant_holds()` makes that compatibility representation auditable. New
    codec implementations should use `mark_invalid` / `mark_valid` rather than
    mutating the outcome fields independently.
    """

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

    def is_absent(self) -> Bool:
        return (not self.present) and (not self.ok) and self.error == ""

    def is_invalid(self) -> Bool:
        return self.present and (not self.ok) and self.error != ""

    def is_valid(self) -> Bool:
        return self.present and self.ok and self.error == "" and self.name != ""

    def invariant_holds(self) -> Bool:
        return self.is_absent() or self.is_invalid() or self.is_valid()

    def mark_invalid(mut self, error: String):
        self.present = True
        self.ok = False
        self.name = ""
        self.inner_json = "{}"
        self.error = error

    def mark_valid(mut self, name: String, inner_json: String):
        self.present = True
        self.ok = True
        self.name = name
        self.inner_json = inner_json
        self.error = ""

    def arg(self, key: String) raises -> String:
        """Typed argument access via EmberJSON (re-parses the tool-call JSON).

        Models emit numeric parameters as JSON ints (e.g. {"start": 12}), so
        integer values are coerced to their decimal string; decode has already
        guaranteed that every other argument is a JSON string.

        EmberJSON `Value` / `Object` references borrow parser-owned storage and
        cannot be retained inside this caller-compatible `Copyable` ToolCall.
        The pinned toolchain also cannot serialize the parsed object back into a
        standalone arguments buffer. Decode therefore validates the envelope and
        every argument once, while this accessor reparses the known-valid bytes.
        """
        if not self.is_valid():
            return ""
        var parsed = parse(self.inner_json)
        ref root = parsed.object()
        ref args = root["arguments"].object()
        if key in args:
            if args[key].is_int():
                return String(args[key].int())
            if args[key].is_uint():
                return String(args[key].uint())
            return String(args[key].string())
        return ""

    def has_arg(self, key: String) raises -> Bool:
        """Distinguish a missing required field from a present empty string."""
        if not self.is_valid():
            return False
        var parsed = parse(self.inner_json)
        ref root = parsed.object()
        ref args = root["arguments"].object()
        return key in args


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
        var opened = model_output.split(open_tag)
        var after = String(opened[1])
        # One harness turn executes at most one tool. String.split exposes every
        # region marker, so detect ambiguity before selecting the first payload.
        if len(opened) > 2:
            call.raw = open_tag + after
            call.mark_invalid("multiple tool_call regions are not supported")
            return call^
        if not (close_tag in after):
            # Unterminated (e.g. the token budget cut the call). Surface it —
            # do NOT silently downgrade to "no tool call".
            call.raw = open_tag + after
            call.mark_invalid("unterminated tool_call")
            return call^

        var closed = after.split(close_tag)
        var inner = String(closed[0])
        call.raw = open_tag + inner + close_tag

        var parsed: Value
        try:
            parsed = parse(inner)
        except:
            call.mark_invalid("tool_call contains invalid JSON")
            return call^
        if not parsed.is_object():
            call.mark_invalid("tool_call inner is not a JSON object")
            return call^
        ref obj = parsed.object()
        if not ("name" in obj):
            call.mark_invalid("tool_call missing name")
            return call^
        if not obj["name"].is_string():
            call.mark_invalid("tool_call name must be a string")
            return call^
        var name = String(obj["name"].string())
        if name == "":
            call.mark_invalid("tool_call name must not be empty")
            return call^
        if not ("arguments" in obj):
            call.mark_invalid("tool_call missing arguments")
            return call^
        if not obj["arguments"].is_object():
            call.mark_invalid("tool_call arguments must be a JSON object")
            return call^

        ref args = obj["arguments"].object()
        for item in args.items():
            if not (
                item.value.is_string() or item.value.is_int() or item.value.is_uint()
            ):
                call.mark_invalid(
                    "tool_call argument '" + item.key + "' must be a string or integer"
                )
                return call^

        call.mark_valid(name, inner)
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
    _check(call.invariant_holds(), "valid outcome invariant")
    _check(call.name == "issue_refund_quote", "tool name")
    _check(call.arg("order_id") == "ORD-1001", "arg order_id")
    _check(call.arg("reason") == "arrived broken", "arg reason")
    _check(call.has_arg("reason") and not call.has_arg("missing"), "arg presence")
    _check("<tool_call>" in call.raw and "</tool_call>" in call.raw, "exact bytes captured")

    # unterminated must be surfaced, not silently dropped
    var partial = decode_tool_call(codec, '<tool_call>\n{"name":"get_order_status"')
    _check(partial.present and not partial.ok, "unterminated surfaced")
    _check(partial.error == "unterminated tool_call", "unterminated error set")
    _check(partial.is_invalid() and partial.invariant_holds(), "invalid outcome invariant")

    # no tool call
    var none = decode_tool_call(codec, "Just a plain answer, no tools.")
    _check((not none.present) and (not none.ok), "no tool call")
    _check(none.is_absent() and none.invariant_holds(), "absent outcome invariant")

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

    # Terminated markup with malformed JSON is an invalid call, never an escaping
    # parser error that takes down the harness.
    var malformed = decode_tool_call(
        codec,
        '<tool_call>\n{"name":"get_order_status","arguments": }\n</tool_call>',
    )
    _check(malformed.is_invalid(), "malformed terminated JSON surfaced")
    _check(malformed.error == "tool_call contains invalid JSON", "malformed JSON diagnostic")

    # Envelope fields are shape-checked before callers can access arguments.
    var bad_name = decode_tool_call(
        codec,
        '<tool_call>\n{"name":42,"arguments":{}}\n</tool_call>',
    )
    _check(bad_name.is_invalid(), "non-string name rejected")
    _check(bad_name.error == "tool_call name must be a string", "name shape diagnostic")

    var bad_args = decode_tool_call(
        codec,
        '<tool_call>\n{"name":"get_order_status","arguments":[]}\n</tool_call>',
    )
    _check(bad_args.is_invalid(), "non-object arguments rejected")
    _check(
        bad_args.error == "tool_call arguments must be a JSON object",
        "arguments shape diagnostic",
    )

    var bad_value = decode_tool_call(
        codec,
        '<tool_call>\n{"name":"get_order_status","arguments":{"order_id":{"nested":true}}}\n</tool_call>',
    )
    _check(bad_value.is_invalid(), "unsupported argument value rejected")
    _check(
        bad_value.error == "tool_call argument 'order_id' must be a string or integer",
        "argument value diagnostic",
    )

    # The harness executes one action per turn. Multiple model-proposed regions
    # must fail closed rather than silently dropping all but the first.
    var multiple = decode_tool_call(
        codec,
        '<tool_call>{"name":"get_order_status","arguments":{"order_id":"ORD-1"}}</tool_call>'
        + '<tool_call>{"name":"get_order_status","arguments":{"order_id":"ORD-2"}}</tool_call>',
    )
    _check(multiple.is_invalid(), "multiple tool calls rejected")
    _check(
        multiple.error == "multiple tool_call regions are not supported",
        "multiple tool calls diagnostic",
    )

    print("ignis_json: all tests passed")
