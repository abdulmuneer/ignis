# SPDX-License-Identifier: Apache-2.0
"""Standalone, model-free verification of a custom Ignis Engine backend.

Build from the repository root:

    pixi run mojo build -I third_party/EmberJSON -I . \
        -I examples/custom_backend \
        examples/custom_backend/remote_backend_demo.mojo \
        -o /tmp/ignis-remote-backend-demo
    /tmp/ignis-remote-backend-demo

The same RemoteBackend struct uses real HTTP when fixture_response_json is
empty.  This executable selects the recorded in-memory transport so it needs no
server, model, network, or API key.
"""

from remote_engine import RemoteBackend
from ignis_json import HermesToolCodec, decode_tool_call


def check(condition: Bool, label: String) raises:
    if not condition:
        raise Error("FAIL " + label)
    print("PASS " + label)


def main() raises:
    var messages = '[{"role":"user","content":"look up snowman"}]'
    var tools = (
        '[{"type":"function","function":{"name":"lookup",'
        + '"description":"Look up a query","parameters":{"type":"object",'
        + '"properties":{"query":{"type":"string"}},"required":["query"]}}}]'
    )
    var tool_response = (
        '{"choices":[{"message":{"content":null,"tool_calls":['
        + '{"function":{"name":"lookup","arguments":'
        + '" { \\"query\\": \\"snowman \\u2603\\" } "}}]}}],'
        + '"usage":{"prompt_tokens":21,"completion_tokens":5,'
        + '"prompt_tokens_details":{"cached_tokens":8}}}'
    )
    var tool_engine = RemoteBackend(
        "http://fixture.invalid/v1", "fixture-model", "EMPTY", tool_response
    )
    var tool_result = tool_engine.generate(messages, tools, 64, True)
    var exact_tool = (
        '<tool_call>\n{"name":"lookup","arguments":'
        + ' { "query": "snowman ☃" } '
        + '}\n</tool_call>'
    )
    check(tool_result.text == exact_tool, "exact tool bytes cross Python/Mojo")
    var codec = HermesToolCodec()
    var decoded = decode_tool_call(codec, tool_result.text)
    check(
        decoded.is_valid() and decoded.raw == exact_tool,
        "Hermes codec retains the exact emitted bytes",
    )
    check(tool_engine.last_request_had_tools, "tool schemas sent when allowed")
    check(
        tool_result.prompt_tokens == 21 and tool_result.cached_tokens == 8
        and tool_result.generated_tokens == 5,
        "usage metrics parsed",
    )
    check(
        tool_result.cache_source == "server_reported"
        and tool_result.metrics_source == "openai_usage"
        and tool_result.kv_flush_status == "not_applicable_remote",
        "metrics provenance is explicit",
    )

    var exact_answer = "  first line\nsecond line ☃  "
    var answer_response = (
        '{"choices":[{"message":{"content":"  first line\\nsecond line '
        + '☃  "}}],"usage":{"prompt_tokens":13,"completion_tokens":7}}'
    )
    var answer_engine = RemoteBackend(
        "http://fixture.invalid", "fixture-model", "EMPTY", answer_response
    )
    var answer_result = answer_engine.generate(messages, tools, 64, False)
    check(answer_result.text == exact_answer, "answer bytes are not stripped")
    check(
        not answer_engine.last_request_had_tools,
        "allow_tools=False removes request tool metadata",
    )
    check(
        answer_result.cache_source == "unreported"
        and "cached_tokens not reported" in answer_result.diagnostic,
        "missing cache telemetry is not fabricated",
    )

    var saw_error = False
    var broken_engine = RemoteBackend(
        "http://fixture.invalid", "fixture-model", "EMPTY", '{"choices":[]}'
    )
    try:
        _ = broken_engine.generate(messages, tools, 16, True)
    except e:
        saw_error = True
        print("PASS invalid response is an error |", e)
    check(saw_error, "invalid response fails closed")

    print("REMOTE_BACKEND_MOJO_OK")
