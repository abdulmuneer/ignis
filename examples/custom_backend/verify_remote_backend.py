#!/usr/bin/env python3
"""Model-free contract tests for the OpenAI-compatible Ignis adapter."""

from __future__ import annotations

import json

import remote_backend


MESSAGES = json.dumps([{"role": "user", "content": "look up snowman"}])
TOOLS = json.dumps(
    [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a query",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
)


def response(message: dict, usage: dict | None = None) -> str:
    body: dict = {"choices": [{"message": message}]}
    if usage is not None:
        body["usage"] = usage
    return json.dumps(body, ensure_ascii=False)


def expect_error(label: str, expected: str, operation) -> None:
    try:
        operation()
    except remote_backend.RemoteBackendError as exc:
        assert expected in str(exc), (label, exc)
    else:
        raise AssertionError(f"{label}: expected RemoteBackendError")


def verify_tool_request_and_metrics() -> None:
    # Keep visible whitespace in the provider's arguments string.  The adapter
    # validates the object but retains those bytes in the Hermes envelope.
    arguments = ' { "query": "snowman ☃" } '
    fixture_response = response(
        {
            "content": None,
            "tool_calls": [
                {"function": {"name": "lookup", "arguments": arguments}}
            ],
        },
        {
            "prompt_tokens": 21,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 8},
        },
    )
    result = json.loads(
        remote_backend.fixture_call(
            MESSAGES,
            TOOLS,
            64,
            "http://fixture.invalid/v1",
            "fixture-model",
            "secret-that-must-not-be-echoed",
            fixture_response,
            True,
        )
    )

    exact = (
        '<tool_call>\n{"name":"lookup","arguments":'
        + arguments
        + "}\n</tool_call>"
    )
    assert result["text"] == exact
    assert result["prompt_tokens"] == 21
    assert result["cached_tokens"] == 8
    assert result["generated_tokens"] == 5
    assert result["cache_source"] == "server_reported"
    assert result["metrics_source"] == "openai_usage"
    assert result["kv_flush_status"] == "not_applicable_remote"
    assert result["diagnostic"] == ""
    assert result["fixture_request"]["url"].endswith("/v1/chat/completions")
    assert result["fixture_request"]["payload"]["tools"] == json.loads(TOOLS)
    assert "secret-that-must-not-be-echoed" not in json.dumps(result)


def verify_answer_only_exact_bytes() -> None:
    exact = "  first line\nsecond line ☃  "
    fixture_response = response(
        {"content": exact},
        {"prompt_tokens": 13, "completion_tokens": 7},
    )
    # Deliberately malformed tools JSON proves that allow_tools=False suppresses
    # the schema before parsing as well as before transport.
    result = json.loads(
        remote_backend.fixture_call(
            MESSAGES,
            "{not valid tools JSON",
            64,
            "http://fixture.invalid",
            "fixture-model",
            "EMPTY",
            fixture_response,
            False,
        )
    )
    assert result["text"] == exact
    assert "tools" not in result["fixture_request"]["payload"]
    assert result["tool_policy"] == {
        "allow_tools": False,
        "schemas_supplied": True,
        "request_tools_supplied": False,
    }
    assert result["cached_tokens"] == 0
    assert result["cache_source"] == "unreported"
    assert result["metrics_source"] == "openai_usage"
    assert result["diagnostic"] == "cached_tokens not reported by server"


def verify_unreported_metrics() -> None:
    result = json.loads(
        remote_backend.fixture_call(
            MESSAGES,
            "",
            16,
            "http://fixture.invalid/v1/chat/completions",
            "fixture-model",
            "EMPTY",
            response({"content": "ok"}),
        )
    )
    assert result["prompt_tokens"] == 0
    assert result["cached_tokens"] == 0
    assert result["generated_tokens"] == 0
    assert result["metrics_source"] == "unreported"
    assert "omitted usage metrics" in result["diagnostic"]


def verify_failures_are_explicit() -> None:
    common = (
        MESSAGES,
        TOOLS,
        16,
        "http://fixture.invalid",
        "fixture-model",
        "EMPTY",
    )
    expect_error(
        "empty choices",
        "choices must be a non-empty array",
        lambda: remote_backend.fixture_call(*common, '{"choices":[]}'),
    )
    expect_error(
        "negative usage",
        "usage.prompt_tokens must be a non-negative integer",
        lambda: remote_backend.fixture_call(
            *common,
            response(
                {"content": "bad"},
                {"prompt_tokens": -1, "completion_tokens": 1},
            ),
        ),
    )
    expect_error(
        "invalid tool arguments",
        "function.arguments is invalid JSON",
        lambda: remote_backend.fixture_call(
            *common,
            response(
                {
                    "content": None,
                    "tool_calls": [
                        {"function": {"name": "lookup", "arguments": "{"}}
                    ],
                },
                {"prompt_tokens": 1, "completion_tokens": 1},
            ),
        ),
    )
    expect_error(
        "invalid tool_calls shape",
        "message.tool_calls must be an array",
        lambda: remote_backend.fixture_call(
            *common,
            response(
                {"content": "bad", "tool_calls": {}},
                {"prompt_tokens": 1, "completion_tokens": 1},
            ),
        ),
    )
    expect_error(
        "HTTP status",
        "fixture HTTP status 503",
        lambda: remote_backend.fixture_call(
            *common, response({"content": "unreachable"}), True, 503
        ),
    )


def main() -> None:
    verify_tool_request_and_metrics()
    verify_answer_only_exact_bytes()
    verify_unreported_metrics()
    verify_failures_are_explicit()
    print("REMOTE_BACKEND_PY_OK")


if __name__ == "__main__":
    main()
