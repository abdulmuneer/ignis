"""OpenAI-compatible transport adapter for an Ignis ``Engine``.

The public boundary is deliberately small: :func:`call` accepts JSON strings
and returns one compact JSON string.  Mojo therefore owns the agent state and
policy while Python owns HTTP and the provider-specific response envelope.

The module also ships :func:`fixture_call`, an in-memory transport with the
same request/response path.  It makes the example runnable in CI and on a
laptop without a server, API key, model download, or even ``requests`` being
installed.  ``requests`` is imported lazily only for a real HTTP call.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any


class RemoteBackendError(RuntimeError):
    """A stable, user-facing failure at the remote-engine boundary."""


Transport = Callable[..., Any]


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _array_json(raw: str, field: str) -> list[Any]:
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RemoteBackendError(f"{field} must be valid JSON: {exc}") from exc
    if not isinstance(value, list):
        raise RemoteBackendError(f"{field} must be a JSON array")
    return value


def _completion_url(endpoint: str) -> str:
    base = endpoint.strip().rstrip("/")
    if not base:
        raise RemoteBackendError("endpoint must not be empty")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _requests_post(url: str, **kwargs: Any) -> Any:
    # Keep the model-free fixture genuinely dependency-free.  A helpful error
    # is raised only when the caller actually selects the HTTP transport.
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - depends on host environment
        raise RemoteBackendError(
            "real HTTP mode requires requests; run inside the Ignis Pixi environment"
        ) from exc
    return requests.post(url, **kwargs)


def _nonnegative_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RemoteBackendError(f"{path} must be a non-negative integer")
    return value


def _usage_metrics(data: Mapping[str, Any]) -> dict[str, Any]:
    diagnostics: list[str] = []
    usage = data.get("usage")
    if usage is None:
        return {
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "generated_tokens": 0,
            "cache_source": "unreported",
            "metrics_source": "unreported",
            "diagnostic": "server omitted usage metrics and cache provenance",
        }
    if not isinstance(usage, Mapping):
        raise RemoteBackendError("usage must be an object when present")

    def metric(name: str) -> int:
        if name not in usage:
            diagnostics.append(f"usage.{name} not reported")
            return 0
        return _nonnegative_int(usage[name], f"usage.{name}")

    prompt_tokens = metric("prompt_tokens")
    generated_tokens = metric("completion_tokens")

    cached_present = False
    cached_tokens = 0
    details = usage.get("prompt_tokens_details")
    if details is not None:
        if not isinstance(details, Mapping):
            raise RemoteBackendError("usage.prompt_tokens_details must be an object")
        if "cached_tokens" in details:
            cached_tokens = _nonnegative_int(
                details["cached_tokens"],
                "usage.prompt_tokens_details.cached_tokens",
            )
            cached_present = True
    # A few compatible servers expose this non-standard flat spelling.  Accept
    # it, but prefer the OpenAI nested field when both are present.
    if not cached_present and "cached_tokens" in usage:
        cached_tokens = _nonnegative_int(
            usage["cached_tokens"], "usage.cached_tokens"
        )
        cached_present = True

    if not cached_present:
        diagnostics.append("cached_tokens not reported by server")

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "generated_tokens": generated_tokens,
        # "server_reported" deliberately does not claim memory or disk.  The
        # REST response proves a count, not which server-side tier supplied it.
        "cache_source": "server_reported" if cached_present else "unreported",
        "metrics_source": "openai_usage",
        "diagnostic": "; ".join(diagnostics),
    }


def _tool_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if content is None:
        text = ""
    elif isinstance(content, str):
        text = content
    else:
        raise RemoteBackendError("choices[0].message.content must be a string or null")

    tool_calls = message.get("tool_calls")
    if tool_calls is None:
        tool_calls = []
    if not isinstance(tool_calls, list):
        raise RemoteBackendError("choices[0].message.tool_calls must be an array")

    # Structured OpenAI calls have no provider-emitted Hermes byte sequence.
    # Convert every call (never silently drop extras) and preserve a string
    # arguments object's whitespace byte-for-byte after validating it as JSON.
    for index, tool_call in enumerate(tool_calls):
        if not isinstance(tool_call, Mapping):
            raise RemoteBackendError(f"tool_calls[{index}] must be an object")
        function = tool_call.get("function")
        if not isinstance(function, Mapping):
            raise RemoteBackendError(f"tool_calls[{index}].function must be an object")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise RemoteBackendError(
                f"tool_calls[{index}].function.name must be a non-empty string"
            )
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                parsed_arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise RemoteBackendError(
                    f"tool_calls[{index}].function.arguments is invalid JSON: {exc}"
                ) from exc
            if not isinstance(parsed_arguments, dict):
                raise RemoteBackendError(
                    f"tool_calls[{index}].function.arguments must encode an object"
                )
            arguments_json = arguments
        elif isinstance(arguments, dict):
            arguments_json = _compact(arguments)
        else:
            raise RemoteBackendError(
                f"tool_calls[{index}].function.arguments must be an object or JSON string"
            )

        if text and not text.endswith("\n"):
            text += "\n"
        text += (
            "<tool_call>\n"
            + '{"name":'
            + _compact(name)
            + ',"arguments":'
            + arguments_json
            + "}\n</tool_call>"
        )
    return text


def _parse_response(data: Any, *, allow_tools: bool, schemas_supplied: bool) -> str:
    if not isinstance(data, Mapping):
        raise RemoteBackendError("response body must be a JSON object")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RemoteBackendError("response.choices must be a non-empty array")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise RemoteBackendError("response.choices[0] must be an object")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise RemoteBackendError("response.choices[0].message must be an object")

    metrics = _usage_metrics(data)
    result = {
        "text": _tool_text(message),
        "prompt_tokens": metrics["prompt_tokens"],
        "cached_tokens": metrics["cached_tokens"],
        "generated_tokens": metrics["generated_tokens"],
        "cache_source": metrics["cache_source"],
        "kv_flush_status": "not_applicable_remote",
        "diagnostic": metrics["diagnostic"],
        "metrics_source": metrics["metrics_source"],
        "tool_policy": {
            "allow_tools": allow_tools,
            "schemas_supplied": schemas_supplied,
            "request_tools_supplied": allow_tools and schemas_supplied,
        },
    }
    return _compact(result)


def call(
    messages_json: str,
    tools_json: str,
    max_new_tokens: int,
    endpoint: str,
    model: str,
    api_key: str = "EMPTY",
    allow_tools: bool = True,
    *,
    transport: Transport | None = None,
    timeout_seconds: float = 120,
) -> str:
    """Execute one OpenAI-compatible chat request.

    ``allow_tools`` is enforced in this Python boundary, not merely trusted to
    the Mojo caller: when false, ``tools_json`` is neither parsed nor placed in
    the HTTP payload.  That makes answer-only suppression independently
    testable and prevents malformed/stale schemas from leaking into a request.
    """
    messages = _array_json(messages_json, "messages_json")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        raise RemoteBackendError("max_new_tokens must be an integer")
    if max_new_tokens <= 0:
        raise RemoteBackendError("max_new_tokens must be greater than zero")
    if not isinstance(model, str) or not model:
        raise RemoteBackendError("model must not be empty")

    schemas_supplied = bool(tools_json)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_new_tokens,
    }
    if allow_tools and schemas_supplied:
        payload["tools"] = _array_json(tools_json, "tools_json")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    post = transport or _requests_post
    try:
        response = post(
            _completion_url(endpoint),
            json=payload,
            headers=headers,
            timeout=timeout_seconds,
        )
    except RemoteBackendError:
        raise
    except Exception as exc:
        raise RemoteBackendError(
            f"remote transport failed ({type(exc).__name__}): {exc}"
        ) from exc
    try:
        response.raise_for_status()
    except Exception as exc:
        raise RemoteBackendError(f"remote HTTP request failed: {exc}") from exc
    try:
        data = response.json()
    except Exception as exc:
        raise RemoteBackendError(f"remote response was not valid JSON: {exc}") from exc
    return _parse_response(
        data, allow_tools=allow_tools, schemas_supplied=schemas_supplied
    )


class _FixtureResponse:
    def __init__(self, response_json: str, status_code: int):
        self.response_json = response_json
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if not 200 <= self.status_code < 300:
            raise RemoteBackendError(f"fixture HTTP status {self.status_code}")

    def json(self) -> Any:
        return json.loads(self.response_json)


class FixtureTransport:
    """Server-free transport that records the exact request payload."""

    def __init__(self, response_json: str, status_code: int = 200):
        self.response = _FixtureResponse(response_json, status_code)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, url: str, **kwargs: Any) -> _FixtureResponse:
        self.requests.append(
            {
                "url": url,
                "payload": kwargs.get("json"),
                "timeout": kwargs.get("timeout"),
            }
        )
        return self.response


def fixture_call(
    messages_json: str,
    tools_json: str,
    max_new_tokens: int,
    endpoint: str,
    model: str,
    api_key: str,
    response_json: str,
    allow_tools: bool = True,
    status_code: int = 200,
) -> str:
    """Run :func:`call` through a recorded, in-memory HTTP response."""
    fixture = FixtureTransport(response_json, status_code)
    result = json.loads(
        call(
            messages_json,
            tools_json,
            max_new_tokens,
            endpoint,
            model,
            api_key,
            allow_tools,
            transport=fixture,
        )
    )
    # Deliberately exclude headers: a fixture report should never echo API keys.
    result["fixture_request"] = fixture.requests[0]
    return _compact(result)
