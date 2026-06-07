"""
remote_backend.py — OpenAI-compatible HTTP backend for Ignis.

Same string-in / compact-JSON-out contract as max_engine.py so RemoteBackend
in Mojo is a near-copy of MaxBackend. Load it via std.python and call
remote_backend.call(...).

Trade-off vs. MaxBackend: cached_tokens is always 0 because the REST boundary
gives no access to the server's internal KV cache. prefix caching may still
happen inside the server, but you cannot observe it from the outside.

Works with:
  - max serve --model-path Qwen/Qwen3-8B  (the local in-process alternative)
  - Any OpenAI-compatible endpoint (together.ai, anyscale, ollama, etc.)
  - OpenAI / Anthropic (via their respective OpenAI-compatible gateways)

Tool calls: max serve returns OpenAI-format tool_calls; this module converts
them to Hermes <tool_call>...</tool_call> format so HermesToolCodec can parse
them without changes.
"""

import json
import requests


def call(
    messages_json: str,
    tools_json: str,
    max_new_tokens: int,
    endpoint: str,
    model: str,
    api_key: str = "EMPTY",
) -> str:
    """String-in / compact-JSON-out boundary, matching max_engine.generate_raw."""
    payload: dict = {
        "model": model,
        "messages": json.loads(messages_json),
        "max_tokens": max_new_tokens,
    }
    if tools_json:
        payload["tools"] = json.loads(tools_json)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    resp = requests.post(
        f"{endpoint}/v1/chat/completions",
        json=payload,
        headers=headers,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()

    choice = data["choices"][0]
    msg = choice["message"]

    text = msg.get("content") or ""
    # OpenAI tool_calls → Hermes format so HermesToolCodec can parse unchanged
    if not text and msg.get("tool_calls"):
        tc = msg["tool_calls"][0]["function"]
        args = tc["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        text = (
            "<tool_call>\n"
            + json.dumps({"name": tc["name"], "arguments": args})
            + "\n</tool_call>"
        )

    usage = data.get("usage", {})
    return json.dumps(
        {
            "text": text,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            # REST boundary: no in-process KV visibility → always 0
            "cached_tokens": 0,
            "generated_tokens": usage.get("completion_tokens", 0),
        }
    )
