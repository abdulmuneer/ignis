# Custom backend: runnable OpenAI-compatible adapter

This example is both reusable and executable. It implements Ignis's real
`Engine` trait, translates OpenAI-compatible responses into Ignis
`EngineResult` values, and includes an in-memory HTTP transport so the entire
boundary can be tested without a network, model, server, or API key.

## Run it now

From the repository root:

```bash
pixi install --frozen
pixi run python examples/custom_backend/verify_remote_backend.py
pixi run mojo build \
  -I third_party/EmberJSON \
  -I . \
  -I examples/custom_backend \
  examples/custom_backend/remote_backend_demo.mojo \
  -o /tmp/ignis-remote-backend-demo
/tmp/ignis-remote-backend-demo
```

The commands make no HTTP requests. Successful output ends with:

```text
REMOTE_BACKEND_PY_OK
REMOTE_BACKEND_MOJO_OK
```

The Mojo executable verifies the boundary through the actual Ignis `Engine`
trait. In particular, it checks:

- tool schemas are present on a tool-enabled request;
- `allow_tools=False` removes them at the Python transport boundary;
- leading/trailing whitespace, newlines, and Unicode survive Python → JSON →
  Mojo without `.strip()` or reconstruction;
- prompt, completion, and cached-token metrics are parsed;
- cache and metric provenance are explicit rather than inferred; and
- malformed provider responses become errors instead of zero-valued successes.

## Files

- `remote_engine.mojo` — reusable `RemoteBackend(Engine)` implementation.
- `remote_backend.py` — HTTP request builder, response decoder, and injectable
  transport seam.
- `remote_backend_demo.mojo` — standalone end-to-end Mojo verification.
- `verify_remote_backend.py` — deeper model-free tests, including HTTP errors,
  malformed metrics, invalid tool arguments, and missing usage fields.

## Use it with an Ignis scenario

Add `examples/custom_backend` to the Mojo import path, then import the backend;
there is no source-copying step:

```mojo
from ignis import IgnisCore, run_retail, write_event_log
from remote_engine import RemoteBackend
from std.python import Python


def main() raises:
    var engine = RemoteBackend(
        "http://localhost:8000",  # base URL, /v1, or full completions URL
        "Qwen/Qwen3-8B",
        "EMPTY",                 # use a real key for a hosted provider
    )
    var harness = IgnisCore(
        "retail-remote",
        "2026-07-17T00:00:00+05:30",
        "Qwen/Qwen3-8B",
    )
    harness.attach_event_log("events.remote.jsonl")
    run_retail(harness, engine)
    write_event_log(harness, "events.remote.jsonl")
```

Save that as `/tmp/retail_remote.mojo`, then build and run it:

```bash
pixi run mojo build \
  -I third_party/EmberJSON \
  -I . \
  -I examples/custom_backend \
  /tmp/retail_remote.mojo \
  -o /tmp/retail-remote
/tmp/retail-remote
```

For `max serve`, Ollama, or another local OpenAI-compatible server, `EMPTY` is
usually an acceptable key. For a hosted service, read the key from the
environment on the Mojo side rather than committing it:

```mojo
var os = Python.import_module("os")
var endpoint = String(os.environ.get("IGNIS_ENDPOINT", "http://localhost:8000"))
var model = String(os.environ.get("IGNIS_MODEL", "Qwen/Qwen3-8B"))
var api_key = String(os.environ.get("IGNIS_API_KEY", "EMPTY"))
var engine = RemoteBackend(endpoint, model, api_key)
```

`RemoteBackend` accepts any of these endpoint forms and normalizes them to one
completion URL:

```text
http://localhost:8000
http://localhost:8000/v1
http://localhost:8000/v1/chat/completions
```

Real HTTP mode lazily imports `requests`, which is already declared in Ignis's
Pixi environment. Fixture mode uses only Python's standard library.

## Boundary contract

The Mojo adapter calls Python with:

```text
messages_json, tools_json, max_new_tokens,
endpoint, model, api_key, allow_tools
```

Python returns compact JSON with every `EngineResult` field:

```json
{
  "text": "...",
  "prompt_tokens": 21,
  "cached_tokens": 8,
  "generated_tokens": 5,
  "cache_source": "server_reported",
  "kv_flush_status": "not_applicable_remote",
  "diagnostic": "",
  "metrics_source": "openai_usage"
}
```

`allow_tools=False` is enforced again in Python. The adapter neither parses nor
sends `tools_json` on that request, so a stale or malformed schema cannot leak
through an answer-only call.

Provider `message.content` is returned byte-for-byte after JSON decoding. An
OpenAI `tool_calls` object has no original Hermes text, so the adapter emits a
deterministic `<tool_call>...</tool_call>` envelope. If `function.arguments` is
a JSON string, its internal whitespace is retained after validation. Every
structured call is converted; multiple calls therefore remain visible to
Ignis's codec, which can reject them according to the harness policy instead of
the adapter silently dropping all but the first.

## Metrics and cache provenance

The adapter reads:

```text
usage.prompt_tokens
usage.completion_tokens
usage.prompt_tokens_details.cached_tokens
```

It also accepts the non-standard `usage.cached_tokens` fallback used by some
compatible servers. A reported cached count receives
`cache_source="server_reported"`: this proves what the server reported, but does
not pretend to know whether memory or disk supplied it. If cached-token telemetry
is absent, the result is `cached_tokens=0`, `cache_source="unreported"`, plus a
diagnostic. If the whole usage object is absent, `metrics_source="unreported"`.

This is intentionally less specific than the in-process `MaxBackend`, which can
observe MAX's own `num_cached_tokens` and configured KV tier. The REST adapter
does not manufacture that visibility.

## Failure behavior

The adapter raises `RemoteBackendError` for invalid input, transport/HTTP
failure, invalid JSON, missing choices/messages, malformed tool arguments, and
negative or non-integer token counts. API keys are sent only in the authorization
header and are deliberately excluded from fixture reports and diagnostics.

To extend the example for a provider with a different response envelope, keep
the `call(...) -> compact JSON` contract and change `_parse_response` or
`_tool_text`. The Mojo harness, tool codec, approval policy, and event log then
remain unchanged.
