# Custom Backend Extension

Shows how to implement the `Engine` trait for a different model provider.
`RemoteBackend` calls any OpenAI-compatible endpoint over HTTP via a Python
companion (`remote_backend.py`), following the same `max_engine.py` pattern:
string-in / compact-JSON-out, with `std.python` bridging the Mojo side.

This is useful for:
- Testing the harness against `max serve` (the out-of-process alternative to MaxBackend)
- Comparing harness behavior across providers (together.ai, Ollama, OpenAI)
- Running the harness on a machine without a local GPU while a remote GPU serves the model

**Trade-off vs. `MaxBackend`:** `cached_tokens` reads 0 here because
`remote_backend.py` does not parse the server's usage field. Prefix caching still
happens inside the server, and an OpenAI-compatible endpoint *can* surface it via
`usage.prompt_tokens_details.cached_tokens` (`max serve` does) — but you depend on
the server to populate it, and you get OpenAI's coarser accounting rather than
MAX's page-granular number. In-process reads `num_cached_tokens` directly and
unconditionally.

## What it adds to ignis.mojo

Place `remote_backend.py` (from this directory) next to `ignis.mojo`, then paste
this struct into `ignis.mojo` next to `MaxBackend`.

### RemoteBackend struct

```mojo
struct RemoteBackend(Engine, Copyable, Movable):
    """Engine backend that calls an OpenAI-compatible endpoint over HTTP.

    cached_tokens is reported as 0 — this module does not parse the server's
    OpenAI usage field (where a max serve endpoint can expose cache reuse). All
    other harness behavior is identical to MaxBackend: same ToolCodec, same
    policy, same event log.

    endpoint: base URL, e.g. "http://localhost:8000"
    model:    model name, e.g. "Qwen/Qwen3-8B"
    api_key:  "EMPTY" for local max serve, real key for hosted providers
    """
    var py: PythonObject   # remote_backend module
    var endpoint: String
    var model: String
    var api_key: String

    def __init__(out self, endpoint: String, model: String, api_key: String) raises:
        var sys = Python.import_module("sys")
        var os = Python.import_module("os")
        _ = sys.path.insert(0, os.getcwd())
        self.py = Python.import_module("remote_backend")
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key

    def generate(
        mut self, messages_json: String, tools_json: String, max_new_tokens: Int
    ) raises -> EngineResult:
        var rj = String(self.py.call(
            messages_json, tools_json, max_new_tokens,
            self.endpoint, self.model, self.api_key,
        ))
        var parsed = parse(rj)
        ref o = parsed.object()
        return EngineResult(
            String(o["text"].string()),
            Int(o["prompt_tokens"].int()),
            Int(o["cached_tokens"].int()),    # always 0 from remote_backend.py
            Int(o["generated_tokens"].int()),
        )
```

### Wiring it into a scenario

```mojo
def run_retail_remote(event_log: String) raises:
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.getcwd())
    var endpoint = String(os.environ.get("IGNIS_ENDPOINT", "http://localhost:8000"))
    var model = String(os.environ.get("IGNIS_MODEL", "Qwen/Qwen3-8B"))
    var api_key = String(os.environ.get("IGNIS_API_KEY", "EMPTY"))
    var harness = IgnisCore("ignis-retail-remote", "2026-06-02T00:00:00+04:00", model)
    print("ignis: connecting to", endpoint, "model=", model)
    var engine = RemoteBackend(endpoint, model, api_key)
    run_retail(harness, engine)
    write_event_log(harness, event_log)
    assert_retail_invariants(harness)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))
    print("note: cached_tokens=0 throughout (REST boundary, no in-process KV visibility)")
```

## Integration checklist

1. Copy `remote_backend.py` to the `ignis/` root.
2. Paste `RemoteBackend` and `run_retail_remote` into `ignis.mojo`.
3. Add `"retail-remote"` branch in `main()`.
4. Add `make retail-remote` to `Makefile`:
   ```makefile
   retail-remote: build
       IGNIS_ENDPOINT=http://localhost:8000 ./ignis retail-remote events.log
   ```
5. Start a separate `max serve` (or any compatible server), then run `make retail-remote`.

## What the event log will show

With `RemoteBackend`, the event log is structurally identical to the in-process
path — same event kinds, same policy events, same tool replay — with one
difference: every `model.cache_report` will read `cached_tokens=0`.

```
{"kind":"model.cache_report","details":"prompt_tokens=214 cached_tokens=0 ..."}
{"kind":"model.cache_report","details":"prompt_tokens=256 cached_tokens=0 ..."}
```

That 0 reflects this backend, not a hard REST limit: a server can report cache
reuse in the OpenAI `usage` field, and you could parse it here. What in-process
gives you is MAX's own page-granular `num_cached_tokens`, directly and without
depending on the server to expose it.

## Extending to other providers

To target OpenAI, Ollama, or any other provider, instantiate `RemoteBackend`
with its endpoint and a real API key:

```mojo
# OpenAI
var engine = RemoteBackend("https://api.openai.com", "gpt-4o-mini", "<key>")

# Ollama (local)
var engine = RemoteBackend("http://localhost:11434", "llama3.2", "EMPTY")
```

The `remote_backend.py` module handles the OpenAI-format `tool_calls` response
and converts it to Hermes `<tool_call>...</tool_call>` format so `HermesToolCodec`
parses it without changes. If the target uses a different tool format, add a
conversion branch to `remote_backend.py` — the Mojo side stays the same.
