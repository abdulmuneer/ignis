# RAG Search Tool Extension

> **This is now a core feature.** In-process semantic RAG ships in the harness:
> `./ignis rag-fixture` / `./ignis rag-live` run a documentation assistant whose
> `search_docs` tool embeds the query with a real MAX embeddings pipeline
> (`max_engine.EmbedEngine`, `PipelineTask.EMBEDDINGS_GENERATION`) **in the same
> OS process as the LLM**, and ranks documents with a Mojo-owned SIMD vector
> index (`ignis_vec.mojo`). This directory remains as the *extension-pattern
> tutorial* it always was — the simplest way to add a read-only Python-backed
> tool — and its keyword `search_backend.py` is still a valid minimal example.

A documentation-assistant agent with a `search_docs(query)` tool that calls
Python-side search through `std.python`. The key pattern: read-only tools that
delegate to a Python companion module need no policy gate and no harness
changes — only a new schema entry, an execution branch, and a fixture backend.

The `search_backend.py` in this directory uses keyword matching for demo
purposes. The core implementation (`ignis_vec.mojo` + `EmbedEngine`) shows the
full upgrade path: real embeddings in-process, with the index and similarity
kernel owned by Mojo rather than delegated to Python.

## Extension points used

- **Tool** — `search_docs(query)` schema; Python call via `std.python`
- **FixtureBackend** — `SearchFixtureBackend` returns canned results for CI
- **Python companion** — `search_backend.py` owns the search logic

## What it adds to ignis.mojo

Place `search_backend.py` (from this directory) next to `ignis.mojo`, then
paste these blocks into `ignis.mojo`.

### Tool schema

```mojo
def search_tools_json() -> String:
    return (
        "[{"
        + '"type":"function","function":{"name":"search_docs",'
        + '"description":"Search the documentation for information about Ignis.",'
        + '"parameters":{"type":"object","properties":{'
        + '"query":{"type":"string","description":"Search query"}},'
        + '"required":["query"]}}}'
        + "]"
    )
```

### Tool execution (Python bridge)

The Mojo side calls `search_mod.search(query)` and gets back a plain string.
This is the same `std.python` bridge pattern used for the MAX engine itself.

```mojo
def execute_search_tool(name: String, query: String) raises -> String:
    if name == "search_docs":
        var sys = Python.import_module("sys")
        var os = Python.import_module("os")
        _ = sys.path.insert(0, os.getcwd())
        var search_mod = Python.import_module("search_backend")
        return String(search_mod.search(query))
    return "Unknown search tool."
```

If you want the module loaded once at startup rather than per-call, hold a
`PythonObject` in a wrapper struct (same pattern as `MaxBackend` holding `py`):

```mojo
struct SearchBackend:
    var mod: PythonObject

    def __init__(out self) raises:
        var sys = Python.import_module("sys")
        var os = Python.import_module("os")
        _ = sys.path.insert(0, os.getcwd())
        self.mod = Python.import_module("search_backend")

    def search(self, query: String) raises -> String:
        return String(self.mod.search(query))
```

### Turn function

Read-only tools require no policy gate. The loop is simpler than the retail
and banking turns: parse → validate → execute → final_answer.

```mojo
def process_search_turn[E: Engine](
    mut harness: IgnisCore, mut engine: E, tools: String, user_text: String
) raises -> String:
    harness.turn_count += 1
    var turn_id = "turn-" + String(harness.turn_count)
    harness.add_event("turn.started", "turn_id=" + turn_id)

    _ = harness.append_entry("user_message", "user", user_text, True, "")

    var r = engine.generate(harness.render_messages(), tools, 192)
    harness.record_model_stats(r)

    var codec = HermesToolCodec()
    var call = decode_tool_call(codec, r.text)

    if not call.present:
        var reply = strip_think(r.text)
        _ = harness.append_entry("assistant_message", "assistant", reply, True, "")
        harness.add_event("turn.completed", "turn_id=" + turn_id + " tool=none")
        harness.emit_telemetry()
        return reply

    if not call.ok:
        harness.add_event("tool.parse_error", "turn_id=" + turn_id + " error=" + call.error)
        harness.add_event("turn.completed", "turn_id=" + turn_id + " status=parse_error")
        harness.emit_telemetry()
        return "tool_parse_error: " + call.error

    var query = call.arg("query")
    harness.replay_log.append(call.raw)
    harness.tool_call_count += 1
    harness.add_event("tool.proposed", "name=" + call.name + " query=" + query)

    var result = execute_search_tool(call.name, query)
    harness.add_event("tool.finished", "name=" + call.name + " ok=true")
    _ = harness.append_entry("assistant_message", "assistant", call.raw, True, call.raw)
    _ = harness.append_entry("tool_result", "tool", result, True, "")
    var reply = final_answer(harness, engine, result)
    _ = harness.append_entry("assistant_message", "assistant", reply, True, "")
    harness.add_event("turn.completed", "turn_id=" + turn_id + " tool=" + call.name)
    harness.emit_telemetry()
    return reply
```

### Fixture backend

The fixture returns a canned `search_docs` call and a canned result so the
harness path is fully testable without loading the model or `search_backend.py`.

```mojo
struct SearchFixtureBackend(Engine, Copyable, Movable):
    var step: Int
    var cache: Int

    def __init__(out self):
        self.step = 0
        self.cache = 0

    def generate(
        mut self, messages_json: String, tools_json: String, max_new_tokens: Int
    ) raises -> EngineResult:
        if tools_json == "":
            return EngineResult(
                "Prefix caching reuses KV pages across turns in multiples of 128 tokens.",
                0, 0, 18,
            )
        var s = self.step
        self.step += 1
        var c = self.cache
        self.cache += 128
        return EngineResult(
            '<tool_call>\n{"name":"search_docs","arguments":{"query":"prefix caching"}}\n</tool_call>',
            150, c, 15,
        )
```

### Scenario runner and invariants

```mojo
def run_search[E: Engine](mut harness: IgnisCore, mut engine: E) raises:
    var tools = search_tools_json()
    _ = harness.append_entry(
        "system", "system",
        "You are a documentation assistant for Ignis. Use search_docs to look up answers. /no_think",
        True, "",
    )
    print("turn1:", process_search_turn(harness, engine, tools,
        "How does prefix caching work in Ignis?"))
    print("turn2:", process_search_turn(harness, engine, tools,
        "How do I add a new tool?"))
    harness.compact("Documentation queries answered via search_docs.")


def assert_search_invariants(harness: IgnisCore) raises:
    var saw_search = False
    var saw_cache_report = False
    for i in range(len(harness.events)):
        var e = harness.events[i]
        if "name=search_docs ok=true" in e:
            saw_search = True
        if "model.cache_report" in e:
            saw_cache_report = True
    if not (saw_search and saw_cache_report):
        raise Error("search invariants failed")
    print("search invariants: search_docs executed, cache report present — OK")


def run_search_fixture(event_log: String) raises:
    var harness = IgnisCore("ignis-search-fixture", "2026-06-02T00:00:00+04:00", "fixture")
    var engine = SearchFixtureBackend()
    run_search(harness, engine)
    write_event_log(harness, event_log)
    assert_search_invariants(harness)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))
```

## Integration checklist

1. Copy `search_backend.py` to the `ignis/` root (next to `ignis.mojo`).
2. Paste the code blocks above into `ignis.mojo`.
3. Add `"search-fixture"` branch in `main()` → calls `run_search_fixture(event_log)`.
4. Add `sc_search_executes` to `run_eval()` (mirrors `sc_order_status_executes`).
5. Run `make search-fixture` — should print `search invariants: ... OK`.

## Upgrading to real embeddings

The only file to change is `search_backend.py`. Replace the body of `search()`:

```python
from sentence_transformers import SentenceTransformer, util
import torch

_model = SentenceTransformer("all-MiniLM-L6-v2")
_corpus = [d["title"] + ". " + d["body"] for d in _DOCS]
_embeddings = _model.encode(_corpus, convert_to_tensor=True)

def search(query: str, top_k: int = 3) -> str:
    q_emb = _model.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(q_emb, _embeddings)[0]
    top_k_indices = torch.topk(scores, k=min(top_k, len(_DOCS))).indices
    hits = [_DOCS[i] for i in top_k_indices]
    return "\n\n".join(f"[{d['title']}]\n{d['body']}" for d in hits)
```

The Mojo extension, fixture, and eval are unchanged.
