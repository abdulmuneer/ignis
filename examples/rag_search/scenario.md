# RAG Search Scenario

## Conversation

```text
system:
  You are a documentation assistant for Ignis. Use search_docs to look up answers. /no_think

turn-1 UserTurn:
  How does prefix caching work in Ignis?

  → model calls search_docs(query="prefix caching")
  → tool executes: search_backend.search("prefix caching")
  → returns top-3 matching doc sections
  → model synthesizes an answer from the results

turn-2 UserTurn:
  How do I add a new tool?

  → model calls search_docs(query="add tool policy")
  → tool executes, returns doc sections on ToolCodec and policy gates
  → model synthesizes an answer

Compact:
  Documentation queries answered via search_docs.
```

## Key behaviors

- The model decides whether to call `search_docs` at all. A question with
  an obvious answer it already knows may be answered directly (no tool call).
  That is correct harness behavior — the model chooses tools.
- The `search_docs` tool has no policy gate: it is read-only and cannot
  affect state. No confirmation step is needed.
- In the fixture path, `search_backend.py` is NOT imported — the fixture
  returns canned results. Only the live path (`run_search_live`) imports it.

## Invariants (deterministic, `search-fixture`)

- `tool.finished name=search_docs ok=true` — at least one search executed.
- `model.cache_report` — cache metrics recorded per model request.
- No `policy.denied` events — read-only tools bypass the gate entirely.

## Python bridge note

The `execute_search_tool` function imports `search_backend` via `std.python`
on each call. For production use, hold the module reference in a struct (see
`SearchBackend` wrapper in the README) so it is loaded once at harness startup,
not per-query.
