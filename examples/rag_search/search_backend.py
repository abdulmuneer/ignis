"""
search_backend.py — in-process document search for the rag_search extension.

The search() function is the boundary Mojo calls through std.python.
Currently uses keyword matching; replace the body with a real embedding model
(e.g. max.nn, sentence-transformers, or any Python embedding library) for
semantic search. The Mojo side doesn't change — only this file does.
"""

_DOCS = [
    {
        "id": "engine-trait",
        "title": "Engine trait",
        "body": (
            "The Engine trait has one method: generate(messages_json, tools_json, max_new_tokens). "
            "MaxBackend wraps the in-process MAX pipeline via PIPELINE_REGISTRY. "
            "FixtureBackend is a deterministic test double with no model. "
            "process_turn[E: Engine] specializes at compile time — no dynamic dispatch."
        ),
    },
    {
        "id": "kv-cache",
        "title": "KV-cache and prefix reuse",
        "body": (
            "Ignis reads num_cached_tokens from MAX per turn. "
            "Prefix caching is on by default; multi-turn prefills are reused page-granularly "
            "(128-token pages observed on Qwen3-8B). "
            "On GPU with KVConnectorType.tiered, KV blocks persist to disk across processes "
            "so a second cold run warm-starts from the prior session's KV."
        ),
    },
    {
        "id": "tool-codec",
        "title": "ToolCodec and EmberJSON",
        "body": (
            "HermesToolCodec parses Qwen3-style <tool_call>...</tool_call> output. "
            "EmberJSON handles all JSON parsing — never hand-roll a parser. "
            "ToolCall.arg(key) extracts arguments with full JSON semantics. "
            "Unterminated or unparseable calls surface as errors, never silently execute."
        ),
    },
    {
        "id": "policy-gate",
        "title": "Policy gates",
        "body": (
            "Sensitive tools run after parsing and before execution inside process_turn. "
            "Bind approval to the exact critical argument — the order_id, or from_account:amount — "
            "not just a generic yes. "
            "Both denial and approval paths must emit auditable events: "
            "tool.approval_requested, policy.denied, policy.approved."
        ),
    },
    {
        "id": "session-timeline",
        "title": "SessionEntry timeline",
        "body": (
            "The timeline is a List[SessionEntry] — real structs, not parallel String columns. "
            "prompt_visible controls which entries are rendered into the model context. "
            "replay_bytes keeps the model's exact tool-call output for audit and replay. "
            "compact() adds a summary entry non-destructively; it does not delete prior entries."
        ),
    },
    {
        "id": "build-gotcha",
        "title": "Build and run gotcha",
        "body": (
            "Always use mojo build then run the binary — never mojo run. "
            "Under JIT, two conflicting M::Context requesters cause an LLVM error at model init. "
            "The Makefile always builds first. "
            "The LLM high-level API (max.entrypoints.llm.LLM) spawns a subprocess and cannot "
            "bootstrap from an embedded interpreter; use PIPELINE_REGISTRY.retrieve() instead."
        ),
    },
]


def search(query: str, top_k: int = 3) -> str:
    """Keyword search over the Ignis doc corpus.

    Scores each doc by how many query words appear in its title+body.
    Returns formatted results or a no-results message.

    To upgrade to semantic search: replace this function body with an
    embedding model call (e.g. sentence-transformers encode + cosine sim).
    The Mojo tool and fixture don't change.
    """
    terms = set(query.lower().split())
    scored = []
    for doc in _DOCS:
        text = (doc["title"] + " " + doc["body"]).lower()
        score = sum(1 for t in terms if t in text)
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    hits = scored[:top_k]
    if not hits:
        return f"No results found for: {query}"
    return "\n\n".join(f"[{d['title']}]\n{d['body']}" for _, d in hits)
