"""Deterministic document search for the standalone RAG example.

``search()`` is the small string-in/string-out boundary used by the Mojo bridge.
``search_hits()`` exposes structured results to the model-free agent demo.  The
implementation deliberately has no third-party dependencies: it is useful as a
fixture, a CI oracle, and a clear extension seam for a semantic ranker.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import re
from typing import Final

_DOCS = [
    {
        "id": "engine-trait",
        "title": "Engine trait",
        "body": (
            "The Engine trait has one method: generate(messages_json, tools_json, "
            "max_new_tokens, allow_tools). "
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
            "On GPU with KVConnectorType.tiered, KV blocks persist across processes; "
            "Ignis claims a durable warm-start only when the restored timeline, model "
            "fingerprint, and all cacheable full prefix pages match."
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
            "Bind approval to the full action identity — the order_id for a refund; "
            "source account, destination account, currency, and canonical minor units for "
            "a transfer — not just a generic yes. "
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


MAX_QUERY_CHARS: Final = 200
MAX_TOP_K: Final = 10
_WORD = re.compile(r"[a-z0-9]+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])")
_STOP_WORDS: Final = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)


class SearchValidationError(ValueError):
    """A caller error at the ``search_docs`` tool boundary."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One immutable, serializable search result."""

    id: str
    title: str
    body: str
    score: int

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def normalize_query(query: str) -> str:
    """Validate a tool argument and return its whitespace-normalized form."""
    if not isinstance(query, str):
        raise SearchValidationError("query must be a string")
    normalized = " ".join(query.split())
    if not normalized:
        raise SearchValidationError("query must not be empty")
    if len(normalized) > MAX_QUERY_CHARS:
        raise SearchValidationError(
            f"query must be at most {MAX_QUERY_CHARS} characters"
        )
    if not _query_terms(normalized):
        raise SearchValidationError("query must contain a searchable term")
    return normalized


def _query_terms(query: str) -> tuple[str, ...]:
    # dict preserves the user's term order while removing duplicates.
    return tuple(
        dict.fromkeys(
            token for token in _tokens(query) if token not in _STOP_WORDS
        )
    )


def _tokens(text: str) -> list[str]:
    # Make identifiers such as ToolCodec and EmberJSON discoverable by natural
    # queries ("tool codec", "ember json") without fuzzy substring matching.
    return _WORD.findall(_CAMEL_BOUNDARY.sub(" ", text).lower())


def _validate_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise SearchValidationError("top_k must be an integer")
    if not 1 <= top_k <= MAX_TOP_K:
        raise SearchValidationError(f"top_k must be between 1 and {MAX_TOP_K}")


def _score(query: str, doc: dict[str, str]) -> int:
    """Small, explainable ranker: exact tokens, title weight, coverage, phrase."""
    terms = _query_terms(query)
    title_tokens = Counter(_tokens(doc["title"]))
    body_tokens = Counter(_tokens(doc["body"]))
    matched = [term for term in terms if title_tokens[term] or body_tokens[term]]
    if not matched:
        return 0

    score = sum(8 * title_tokens[term] + 2 * body_tokens[term] for term in terms)
    score += 3 * len(matched)
    # Prefer a document covering the whole query over one repeating one term.
    if len(matched) == len(terms):
        score += 6
    phrase = " ".join(terms)
    if len(terms) > 1 and phrase in " ".join(_tokens(doc["title"])):
        score += 12
    elif len(terms) > 1 and phrase in " ".join(_tokens(doc["body"])):
        score += 6
    return score


def search_hits(query: str, top_k: int = 3) -> list[SearchHit]:
    """Return results ranked deterministically by score, then corpus order."""
    normalized = normalize_query(query)
    _validate_top_k(top_k)
    scored: list[tuple[int, int, dict[str, str]]] = []
    for corpus_index, doc in enumerate(_DOCS):
        score = _score(normalized, doc)
        if score:
            scored.append((score, corpus_index, doc))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [
        SearchHit(doc["id"], doc["title"], doc["body"], score)
        for score, _, doc in scored[:top_k]
    ]


def format_hits(query: str, hits: list[SearchHit]) -> str:
    """Stable text returned to the model as the ``search_docs`` tool result."""
    normalized = normalize_query(query)
    if not hits:
        return f"No results found for: {normalized}"
    return "\n\n".join(f"[{hit.id}] {hit.title}\n{hit.body}" for hit in hits)


def search(query: str, top_k: int = 3) -> str:
    """Validated string-in/string-out API called through ``std.python``."""
    normalized = normalize_query(query)
    return format_hits(normalized, search_hits(normalized, top_k))
