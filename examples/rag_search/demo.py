# SPDX-License-Identifier: Apache-2.0
"""Runnable, model-free ``search_docs`` agent loop.

This is intentionally small enough to read in one sitting while preserving the
important control-plane boundaries from Ignis: validate before execution,
record retrieval evidence, and disable tools while rendering the final answer.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from search_backend import (
    SearchHit,
    SearchValidationError,
    format_hits,
    normalize_query,
    search_hits,
)

SESSION_ID = "rag-search-demo"


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    session_id: str
    kind: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DemoResult:
    status: str
    query: str
    answer: str
    tool_result: str
    events: tuple[Event, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "query": self.query,
            "answer": self.answer,
            "tool_result": self.tool_result,
            "events": [event.to_dict() for event in self.events],
        }


class GroundedAnswerer:
    """Deterministic substitute for the final model call.

    ``allow_tools`` is deliberately explicit.  A real engine would receive the
    same false capability flag while the tool schemas remain in prompt history.
    """

    def __init__(self) -> None:
        self.calls: list[bool] = []

    def generate(
        self, query: str, hits: Sequence[SearchHit], *, allow_tools: bool
    ) -> str:
        self.calls.append(allow_tools)
        if allow_tools:
            raise RuntimeError("the grounded-answer phase must be answer-only")
        if not hits:
            return f'I could not find matching Ignis documentation for "{query}".'
        label = "section" if len(hits) == 1 else "sections"
        return (
            f'Ignis documentation matched {len(hits)} {label} for "{query}":\n\n'
            + format_hits(query, list(hits))
        )


class SearchAgent:
    """One-turn read-only RAG controller with inspectable events."""

    def __init__(self, answerer: GroundedAnswerer | None = None) -> None:
        self.answerer = answerer or GroundedAnswerer()
        self.events: list[Event] = []
        self.search_calls = 0

    def _emit(self, kind: str, **details: Any) -> None:
        self.events.append(Event(len(self.events) + 1, SESSION_ID, kind, details))

    def run(self, query: str, top_k: int = 3) -> DemoResult:
        self.events.clear()
        self.search_calls = 0
        turn_id = "turn-1"
        self._emit("turn.started", turn_id=turn_id)
        self._emit("tool.proposed", name="search_docs", query=query)

        try:
            normalized = normalize_query(query)
            hits = search_hits(normalized, top_k)
        except SearchValidationError as error:
            message = f"Search rejected: {error}."
            self._emit(
                "tool.validation_failed", name="search_docs", error=str(error)
            )
            self._emit("turn.completed", turn_id=turn_id, status="rejected")
            return DemoResult("rejected", "", message, "", tuple(self.events))

        self.search_calls += 1
        self._emit(
            "rag.search",
            query=normalized,
            hit_ids=[hit.id for hit in hits],
            scores=[hit.score for hit in hits],
        )
        tool_result = format_hits(normalized, hits)
        self._emit(
            "tool.finished",
            name="search_docs",
            ok=True,
            result_count=len(hits),
        )

        # The retrieval capability is closed before answer rendering.  The
        # answerer can consume only the already-verified immutable hits.
        self._emit("answer.started", allow_tools=False, source="search_docs")
        answer = self.answerer.generate(normalized, hits, allow_tools=False)
        self._emit("answer.completed", allow_tools=False, grounded=bool(hits))
        status = "ok" if hits else "no_results"
        self._emit("turn.completed", turn_id=turn_id, status=status)
        return DemoResult(status, normalized, answer, tool_result, tuple(self.events))


def write_events(path: Path, events: Sequence[Event]) -> None:
    """Atomically replace ``path`` with this deterministic run's JSONL events."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = "".join(
        json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        for event in events
    )
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the deterministic Ignis search_docs example."
    )
    parser.add_argument(
        "query",
        nargs="+",
        help="documentation query; unquoted words are joined with spaces",
    )
    parser.add_argument("--top-k", type=int, default=3, help="results to return (1-10)")
    parser.add_argument("--events", type=Path, help="write deterministic JSONL events")
    parser.add_argument(
        "--json", action="store_true", help="print the complete result as JSON"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = SearchAgent().run(" ".join(args.query), args.top_k)
    if args.events is not None:
        write_events(args.events, result.events)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(result.answer)
    return 2 if result.status == "rejected" else 0


if __name__ == "__main__":
    sys.exit(main())
