# SPDX-License-Identifier: Apache-2.0
"""Deterministic contract checks for the runnable RAG/search example."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from demo import GroundedAnswerer, SearchAgent
from search_backend import SearchValidationError, search, search_hits

HERE = Path(__file__).resolve().parent

KV_RESULT = (
    "[kv-cache] KV-cache and prefix reuse\n"
    "Ignis reads num_cached_tokens from MAX per turn. Prefix caching is on by "
    "default; multi-turn prefills are reused page-granularly (128-token pages "
    "observed on Qwen3-8B). On GPU with KVConnectorType.tiered, KV blocks "
    "persist across processes; Ignis claims a durable warm-start only when the "
    "restored timeline, model fingerprint, and all cacheable full prefix pages "
    "match."
)
KV_ANSWER = (
    'Ignis documentation matched 1 section for "prefix caching":\n\n' + KV_RESULT
)


def expected_success_events() -> list[dict[str, object]]:
    return [
        {
            "seq": 1,
            "session_id": "rag-search-demo",
            "kind": "turn.started",
            "details": {"turn_id": "turn-1"},
        },
        {
            "seq": 2,
            "session_id": "rag-search-demo",
            "kind": "tool.proposed",
            "details": {"name": "search_docs", "query": "prefix caching"},
        },
        {
            "seq": 3,
            "session_id": "rag-search-demo",
            "kind": "rag.search",
            "details": {
                "query": "prefix caching",
                "hit_ids": ["kv-cache"],
                "scores": [32],
            },
        },
        {
            "seq": 4,
            "session_id": "rag-search-demo",
            "kind": "tool.finished",
            "details": {"name": "search_docs", "ok": True, "result_count": 1},
        },
        {
            "seq": 5,
            "session_id": "rag-search-demo",
            "kind": "answer.started",
            "details": {"allow_tools": False, "source": "search_docs"},
        },
        {
            "seq": 6,
            "session_id": "rag-search-demo",
            "kind": "answer.completed",
            "details": {"allow_tools": False, "grounded": True},
        },
        {
            "seq": 7,
            "session_id": "rag-search-demo",
            "kind": "turn.completed",
            "details": {"turn_id": "turn-1", "status": "ok"},
        },
    ]


def check_ranking_and_format() -> None:
    assert [(hit.id, hit.score) for hit in search_hits("prefix caching")] == [
        ("kv-cache", 32)
    ]
    assert [(hit.id, hit.score) for hit in search_hits("add tool policy")] == [
        ("policy-gate", 20),
        ("tool-codec", 19),
        ("session-timeline", 5),
    ]
    # CamelCase identifiers remain discoverable without unsafe substring hits.
    assert search_hits("ember json", 1)[0].id == "tool-codec"
    assert search_hits("cachet") == []
    assert search("prefix caching", 1) == KV_RESULT
    assert search("quantum bananas") == "No results found for: quantum bananas"


def check_validation() -> None:
    invalid = ("", "   ", "the and how", "x" * 201)
    for query in invalid:
        try:
            search_hits(query)
        except SearchValidationError:
            pass
        else:
            raise AssertionError(f"invalid query executed: {query!r}")
    for top_k in (0, 11, True, 1.5):
        try:
            search_hits("cache", top_k)  # type: ignore[arg-type]
        except SearchValidationError:
            pass
        else:
            raise AssertionError(f"invalid top_k executed: {top_k!r}")


def check_agent_contract() -> None:
    answerer = GroundedAnswerer()
    agent = SearchAgent(answerer)
    result = agent.run("prefix caching", 2)
    assert result.status == "ok"
    assert result.query == "prefix caching"
    assert result.tool_result == KV_RESULT
    assert result.answer == KV_ANSWER
    assert agent.search_calls == 1
    assert answerer.calls == [False]
    assert [event.to_dict() for event in result.events] == expected_success_events()

    no_results = agent.run("quantum bananas")
    assert no_results.status == "no_results"
    assert no_results.tool_result == "No results found for: quantum bananas"
    assert (
        no_results.answer
        == 'I could not find matching Ignis documentation for "quantum bananas".'
    )
    assert no_results.events[-1].details["status"] == "no_results"
    assert no_results.events[-2].details == {
        "allow_tools": False,
        "grounded": False,
    }

    rejected = agent.run("   ")
    assert rejected.status == "rejected"
    assert rejected.answer == "Search rejected: query must not be empty."
    assert agent.search_calls == 0
    assert [event.kind for event in rejected.events] == [
        "turn.started",
        "tool.proposed",
        "tool.validation_failed",
        "turn.completed",
    ]

    try:
        answerer.generate("cache", [], allow_tools=True)
    except RuntimeError as error:
        assert str(error) == "the grounded-answer phase must be answer-only"
    else:
        raise AssertionError("answer phase accepted tool authority")


def check_cli_and_jsonl() -> None:
    with TemporaryDirectory() as directory:
        events_path = Path(directory) / "events.jsonl"
        completed = subprocess.run(
            [
                sys.executable,
                str(HERE / "demo.py"),
                "prefix",
                "caching",
                "--top-k",
                "1",
                "--events",
                str(events_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stderr == ""
        assert completed.stdout == KV_ANSWER + "\n"
        persisted = [
            json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()
        ]
        assert persisted == expected_success_events()

        rejected = subprocess.run(
            [sys.executable, str(HERE / "demo.py"), "   "],
            check=False,
            capture_output=True,
            text=True,
        )
        assert rejected.returncode == 2
        assert rejected.stdout == "Search rejected: query must not be empty.\n"
        assert rejected.stderr == ""


def main() -> None:
    check_ranking_and_format()
    check_validation()
    check_agent_contract()
    check_cli_and_jsonl()
    print("RAG_SEARCH_EXAMPLE_OK")


if __name__ == "__main__":
    main()
