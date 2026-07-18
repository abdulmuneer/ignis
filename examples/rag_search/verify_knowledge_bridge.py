# SPDX-License-Identifier: Apache-2.0
"""Black-box verification for the durable Mojo -> Python search bridge."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from knowledge_base import KnowledgeBase, SCHEMA_VERSION


HERE = Path(__file__).resolve().parent


def run_bridge(
    bridge: Path,
    *,
    root: Path,
    database: Path,
    query: str,
    top_k: int,
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["IGNIS_RAG_PYTHONPATH"] = str(HERE)
    return subprocess.run(
        [str(bridge), str(root), str(database), query, str(top_k)],
        cwd=cwd,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


def parse_compact_json(completed: subprocess.CompletedProcess[str]) -> dict[str, object]:
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert completed.stdout.endswith("\n")
    encoded = completed.stdout[:-1]
    assert "\n" not in encoded, "bridge response must be one compact JSON line"
    payload = json.loads(encoded)
    assert isinstance(payload, dict)
    assert encoded == json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return payload


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_knowledge_bridge.py COMPILED_BRIDGE")
    bridge = Path(sys.argv[1]).expanduser().resolve(strict=True)
    assert bridge.is_file()
    assert os.access(bridge, os.X_OK)

    with TemporaryDirectory() as directory:
        base = Path(directory)
        root = base / "team-handbook"
        root.mkdir()
        guide_text = (
            "# Credential incident runbook\n"
            "\n"
            "During an incident, rotate the compromised credential before restoring traffic.\n"
            "Record the owner, ticket, UTC time, and verification evidence.\n"
        )
        guide = root / "guide.md"
        guide.write_text(guide_text, encoding="utf-8", newline="\n")
        operations = root / "operations"
        operations.mkdir()
        (operations / "cache.rst").write_text(
            "Prefix cache operations\n"
            "=======================\n"
            "Warm the prefix cache and watch eviction latency before a rollout.\n",
            encoding="utf-8",
            newline="\n",
        )

        database = base / "state" / "knowledge.sqlite3"
        with KnowledgeBase(root, database) as knowledge_base:
            report = knowledge_base.index()
            status = knowledge_base.status()
        assert report.added == 2
        assert status.document_count == 2
        assert status.snapshot_id == report.snapshot_id

        unrelated_cwd = base / "unrelated-working-directory"
        unrelated_cwd.mkdir()
        assert unrelated_cwd.resolve() != HERE

        success = parse_compact_json(
            run_bridge(
                bridge,
                root=root,
                database=database,
                query="  compromised   credential  ",
                top_k=1,
                cwd=unrelated_cwd,
            )
        )
        assert success["schema_version"] == SCHEMA_VERSION
        assert success["snapshot_id"] == report.snapshot_id
        assert success["query"] == "compromised credential"
        assert success["result_count"] == 1
        results = success["results"]
        assert isinstance(results, list) and len(results) == 1
        hit = results[0]
        assert isinstance(hit, dict)
        assert hit["source"] == "guide.md"
        assert hit["source_hash"] == hashlib.sha256(
            guide_text.encode("utf-8")
        ).hexdigest()
        assert hit["source_version"] == 1
        assert hit["snapshot_id"] == report.snapshot_id
        assert isinstance(hit["id"], str) and hit["id"].startswith("chunk-sha256:")
        assert isinstance(hit["line_start"], int) and hit["line_start"] <= 3
        assert isinstance(hit["line_end"], int) and hit["line_end"] >= 3
        expected_citation = (
            f"guide.md:{hit['line_start']}"
            if hit["line_start"] == hit["line_end"]
            else f"guide.md:{hit['line_start']}-{hit['line_end']}"
        )
        assert hit["citation"] == expected_citation
        assert "compromised credential" in hit["text"]
        assert isinstance(hit["score"], (int, float)) and hit["score"] > 0

        no_results = parse_compact_json(
            run_bridge(
                bridge,
                root=root,
                database=database,
                query="absentnevertoken",
                top_k=2,
                cwd=unrelated_cwd,
            )
        )
        assert no_results == {
            "query": "absentnevertoken",
            "result_count": 0,
            "results": [],
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": report.snapshot_id,
        }

        missing_environment = os.environ.copy()
        missing_environment.pop("IGNIS_RAG_PYTHONPATH", None)
        missing_environment.pop("PYTHONPATH", None)
        rejected = subprocess.run(
            [str(bridge), str(root), str(database), "credential", "1"],
            cwd=unrelated_cwd,
            env=missing_environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert rejected.returncode != 0
        assert not rejected.stdout.lstrip().startswith("{")
        assert "IGNIS_RAG_PYTHONPATH" in rejected.stdout + rejected.stderr

    print("KNOWLEDGE_BRIDGE_OK")


if __name__ == "__main__":
    main()
