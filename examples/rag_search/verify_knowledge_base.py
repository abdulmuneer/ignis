# SPDX-License-Identifier: Apache-2.0
"""Focused integration checks for the durable local knowledge base."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
from tempfile import TemporaryDirectory
import threading
import time

from knowledge_base import (
    ConfigurationError,
    CoordinationError,
    compact_search_json,
    IndexConfig,
    KnowledgeBase,
    LimitExceededError,
    QueryValidationError,
    SchemaVersionError,
    UnsafePathError,
)


def assert_raises(error_type: type[BaseException], operation: object) -> BaseException:
    try:
        operation()  # type: ignore[operator]
    except error_type as error:
        return error
    raise AssertionError(f"expected {error_type.__name__}")


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def config(**overrides: object) -> IndexConfig:
    values: dict[str, object] = {
        "max_files": 20,
        "max_file_bytes": 512,
        "max_total_bytes": 700,
        "chunk_chars": 128,
        "chunk_lines": 3,
        "chunk_overlap_lines": 1,
        "writer_lock_timeout_seconds": 0.2,
    }
    values.update(overrides)
    return IndexConfig(**values)  # type: ignore[arg-type]


def check_lifecycle_and_safety(base: Path) -> None:
    root = base / "docs"
    root.mkdir()
    write(
        root / "guide.md",
        "# Cache operations\n"
        "Warm the service before traffic.\n"
        "The amber canary phrase proves grounded retrieval.\n"
        "Watch eviction and latency metrics.\n"
        "    indentedneedle = True\n"
        "    second_line = indentedneedle\n",
    )
    write(
        root / "nested" / "policy.rst",
        "Transfer policy\n===============\nApprovals bind the complete action identity.\n",
    )
    write(root / ".hidden.md", "hidden-only password material\n")
    write(root / "unsafe\nname.md", "forged-terminal-path material\n")
    (root / "invalid.txt").write_bytes(b"not utf8: \xff\n")
    (root / "nul.txt").write_bytes(b"not\x00searchable\n")
    (root / "ignored.bin").write_bytes(b"amber canary")

    outside = base / "outside.txt"
    write(outside, "outside-only forbidden disclosure\n")
    os.symlink(outside, root / "linked.txt")
    outside_tree = base / "outside-tree"
    write(
        outside_tree / "nested" / "secret.md",
        "intermediate-link-only forbidden disclosure\n",
    )
    os.symlink(outside_tree, root / "linked-directory")
    (root / "inside-target" / "subdir").mkdir(parents=True)
    os.symlink(root / "inside-target", root / "inside-link")

    db_path = base / "private-state" / "knowledge.sqlite3"
    with KnowledgeBase(root, db_path, config=config()) as knowledge_base:
        first = knowledge_base.index()
        assert first.added == 2
        assert first.updated == 0
        assert first.rechunked == 0
        assert first.deleted == 0
        assert first.scanned == 2
        assert first.skipped >= 4
        reasons = {(issue.path, issue.reason) for issue in first.issues}
        assert ("linked.txt", "symlink skipped") in reasons
        assert ("invalid.txt", "not strict UTF-8") in reasons
        assert ("nul.txt", "contains a NUL byte") in reasons
        assert ("<unsafe-name>", "path contains control characters") in reasons
        assert all("forbidden disclosure" not in issue.reason for issue in first.issues)

        hit = knowledge_base.search("amber canary", top_k=1)[0]
        assert hit.path == "guide.md"
        assert hit.chunk_id.startswith("chunk-sha256:")
        assert hit.source == "guide.md"
        assert hit.start_line <= 3 <= hit.end_line
        assert hit.citation == f"guide.md:{hit.start_line}-{hit.end_line}"
        assert hit.source_version == 1
        assert len(hit.source_hash) == 64
        assert hit.snapshot_id == first.snapshot_id
        assert "amber canary" in hit.text
        code_hit = knowledge_base.search("indentedneedle", top_k=1)[0]
        assert "    indentedneedle = True" in code_hit.text
        cited_lines = (root / code_hit.path).read_text(encoding="utf-8").splitlines()
        cited_text = "\n".join(
            cited_lines[code_hit.start_line - 1 : code_hit.end_line]
        )
        assert code_hit.text in cited_text
        assert knowledge_base.search("outside-only") == []
        assert knowledge_base.search("intermediate-link-only") == []
        assert knowledge_base.search("hidden-only") == []
        assert knowledge_base.search("forged-terminal-path") == []

        relative_link_error = assert_raises(
            UnsafePathError,
            lambda: knowledge_base.index([Path("linked-directory/nested")]),
        )
        assert "symlink component" in str(relative_link_error)
        absolute_link_error = assert_raises(
            UnsafePathError,
            lambda: knowledge_base.index(
                [knowledge_base.root / "inside-link" / "subdir"]
            ),
        )
        assert "symlink component" in str(absolute_link_error)
        assert knowledge_base.search("intermediate-link-only") == []

        bridge_payload = json.loads(
            compact_search_json(root, db_path, "  amber   canary  ", "1")
        )
        assert bridge_payload["schema_version"] == 1
        assert bridge_payload["snapshot_id"] == first.snapshot_id
        assert bridge_payload["query"] == "amber canary"
        assert bridge_payload["result_count"] == 1
        assert bridge_payload["results"][0]["citation"] == hit.citation
        assert bridge_payload["results"][0]["snapshot_id"] == first.snapshot_id
        zero_hit_payload = json.loads(
            compact_search_json(root, db_path, "absent-never-indexed", 1)
        )
        assert zero_hit_payload["result_count"] == 0
        assert zero_hit_payload["results"] == []
        assert zero_hit_payload["snapshot_id"] == first.snapshot_id
        assert_raises(
            QueryValidationError,
            lambda: compact_search_json(root, db_path, "amber", "1 OR 2"),
        )

        status = knowledge_base.status()
        assert status.document_count == 2
        assert status.chunk_count == first.chunks
        assert status.snapshot_id == first.snapshot_id
        assert status.corpus_fingerprint == first.corpus_fingerprint
        assert status.index_config_fingerprint == first.index_config_fingerprint
        assert status.last_indexed_at is not None
        status_payload = str(status.to_dict())
        assert "amber canary" not in status_payload
        knowledge_base.verify_integrity()
        status_trace: list[str] = []
        knowledge_base._connection.set_trace_callback(status_trace.append)
        _ = knowledge_base.status()
        knowledge_base._connection.set_trace_callback(None)
        assert "BEGIN" in status_trace and "COMMIT" in status_trace

        # A no-op sync keeps both the snapshot identity and unchanged chunk IDs.
        original_chunker = knowledge_base._chunk
        knowledge_base._chunk = lambda _text: (_ for _ in ()).throw(  # type: ignore[method-assign]
            AssertionError("unchanged content was re-chunked")
        )
        unchanged = knowledge_base.index()
        knowledge_base._chunk = original_chunker  # type: ignore[method-assign]
        unchanged_hit = knowledge_base.search("amber canary", top_k=1)[0]
        assert unchanged.unchanged == 2
        assert unchanged.added == unchanged.updated == unchanged.deleted == 0
        assert unchanged.rechunked == 0
        assert unchanged.snapshot_id == first.snapshot_id
        assert unchanged_hit.chunk_id == hit.chunk_id
        assert unchanged_hit.source_version == 1

        # The total-size failure happens before mutation.  The complete previous
        # snapshot remains searchable and its identity does not change.
        write(root / "large-a.txt", "bulk-alpha " * 40)
        write(root / "large-b.txt", "bulk-beta " * 40)
        before_failure = knowledge_base.status()
        assert_raises(LimitExceededError, knowledge_base.index)
        after_failure = knowledge_base.status()
        assert after_failure.snapshot_id == before_failure.snapshot_id
        assert after_failure.document_count == before_failure.document_count
        assert knowledge_base.search("amber canary", top_k=1)[0].chunk_id == hit.chunk_id
        assert knowledge_base.search("bulk-alpha") == []
        (root / "large-a.txt").unlink()
        (root / "large-b.txt").unlink()

        # Hash-based incremental replacement changes only one source and bumps
        # its monotonic source version.
        write(
            root / "guide.md",
            "# Cache operations\n"
            "Warm the service before traffic.\n"
            "The cobalt rollout phrase is the new grounded fact.\n"
            "Watch eviction and latency metrics.\n",
        )
        changed = knowledge_base.index([Path("guide.md")])
        assert changed.updated == 1
        assert changed.unchanged == 0
        assert changed.snapshot_id != first.snapshot_id
        assert knowledge_base.search("amber canary") == []
        changed_hit = knowledge_base.search("cobalt rollout", top_k=1)[0]
        assert changed_hit.source_version == 2
        assert changed_hit.source_hash != hit.source_hash
        assert changed_hit.snapshot_id == changed.snapshot_id

        # FTS punctuation/operators are always escaped into literal terms.
        assert knowledge_base.search('cobalt" OR outside*', top_k=5)
        assert_raises(QueryValidationError, lambda: knowledge_base.search("***"))
        assert_raises(QueryValidationError, lambda: knowledge_base.search("x" * 301))
        assert_raises(QueryValidationError, lambda: knowledge_base.search("cache", top_k=0))
        assert_raises(QueryValidationError, lambda: knowledge_base.search("cache", top_k=True))
        assert_raises(UnsafePathError, lambda: knowledge_base.index([outside]))

        # Full synchronization removes deleted sources and their FTS rows.
        (root / "nested" / "policy.rst").unlink()
        deleted = knowledge_base.index()
        assert deleted.deleted == 1
        assert knowledge_base.search("complete action identity") == []
        assert knowledge_base.status().document_count == 1
        knowledge_base.verify_integrity()

        # Explicit spellings of the corpus root must reconcile deletions just
        # like the default full sync; a literal "." scope must not preserve
        # stale rows.
        write(root / "temporary.md", "ephemeral zephyr evidence\n")
        assert knowledge_base.index([Path(".")]).added == 1
        (root / "temporary.md").unlink()
        explicit_root = knowledge_base.index([knowledge_base.root])
        assert explicit_root.deleted == 1
        assert knowledge_base.search("ephemeral zephyr") == []

        # A read-only connection is safe alongside the WAL writer and observes
        # the next complete commit on its next read transaction.
        with KnowledgeBase(root, db_path, config=config(), read_only=True) as reader:
            assert reader.search("cobalt rollout")
            write(
                root / "guide.md",
                "# Cache operations\nA violet deployment phrase replaced cobalt.\n",
            )
            final_report = knowledge_base.index()
            assert final_report.updated == 1
            assert reader.search("rollout") == []
            reader_hit = reader.search("violet deployment", top_k=1)[0]
            assert reader_hit.snapshot_id == final_report.snapshot_id
            assert reader.status().snapshot_id == final_report.snapshot_id
            persistent_trace: list[str] = []
            fresh_connections: list[sqlite3.Connection] = []
            original_verify = reader._verify_connection_integrity

            def observe_fresh_connection(
                connection: sqlite3.Connection, *, fts_command: bool
            ) -> None:
                assert connection is not reader._connection
                assert connection.in_transaction
                assert not fts_command
                fresh_connections.append(connection)
                original_verify(connection, fts_command=fts_command)

            reader._verify_connection_integrity = (  # type: ignore[method-assign]
                observe_fresh_connection
            )
            reader._connection.set_trace_callback(persistent_trace.append)
            reader.verify_integrity()
            reader._connection.set_trace_callback(None)
            reader._verify_connection_integrity = original_verify  # type: ignore[method-assign]
            assert persistent_trace == []
            assert len(fresh_connections) == 1
            assert_raises(
                sqlite3.ProgrammingError,
                lambda: fresh_connections[0].execute("SELECT 1"),
            )
            assert reader.search("violet deployment")
            assert_raises(ConfigurationError, reader.index)

    # Chunking is part of snapshot identity.  Reopening with a changed chunker
    # forces one full re-chunk, but does not pretend the source content changed.
    changed_config = config(chunk_lines=2, chunk_overlap_lines=1)
    with KnowledgeBase(root, db_path, config=changed_config) as knowledge_base:
        before = knowledge_base.search("violet deployment", top_k=1)[0]
        reconfigured = knowledge_base.index()
        after = knowledge_base.search("violet deployment", top_k=1)[0]
        assert reconfigured.rechunked == 1
        assert reconfigured.added == reconfigured.updated == reconfigured.deleted == 0
        assert reconfigured.corpus_fingerprint == final_report.corpus_fingerprint
        assert reconfigured.index_config_fingerprint != final_report.index_config_fingerprint
        assert reconfigured.snapshot_id != final_report.snapshot_id
        assert after.source_version == before.source_version
        knowledge_base.verify_integrity()

    assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(Path(str(db_path) + ".lock")).st_mode) == 0o600


def check_document_count_limit(base: Path) -> None:
    root = base / "count-root"
    root.mkdir()
    write(root / "one.md", "one searchable document\n")
    write(root / "two.md", "two searchable document\n")
    db_path = base / "count.sqlite3"
    with KnowledgeBase(root, db_path, config=config(max_files=1)) as knowledge_base:
        initial = knowledge_base.status()
        assert_raises(LimitExceededError, knowledge_base.index)
        assert knowledge_base.status().snapshot_id == initial.snapshot_id
        assert knowledge_base.status().document_count == 0


def check_schema_version_failure(base: Path) -> None:
    root = base / "version-root"
    root.mkdir()
    db_path = base / "version.sqlite3"
    with KnowledgeBase(root, db_path, config=config()):
        pass
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA user_version=999")
    connection.close()
    assert_raises(
        SchemaVersionError,
        lambda: KnowledgeBase(root, db_path, config=config(), read_only=True),
    )


def check_chunk_identity_reconfiguration(base: Path) -> None:
    root = base / "chunk-identity-root"
    root.mkdir()
    write(root / "long.txt", "collisiontoken " + "x" * 430 + "\n")
    db_path = base / "chunk-identity.sqlite3"
    first_config = config(chunk_chars=128, chunk_lines=2)
    with KnowledgeBase(root, db_path, config=first_config) as knowledge_base:
        knowledge_base.index()
        first = knowledge_base.search("collisiontoken", top_k=1)[0]
        assert len(first.text) == 128
    second_config = config(chunk_chars=300, chunk_lines=2)
    with KnowledgeBase(root, db_path, config=second_config) as knowledge_base:
        report = knowledge_base.index()
        second = knowledge_base.search("collisiontoken", top_k=1)[0]
        assert report.rechunked == 1
        assert len(second.text) == 300
        assert second.source_hash == first.source_hash
        assert second.start_line == first.start_line == 1
        assert second.end_line == first.end_line == 1
        assert second.chunk_id != first.chunk_id


def check_integrity_coordination(base: Path) -> None:
    root = base / "coordination-root"
    root.mkdir()
    write(root / "stable.md", "stable searchable anchor\n")
    db_path = base / "coordination.sqlite3"
    shared_config = config(writer_lock_timeout_seconds=1.0)

    with KnowledgeBase(root, db_path, config=shared_config) as writer:
        writer.index()
        with KnowledgeBase(
            root, db_path, config=shared_config, read_only=True
        ) as reader:
            # Prove the ordering directly: while an indexer's exclusive lock is
            # held, a read-only verifier must not enter SQLite quick_check.  The
            # old implementation entered immediately and could observe FTS5
            # shadow tables across different WAL commits.
            attempted = threading.Event()
            entered_sqlite_verification = threading.Event()
            reader_failures: list[BaseException] = []
            original_verify = reader._verify_connection_integrity

            def observed_verify(
                connection: sqlite3.Connection, *, fts_command: bool
            ) -> None:
                entered_sqlite_verification.set()
                original_verify(connection, fts_command=fts_command)

            reader._verify_connection_integrity = observed_verify  # type: ignore[method-assign]

            def verify_in_thread() -> None:
                attempted.set()
                try:
                    reader.verify_integrity()
                except BaseException as error:  # surfaced on the main thread below
                    reader_failures.append(error)

            verification_thread = threading.Thread(
                target=verify_in_thread,
                name="read-only-integrity-check",
            )
            with writer._writer_lock():
                verification_thread.start()
                assert attempted.wait(1.0)
                assert not entered_sqlite_verification.wait(0.1)
            verification_thread.join(2.0)
            assert not verification_thread.is_alive()
            assert entered_sqlite_verification.is_set()
            assert reader_failures == []
            reader._verify_connection_integrity = original_verify  # type: ignore[method-assign]

            # Exercise the original failure mode under sustained add/delete
            # churn.  Before shared/exclusive coordination this loop reliably
            # produced a false ``fts5: corruption found reading blob`` result
            # from the read-only PRAGMA quick_check; every verification now
            # runs wholly between writer critical sections.
            transient = root / "transient.md"
            writer_started = threading.Event()
            writer_finished = threading.Event()
            stop_writer = threading.Event()
            writer_failures: list[BaseException] = []

            def churn_index() -> None:
                try:
                    writer_started.set()
                    for revision in range(200):
                        if stop_writer.is_set():
                            break
                        if revision % 2 == 0:
                            write(
                                transient,
                                (
                                    "transient fts mutation alpha beta gamma "
                                    f"revision-{revision}\n"
                                )
                                * 7,
                            )
                        else:
                            transient.unlink(missing_ok=True)
                        writer.index()
                        time.sleep(0.001)
                except BaseException as error:  # surfaced on the main thread below
                    writer_failures.append(error)
                finally:
                    writer_finished.set()

            index_thread = threading.Thread(
                target=churn_index,
                name="knowledge-base-indexer",
            )
            index_thread.start()
            assert writer_started.wait(1.0)
            integrity_failures: list[BaseException] = []
            integrity_checks = 0
            while not writer_finished.is_set():
                try:
                    reader.verify_integrity()
                    integrity_checks += 1
                except BaseException as error:
                    integrity_failures.append(error)
                    stop_writer.set()
                    break
                time.sleep(0.001)
            index_thread.join(10.0)
            assert not index_thread.is_alive()
            assert writer_failures == [], repr(writer_failures)
            assert integrity_failures == [], repr(integrity_failures)
            assert integrity_checks > 0
            reader.verify_integrity()

        # Contention is bounded and has a distinct operational error rather
        # than being mislabeled as database corruption.
        timeout_config = config(writer_lock_timeout_seconds=0.05)
        with KnowledgeBase(
            root, db_path, config=timeout_config, read_only=True
        ) as timeout_reader:
            with writer._writer_lock():
                started_at = time.monotonic()
                timeout_error = assert_raises(
                    CoordinationError, timeout_reader.verify_integrity
                )
                elapsed = time.monotonic() - started_at
            assert "active indexer" in str(timeout_error)
            assert 0.04 <= elapsed < 0.5

    lock_path = Path(str(db_path) + ".lock")
    lock_path.unlink()
    with KnowledgeBase(root, db_path, config=shared_config, read_only=True) as reader:
        # Search remains genuinely read-only and useful without coordination;
        # only full integrity verification fails closed.  It must not recreate
        # or repair the missing lock as a side effect.
        assert reader.search("stable anchor")
        missing_error = assert_raises(ConfigurationError, reader.verify_integrity)
        assert "coordination lock is missing" in str(missing_error)
        assert not lock_path.exists()

    write(lock_path, "")
    os.chmod(lock_path, 0o644)
    with KnowledgeBase(root, db_path, config=shared_config, read_only=True) as reader:
        assert reader.search("stable anchor")
        unsafe_error = assert_raises(ConfigurationError, reader.verify_integrity)
        assert "unsafe permissions" in str(unsafe_error)
        assert stat.S_IMODE(os.stat(lock_path).st_mode) == 0o644


def main() -> None:
    with TemporaryDirectory() as directory:
        base = Path(directory)
        check_lifecycle_and_safety(base)
        check_document_count_limit(base)
        check_schema_version_failure(base)
        check_chunk_identity_reconfiguration(base)
        check_integrity_coordination(base)
    print("KNOWLEDGE_BASE_OK")


if __name__ == "__main__":
    sys.exit(main())
