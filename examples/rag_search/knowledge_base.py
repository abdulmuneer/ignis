# SPDX-License-Identifier: Apache-2.0
"""A persistent, local-first knowledge base with explicit safety boundaries.

The module is intentionally standard-library only.  It is suitable for a local
documentation assistant, not merely a test fixture:

* SQLite FTS5 provides durable, ranked retrieval.
* a complete filesystem snapshot is validated before one atomic transaction;
* content hashes avoid re-chunking unchanged documents and identify every hit;
* paths, symlinks, encodings, file sizes, corpus sizes, and queries are bounded;
* every chunk carries a stable ``path:start-end`` citation.

``KnowledgeBase.index()`` is the only write operation.  Search-only processes
should open the database with ``read_only=True``.  SQLite WAL permits those
readers to continue using the previous committed snapshot while an indexer is
building the next one.  A process-level lock serializes cooperating indexers.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import threading
import time
import unicodedata
from collections.abc import Iterator, Sequence
from typing import Any, Final, overload

try:  # ``fcntl`` is available on the Unix platforms supported by Ignis.
    import fcntl
except ImportError:  # pragma: no cover - a clear error is raised before writes.
    fcntl = None  # type: ignore[assignment]


SCHEMA_VERSION: Final = 1
APPLICATION_ID: Final = 0x49474E49  # "IGNI"
_EMPTY_FINGERPRINT: Final = hashlib.sha256(b"").hexdigest()
_TERM = re.compile(r"[^\W_]+(?:[_-][^\W_]+)*", re.UNICODE)
_REQUIRED_TABLES: Final = frozenset(
    {"metadata", "documents", "chunks", "chunks_fts"}
)
# BSD/macOS ``flock`` calls made by one process do not reliably contend with
# one another: a second descriptor can convert the process's existing lock.
# Serialize coordination operations that refer to the same lock inode before
# taking the OS lock.  Cross-process integrity checks still share ``LOCK_SH``;
# only the uncommon full-verification path is serialized within one process.
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[tuple[int, int], threading.Lock] = {}


def _process_lock_for(info: os.stat_result) -> threading.Lock:
    identity = (int(info.st_dev), int(info.st_ino))
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(identity)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[identity] = lock
        return lock


class KnowledgeBaseError(Exception):
    """Base class for errors callers may safely present without a traceback."""


class ConfigurationError(KnowledgeBaseError):
    """The root, database, platform, or configuration is unusable."""


class SchemaVersionError(ConfigurationError):
    """The database belongs to a different schema version."""


class IndexingError(KnowledgeBaseError):
    """A snapshot could not be built or committed; the old snapshot remains."""


class UnsafePathError(IndexingError):
    """A requested path escapes the root or changed during a safe read."""


class LimitExceededError(IndexingError):
    """A corpus-wide resource bound was exceeded."""


class QueryValidationError(KnowledgeBaseError, ValueError):
    """A query or ``top_k`` value is outside the public search contract."""


class IntegrityError(KnowledgeBaseError):
    """SQLite, relational, or FTS integrity verification failed."""


class CoordinationError(KnowledgeBaseError):
    """A bounded cross-process coordination operation could not complete."""


@dataclass(frozen=True, slots=True)
class IndexConfig:
    """Resource and parsing limits for one knowledge base."""

    extensions: tuple[str, ...] = (".md", ".rst", ".txt")
    skip_hidden: bool = True
    max_files: int = 10_000
    max_file_bytes: int = 2 * 1024 * 1024
    max_total_bytes: int = 64 * 1024 * 1024
    chunk_chars: int = 1_800
    chunk_lines: int = 40
    chunk_overlap_lines: int = 2
    max_query_chars: int = 300
    max_query_terms: int = 24
    max_top_k: int = 20
    busy_timeout_ms: int = 5_000
    writer_lock_timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        normalized = tuple(sorted({extension.lower() for extension in self.extensions}))
        if not normalized or any(
            not item.startswith(".") or "/" in item or "\\" in item
            for item in normalized
        ):
            raise ConfigurationError("extensions must be non-empty filename suffixes")
        object.__setattr__(self, "extensions", normalized)
        integer_bounds = {
            "max_files": (self.max_files, 1, 1_000_000),
            "max_file_bytes": (self.max_file_bytes, 1, 1024 * 1024 * 1024),
            "max_total_bytes": (self.max_total_bytes, 1, 16 * 1024**3),
            "chunk_chars": (self.chunk_chars, 128, 100_000),
            "chunk_lines": (self.chunk_lines, 1, 10_000),
            "max_query_chars": (self.max_query_chars, 1, 10_000),
            "max_query_terms": (self.max_query_terms, 1, 1_000),
            "max_top_k": (self.max_top_k, 1, 1_000),
            "busy_timeout_ms": (self.busy_timeout_ms, 0, 600_000),
        }
        for name, (value, minimum, maximum) in integer_bounds.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigurationError(f"{name} must be an integer")
            if not minimum <= value <= maximum:
                raise ConfigurationError(
                    f"{name} must be between {minimum} and {maximum}"
                )
        if (
            isinstance(self.chunk_overlap_lines, bool)
            or not isinstance(self.chunk_overlap_lines, int)
            or not 0 <= self.chunk_overlap_lines < self.chunk_lines
        ):
            raise ConfigurationError(
                "chunk_overlap_lines must be a non-negative integer smaller than chunk_lines"
            )
        if (
            isinstance(self.writer_lock_timeout_seconds, bool)
            or not isinstance(self.writer_lock_timeout_seconds, (int, float))
            or not 0 < self.writer_lock_timeout_seconds <= 600
        ):
            raise ConfigurationError(
                "writer_lock_timeout_seconds must be greater than zero and at most 600"
            )


@dataclass(frozen=True, slots=True)
class IndexIssue:
    """A permanently ineligible path omitted from a completed snapshot."""

    path: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class IndexReport:
    snapshot_id: str
    corpus_fingerprint: str
    index_config_fingerprint: str
    scanned: int
    added: int
    updated: int
    rechunked: int
    unchanged: int
    deleted: int
    chunks: int
    skipped: int
    issues: tuple[IndexIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SearchResult:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    text: str
    score: float
    source_version: int
    source_hash: str
    snapshot_id: str

    @property
    def source(self) -> str:
        return self.path

    @property
    def citation(self) -> str:
        if self.start_line == self.end_line:
            return f"{self.path}:{self.start_line}"
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["source"] = self.source
        value["citation"] = self.citation
        return value


@dataclass(frozen=True, slots=True, eq=False)
class SearchResponse(Sequence[SearchResult]):
    """One transactionally consistent search response, including zero hits."""

    query: str
    snapshot_id: str
    hits: tuple[SearchResult, ...]

    def __len__(self) -> int:
        return len(self.hits)

    def __iter__(self) -> Iterator[SearchResult]:
        return iter(self.hits)

    @overload
    def __getitem__(self, index: int) -> SearchResult: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[SearchResult, ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> SearchResult | tuple[SearchResult, ...]:
        return self.hits[index]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SearchResponse):
            return (
                self.query == other.query
                and self.snapshot_id == other.snapshot_id
                and self.hits == other.hits
            )
        if isinstance(other, Sequence) and not isinstance(other, (str, bytes, bytearray)):
            return self.hits == tuple(other)
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "result_count": len(self.hits),
            "results": [hit.to_dict() for hit in self.hits],
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": self.snapshot_id,
        }


@dataclass(frozen=True, slots=True)
class KnowledgeBaseStatus:
    schema_version: int
    root: str
    db_path: str
    read_only: bool
    snapshot_id: str
    corpus_fingerprint: str
    index_config_fingerprint: str
    document_count: int
    chunk_count: int
    last_indexed_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _Chunk:
    ordinal: int
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True, slots=True)
class _Document:
    path: str
    content_hash: str
    size_bytes: int
    mtime_ns: int
    chunks: tuple[_Chunk, ...]


@dataclass(frozen=True, slots=True)
class _Scope:
    path: str
    is_file: bool

    def contains(self, candidate: str) -> bool:
        if not self.path:
            return True
        if self.is_file:
            return candidate == self.path
        return candidate == self.path or candidate.startswith(self.path + "/")


class KnowledgeBase:
    """A durable FTS5 index constrained to one canonical filesystem root."""

    def __init__(
        self,
        root: str | Path,
        db_path: str | Path,
        *,
        config: IndexConfig | None = None,
        read_only: bool = False,
    ) -> None:
        self.config = config or IndexConfig()
        self._current_index_config_fingerprint = self._index_config_fingerprint(
            self.config
        )
        self.read_only = bool(read_only)
        self._mutex = threading.RLock()
        self._closed = False

        requested_root = Path(root).expanduser()
        try:
            self.root = requested_root.resolve(strict=True)
        except OSError as error:
            raise ConfigurationError(f"knowledge root is unavailable: {requested_root}") from error
        if not self.root.is_dir():
            raise ConfigurationError(f"knowledge root is not a directory: {self.root}")

        requested_db = Path(db_path).expanduser()
        if not requested_db.is_absolute():
            requested_db = Path.cwd() / requested_db
        self.db_path = requested_db.absolute()
        self._lock_path = self.db_path.with_name(self.db_path.name + ".lock")

        if self.read_only:
            try:
                self._validate_existing_database_path()
                self._connection = self._connect_read_only()
                self._configure_connection(self._connection, writer=False)
                self._validate_schema()
            except sqlite3.Error as error:
                if hasattr(self, "_connection"):
                    self._connection.close()
                raise IntegrityError(
                    "knowledge database is invalid or corrupt"
                ) from error
            except Exception:
                if hasattr(self, "_connection"):
                    self._connection.close()
                raise
        else:
            self._prepare_private_parent()
            if fcntl is None:
                raise ConfigurationError("writable indexing requires Unix file locking")
            with self._writer_lock():
                created = self._precreate_database()
                try:
                    self._connection = sqlite3.connect(
                        str(self.db_path),
                        timeout=self.config.busy_timeout_ms / 1000,
                        isolation_level=None,
                        check_same_thread=False,
                    )
                    self._connection.row_factory = sqlite3.Row
                    self._configure_connection(self._connection, writer=True)
                    self._initialize_or_validate_schema()
                except sqlite3.Error as error:
                    if hasattr(self, "_connection"):
                        self._connection.close()
                    raise IntegrityError(
                        "knowledge database is invalid or corrupt"
                    ) from error
                except Exception:
                    if hasattr(self, "_connection"):
                        self._connection.close()
                    raise
                self._harden_new_sidecars()

    def __enter__(self) -> "KnowledgeBase":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        with self._mutex:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def index(self, paths: Sequence[str | Path] | None = None) -> IndexReport:
        """Atomically synchronize all files, or the explicitly selected scopes.

        A full-root call (the default) also removes records for deleted files.
        Explicit directory scopes remove missing records below those directories;
        explicit file scopes update only that file.  Any transient scan/read error
        aborts before mutation, leaving the prior committed snapshot searchable.
        """
        self._ensure_writable()
        with self._mutex, self._writer_lock():
            stored_config_fingerprint = self._metadata("index_config_fingerprint")
            force_rechunk = (
                stored_config_fingerprint != self._current_index_config_fingerprint
            )
            if force_rechunk and paths is not None:
                raise ConfigurationError(
                    "index configuration changed; run a full-root index before partial refreshes"
                )
            existing_hashes = {
                str(row["path"]): str(row["content_hash"])
                for row in self._connection.execute(
                    "SELECT path, content_hash FROM documents"
                )
            }
            documents, issues, scopes = self._build_snapshot(
                paths,
                existing_hashes=existing_hashes,
                force_rechunk=force_rechunk,
            )
            try:
                return self._commit_snapshot(
                    documents, issues, scopes, force_rechunk=force_rechunk
                )
            except KnowledgeBaseError:
                raise
            except sqlite3.Error as error:
                raise IndexingError(f"SQLite rejected the new snapshot: {error}") from error

    def search(self, query: str, *, top_k: int = 5) -> SearchResponse:
        """Return deterministic FTS5 results from one committed snapshot."""
        return self._search_snapshot(query, top_k=top_k)

    def _search_snapshot(
        self, query: str, *, top_k: int = 5
    ) -> SearchResponse:
        """Return snapshot identity and hits from the same read transaction."""
        normalized_query = " ".join(query.split()) if isinstance(query, str) else query
        fts_query = self._validate_query(query)
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise QueryValidationError("top_k must be an integer")
        if not 1 <= top_k <= self.config.max_top_k:
            raise QueryValidationError(
                f"top_k must be between 1 and {self.config.max_top_k}"
            )

        with self._mutex:
            self._ensure_open()
            try:
                self._connection.execute("BEGIN")
                snapshot_id = self._metadata("snapshot_id")
                rows = self._connection.execute(
                    """
                    SELECT c.id AS chunk_id,
                           d.path,
                           c.ordinal,
                           c.start_line,
                           c.end_line,
                           c.text,
                           bm25(chunks_fts, 1.0) AS rank,
                           d.version AS source_version,
                           d.content_hash AS source_hash
                      FROM chunks_fts
                      JOIN chunks AS c ON c.id = chunks_fts.rowid
                      JOIN documents AS d ON d.id = c.document_id
                     WHERE chunks_fts MATCH ?
                     ORDER BY rank ASC, d.path ASC, c.ordinal ASC
                     LIMIT ?
                    """,
                    (fts_query, top_k),
                ).fetchall()
                self._connection.execute("COMMIT")
            except sqlite3.Error as error:
                self._safe_rollback()
                raise IntegrityError(f"search failed: {error}") from error

        results = tuple(
            SearchResult(
                chunk_id=self._chunk_identity(
                    path=str(row["path"]),
                    source_hash=str(row["source_hash"]),
                    ordinal=int(row["ordinal"]),
                    start_line=int(row["start_line"]),
                    end_line=int(row["end_line"]),
                    text=str(row["text"]),
                ),
                path=str(row["path"]),
                start_line=int(row["start_line"]),
                end_line=int(row["end_line"]),
                text=str(row["text"]),
                score=round(-float(row["rank"]), 8),
                source_version=int(row["source_version"]),
                source_hash=str(row["source_hash"]),
                snapshot_id=snapshot_id,
            )
            for row in rows
        )
        return SearchResponse(normalized_query, snapshot_id, results)

    def status(self) -> KnowledgeBaseStatus:
        """Return bounded operational metadata without document bodies."""
        with self._mutex:
            self._ensure_open()
            try:
                self._connection.execute("BEGIN")
                row = self._connection.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM documents) AS document_count,
                        (SELECT COUNT(*) FROM chunks) AS chunk_count
                    """
                ).fetchone()
                last_indexed = self._metadata("last_indexed_at") or None
                result = KnowledgeBaseStatus(
                    schema_version=SCHEMA_VERSION,
                    root=str(self.root),
                    db_path=str(self.db_path),
                    read_only=self.read_only,
                    snapshot_id=self._metadata("snapshot_id"),
                    corpus_fingerprint=self._metadata("corpus_fingerprint"),
                    index_config_fingerprint=self._metadata(
                        "index_config_fingerprint"
                    ),
                    document_count=int(row["document_count"]),
                    chunk_count=int(row["chunk_count"]),
                    last_indexed_at=last_indexed,
                )
                self._connection.execute("COMMIT")
                return result
            except Exception:
                self._safe_rollback()
                raise

    def verify_integrity(self) -> None:
        """Verify SQLite, foreign-key, row-count, and FTS/content consistency."""
        # SQLite's FTS5 ``quick_check`` can transiently report corrupt shadow
        # rows when it overlaps a WAL writer.  A read-only handle retained
        # across many WAL generations can also retain stale FTS5 state.  Full
        # read-only verification therefore takes the shared side of the same
        # lock that indexers hold exclusively, then uses a fresh connection for
        # exactly one read transaction.  Search and status keep using the
        # persistent connection without taking the coordination lock.
        with self._mutex, self._integrity_lock():
            self._ensure_open()
            if self.read_only:
                self._verify_fresh_read_only_connection()
                return

            started_transaction = not self._connection.in_transaction
            try:
                if started_transaction:
                    self._connection.execute("BEGIN")
                self._verify_integrity_unlocked(fts_command=True)
                if started_transaction:
                    self._connection.execute("COMMIT")
            except Exception:
                if started_transaction:
                    self._safe_rollback()
                raise

    def _verify_fresh_read_only_connection(self) -> None:
        """Verify one committed snapshot without reusing the search handle."""
        connection = self._connect_read_only()
        try:
            self._configure_connection(connection, writer=False)
            connection.execute("BEGIN")
            self._verify_connection_integrity(connection, fts_command=False)
            connection.execute("COMMIT")
        except (ConfigurationError, IntegrityError):
            self._safe_rollback_connection(connection)
            raise
        except sqlite3.Error as error:
            self._safe_rollback_connection(connection)
            raise IntegrityError(
                f"database integrity verification failed: {error}"
            ) from error
        finally:
            connection.close()

    def _prepare_private_parent(self) -> None:
        parent = self.db_path.parent
        missing: list[Path] = []
        cursor = parent
        while not cursor.exists():
            missing.append(cursor)
            if cursor.parent == cursor:
                break
            cursor = cursor.parent
        try:
            parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            for directory in missing:
                os.chmod(directory, 0o700)
        except OSError as error:
            raise ConfigurationError(f"cannot create database directory: {parent}") from error
        if not parent.is_dir():
            raise ConfigurationError(f"database parent is not a directory: {parent}")

    def _validate_existing_database_path(self) -> None:
        try:
            info = os.lstat(self.db_path)
        except OSError as error:
            raise ConfigurationError(f"knowledge database is unavailable: {self.db_path}") from error
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise ConfigurationError("knowledge database must be a regular, non-symlink file")

    def _precreate_database(self) -> bool:
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(self.db_path, flags, 0o600)
        except FileExistsError:
            self._validate_existing_database_path()
            return False
        except OSError as error:
            raise ConfigurationError(f"cannot create database: {self.db_path}") from error
        else:
            os.close(descriptor)
            os.chmod(self.db_path, 0o600)
            return True

    def _connect_read_only(self) -> sqlite3.Connection:
        uri = self.db_path.resolve(strict=True).as_uri() + "?mode=ro"
        try:
            connection = sqlite3.connect(
                uri,
                uri=True,
                timeout=self.config.busy_timeout_ms / 1000,
                isolation_level=None,
                check_same_thread=False,
            )
        except sqlite3.Error as error:
            raise ConfigurationError(f"cannot open read-only database: {error}") from error
        connection.row_factory = sqlite3.Row
        return connection

    def _configure_connection(
        self, connection: sqlite3.Connection, *, writer: bool
    ) -> None:
        try:
            connection.execute(f"PRAGMA busy_timeout={self.config.busy_timeout_ms}")
            connection.execute("PRAGMA foreign_keys=ON")
            if writer:
                mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                if str(mode).lower() != "wal":
                    raise ConfigurationError("SQLite WAL mode is required")
                connection.execute("PRAGMA synchronous=FULL")
                connection.execute("PRAGMA wal_autocheckpoint=1000")
            else:
                connection.execute("PRAGMA query_only=ON")
        except sqlite3.Error as error:
            raise ConfigurationError(f"cannot configure SQLite: {error}") from error

    def _initialize_or_validate_schema(self) -> None:
        version = int(self._connection.execute("PRAGMA user_version").fetchone()[0])
        tables = {
            str(row[0])
            for row in self._connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            )
        }
        user_tables = {name for name in tables if not name.startswith("sqlite_")}
        if version == 0 and not user_tables:
            self._initialize_schema()
            return
        if version != SCHEMA_VERSION:
            raise SchemaVersionError(
                f"database schema version {version} is unsupported; expected {SCHEMA_VERSION}"
            )
        self._validate_schema()

    def _initialize_schema(self) -> None:
        empty_snapshot = self._snapshot_identity(
            _EMPTY_FINGERPRINT, self._current_index_config_fingerprint
        )
        root_value = str(self.root)
        try:
            self._connection.executescript(
                """
                BEGIN IMMEDIATE;

                CREATE TABLE metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                ) WITHOUT ROWID;

                CREATE TABLE documents (
                    id INTEGER PRIMARY KEY,
                    path TEXT NOT NULL UNIQUE,
                    content_hash TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
                    mtime_ns INTEGER NOT NULL CHECK(mtime_ns >= 0),
                    version INTEGER NOT NULL CHECK(version >= 1)
                );

                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL CHECK(ordinal >= 0),
                    start_line INTEGER NOT NULL CHECK(start_line >= 1),
                    end_line INTEGER NOT NULL CHECK(end_line >= start_line),
                    text TEXT NOT NULL,
                    UNIQUE(document_id, ordinal)
                );

                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    text,
                    content='chunks',
                    content_rowid='id',
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TRIGGER chunks_after_insert AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
                END;
                CREATE TRIGGER chunks_after_delete AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, text)
                    VALUES ('delete', old.id, old.text);
                END;
                CREATE TRIGGER chunks_after_update AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, text)
                    VALUES ('delete', old.id, old.text);
                    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
                END;
                """
            )
            self._connection.executemany(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                (
                    ("schema_version", str(SCHEMA_VERSION)),
                    ("root", root_value),
                    ("snapshot_id", empty_snapshot),
                    ("corpus_fingerprint", _EMPTY_FINGERPRINT),
                    (
                        "index_config_fingerprint",
                        self._current_index_config_fingerprint,
                    ),
                    ("last_indexed_at", ""),
                ),
            )
            self._connection.execute(f"PRAGMA application_id={APPLICATION_ID}")
            self._connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self._connection.execute("COMMIT")
        except sqlite3.Error as error:
            self._safe_rollback()
            raise ConfigurationError(
                "cannot initialize schema; this Python build may lack SQLite FTS5"
            ) from error

    def _validate_schema(self) -> None:
        version = int(self._connection.execute("PRAGMA user_version").fetchone()[0])
        if version != SCHEMA_VERSION:
            raise SchemaVersionError(
                f"database schema version {version} is unsupported; expected {SCHEMA_VERSION}"
            )
        tables = {
            str(row[0])
            for row in self._connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            )
        }
        missing = sorted(_REQUIRED_TABLES - tables)
        if missing:
            raise SchemaVersionError("database schema is incomplete: " + ", ".join(missing))
        try:
            metadata_version = self._metadata("schema_version")
            stored_root = self._metadata("root")
        except IntegrityError as error:
            raise SchemaVersionError(str(error)) from error
        if metadata_version != str(SCHEMA_VERSION):
            raise SchemaVersionError("metadata schema version does not match SQLite user_version")
        if stored_root != str(self.root):
            raise ConfigurationError(
                f"database is bound to knowledge root {stored_root!r}, not {str(self.root)!r}"
            )
        application_id = int(
            self._connection.execute("PRAGMA application_id").fetchone()[0]
        )
        if application_id != APPLICATION_ID:
            raise SchemaVersionError(
                f"database application_id {application_id} is not an Ignis knowledge base"
            )
        config_fingerprint = self._metadata("index_config_fingerprint")
        if not re.fullmatch(r"[0-9a-f]{64}", config_fingerprint):
            raise SchemaVersionError("index configuration fingerprint is malformed")

    def _harden_new_sidecars(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(self.db_path) + suffix)
            try:
                info = os.lstat(candidate)
                if stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid():
                    os.chmod(candidate, 0o600)
            except FileNotFoundError:
                pass

    @contextmanager
    def _writer_lock(self) -> Iterator[None]:
        with self._coordination_lock(exclusive=True, create=True):
            yield

    @contextmanager
    def _integrity_lock(self) -> Iterator[None]:
        # Read-only callers must never create, chmod, or otherwise repair this
        # file.  Its absence or unsafe identity means there is no trustworthy
        # object on which readers and writers can coordinate, so verification
        # fails closed while ordinary read-only search remains available.
        with self._coordination_lock(exclusive=False, create=False):
            yield

    @contextmanager
    def _coordination_lock(
        self, *, exclusive: bool, create: bool
    ) -> Iterator[None]:
        if fcntl is None:
            operation = "writable indexing" if exclusive else "integrity verification"
            raise ConfigurationError(f"{operation} requires Unix file locking")

        flags = os.O_RDWR | os.O_CREAT if create else os.O_RDONLY
        flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(self._lock_path, flags, 0o600)
        except FileNotFoundError as error:
            if not create:
                raise ConfigurationError(
                    "knowledge-base coordination lock is missing; "
                    "open the database once with a writable KnowledgeBase"
                ) from error
            raise ConfigurationError(
                f"cannot open knowledge-base coordination lock: {self._lock_path}"
            ) from error
        except OSError as error:
            raise ConfigurationError(
                f"cannot safely open knowledge-base coordination lock: {self._lock_path}"
            ) from error

        try:
            process_lock: threading.Lock | None = None
            process_lock_acquired = False
            file_lock_acquired = False
            try:
                info = os.fstat(descriptor)
                if not stat.S_ISREG(info.st_mode):
                    raise ConfigurationError(
                        "knowledge-base coordination lock must be a regular file"
                    )
                if info.st_uid != os.geteuid():
                    raise ConfigurationError(
                        "knowledge-base coordination lock must be owned by the current user"
                    )
                if create:
                    os.fchmod(descriptor, 0o600)
                elif stat.S_IMODE(info.st_mode) & 0o077:
                    raise ConfigurationError(
                        "knowledge-base coordination lock has unsafe permissions"
                    )
                process_lock = _process_lock_for(info)
            except OSError as error:
                raise ConfigurationError(
                    f"cannot validate knowledge-base coordination lock: {self._lock_path}"
                ) from error

            deadline = time.monotonic() + float(
                self.config.writer_lock_timeout_seconds
            )
            timeout_error: KnowledgeBaseError
            if exclusive:
                timeout_error = IndexingError(
                    "timed out waiting for the knowledge-base writer lock"
                )
            else:
                timeout_error = CoordinationError(
                    "timed out waiting for an active indexer before "
                    "integrity verification"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not process_lock.acquire(timeout=remaining):
                raise timeout_error
            process_lock_acquired = True

            lock_mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            try:
                while True:
                    try:
                        fcntl.flock(descriptor, lock_mode | fcntl.LOCK_NB)
                        file_lock_acquired = True
                        break
                    except BlockingIOError as error:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise timeout_error from error
                        time.sleep(min(0.05, remaining))
                    except OSError as error:
                        operation = "writer" if exclusive else "integrity"
                        raise CoordinationError(
                            f"cannot acquire the knowledge-base {operation} lock"
                        ) from error
                yield
            finally:
                try:
                    if file_lock_acquired:
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
                finally:
                    # Never strand the in-process mutex if an unexpected OS
                    # unlock error occurs during cleanup.
                    if process_lock_acquired:
                        process_lock.release()
        finally:
            os.close(descriptor)

    def _build_snapshot(
        self,
        paths: Sequence[str | Path] | None,
        *,
        existing_hashes: dict[str, str],
        force_rechunk: bool,
    ) -> tuple[list[_Document], tuple[IndexIssue, ...], tuple[_Scope, ...]]:
        scopes = self._resolve_scopes(paths)
        candidates: dict[str, Path] = {}
        issues: list[IndexIssue] = []
        for scope in scopes:
            absolute = self.root / PurePosixPath(scope.path) if scope.path else self.root
            if scope.is_file:
                self._consider_file(absolute, candidates, issues)
            else:
                self._walk_directory(absolute, candidates, issues)

        ordered = sorted(candidates.items())
        if len(ordered) > self.config.max_files:
            raise LimitExceededError(
                f"corpus contains more than {self.config.max_files} eligible files"
            )

        documents: list[_Document] = []
        total_bytes = 0
        for relative_text, relative in ordered:
            try:
                raw, mtime_ns = self._secure_read(relative)
            except (UnsafePathError, LimitExceededError):
                raise
            except OSError as error:
                raise IndexingError(f"transient read failure for {relative_text}: {error}") from error
            total_bytes += len(raw)
            if total_bytes > self.config.max_total_bytes:
                raise LimitExceededError(
                    f"corpus exceeds {self.config.max_total_bytes} bytes"
                )
            content_hash = hashlib.sha256(raw).hexdigest()
            if not force_rechunk and existing_hashes.get(relative_text) == content_hash:
                documents.append(
                    _Document(
                        path=relative_text,
                        content_hash=content_hash,
                        size_bytes=len(raw),
                        mtime_ns=mtime_ns,
                        chunks=(),
                    )
                )
                continue
            try:
                text = raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                issues.append(IndexIssue(relative_text, "not strict UTF-8"))
                continue
            if "\x00" in text:
                issues.append(IndexIssue(relative_text, "contains a NUL byte"))
                continue
            chunks = self._chunk(text)
            documents.append(
                _Document(
                    path=relative_text,
                    content_hash=content_hash,
                    size_bytes=len(raw),
                    mtime_ns=mtime_ns,
                    chunks=chunks,
                )
            )
        issues.sort(key=lambda issue: (issue.path, issue.reason))
        return documents, tuple(issues), scopes

    def _resolve_scopes(self, paths: Sequence[str | Path] | None) -> tuple[_Scope, ...]:
        if paths is None:
            return (_Scope("", False),)
        if isinstance(paths, (str, bytes, Path)):
            raise UnsafePathError("paths must be a sequence, not one path-like value")
        if not paths:
            raise UnsafePathError("paths must not be empty")
        scopes: dict[tuple[str, bool], _Scope] = {}
        for requested in paths:
            path = Path(requested)
            if path.is_absolute():
                try:
                    # Resolve once to prove the target stays beneath the root,
                    # but retain the lexical spelling for the component-wise
                    # no-symlink check below.  Replacing ``path`` with its
                    # resolved target here would silently accept an absolute
                    # spelling such as ``root/link/subdir`` when ``link``
                    # points to another directory inside the root.
                    resolved = path.resolve(strict=True)
                    resolved.relative_to(self.root)
                    relative = path.relative_to(self.root)
                except (OSError, ValueError) as error:
                    raise UnsafePathError(f"path escapes knowledge root: {path}") from error
            else:
                relative = path
            if any(part in ("", ".", "..") for part in relative.parts):
                raise UnsafePathError(f"path is not canonical beneath knowledge root: {path}")
            if self.config.skip_hidden and any(part.startswith(".") for part in relative.parts):
                raise UnsafePathError(f"hidden scope is disabled: {path}")
            # ``lstat`` only on the final spelling follows symlinks in earlier
            # components (for example ``root/link/subdir``).  Inspect the
            # lexical path one component at a time so a relative scope cannot
            # use an intermediate link to escape the canonical root.
            absolute = self.root
            components = relative.parts
            try:
                info = os.lstat(absolute)
                for index, part in enumerate(components):
                    absolute /= part
                    info = os.lstat(absolute)
                    if stat.S_ISLNK(info.st_mode):
                        raise UnsafePathError(
                            f"index scope contains a symlink component: {path}"
                        )
                    if index < len(components) - 1 and not stat.S_ISDIR(info.st_mode):
                        raise UnsafePathError(
                            f"index scope has a non-directory component: {path}"
                        )
            except UnsafePathError:
                raise
            except OSError as error:
                raise UnsafePathError(f"index scope is unavailable: {path}") from error
            if stat.S_ISREG(info.st_mode):
                is_file = True
            elif stat.S_ISDIR(info.st_mode):
                is_file = False
            else:
                raise UnsafePathError(f"index scope must be a regular file or directory: {path}")
            # ``Path('.')`` and an absolute path equal to ``root`` both denote
            # the full corpus. Store that scope as the canonical empty prefix;
            # the literal "." prefix would fail to match every document during
            # deletion reconciliation and leave stale search hits behind.
            relative_text = "" if relative == Path(".") else relative.as_posix()
            scopes[(relative_text, is_file)] = _Scope(relative_text, is_file)
        return tuple(sorted(scopes.values(), key=lambda scope: (scope.path, scope.is_file)))

    def _walk_directory(
        self,
        directory: Path,
        candidates: dict[str, Path],
        issues: list[IndexIssue],
    ) -> None:
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError as error:
            relative = self._relative_display(directory)
            raise IndexingError(f"cannot scan directory {relative}: {error}") from error
        for entry in entries:
            relative = Path(entry.path).relative_to(self.root)
            relative_text = relative.as_posix()
            if self._is_database_artifact(Path(entry.path)):
                continue
            if self.config.skip_hidden and entry.name.startswith("."):
                continue
            try:
                if entry.is_symlink():
                    issues.append(IndexIssue(relative_text, "symlink skipped"))
                    continue
                if entry.is_dir(follow_symlinks=False):
                    self._walk_directory(Path(entry.path), candidates, issues)
                elif entry.is_file(follow_symlinks=False):
                    self._consider_file(Path(entry.path), candidates, issues)
            except OSError as error:
                raise IndexingError(f"cannot inspect {relative_text}: {error}") from error

    def _consider_file(
        self,
        absolute: Path,
        candidates: dict[str, Path],
        issues: list[IndexIssue],
    ) -> None:
        relative = absolute.relative_to(self.root)
        relative_text = relative.as_posix()
        if any(
            unicodedata.category(character) in {"Cc", "Cf"}
            for character in relative_text
        ):
            issues.append(
                IndexIssue("<unsafe-name>", "path contains control characters")
            )
            return
        if self._is_database_artifact(absolute):
            return
        if absolute.suffix.lower() not in self.config.extensions:
            return
        if self.config.skip_hidden and any(part.startswith(".") for part in relative.parts):
            return
        try:
            info = os.lstat(absolute)
        except OSError as error:
            raise IndexingError(f"cannot inspect {relative_text}: {error}") from error
        if stat.S_ISLNK(info.st_mode):
            issues.append(IndexIssue(relative_text, "symlink skipped"))
            return
        if not stat.S_ISREG(info.st_mode):
            issues.append(IndexIssue(relative_text, "not a regular file"))
            return
        if info.st_size > self.config.max_file_bytes:
            issues.append(
                IndexIssue(
                    relative_text,
                    f"exceeds {self.config.max_file_bytes}-byte file limit",
                )
            )
            return
        candidates[relative_text] = relative

    def _secure_read(self, relative: Path) -> tuple[bytes, int]:
        """Open every path component with ``O_NOFOLLOW`` and enforce a read bound."""
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | nofollow
        directory_flags |= getattr(os, "O_CLOEXEC", 0)
        file_flags = os.O_RDONLY | nofollow | getattr(os, "O_CLOEXEC", 0)
        try:
            current = os.open(self.root, directory_flags)
            try:
                for component in relative.parts[:-1]:
                    next_descriptor = os.open(component, directory_flags, dir_fd=current)
                    os.close(current)
                    current = next_descriptor
                descriptor = os.open(relative.name, file_flags, dir_fd=current)
            finally:
                os.close(current)
        except OSError as error:
            if error.errno in (errno.ELOOP, errno.ENOTDIR):
                raise UnsafePathError(f"path became unsafe during read: {relative.as_posix()}") from error
            raise

        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise UnsafePathError(f"path is not a regular file: {relative.as_posix()}")
            if before.st_size > self.config.max_file_bytes:
                raise LimitExceededError(
                    f"{relative.as_posix()} exceeds {self.config.max_file_bytes}-byte file limit"
                )
            remaining = self.config.max_file_bytes + 1
            pieces: list[bytes] = []
            while remaining:
                piece = os.read(descriptor, min(64 * 1024, remaining))
                if not piece:
                    break
                pieces.append(piece)
                remaining -= len(piece)
            raw = b"".join(pieces)
            if len(raw) > self.config.max_file_bytes:
                raise LimitExceededError(
                    f"{relative.as_posix()} exceeds {self.config.max_file_bytes}-byte file limit"
                )
            after = os.fstat(descriptor)
            identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            if identity_before != identity_after or len(raw) != after.st_size:
                raise IndexingError(
                    f"file changed while indexing: {relative.as_posix()}"
                )
            return raw, int(after.st_mtime_ns)
        finally:
            os.close(descriptor)

    def _chunk(self, text: str) -> tuple[_Chunk, ...]:
        lines = text.splitlines()
        if not lines:
            return ()
        units: list[tuple[int, str]] = []
        for line_number, line in enumerate(lines, start=1):
            if not line:
                units.append((line_number, ""))
                continue
            for offset in range(0, len(line), self.config.chunk_chars):
                units.append((line_number, line[offset : offset + self.config.chunk_chars]))

        chunks: list[_Chunk] = []
        start = 0
        while start < len(units):
            end = start
            character_count = 0
            first_line = units[start][0]
            last_line = first_line
            while end < len(units):
                line_number, fragment = units[end]
                distinct_lines = line_number - first_line + 1
                separator = 1 if end > start else 0
                if end > start and (
                    character_count + separator + len(fragment) > self.config.chunk_chars
                    or distinct_lines > self.config.chunk_lines
                ):
                    break
                character_count += separator + len(fragment)
                last_line = line_number
                end += 1
                if character_count >= self.config.chunk_chars:
                    break
            body = "\n".join(fragment for _, fragment in units[start:end])
            # Whitespace is source data for Python, YAML, Markdown, and many
            # runbooks. Use stripping only for the emptiness decision; storing
            # the stripped form would make a cited excerpt differ from its
            # actual source lines.
            if body.strip():
                chunks.append(
                    _Chunk(len(chunks), first_line, last_line, body)
                )
            if end >= len(units):
                break
            next_start = end
            if self.config.chunk_overlap_lines:
                overlap_line = max(first_line + 1, last_line - self.config.chunk_overlap_lines + 1)
                for candidate in range(start + 1, end):
                    if units[candidate][0] >= overlap_line:
                        next_start = candidate
                        break
            start = max(start + 1, next_start)
        return tuple(chunks)

    def _commit_snapshot(
        self,
        documents: list[_Document],
        issues: tuple[IndexIssue, ...],
        scopes: tuple[_Scope, ...],
        *,
        force_rechunk: bool,
    ) -> IndexReport:
        existing_rows = self._connection.execute(
            "SELECT id, path, content_hash, version FROM documents"
        ).fetchall()
        existing = {str(row["path"]): row for row in existing_rows}
        desired = dict(existing)
        for path in list(desired):
            if any(scope.contains(path) for scope in scopes):
                del desired[path]
        incoming = {document.path: document for document in documents}
        desired.update({path: document for path, document in incoming.items()})

        fingerprint = self._fingerprint(
            (path, str(item["content_hash"]) if isinstance(item, sqlite3.Row) else item.content_hash)
            for path, item in desired.items()
        )
        snapshot_id = self._snapshot_identity(
            fingerprint, self._current_index_config_fingerprint
        )
        added = updated = rechunked = unchanged = deleted = 0
        deleted_paths = sorted(
            path
            for path in existing
            if any(scope.contains(path) for scope in scopes) and path not in incoming
        )

        try:
            self._connection.execute("BEGIN IMMEDIATE")
            for path in deleted_paths:
                row = existing[path]
                self._connection.execute(
                    "DELETE FROM chunks WHERE document_id = ?", (int(row["id"]),)
                )
                self._connection.execute("DELETE FROM documents WHERE id = ?", (int(row["id"]),))
                deleted += 1

            for document in documents:
                old = existing.get(document.path)
                same_content = (
                    old is not None
                    and str(old["content_hash"]) == document.content_hash
                )
                if same_content and not force_rechunk:
                    self._connection.execute(
                        "UPDATE documents SET size_bytes = ?, mtime_ns = ? WHERE id = ?",
                        (document.size_bytes, document.mtime_ns, int(old["id"])),
                    )
                    unchanged += 1
                    continue
                if old is None:
                    cursor = self._connection.execute(
                        """
                        INSERT INTO documents(path, content_hash, size_bytes, mtime_ns, version)
                        VALUES (?, ?, ?, ?, 1)
                        """,
                        (
                            document.path,
                            document.content_hash,
                            document.size_bytes,
                            document.mtime_ns,
                        ),
                    )
                    document_id = int(cursor.lastrowid)
                    added += 1
                else:
                    document_id = int(old["id"])
                    self._connection.execute(
                        "DELETE FROM chunks WHERE document_id = ?", (document_id,)
                    )
                    if same_content:
                        self._connection.execute(
                            """
                            UPDATE documents
                               SET size_bytes = ?, mtime_ns = ?
                             WHERE id = ?
                            """,
                            (document.size_bytes, document.mtime_ns, document_id),
                        )
                        rechunked += 1
                    else:
                        self._connection.execute(
                            """
                            UPDATE documents
                               SET content_hash = ?, size_bytes = ?, mtime_ns = ?, version = version + 1
                             WHERE id = ?
                            """,
                            (
                                document.content_hash,
                                document.size_bytes,
                                document.mtime_ns,
                                document_id,
                            ),
                        )
                        updated += 1
                self._connection.executemany(
                    """
                    INSERT INTO chunks(document_id, ordinal, start_line, end_line, text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        (
                            document_id,
                            chunk.ordinal,
                            chunk.start_line,
                            chunk.end_line,
                            chunk.text,
                        )
                        for chunk in document.chunks
                    ),
                )

            indexed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._set_metadata("snapshot_id", snapshot_id)
            self._set_metadata("corpus_fingerprint", fingerprint)
            self._set_metadata(
                "index_config_fingerprint", self._current_index_config_fingerprint
            )
            self._set_metadata("last_indexed_at", indexed_at)
            self._verify_integrity_unlocked(fts_command=True)
            total_chunks = int(
                self._connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            )
            self._connection.execute("COMMIT")
        except Exception:
            self._safe_rollback()
            raise

        self._harden_new_sidecars()
        return IndexReport(
            snapshot_id=snapshot_id,
            corpus_fingerprint=fingerprint,
            index_config_fingerprint=self._current_index_config_fingerprint,
            scanned=len(documents),
            added=added,
            updated=updated,
            rechunked=rechunked,
            unchanged=unchanged,
            deleted=deleted,
            chunks=total_chunks,
            skipped=len(issues),
            issues=issues,
        )

    def _verify_integrity_unlocked(self, *, fts_command: bool) -> None:
        self._verify_connection_integrity(
            self._connection, fts_command=fts_command
        )

    def _verify_connection_integrity(
        self, connection: sqlite3.Connection, *, fts_command: bool
    ) -> None:
        try:
            application_id = int(
                connection.execute("PRAGMA application_id").fetchone()[0]
            )
            if application_id != APPLICATION_ID:
                raise IntegrityError(
                    f"unexpected SQLite application_id: {application_id}"
                )
            quick = [str(row[0]) for row in connection.execute("PRAGMA quick_check")]
            if quick != ["ok"]:
                raise IntegrityError("SQLite quick_check failed: " + "; ".join(quick))
            foreign = connection.execute("PRAGMA foreign_key_check").fetchone()
            if foreign is not None:
                raise IntegrityError("foreign-key integrity check failed")
            chunk_count = int(
                connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            )
            fts_count = int(
                connection.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            )
            if chunk_count != fts_count:
                raise IntegrityError(
                    f"FTS/content count mismatch: {fts_count} != {chunk_count}"
                )
            orphan = connection.execute(
                """
                SELECT 1
                  FROM chunks_fts AS f
                  LEFT JOIN chunks AS c ON c.id = f.rowid
                 WHERE c.id IS NULL
                 LIMIT 1
                """
            ).fetchone()
            if orphan is not None:
                raise IntegrityError("FTS index contains an orphaned row")
            if fts_command:
                connection.execute(
                    "INSERT INTO chunks_fts(chunks_fts, rank) VALUES ('integrity-check', 1)"
                )
            actual_fingerprint = self._fingerprint(
                (str(row["path"]), str(row["content_hash"]))
                for row in connection.execute(
                    "SELECT path, content_hash FROM documents"
                )
            )
            stored_fingerprint = self._metadata_from_connection(
                connection, "corpus_fingerprint"
            )
            if actual_fingerprint != stored_fingerprint:
                raise IntegrityError("stored corpus fingerprint does not match documents")
            config_fingerprint = self._metadata_from_connection(
                connection, "index_config_fingerprint"
            )
            if not re.fullmatch(r"[0-9a-f]{64}", config_fingerprint):
                raise IntegrityError("stored index configuration fingerprint is malformed")
            expected_snapshot = self._snapshot_identity(
                actual_fingerprint, config_fingerprint
            )
            if (
                self._metadata_from_connection(connection, "snapshot_id")
                != expected_snapshot
            ):
                raise IntegrityError("snapshot identity does not match corpus and configuration")
        except IntegrityError:
            raise
        except sqlite3.Error as error:
            raise IntegrityError(f"database integrity verification failed: {error}") from error

    def _validate_query(self, query: str) -> str:
        if not isinstance(query, str):
            raise QueryValidationError("query must be a string")
        normalized = " ".join(query.split())
        if not normalized:
            raise QueryValidationError("query must not be empty")
        if len(normalized) > self.config.max_query_chars:
            raise QueryValidationError(
                f"query must be at most {self.config.max_query_chars} characters"
            )
        terms = tuple(dict.fromkeys(match.group(0).casefold() for match in _TERM.finditer(normalized)))
        if not terms:
            raise QueryValidationError("query must contain a searchable term")
        if len(terms) > self.config.max_query_terms:
            raise QueryValidationError(
                f"query must contain at most {self.config.max_query_terms} searchable terms"
            )
        # Terms come from a conservative word matcher; quoting still ensures FTS
        # operators in user input are always data, never query syntax.
        return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)

    @staticmethod
    def _fingerprint(entries: Iterator[tuple[str, str]]) -> str:
        digest = hashlib.sha256()
        for path, content_hash in sorted(entries):
            digest.update(path.encode("utf-8"))
            digest.update(b"\x00")
            digest.update(content_hash.encode("ascii"))
            digest.update(b"\n")
        return digest.hexdigest()

    @staticmethod
    def _index_config_fingerprint(config: IndexConfig) -> str:
        digest = hashlib.sha256()
        values = (
            "ignis-index-config-v1",
            ",".join(config.extensions),
            "hidden=skip" if config.skip_hidden else "hidden=include",
            f"max_file_bytes={config.max_file_bytes}",
            f"chunk_chars={config.chunk_chars}",
            f"chunk_lines={config.chunk_lines}",
            f"chunk_overlap_lines={config.chunk_overlap_lines}",
            "encoding=utf-8-strict",
            "nul=reject",
        )
        for value in values:
            digest.update(value.encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    @staticmethod
    def _snapshot_identity(corpus_fingerprint: str, config_fingerprint: str) -> str:
        digest = hashlib.sha256()
        digest.update(b"ignis-kb-snapshot-v1\x00")
        digest.update(corpus_fingerprint.encode("ascii"))
        digest.update(b"\x00")
        digest.update(config_fingerprint.encode("ascii"))
        return "sha256:" + digest.hexdigest()

    @staticmethod
    def _chunk_identity(
        *,
        path: str,
        source_hash: str,
        ordinal: int,
        start_line: int,
        end_line: int,
        text: str,
    ) -> str:
        """Return an index-independent identity suitable for logs and APIs."""
        digest = hashlib.sha256()
        for value in (path, source_hash, str(ordinal), str(start_line), str(end_line)):
            digest.update(value.encode("utf-8"))
            digest.update(b"\x00")
        digest.update(hashlib.sha256(text.encode("utf-8")).digest())
        return "chunk-sha256:" + digest.hexdigest()

    def _metadata(self, key: str) -> str:
        return self._metadata_from_connection(self._connection, key)

    @staticmethod
    def _metadata_from_connection(connection: sqlite3.Connection, key: str) -> str:
        row = connection.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            raise IntegrityError(f"required metadata is missing: {key}")
        return str(row[0])

    def _set_metadata(self, key: str, value: str) -> None:
        cursor = self._connection.execute(
            "UPDATE metadata SET value = ? WHERE key = ?", (value, key)
        )
        if cursor.rowcount != 1:
            raise IntegrityError(f"required metadata is missing: {key}")

    def _is_database_artifact(self, path: Path) -> bool:
        absolute = path.absolute()
        return absolute in {
            self.db_path,
            self._lock_path,
            Path(str(self.db_path) + "-wal"),
            Path(str(self.db_path) + "-shm"),
        }

    def _relative_display(self, path: Path) -> str:
        try:
            value = path.relative_to(self.root).as_posix()
            return value or "."
        except ValueError:
            return "<outside-root>"

    def _ensure_writable(self) -> None:
        self._ensure_open()
        if self.read_only:
            raise ConfigurationError("knowledge base was opened read-only")

    def _ensure_open(self) -> None:
        if self._closed:
            raise ConfigurationError("knowledge base is closed")

    def _safe_rollback(self) -> None:
        self._safe_rollback_connection(self._connection)

    @staticmethod
    def _safe_rollback_connection(connection: sqlite3.Connection) -> None:
        try:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
        except sqlite3.Error:
            pass


def compact_search_json(
    root: str | Path,
    db_path: str | Path,
    query: str,
    top_k: int | str = 5,
) -> str:
    """Return one read-only search as stable, compact, schema-versioned JSON.

    A decimal string is accepted for ``top_k`` solely for the Mojo command-line
    bridge. All normal query and result bounds remain enforced by
    :class:`KnowledgeBase`.
    """
    if isinstance(top_k, bool):
        raise QueryValidationError("top_k must be an integer")
    if isinstance(top_k, str):
        if re.fullmatch(r"[1-9][0-9]*", top_k) is None:
            raise QueryValidationError("top_k must be a positive decimal integer")
        parsed_top_k = int(top_k)
    elif isinstance(top_k, int):
        parsed_top_k = top_k
    else:
        raise QueryValidationError("top_k must be an integer")

    with KnowledgeBase(root, db_path, read_only=True) as knowledge_base:
        response = knowledge_base.search(query, top_k=parsed_top_k)
    hits = response.hits
    payload = {
        "query": response.query,
        "result_count": len(hits),
        "results": [
            {
                "citation": hit.citation,
                "id": hit.chunk_id,
                "line_end": hit.end_line,
                "line_start": hit.start_line,
                "score": hit.score,
                "snapshot_id": hit.snapshot_id,
                "source": hit.source,
                "source_hash": hit.source_hash,
                "source_version": hit.source_version,
                "text": hit.text,
            }
            for hit in hits
        ],
        "schema_version": SCHEMA_VERSION,
        "snapshot_id": response.snapshot_id,
    }
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


__all__ = [
    "APPLICATION_ID",
    "SCHEMA_VERSION",
    "ConfigurationError",
    "CoordinationError",
    "compact_search_json",
    "IndexConfig",
    "IndexIssue",
    "IndexReport",
    "IndexingError",
    "IntegrityError",
    "KnowledgeBase",
    "KnowledgeBaseError",
    "KnowledgeBaseStatus",
    "LimitExceededError",
    "QueryValidationError",
    "SchemaVersionError",
    "SearchResponse",
    "SearchResult",
    "UnsafePathError",
]
