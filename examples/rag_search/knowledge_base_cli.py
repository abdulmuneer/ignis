# SPDX-License-Identifier: Apache-2.0
"""Operational CLI for the durable local knowledge-base example.

Run ``python knowledge_base_cli.py --help`` for the four supported workflows:
atomic indexing, read-only search, integrity/status inspection, and a bounded
loopback HTTP sidecar.  The HTTP token is accepted only through
``IGNIS_RAG_API_TOKEN``; there is intentionally no command-line token flag.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Mapping, Sequence
import unicodedata

from knowledge_base import KnowledgeBase, KnowledgeBaseError
from knowledge_base_http import (
    DEFAULT_PENDING_REQUESTS,
    DEFAULT_SEARCH_TIMEOUT_SECONDS,
    DEFAULT_SOCKET_TIMEOUT_SECONDS,
    DEFAULT_WORKERS,
    PUBLIC_API_VERSION,
    ServerSettings,
    TOKEN_ENV,
    create_server,
    json_safe,
    normalize_search_results,
    serve_with_signals,
    token_from_environment,
    validate_query,
    validate_top_k,
)


DEFAULT_DB_NAME = ".ignis-rag/knowledge.sqlite3"


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_port(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if not 0 <= parsed <= 65_535:
        raise argparse.ArgumentTypeError("must be between 0 and 65535")
    return parsed


def _bounded_float(minimum: float, maximum: float) -> Any:
    def parse(value: str) -> float:
        try:
            parsed = float(value)
        except ValueError as error:
            raise argparse.ArgumentTypeError("must be a number") from error
        if not minimum <= parsed <= maximum:
            raise argparse.ArgumentTypeError(
                f"must be between {minimum:g} and {maximum:g}"
            )
        return parsed

    return parse


def _common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("IGNIS_RAG_ROOT", ".")),
        help="corpus root (default: IGNIS_RAG_ROOT or current directory)",
    )
    common.add_argument(
        "--db",
        type=Path,
        help=(
            "SQLite index path (default: IGNIS_RAG_DB or "
            f"ROOT/{DEFAULT_DB_NAME})"
        ),
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Index and search a durable local text knowledge base.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    common = _common_parser()

    index = subcommands.add_parser(
        "index",
        parents=[common],
        help="atomically update the index and verify its integrity",
        description=(
            "With no PATH, scan ROOT and atomically synchronize additions, changes, "
            "and deletions. With PATHs, refresh only those safe paths beneath ROOT."
        ),
    )
    index.add_argument("paths", nargs="*", type=Path, metavar="PATH")
    index.add_argument("--json", action="store_true", help="print JSON")

    search = subcommands.add_parser(
        "search",
        parents=[common],
        help="search the existing index in read-only mode",
    )
    search.add_argument("query", help="query text (quote multi-word queries)")
    search.add_argument(
        "--top-k",
        type=_positive_int,
        default=5,
        help="maximum results, between 1 and 10 (default: 5)",
    )
    search.add_argument("--json", action="store_true", help="print JSON")

    status = subcommands.add_parser(
        "status",
        parents=[common],
        help="verify integrity and inspect the existing index",
    )
    status.add_argument("--json", action="store_true", help="print JSON")

    serve = subcommands.add_parser(
        "serve",
        parents=[common],
        help="serve authenticated read-only JSON on loopback",
        description=(
            f"Serve a local sidecar. {TOKEN_ENV} must contain a 32+ character token. "
            "Non-loopback hosts are rejected."
        ),
    )
    serve.add_argument("--host", default="127.0.0.1", help="loopback host only")
    serve.add_argument(
        "--port", type=_nonnegative_port, default=8787, help="listen port (default: 8787)"
    )
    serve.add_argument(
        "--workers",
        type=_positive_int,
        default=DEFAULT_WORKERS,
        help=f"bounded core workers (default: {DEFAULT_WORKERS})",
    )
    serve.add_argument(
        "--pending-requests",
        type=_positive_int,
        default=DEFAULT_PENDING_REQUESTS,
        help=f"bounded queued operations (default: {DEFAULT_PENDING_REQUESTS})",
    )
    serve.add_argument(
        "--search-timeout",
        type=_bounded_float(0.05, 60.0),
        default=DEFAULT_SEARCH_TIMEOUT_SECONDS,
        help=f"core operation timeout in seconds (default: {DEFAULT_SEARCH_TIMEOUT_SECONDS:g})",
    )
    serve.add_argument(
        "--socket-timeout",
        type=_bounded_float(1.0, 60.0),
        default=DEFAULT_SOCKET_TIMEOUT_SECONDS,
        help=f"client socket timeout in seconds (default: {DEFAULT_SOCKET_TIMEOUT_SECONDS:g})",
    )
    serve.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="structured audit log level (default: INFO)",
    )
    return parser


def _resolve_locations(args: argparse.Namespace) -> tuple[Path, Path]:
    root = args.root.expanduser().resolve()
    configured_db = args.db
    if configured_db is None:
        environment_db = os.environ.get("IGNIS_RAG_DB")
        configured_db = Path(environment_db) if environment_db else root / DEFAULT_DB_NAME
    # Preserve the lexical final component so KnowledgeBase can lstat it and
    # reject a symlink. ``resolve()`` here would erase that safety boundary.
    db_path = configured_db.expanduser().absolute()
    return root, db_path


def _mapping(value: Any, *, label: str) -> dict[str, Any]:
    normalized = json_safe(value)
    if not isinstance(normalized, Mapping):
        raise RuntimeError(f"{label} must return an object")
    return dict(normalized)


def _print_json(value: Any, *, stream: Any = sys.stdout) -> None:
    print(
        json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True),
        file=stream,
    )


def _terminal_safe(value: Any, *, preserve_layout: bool = False) -> str:
    """Escape terminal controls in untrusted paths and document excerpts."""
    text = str(value)
    pieces: list[str] = []
    for character in text:
        if preserve_layout and character in ("\n", "\t"):
            pieces.append(character)
        elif unicodedata.category(character) in {"Cc", "Cf"}:
            codepoint = ord(character)
            pieces.append(
                f"\\u{codepoint:04x}"
                if codepoint <= 0xFFFF
                else f"\\U{codepoint:08x}"
            )
        else:
            pieces.append(character)
    return "".join(pieces)


def _human_index(report: Mapping[str, Any]) -> None:
    snapshot = report.get("snapshot_id", "-")
    print(f"Indexed snapshot {snapshot}")
    labels = (
        "scanned",
        "added",
        "updated",
        "rechunked",
        "unchanged",
        "deleted",
        "chunks",
        "skipped",
    )
    print("  " + "  ".join(f"{label}={report.get(label, 0)}" for label in labels))
    issues = report.get("issues", [])
    if issues:
        print(f"  issues={len(issues)} (use --json for structured details)")
    print("Integrity: ok")


def _human_search(response: Mapping[str, Any]) -> None:
    results = response.get("results", [])
    if not results:
        print("No results.")
        return
    for index, hit in enumerate(results, 1):
        source = hit.get("source") or hit["id"]
        start = hit.get("line_start")
        end = hit.get("line_end")
        locator = _terminal_safe(source)
        if start is not None:
            locator += f":{start}" + (f"-{end}" if end is not None and end != start else "")
        print(f"{index}. [{locator}] score={hit['score']:.6f}")
        print(_terminal_safe(hit["text"], preserve_layout=True).rstrip())
        if index != len(results):
            print()


def _human_status(status: Mapping[str, Any]) -> None:
    order = (
        "schema_version",
        "root",
        "db_path",
        "read_only",
        "snapshot_id",
        "corpus_fingerprint",
        "document_count",
        "chunk_count",
        "last_indexed_at",
    )
    for name in order:
        if name in status:
            print(f"{name}: {_terminal_safe(status[name])}")
    print("integrity: ok")


def _run_index(args: argparse.Namespace, root: Path, db_path: Path) -> int:
    paths: Sequence[Path] | None = args.paths or None
    with KnowledgeBase(root, db_path, read_only=False) as knowledge_base:
        report = _mapping(knowledge_base.index(paths), label="index()")
        knowledge_base.verify_integrity()
    if args.json:
        _print_json({"schema_version": PUBLIC_API_VERSION, "status": "ok", "integrity": "ok", "report": report})
    else:
        _human_index(report)
    return 0


def _run_search(args: argparse.Namespace, root: Path, db_path: Path) -> int:
    query = validate_query(args.query)
    top_k = validate_top_k(args.top_k)
    with KnowledgeBase(root, db_path, read_only=True) as knowledge_base:
        raw = knowledge_base.search(query, top_k=top_k)
    response = normalize_search_results(raw, query=query, top_k=top_k)
    if args.json:
        _print_json(response)
    else:
        _human_search(response)
    return 0


def _run_status(args: argparse.Namespace, root: Path, db_path: Path) -> int:
    with KnowledgeBase(root, db_path, read_only=True) as knowledge_base:
        knowledge_base.verify_integrity()
        status = _mapping(knowledge_base.status(), label="status()")
    if args.json:
        _print_json({"schema_version": PUBLIC_API_VERSION, "integrity": "ok", "status": status})
    else:
        _human_status(status)
    return 0


def _run_serve(args: argparse.Namespace, root: Path, db_path: Path) -> int:
    token = token_from_environment()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(message)s",
        stream=sys.stderr,
    )
    logger = logging.getLogger("ignis.rag.http")
    with KnowledgeBase(root, db_path, read_only=True) as knowledge_base:
        # Refuse traffic when the on-disk snapshot is not internally sound.
        knowledge_base.verify_integrity()
        settings = ServerSettings(
            host=args.host,
            port=args.port,
            token=token,
            workers=args.workers,
            pending_requests=args.pending_requests,
            search_timeout_seconds=args.search_timeout,
            socket_timeout_seconds=args.socket_timeout,
        )
        server = create_server(knowledge_base, settings, logger=logger)
        address = server.server_address
        logger.info(
            json.dumps(
                {
                    "event": "server_started",
                    "host": address[0],
                    "port": address[1],
                    "read_only": True,
                },
                separators=(",", ":"),
            )
        )
        serve_with_signals(server)
    logger.info('{"event":"server_stopped"}')
    return 0


def _error_code(error: BaseException) -> str:
    name = type(error).__name__
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root, db_path = _resolve_locations(args)
    try:
        if args.command == "index":
            return _run_index(args, root, db_path)
        if args.command == "search":
            return _run_search(args, root, db_path)
        if args.command == "status":
            return _run_status(args, root, db_path)
        if args.command == "serve":
            return _run_serve(args, root, db_path)
    except (
        KnowledgeBaseError,
        ValueError,
        RuntimeError,
        OSError,
        sqlite3.Error,
    ) as error:
        payload = {"schema_version": PUBLIC_API_VERSION, "error": {"code": _error_code(error), "message": str(error)}}
        if getattr(args, "json", False):
            _print_json(payload, stream=sys.stderr)
        else:
            print(f"error: {_terminal_safe(error)}", file=sys.stderr)
        return 2 if isinstance(error, ValueError) else 1
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
