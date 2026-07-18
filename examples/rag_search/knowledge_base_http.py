# SPDX-License-Identifier: Apache-2.0
"""Bounded, authenticated HTTP interface for the local knowledge base.

This module is deliberately a *local sidecar*, not a public web framework.  It
refuses non-loopback binds, exposes only read operations, and has no CORS
support.  Put a purpose-built, TLS-terminating service in front of the core if
you need a network API.

The core object is intentionally tiny and duck-typed.  It must provide::

    search(query: str, top_k: int) -> Sequence[hit] | {"results": Sequence[hit]}
    status() -> Mapping[str, JSONValue]

Each hit may be a mapping, a dataclass, or an object with ``to_dict()``.  The
normalizer below is the only place that needs changing if the core result names
change.
"""

from __future__ import annotations

from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass, is_dataclass
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import logging
import math
import os
from queue import Empty, Full, Queue
import re
import signal
import socket
import threading
import time
from types import FrameType
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit
import uuid


PUBLIC_API_VERSION = 1
MAX_REQUEST_BODY_BYTES = 32 * 1024
MAX_QUERY_CHARS = 200
MAX_TOP_K = 10
MAX_RESULT_TEXT_CHARS = 16_000
MAX_RESPONSE_BODY_BYTES = 256 * 1024
DEFAULT_SEARCH_TIMEOUT_SECONDS = 5.0
DEFAULT_SOCKET_TIMEOUT_SECONDS = 10.0
DEFAULT_WORKERS = 4
DEFAULT_PENDING_REQUESTS = 4
TOKEN_ENV = "IGNIS_RAG_API_TOKEN"

_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}\Z")
_INTEGER = re.compile(r"0|[1-9][0-9]*\Z")
_HIT_ID_FIELDS = ("id", "chunk_id", "document_id")
_HIT_SOURCE_FIELDS = ("source", "path", "uri")
_HIT_TEXT_FIELDS = ("text", "snippet", "content", "body")


class InterfaceConfigurationError(ValueError):
    """Unsafe or incomplete sidecar configuration."""


class CoreContractError(RuntimeError):
    """The knowledge-base core returned an unsupported result."""


class _DuplicateKeyError(ValueError):
    pass


class _BusyError(RuntimeError):
    pass


class _RequestBodyError(ValueError):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass(frozen=True, slots=True)
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 8787
    token: str = ""
    workers: int = DEFAULT_WORKERS
    pending_requests: int = DEFAULT_PENDING_REQUESTS
    search_timeout_seconds: float = DEFAULT_SEARCH_TIMEOUT_SECONDS
    socket_timeout_seconds: float = DEFAULT_SOCKET_TIMEOUT_SECONDS
    max_request_body_bytes: int = MAX_REQUEST_BODY_BYTES
    max_response_body_bytes: int = MAX_RESPONSE_BODY_BYTES

    def validate(self) -> None:
        if not is_loopback_host(self.host):
            raise InterfaceConfigurationError(
                "serve only accepts a loopback host (127.0.0.0/8, ::1, or localhost)"
            )
        if isinstance(self.port, bool) or not 0 <= self.port <= 65_535:
            raise InterfaceConfigurationError("port must be between 0 and 65535")
        validate_token(self.token)
        if not 1 <= self.workers <= 32:
            raise InterfaceConfigurationError("workers must be between 1 and 32")
        if not 1 <= self.pending_requests <= 64:
            raise InterfaceConfigurationError(
                "pending_requests must be between 1 and 64"
            )
        if not 0.05 <= self.search_timeout_seconds <= 60.0:
            raise InterfaceConfigurationError(
                "search timeout must be between 0.05 and 60 seconds"
            )
        if not 1.0 <= self.socket_timeout_seconds <= 60.0:
            raise InterfaceConfigurationError(
                "socket timeout must be between 1 and 60 seconds"
            )
        if self.socket_timeout_seconds < self.search_timeout_seconds:
            raise InterfaceConfigurationError(
                "socket timeout must be at least the core search timeout"
            )
        if not 1_024 <= self.max_request_body_bytes <= 1024 * 1024:
            raise InterfaceConfigurationError(
                "max request body must be between 1024 bytes and 1 MiB"
            )
        if not 1_024 <= self.max_response_body_bytes <= 4 * 1024 * 1024:
            raise InterfaceConfigurationError(
                "max response body must be between 1024 bytes and 4 MiB"
            )


def token_from_environment(name: str = TOKEN_ENV) -> str:
    """Load the API token without placing it in shell history or process args."""
    token = os.environ.get(name)
    if token is None:
        raise InterfaceConfigurationError(
            f"{name} is required; generate a token with secrets.token_urlsafe(32)"
        )
    validate_token(token)
    return token


def validate_token(token: str) -> None:
    if not isinstance(token, str):
        raise InterfaceConfigurationError("API token must be text")
    if not 32 <= len(token) <= 512:
        raise InterfaceConfigurationError(
            "API token must contain between 32 and 512 characters"
        )
    if not token.isascii() or any(character.isspace() for character in token):
        raise InterfaceConfigurationError(
            "API token must be printable ASCII without whitespace"
        )
    if any(ord(character) < 0x21 or ord(character) > 0x7E for character in token):
        raise InterfaceConfigurationError(
            "API token must be printable ASCII without whitespace"
        )


def is_loopback_host(host: str) -> bool:
    """Return true only when every address for ``host`` is loopback."""
    if not isinstance(host, str) or not host:
        return False
    try:
        addresses = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False
    resolved: set[str] = set()
    for family, _, _, _, sockaddr in addresses:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        resolved.add(sockaddr[0].split("%", 1)[0])
    return bool(resolved) and all(
        ipaddress.ip_address(address).is_loopback for address in resolved
    )


def validate_query(query: Any) -> str:
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query must be at most {MAX_QUERY_CHARS} characters")
    if any(ord(character) < 0x20 and not character.isspace() for character in query):
        raise ValueError("query must not contain control characters")
    normalized = " ".join(query.split())
    if not normalized:
        raise ValueError("query must not be empty")
    return normalized


def validate_top_k(top_k: Any) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be an integer")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
    return top_k


def _as_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        converted = to_dict()
        if isinstance(converted, Mapping):
            return converted
    if is_dataclass(value) and not isinstance(value, type):
        converted = asdict(value)
        if isinstance(converted, Mapping):
            return converted
    try:
        attributes = vars(value)
    except TypeError:
        attributes = None
    if isinstance(attributes, Mapping):
        return attributes
    raise CoreContractError(f"{label} must be mapping-like")


def _first(mapping: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in mapping:
            return mapping[name]
    return None


def _bounded_text(
    value: Any, *, field: str, limit: int, truncate: bool = False
) -> tuple[str, bool]:
    if value is None:
        return "", False
    if not isinstance(value, (str, os.PathLike)):
        raise CoreContractError(f"search hit {field} must be text")
    text = os.fspath(value) if isinstance(value, os.PathLike) else value
    if len(text) <= limit:
        return text, False
    if truncate:
        return text[:limit], True
    raise CoreContractError(f"search hit {field} exceeds {limit} characters")


def normalize_search_results(raw: Any, *, query: str, top_k: int) -> dict[str, Any]:
    """Convert core hits to the stable, bounded public response schema."""
    envelope_snapshot = getattr(raw, "snapshot_id", None)
    envelope_query = getattr(raw, "query", None)
    if isinstance(raw, Mapping):
        candidates = raw.get("results", raw.get("hits"))
        envelope_snapshot = raw.get("snapshot_id", envelope_snapshot)
        envelope_query = raw.get("query", envelope_query)
    elif hasattr(raw, "hits"):
        candidates = raw.hits
    else:
        candidates = raw
    if isinstance(candidates, (str, bytes, bytearray)) or not isinstance(
        candidates, Sequence
    ):
        raise CoreContractError(
            "search() must return a sequence or a mapping containing results/hits"
        )
    if len(candidates) > top_k:
        raise CoreContractError("search() returned more hits than requested")

    results: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        hit = _as_mapping(candidate, label=f"search hit {index}")
        identifier, id_truncated = _bounded_text(
            _first(hit, _HIT_ID_FIELDS), field="id", limit=256
        )
        source, source_truncated = _bounded_text(
            _first(hit, _HIT_SOURCE_FIELDS), field="source", limit=2_048
        )
        title, title_truncated = _bounded_text(
            hit.get("title"), field="title", limit=512, truncate=True
        )
        text, text_truncated = _bounded_text(
            _first(hit, _HIT_TEXT_FIELDS),
            field="text",
            limit=MAX_RESULT_TEXT_CHARS,
            truncate=True,
        )
        if not identifier:
            raise CoreContractError("search hit id is required")
        if not source:
            raise CoreContractError("search hit source is required")
        if not text:
            raise CoreContractError("search hit text is required")
        if not re.fullmatch(r"chunk-sha256:[0-9a-f]{64}", identifier):
            raise CoreContractError("search hit id is not a stable chunk identity")
        source_parts = source.split("/")
        if source.startswith("/") or "\\" in source or any(
            part in ("", ".", "..") for part in source_parts
        ):
            raise CoreContractError("search hit source is not a safe relative path")

        raw_score = hit.get("score", 0.0)
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise CoreContractError("search hit score must be numeric")
        score = float(raw_score)
        if not math.isfinite(score):
            raise CoreContractError("search hit score must be finite")

        normalized: dict[str, Any] = {
            "id": identifier,
            "source": source,
            "title": title,
            "text": text,
            "score": score,
        }
        for field, aliases in (
            ("line_start", ("line_start", "start_line")),
            ("line_end", ("line_end", "end_line")),
        ):
            value = _first(hit, aliases)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise CoreContractError(
                    f"search hit {field} must be a positive integer"
                )
            normalized[field] = value
        if normalized["line_end"] < normalized["line_start"]:
            raise CoreContractError("search hit line_end precedes line_start")
        source_version = hit.get("source_version")
        if (
            isinstance(source_version, bool)
            or not isinstance(source_version, int)
            or source_version < 1
        ):
            raise CoreContractError(
                "search hit source_version must be a positive integer"
            )
        normalized["source_version"] = source_version
        for field, limit in (
            ("citation", 2_048),
            ("source_hash", 256),
            ("snapshot_id", 256),
        ):
            value = hit.get(field)
            if value is None and field == "citation":
                value = getattr(candidate, "citation", None)
                if value is None and source:
                    start = normalized.get("line_start")
                    end = normalized.get("line_end")
                    value = source
                    if start is not None:
                        value += f":{start}"
                        if end is not None and end != start:
                            value += f"-{end}"
            bounded, _ = _bounded_text(value, field=field, limit=limit)
            if not bounded:
                raise CoreContractError(f"search hit {field} is required")
            normalized[field] = bounded
        expected_citation = source + ":" + str(normalized["line_start"])
        if normalized["line_end"] != normalized["line_start"]:
            expected_citation += "-" + str(normalized["line_end"])
        if normalized["citation"] != expected_citation:
            raise CoreContractError("search hit citation does not match its source span")
        if not re.fullmatch(r"[0-9a-f]{64}", normalized["source_hash"]):
            raise CoreContractError("search hit source_hash is malformed")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", normalized["snapshot_id"]):
            raise CoreContractError("search hit snapshot_id is malformed")
        if id_truncated or source_truncated or title_truncated or text_truncated:
            normalized["truncated"] = True
        results.append(normalized)

    if envelope_query is not None and envelope_query != query:
        raise CoreContractError("search response query does not match the request")
    if not isinstance(envelope_snapshot, str) or not re.fullmatch(
        r"sha256:[0-9a-f]{64}", envelope_snapshot
    ):
        raise CoreContractError("search response snapshot_id is missing or malformed")
    snapshot_ids = {result["snapshot_id"] for result in results}
    if snapshot_ids and snapshot_ids != {envelope_snapshot}:
        raise CoreContractError("search results mix multiple corpus snapshots")
    return {
        "schema_version": PUBLIC_API_VERSION,
        "query": query,
        "snapshot_id": envelope_snapshot,
        "result_count": len(results),
        "results": results,
    }


def json_safe(value: Any, *, depth: int = 0) -> Any:
    """Normalize status/index reports without allowing unbounded object walks."""
    if depth > 12:
        raise CoreContractError("core response is nested too deeply")
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CoreContractError("core response contains a non-finite number")
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value), depth=depth + 1)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return json_safe(to_dict(), depth=depth + 1)
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise CoreContractError("core response object keys must be strings")
            normalized[key] = json_safe(item, depth=depth + 1)
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [json_safe(item, depth=depth + 1) for item in value]
    try:
        attributes = vars(value)
    except TypeError:
        attributes = None
    if isinstance(attributes, Mapping):
        public = {
            key: item
            for key, item in attributes.items()
            if isinstance(key, str) and not key.startswith("_")
        }
        return json_safe(public, depth=depth + 1)
    raise CoreContractError(
        f"core response contains unsupported {type(value).__name__}"
    )


class _DaemonPool:
    """Small bounded executor whose stuck workers cannot block process exit."""

    def __init__(self, workers: int, pending: int) -> None:
        self._queue: Queue[
            tuple[Future[Any], Callable[..., Any], tuple[Any, ...]] | None
        ] = Queue(maxsize=pending)
        self._closed = False
        self._lock = threading.Lock()
        self._threads = [
            threading.Thread(
                target=self._work,
                name=f"ignis-rag-worker-{index + 1}",
                daemon=True,
            )
            for index in range(workers)
        ]
        for thread in self._threads:
            thread.start()

    def submit(self, function: Callable[..., Any], *args: Any) -> Future[Any]:
        future: Future[Any] = Future()
        with self._lock:
            if self._closed:
                raise _BusyError("worker pool is closed")
            try:
                self._queue.put_nowait((future, function, args))
            except Full as error:
                raise _BusyError("worker queue is full") from error
        return future

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                future, function, args = item
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(function(*args))
                    except BaseException as error:  # captured for request thread
                        future.set_exception(error)
            finally:
                self._queue.task_done()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        while True:
            try:
                item = self._queue.get_nowait()
            except Empty:
                break
            if item is not None:
                item[0].cancel()
            self._queue.task_done()
        for _ in self._threads:
            try:
                self._queue.put_nowait(None)
            except Full:
                break
        for thread in self._threads:
            thread.join(timeout=0.25)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"invalid JSON number: {value}")


class KnowledgeBaseHTTPServer(ThreadingHTTPServer):
    """Thread-per-connection shell around a separate bounded core worker pool."""

    daemon_threads = True
    block_on_close = False
    request_queue_size = 32
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        core: Any,
        settings: ServerSettings,
        logger: logging.Logger,
    ) -> None:
        self.core = core
        self.settings = settings
        self.audit_logger = logger
        self.pool = _DaemonPool(settings.workers, settings.pending_requests)
        self._connection_slots = threading.BoundedSemaphore(
            settings.workers + settings.pending_requests
        )
        self._connection_count = 0
        self._connection_count_lock = threading.Lock()
        self._closing = threading.Event()
        super().__init__(address, KnowledgeBaseRequestHandler)
        bound_host = self.server_address[0]
        if not ipaddress.ip_address(bound_host.split("%", 1)[0]).is_loopback:
            self.server_close()
            raise InterfaceConfigurationError("resolved bind address is not loopback")

    def get_request(self) -> tuple[socket.socket, Any]:
        connection, address = super().get_request()
        connection.settimeout(self.settings.socket_timeout_seconds)
        return connection, address

    @property
    def active_connection_count(self) -> int:
        with self._connection_count_lock:
            return self._connection_count

    def process_request(self, request: socket.socket, client_address: Any) -> None:
        # ThreadingHTTPServer otherwise creates one unbounded parser thread per
        # accepted socket before authentication or the bounded core pool runs.
        if not self._connection_slots.acquire(blocking=False):
            body = json.dumps(
                {
                    "schema_version": PUBLIC_API_VERSION,
                    "error": {
                        "code": "connection_limit",
                        "message": "Too many active connections",
                    },
                },
                separators=(",", ":"),
            ).encode("ascii")
            response = (
                b"HTTP/1.1 503 Service Unavailable\r\n"
                b"Content-Type: application/json; charset=utf-8\r\n"
                + b"Content-Length: "
                + str(len(body)).encode("ascii")
                + b"\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n"
                + body
            )
            try:
                request.settimeout(0.25)
                request.sendall(response)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            self.audit_logger.warning(
                json.dumps(
                    {
                        "event": "connection_rejected",
                        "remote": client_address[0],
                    },
                    separators=(",", ":"),
                )
            )
            return
        with self._connection_count_lock:
            self._connection_count += 1
        try:
            super().process_request(request, client_address)
        except BaseException:
            with self._connection_count_lock:
                self._connection_count -= 1
            self._connection_slots.release()
            raise

    def process_request_thread(
        self, request: socket.socket, client_address: Any
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._connection_count_lock:
                self._connection_count -= 1
            self._connection_slots.release()

    def run_core(self, function: Callable[..., Any], *args: Any) -> Any:
        try:
            future = self.pool.submit(function, *args)
        except _BusyError:
            raise
        try:
            return future.result(timeout=self.settings.search_timeout_seconds)
        except FutureTimeout as error:
            future.cancel()
            raise TimeoutError("core operation timed out") from error

    def handle_error(self, _request: Any, client_address: Any) -> None:
        # ThreadingMixIn's default writes a traceback to stderr for malformed
        # or reset connections. Keep the local service observable without
        # disclosing parser/core internals or request material.
        self.audit_logger.warning(
            json.dumps(
                {
                    "event": "connection_error",
                    "remote": client_address[0] if client_address else "-",
                },
                separators=(",", ":"),
            )
        )

    def begin_shutdown(self) -> None:
        if self._closing.is_set():
            return
        self._closing.set()
        # HTTPServer.shutdown() must be invoked from a different thread than
        # serve_forever().  Signal handlers run on the main serving thread.
        threading.Thread(target=self.shutdown, name="ignis-rag-stop", daemon=True).start()

    def server_close(self) -> None:
        self.pool.close()
        super().server_close()


class _IPv6KnowledgeBaseHTTPServer(KnowledgeBaseHTTPServer):
    address_family = socket.AF_INET6


class KnowledgeBaseRequestHandler(BaseHTTPRequestHandler):
    """Strict JSON routes; no directory serving, CORS, or request-body logs."""

    protocol_version = "HTTP/1.1"
    server_version = "IgnisRAG"
    sys_version = ""

    @property
    def kb_server(self) -> KnowledgeBaseHTTPServer:
        return self.server  # type: ignore[return-value]

    def version_string(self) -> str:
        return self.server_version

    def handle_one_request(self) -> None:
        # ``socket.settimeout`` is an inactivity timeout; a drip-fed request can
        # reset it forever. This absolute per-request deadline bounds parser
        # threads even before authentication is available.
        timer = threading.Timer(
            self.kb_server.settings.socket_timeout_seconds,
            self._expire_request,
        )
        timer.daemon = True
        timer.start()
        try:
            super().handle_one_request()
        finally:
            timer.cancel()

    def _expire_request(self) -> None:
        self.close_connection = True
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def log_message(self, _format: str, *args: Any) -> None:
        # BaseHTTPRequestHandler would interpolate raw request data.  All logs
        # go through _audit(), which never includes headers, bodies, or queries.
        del args

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        del code, size

    def send_error(
        self,
        code: int,
        message: str | None = None,
        explain: str | None = None,
    ) -> None:
        # Parser-level errors also get JSON rather than the stdlib HTML page.
        del message, explain
        self._start_request()
        public = HTTPStatus(code).phrase if code in HTTPStatus._value2member_map_ else "Bad request"
        self._send_error(code, "http_error", public)

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_PUT(self) -> None:
        self._method_not_allowed()

    def do_PATCH(self) -> None:
        self._method_not_allowed()

    def do_DELETE(self) -> None:
        self._method_not_allowed()

    def do_OPTIONS(self) -> None:
        # Intentionally no CORS preflight support.
        self._method_not_allowed()

    def _start_request(self) -> None:
        if hasattr(self, "_request_id"):
            return
        headers = getattr(self, "headers", None)
        supplied = headers.get_all("X-Request-ID", []) if headers else []
        if len(supplied) == 1 and _REQUEST_ID.fullmatch(supplied[0]):
            self._request_id = supplied[0]
        else:
            self._request_id = uuid.uuid4().hex
        self._started_at = time.monotonic()
        self._response_status = 500

    def _dispatch(self, method: str) -> None:
        self._start_request()
        parsed = urlsplit(self.path)
        safe_path = parsed.path
        try:
            if parsed.query or parsed.fragment:
                self._send_error(
                    400,
                    "query_string_not_allowed",
                    "Query strings are not allowed",
                    head=method == "HEAD",
                )
                return
            if method in ("GET", "HEAD") and safe_path == "/healthz":
                self._send_json(200, {"status": "ok"}, head=method == "HEAD")
                return
            if method in ("GET", "HEAD") and safe_path == "/readyz":
                self._handle_ready(head=method == "HEAD")
                return
            if method == "GET" and safe_path == "/v1/status":
                if not self._authenticated():
                    return
                self._handle_status()
                return
            if method == "POST" and safe_path == "/v1/search":
                if not self._authenticated():
                    return
                self._handle_search()
                return
            known_path = safe_path in {"/healthz", "/readyz", "/v1/status", "/v1/search"}
            if known_path:
                self._method_not_allowed()
            else:
                if method == "POST":
                    self.close_connection = True
                self._send_error(
                    404, "not_found", "Route not found", head=method == "HEAD"
                )
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as error:
            self._audit("handler_error", error_type=type(error).__name__)
            if not self.wfile.closed:
                try:
                    self._send_error(500, "internal_error", "Internal server error")
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
        finally:
            self._audit(
                "http_request",
                method=method,
                path=safe_path,
                status=self._response_status,
                duration_ms=round((time.monotonic() - self._started_at) * 1000, 2),
                remote=self.client_address[0],
            )

    def _method_not_allowed(self) -> None:
        self._start_request()
        if self.command in {"POST", "PUT", "PATCH"}:
            self.close_connection = True
        self._send_error(
            405,
            "method_not_allowed",
            "Method not allowed",
            headers={"Allow": "GET, HEAD, POST"},
            head=self.command == "HEAD",
        )

    def _authenticated(self) -> bool:
        values = self.headers.get_all("Authorization", [])
        authorized = False
        if len(values) == 1:
            pieces = values[0].split(" ")
            if len(pieces) == 2 and pieces[0].lower() == "bearer" and pieces[1]:
                authorized = hmac.compare_digest(pieces[1], self.kb_server.settings.token)
        if not authorized:
            # A rejected POST body remains unread.  Closing prevents those bytes
            # from being interpreted as a second request on this connection.
            if self.command == "POST":
                self.close_connection = True
            self._send_error(
                401,
                "unauthorized",
                "A valid bearer token is required",
                headers={"WWW-Authenticate": 'Bearer realm="ignis-rag"'},
            )
        return authorized

    def _handle_ready(self, *, head: bool) -> None:
        try:
            status = self.kb_server.run_core(self.kb_server.core.status)
            safe_status = json_safe(status)
            ready = not (isinstance(safe_status, Mapping) and safe_status.get("ready") is False)
        except (_BusyError, TimeoutError):
            ready = False
        except Exception as error:
            self._audit("readiness_error", error_type=type(error).__name__)
            ready = False
        if ready:
            self._send_json(200, {"status": "ready"}, head=head)
        else:
            self._send_error(503, "not_ready", "Knowledge base is not ready", head=head)

    def _handle_status(self) -> None:
        try:
            status = self.kb_server.run_core(self.kb_server.core.status)
            payload = json_safe(status)
            if not isinstance(payload, Mapping):
                raise CoreContractError("status() must return a mapping-like value")
        except _BusyError:
            self._send_error(503, "busy", "Knowledge base is busy")
            return
        except TimeoutError:
            self._send_error(504, "timeout", "Knowledge-base status timed out")
            return
        except CoreContractError:
            self._send_error(500, "core_contract_error", "Invalid knowledge-base response")
            return
        except Exception as error:
            self._audit("status_error", error_type=type(error).__name__)
            self._send_error(500, "status_failed", "Knowledge-base status failed")
            return
        self._send_json(200, {"request_id": self._request_id, "status": payload})

    def _handle_search(self) -> None:
        try:
            body = self._read_json_body()
        except _RequestBodyError as error:
            self._send_error(error.status, error.code, str(error))
            return
        if not isinstance(body, dict):
            self._send_error(400, "invalid_request", "JSON body must be an object")
            return
        unknown = sorted(set(body) - {"query", "top_k"})
        if unknown:
            self._send_error(
                400,
                "unknown_field",
                "Unknown JSON field: " + ", ".join(unknown),
            )
            return
        if "query" not in body:
            self._send_error(400, "missing_field", "query is required")
            return
        try:
            query = validate_query(body["query"])
            top_k = validate_top_k(body.get("top_k", 5))
        except ValueError as error:
            self._send_error(422, "validation_error", str(error))
            return

        try:
            raw = self.kb_server.run_core(
                lambda: self.kb_server.core.search(query, top_k=top_k)
            )
            response = normalize_search_results(raw, query=query, top_k=top_k)
        except _BusyError:
            self._send_error(503, "busy", "Knowledge base is busy")
            return
        except TimeoutError:
            self._send_error(504, "timeout", "Search timed out")
            return
        except (CoreContractError, TypeError):
            self._send_error(500, "core_contract_error", "Invalid knowledge-base response")
            return
        except ValueError as error:
            # Core validation is safe to classify, but not echo: it may include
            # corpus paths or query text.
            self._audit("search_rejected", error_type=type(error).__name__)
            self._send_error(422, "search_rejected", "Search was rejected")
            return
        except Exception as error:
            self._audit("search_error", error_type=type(error).__name__)
            self._send_error(500, "search_failed", "Search failed")
            return
        response["request_id"] = self._request_id
        self._send_json(200, response)

    def _read_json_body(self) -> Any:
        transfer_encoding = self.headers.get_all("Transfer-Encoding", [])
        if transfer_encoding:
            self.close_connection = True
            raise _RequestBodyError(400, "transfer_encoding_not_supported", "Transfer-Encoding is not supported")
        content_types = self.headers.get_all("Content-Type", [])
        if len(content_types) != 1:
            # The declared body has not been consumed. Closing is mandatory or
            # its bytes could be parsed as a second request on this HTTP/1.1
            # connection.
            self.close_connection = True
            raise _RequestBodyError(415, "unsupported_media_type", "Content-Type must be application/json")
        media_type, *parameters = [part.strip() for part in content_types[0].split(";")]
        if media_type.lower() != "application/json":
            self.close_connection = True
            raise _RequestBodyError(415, "unsupported_media_type", "Content-Type must be application/json")
        for parameter in parameters:
            name, separator, value = parameter.partition("=")
            if not separator or name.strip().lower() != "charset" or value.strip().lower() not in {
                "utf-8",
                '"utf-8"',
            }:
                self.close_connection = True
                raise _RequestBodyError(415, "unsupported_media_type", "JSON charset must be UTF-8")

        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not _INTEGER.fullmatch(lengths[0]):
            self.close_connection = True
            raise _RequestBodyError(411, "length_required", "A single valid Content-Length is required")
        length = int(lengths[0])
        if length == 0:
            raise _RequestBodyError(400, "empty_body", "JSON body must not be empty")
        if length > self.kb_server.settings.max_request_body_bytes:
            self.close_connection = True
            raise _RequestBodyError(
                413,
                "payload_too_large",
                f"JSON body exceeds {self.kb_server.settings.max_request_body_bytes} bytes"
            )
        try:
            raw = self.rfile.read(length)
        except socket.timeout as error:
            self.close_connection = True
            raise _RequestBodyError(408, "request_timeout", "Timed out while reading request body") from error
        if len(raw) != length:
            self.close_connection = True
            raise _RequestBodyError(400, "incomplete_body", "Request body ended before Content-Length")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise _RequestBodyError(400, "invalid_utf8", "JSON body must be UTF-8") from error
        try:
            return json.loads(
                text,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json,
            )
        except (_DuplicateKeyError, ValueError, RecursionError, json.JSONDecodeError) as error:
            raise _RequestBodyError(400, "malformed_json", "Malformed JSON body") from error

    def _send_error(
        self,
        status: int,
        code: str,
        message: str,
        *,
        headers: Mapping[str, str] | None = None,
        head: bool = False,
    ) -> None:
        self._send_json(
            status,
            {
                "error": {
                    "code": code,
                    "message": message,
                    "request_id": self._request_id,
                }
            },
            headers=headers,
            head=head,
        )

    def _send_json(
        self,
        status: int,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        head: bool = False,
    ) -> None:
        versioned_payload = dict(payload)
        versioned_payload.setdefault("schema_version", PUBLIC_API_VERSION)
        encoded = json.dumps(
            versioned_payload,
            # ASCII escaping keeps untrusted C1/bidi controls inert even when a
            # user inspects the raw response with curl. JSON clients recover
            # the original Unicode after decoding.
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(encoded) > self.kb_server.settings.max_response_body_bytes:
            status = 500
            encoded = json.dumps(
                {
                    "schema_version": PUBLIC_API_VERSION,
                    "error": {
                        "code": "response_too_large",
                        "message": "Knowledge-base response exceeded its safety limit",
                        "request_id": self._request_id,
                    }
                },
                separators=(",", ":"),
            ).encode("utf-8")
        self._response_status = status
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("X-Request-ID", self._request_id)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        if self.close_connection:
            self.send_header("Connection", "close")
        if headers:
            for name, value in headers.items():
                self.send_header(name, value)
        self.end_headers()
        if not head:
            self.wfile.write(encoded)

    def _audit(self, event: str, **fields: Any) -> None:
        record = {"event": event, "request_id": getattr(self, "_request_id", "-")}
        record.update(fields)
        self.kb_server.audit_logger.info(
            json.dumps(record, ensure_ascii=True, separators=(",", ":"))
        )


def create_server(
    core: Any,
    settings: ServerSettings,
    *,
    logger: logging.Logger | None = None,
) -> KnowledgeBaseHTTPServer:
    settings.validate()
    selected_logger = logger or logging.getLogger("ignis.rag.http")
    family = socket.AF_INET6 if ":" in settings.host else socket.AF_INET
    server_type = (
        _IPv6KnowledgeBaseHTTPServer if family == socket.AF_INET6 else KnowledgeBaseHTTPServer
    )
    return server_type((settings.host, settings.port), core, settings, selected_logger)


def serve_with_signals(server: KnowledgeBaseHTTPServer) -> None:
    """Serve until SIGINT/SIGTERM, then stop accepting work and close cleanly."""
    previous: dict[signal.Signals, Any] = {}

    def stop(signum: int, _frame: FrameType | None) -> None:
        server.audit_logger.info(
            json.dumps(
                {"event": "shutdown_requested", "signal": signal.Signals(signum).name},
                separators=(",", ":"),
            )
        )
        server.begin_shutdown()

    for name in ("SIGINT", "SIGTERM"):
        selected = getattr(signal, name, None)
        if selected is not None:
            previous[selected] = signal.getsignal(selected)
            signal.signal(selected, stop)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        for selected, handler in previous.items():
            signal.signal(selected, handler)
