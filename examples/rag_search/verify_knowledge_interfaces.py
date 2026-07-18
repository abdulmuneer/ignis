# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for the real CLI and loopback HTTP interfaces."""

from __future__ import annotations

from http.client import HTTPConnection
from io import StringIO
import json
import logging
import os
from pathlib import Path
import selectors
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any

from knowledge_base import KnowledgeBase
from knowledge_base_http import (
    InterfaceConfigurationError,
    PUBLIC_API_VERSION,
    ServerSettings,
    TOKEN_ENV,
    create_server,
)


HERE = Path(__file__).resolve().parent
CLI = HERE / "knowledge_base_cli.py"
TOKEN = "local-test-token-0123456789-abcdef"


def run_cli(cwd: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), *arguments],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )


def decode(completed: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    value = json.loads(completed.stdout)
    assert isinstance(value, dict)
    assert value["schema_version"] == PUBLIC_API_VERSION
    return value


def request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    connection = HTTPConnection(host, port, timeout=3)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        raw = response.read()
        payload = json.loads(raw)
        return response.status, dict(response.getheaders()), payload
    finally:
        connection.close()


def check_cli(base: Path, root: Path, db_path: Path) -> None:
    # Invoke the absolute script from a different cwd: imports and all public
    # paths must not depend on the repository root.
    indexed = decode(
        run_cli(
            base,
            "index",
            "--root",
            str(root),
            "--db",
            str(db_path),
            "--json",
        )
    )
    assert indexed["integrity"] == "ok"
    assert indexed["report"]["added"] == 2
    assert indexed["report"]["snapshot_id"].startswith("sha256:")

    searched = decode(
        run_cli(
            base,
            "search",
            "--root",
            str(root),
            "--db",
            str(db_path),
            "atomic evidence",
            "--top-k",
            "2",
            "--json",
        )
    )
    assert searched["result_count"] == 1
    hit = searched["results"][0]
    assert hit["source"] == "runbook.md"
    assert hit["citation"] == "runbook.md:1-3"
    assert hit["id"].startswith("chunk-sha256:")
    assert hit["snapshot_id"] == searched["snapshot_id"]
    source_lines = (root / hit["source"]).read_text(encoding="utf-8").splitlines()
    cited = "\n".join(source_lines[hit["line_start"] - 1 : hit["line_end"]])
    assert hit["text"] in cited

    no_results = decode(
        run_cli(
            base,
            "search",
            "--root",
            str(root),
            "--db",
            str(db_path),
            "absentquasar",
            "--json",
        )
    )
    assert no_results["results"] == []
    assert no_results["snapshot_id"] == searched["snapshot_id"]

    status = decode(
        run_cli(
            base,
            "status",
            "--root",
            str(root),
            "--db",
            str(db_path),
            "--json",
        )
    )
    assert status["integrity"] == "ok"
    assert status["status"]["document_count"] == 2
    assert "atomic evidence" not in json.dumps(status)

    human = run_cli(
        base,
        "search",
        "--root",
        str(root),
        "--db",
        str(db_path),
        "terminalneedle",
    )
    assert human.returncode == 0 and human.stderr == ""
    assert "\x1b" not in human.stdout and "\\u001b" in human.stdout

    alias = base / "database-alias.sqlite3"
    alias.symlink_to(db_path)
    symlinked = run_cli(
        base,
        "status",
        "--root",
        str(root),
        "--db",
        str(alias),
        "--json",
    )
    assert symlinked.returncode == 1
    assert "non-symlink" in json.loads(symlinked.stderr)["error"]["message"]

    # A damaged index is an operational error, not an invitation to leak an
    # implementation traceback.  The operator gets a stable machine-readable
    # diagnosis and can rebuild from the source corpus.
    corrupt_db = base / "corrupt.sqlite3"
    corrupt_db.write_bytes(b"this is not a sqlite database\n")
    corrupt = run_cli(
        base,
        "status",
        "--root",
        str(root),
        "--db",
        str(corrupt_db),
        "--json",
    )
    assert corrupt.returncode == 1
    assert corrupt.stdout == ""
    assert "Traceback" not in corrupt.stderr
    corrupt_error = json.loads(corrupt.stderr)
    assert corrupt_error["error"] == {
        "code": "integrity_error",
        "message": "knowledge database is invalid or corrupt",
    }

    rejected = run_cli(
        base,
        "search",
        "--root",
        str(root),
        "--db",
        str(db_path),
        "***",
        "--json",
    )
    assert rejected.returncode == 2
    error = json.loads(rejected.stderr)
    assert error["schema_version"] == PUBLIC_API_VERSION
    assert error["error"]["code"] == "query_validation_error"


def check_cli_serve(base: Path, root: Path, db_path: Path) -> None:
    """Exercise the actual long-running CLI, env auth, and signal shutdown."""
    environment = os.environ.copy()
    environment[TOKEN_ENV] = TOKEN
    process = subprocess.Popen(
        [
            sys.executable,
            str(CLI),
            "serve",
            "--root",
            str(root),
            "--db",
            str(db_path),
            "--port",
            "0",
            "--workers",
            "2",
            "--pending-requests",
            "2",
        ],
        cwd=base,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    started_line = ""
    remaining_stderr = ""
    try:
        assert process.stderr is not None
        with selectors.DefaultSelector() as selector:
            selector.register(process.stderr, selectors.EVENT_READ)
            assert selector.select(timeout=5), "serve command did not become ready"
        started_line = process.stderr.readline()
        started = json.loads(started_line)
        assert started["event"] == "server_started"
        assert started["host"] == "127.0.0.1"
        port = int(started["port"])
        assert port > 0

        status, _, ready = request("127.0.0.1", port, "GET", "/readyz")
        assert status == 200 and ready["status"] == "ready"
        status, _, payload = request(
            "127.0.0.1",
            port,
            "POST",
            "/v1/search",
            body=json.dumps({"query": "atomic evidence", "top_k": 1}),
            headers={
                "Authorization": "Bearer " + TOKEN,
                "Content-Type": "application/json",
            },
        )
        assert status == 200
        assert payload["results"][0]["citation"] == "runbook.md:1-3"

        process.terminate()
        stdout, remaining_stderr = process.communicate(timeout=5)
        assert process.returncode == 0
        assert stdout == ""
        logs = started_line + remaining_stderr
        assert '"event":"shutdown_requested"' in logs
        assert '"event":"server_stopped"' in logs
        assert TOKEN not in logs
        assert "atomic evidence" not in logs
        assert "Traceback" not in logs
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


def check_http(root: Path, db_path: Path) -> None:
    stream = StringIO()
    logger = logging.getLogger("ignis.rag.http.verify")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler(stream))

    with KnowledgeBase(root, db_path, read_only=True) as knowledge_base:
        settings = ServerSettings(
            port=0,
            token=TOKEN,
            workers=2,
            pending_requests=2,
            search_timeout_seconds=0.1,
            socket_timeout_seconds=1.0,
            max_request_body_bytes=1_024,
        )
        server = create_server(knowledge_base, settings, logger=logger)
        host, port = server.server_address[:2]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        auth = {"Authorization": "Bearer " + TOKEN}
        try:
            status, headers, health = request(host, port, "GET", "/healthz")
            assert status == 200 and health == {
                "schema_version": PUBLIC_API_VERSION,
                "status": "ok",
            }
            assert headers["Cache-Control"] == "no-store"
            assert headers["X-Content-Type-Options"] == "nosniff"

            status, _, _ = request(host, port, "GET", "/v1/status")
            assert status == 401
            status, _, status_payload = request(
                host, port, "GET", "/v1/status", headers=auth
            )
            assert status == 200
            assert status_payload["status"]["document_count"] == 2

            search_headers = {
                **auth,
                "Content-Type": "application/json",
                "X-Request-ID": "verification-request-1",
            }
            status, response_headers, payload = request(
                host,
                port,
                "POST",
                "/v1/search",
                body=json.dumps({"query": "atomic evidence", "top_k": 2}),
                headers=search_headers,
            )
            assert status == 200
            assert response_headers["X-Request-ID"] == "verification-request-1"
            assert payload["request_id"] == "verification-request-1"
            assert payload["schema_version"] == PUBLIC_API_VERSION
            assert payload["results"][0]["citation"] == "runbook.md:1-3"
            assert payload["results"][0]["source_version"] == 1

            status, _, empty = request(
                host,
                port,
                "POST",
                "/v1/search",
                body=json.dumps({"query": "absentquasar"}),
                headers={**auth, "Content-Type": "application/json"},
            )
            assert status == 200 and empty["results"] == []
            assert empty["snapshot_id"] == payload["snapshot_id"]

            status, _, _ = request(
                host,
                port,
                "POST",
                "/v1/search",
                body='{"query":"one","query":"two"}',
                headers={**auth, "Content-Type": "application/json"},
            )
            assert status == 400
            status, _, _ = request(
                host,
                port,
                "POST",
                "/v1/search",
                body="not json",
                headers={**auth, "Content-Type": "text/plain"},
            )
            assert status == 415

            # Rejected media is never consumed. The server must close instead
            # of interpreting those body bytes (or a pipelined suffix) as a
            # second request on the authenticated connection.
            with socket.create_connection((host, port), timeout=3) as raw_socket:
                bad_body = b'{"query":"must-not-run"}'
                raw_socket.sendall(
                    b"POST /v1/search HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    + ("Authorization: Bearer " + TOKEN + "\r\n").encode("ascii")
                    + b"Content-Type: text/plain\r\n"
                    + b"Content-Length: "
                    + str(len(bad_body)).encode("ascii")
                    + b"\r\n\r\n"
                    + bad_body
                    + b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
                )
                raw_socket.shutdown(socket.SHUT_WR)
                pieces: list[bytes] = []
                while True:
                    piece = raw_socket.recv(4_096)
                    if not piece:
                        break
                    pieces.append(piece)
                rejected_pipeline = b"".join(pieces)
            assert rejected_pipeline.count(b"HTTP/1.1") == 1
            assert b"415 Unsupported Media Type" in rejected_pipeline
            assert b"Connection: close" in rejected_pipeline
            status, _, too_large = request(
                host,
                port,
                "POST",
                "/v1/search",
                body=json.dumps({"query": "x" * 1_100}),
                headers={**auth, "Content-Type": "application/json"},
            )
            assert status == 413
            assert too_large["error"]["code"] == "payload_too_large"
            status, _, _ = request(
                host, port, "GET", "/healthz?secret=not-logged"
            )
            assert status == 400

            head_connection = HTTPConnection(host, port, timeout=3)
            try:
                head_connection.request("HEAD", "/v1/status", headers=auth)
                head_response = head_connection.getresponse()
                assert head_response.status == 405
                assert head_response.read() == b""
                assert int(head_response.getheader("Content-Length", "0")) > 0
            finally:
                head_connection.close()

            # Parser errors can arrive before BaseHTTPRequestHandler creates
            # ``headers``. They must receive a bounded JSON error without a
            # traceback from the server thread.
            with socket.create_connection((host, port), timeout=3) as raw_socket:
                raw_socket.sendall(b"GARBAGE\r\n\r\n")
                raw_response = raw_socket.recv(4_096)
            # This is parsed as HTTP/0.9, whose wire format omits the status
            # line. It must still produce a bounded JSON error without a crash.
            assert raw_response.startswith(b"{")
            assert b"http_error" in raw_response

            partials: list[socket.socket] = []
            try:
                for _ in range(12):
                    connection = socket.create_connection((host, port), timeout=1)
                    connection.sendall(b"GET /healthz HTTP/1.1\r\n")
                    partials.append(connection)
                time.sleep(0.1)
                assert server.active_connection_count <= (
                    settings.workers + settings.pending_requests
                )
            finally:
                for connection in partials:
                    connection.close()
            deadline = time.monotonic() + 2
            while server.active_connection_count and time.monotonic() < deadline:
                time.sleep(0.02)
            assert server.active_connection_count == 0
            assert request(host, port, "GET", "/healthz")[0] == 200
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
            assert not thread.is_alive()

    logs = stream.getvalue()
    assert TOKEN not in logs
    assert "atomic evidence" not in logs
    assert "not-logged" not in logs
    assert "Traceback" not in logs

    try:
        ServerSettings(host="0.0.0.0", token=TOKEN).validate()
    except InterfaceConfigurationError:
        pass
    else:
        raise AssertionError("HTTP interface accepted a non-loopback bind")


def main() -> None:
    with TemporaryDirectory() as directory:
        base = Path(directory)
        root = base / "real-docs"
        root.mkdir()
        (root / "runbook.md").write_text(
            "# Recovery\nAtomic evidence survives a failed refresh.\nUse exact citations.\n",
            encoding="utf-8",
        )
        (root / "policy.txt").write_text(
            "Approval policy binds the complete action identity.\n"
            "terminalneedle \x1b]2;untrusted-title\x07 remains inert.\n",
            encoding="utf-8",
        )
        db_path = base / "state" / "knowledge.sqlite3"
        check_cli(base, root, db_path)
        check_cli_serve(base, root, db_path)
        check_http(root, db_path)
    print("KNOWLEDGE_INTERFACES_OK")


if __name__ == "__main__":
    sys.exit(main())
