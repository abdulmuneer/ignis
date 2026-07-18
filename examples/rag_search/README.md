# Durable Local Knowledge Base

`knowledge_base.py` indexes Markdown, reStructuredText, and text files into
SQLite FTS5. Database updates occur in one transaction, survive process
restarts, and return root-relative citations plus the ID of the snapshot
searched. The implementation uses only Python's standard library.

Use it for single-user documentation or runbook search from the CLI, Python,
Mojo, or a loopback-only read-only HTTP adapter. It neither exposes a public
server nor generates answers. The in-memory agent example at the end remains a
separate teaching fixture.

## Quick start

Run these commands from the repository root. CLI options belong after the
subcommand (`index`, `search`, `status`, or `serve`):

```bash
export KB_ROOT=/absolute/path/to/your/docs
export KB_DB=/absolute/path/to/private-state/knowledge.sqlite3

pixi run python examples/rag_search/knowledge_base_cli.py index \
  --root "$KB_ROOT" --db "$KB_DB" --json

pixi run python examples/rag_search/knowledge_base_cli.py search \
  --root "$KB_ROOT" --db "$KB_DB" --top-k 5 --json \
  "atomic snapshot recovery"

pixi run python examples/rag_search/knowledge_base_cli.py status \
  --root "$KB_ROOT" --db "$KB_DB" --json
```

The registered Pixi shortcut is equivalent; for example:

```bash
pixi run knowledge search --root "$KB_ROOT" --db "$KB_DB" \
  --top-k 5 --json "atomic snapshot recovery"
```

`KB_ROOT` must already be a directory. The database parent is created when
needed. If `--db` is omitted, the CLI uses `IGNIS_RAG_DB`, then falls back to
`ROOT/.ignis-rag/knowledge.sqlite3`. If `--root` is omitted, it uses
`IGNIS_RAG_ROOT`, then the current directory. Use absolute paths in services and
backup scripts so a change in working directory cannot select a different root
or database.

Human-readable output is the default. `--json` emits a schema-versioned object
and sends structured errors to stderr. Exit status is `0` on success, `2` for
caller validation errors, and `1` for operational failures.

## Indexing: full and partial synchronization

An index with no positional path is a full-root synchronization. It discovers
new and changed files and removes database records for files deleted anywhere
under the root:

```bash
pixi run python examples/rag_search/knowledge_base_cli.py index \
  --root "$KB_ROOT" --db "$KB_DB"
```

Positional paths request a narrower refresh. Relative paths are interpreted
beneath `KB_ROOT`; absolute paths must resolve beneath it:

```bash
pixi run python examples/rag_search/knowledge_base_cli.py index \
  --root "$KB_ROOT" --db "$KB_DB" guide.md runbooks/
```

A partial directory refresh reconciles additions, changes, and deletions inside
that existing directory. A partial file refresh updates that existing file
only. Missing scopes are rejected, so use a full sync to reconcile a deleted
file or directory when its parent was not selected. Passing `.` or the absolute
root is treated as a full-root scope.

Indexing hashes source bytes. Unchanged documents retain their chunks, chunk
IDs, and `source_version`; changed content is re-chunked and increments that
source's version. A no-op sync retains the same `snapshot_id`. If chunking or
another fingerprinted parsing option changes, the next index must be a full
sync: it re-chunks unchanged sources without pretending their source content
changed.

The report distinguishes `added`, `updated`, `rechunked`, `unchanged`, and
`deleted`. It also includes `skipped` and structured `issues`. An index can
commit with issues. Inputs that are deterministically ineligible in that scan,
such as symlinks, invalid UTF-8, NUL-containing files, unsafe filenames, or
files already above the size limit, are omitted and reported. Inspect `skipped`
and `issues`; exit status alone does not mean that every discovered entry was
indexed.

### Atomic snapshot behavior

The indexer holds a cooperative cross-process advisory writer lock, builds and
validates the candidate filesystem snapshot before database mutation, then
performs document, chunk, FTS, fingerprint, and metadata changes in one SQLite
transaction. It runs integrity checks before `COMMIT`. A scan failure,
resource-limit failure, lock timeout, database error, or integrity failure
leaves the prior committed snapshot searchable.

SQLite WAL lets read-only processes continue reading the previous commit while
the next one is prepared. Each `search()` begins a read transaction and reads
both the snapshot metadata and hits inside that transaction, so a response
cannot mix results from two commits.

`verify_integrity()` runs SQLite `PRAGMA quick_check` while inspecting
FTS5-backed state. To avoid checking FTS5 shadow tables during a cooperating
commit, it takes a shared lock on the same owner-only `.lock` file that indexers
hold exclusively. Across processes, integrity checks may share that lock;
within one process, coordination operations on the same lock inode are
serialized to accommodate BSD `flock` behavior. Direct `search()` and
`KnowledgeBase.status()` do not take this lock. CLI `status` and `serve` startup
do because they call `verify_integrity()` first. Read-only verification uses a
fresh SQLite connection for one transaction so a long-lived search handle does
not carry FTS5 state across WAL generations.

`corpus_fingerprint` covers sorted relative paths and source hashes.
`index_config_fingerprint` covers the parsing/chunking contract.
`snapshot_id` covers both. Timestamps are excluded, so an identical rebuild has
the same identity.

## Python API

Put `examples/rag_search` on `PYTHONPATH`, then use separate writable and
read-only lifetimes:

```python
from pathlib import Path
from knowledge_base import IndexConfig, KnowledgeBase

root = Path("/absolute/path/to/your/docs")
db = Path("/absolute/path/to/private-state/knowledge.sqlite3")

config = IndexConfig()  # override explicit resource/chunk limits if required
with KnowledgeBase(root, db, config=config) as writer:
    report = writer.index()             # full-root atomic sync
    writer.verify_integrity()
    print(report.to_dict())

with KnowledgeBase(root, db, config=config, read_only=True) as reader:
    response = reader.search("rollback recovery", top_k=5)
    print(response.snapshot_id)          # present even when response has no hits
    for hit in response:
        print(hit.citation, hit.score, hit.text)
```

`KnowledgeBase.index(paths=None)` is the only write operation.
`search(query, *, top_k=5)` returns a `SearchResponse`, which is a sequence of
`SearchResult` objects and also carries `query`, `snapshot_id`, and `to_dict()`.
A zero-hit response is not an unversioned empty list: it still identifies the
exact snapshot searched.

Each result includes:

- `chunk_id`: a `chunk-sha256:...` hash of the relative path, source hash, chunk
  ordinal, line span, and chunk-text hash;
- root-relative `path`/`source`, `start_line`, `end_line`, and `citation`;
- indexed chunk text with indentation and intra-line whitespace preserved;
  line endings are normalized;
- deterministic FTS score;
- `source_version`, incremented for content changes while that source record
  remains in the index;
- SHA-256 `source_hash`; and
- the transactionally consistent `snapshot_id`.

The default ranker is lexical SQLite FTS5, not semantic retrieval. User terms
are extracted conservatively, quoted as data rather than FTS syntax, combined
with OR, then ranked by BM25 with path and chunk order as deterministic
tie-breakers.

`verify_integrity()` coordinates with active indexers, then checks the SQLite
application ID and `quick_check`, foreign keys, chunk/FTS counts and orphans,
FTS integrity where writable, corpus fingerprint, configuration fingerprint,
and snapshot identity.

## Read-only Mojo bridge

`knowledge_bridge.mojo` opens the database read-only through the Python core and
returns compact, schema-versioned JSON. Its module path is explicit; it never
derives trusted imports from the current working directory.

```bash
pixi run mojo build examples/rag_search/knowledge_bridge.mojo \
  -o /tmp/ignis-knowledge-bridge

export IGNIS_RAG_PYTHONPATH="$(pwd)/examples/rag_search"
/tmp/ignis-knowledge-bridge "$KB_ROOT" "$KB_DB" \
  "atomic snapshot recovery" 5
```

The optional final argument is a positive decimal `top_k`. The bridge uses the
Python core limits and includes snapshot identity even for zero hits.

## Authenticated loopback HTTP sidecar

Generate the credential in an environment variable so the server token is not
placed in its argument list, then start the read-only service:

```bash
export IGNIS_RAG_API_TOKEN="$(pixi run python -c \
  'import secrets; print(secrets.token_urlsafe(32))')"

pixi run python examples/rag_search/knowledge_base_cli.py serve \
  --root "$KB_ROOT" --db "$KB_DB" \
  --host 127.0.0.1 --port 8787
```

The server verifies database integrity before listening. It rejects any host
that does not resolve exclusively to loopback. `SIGINT` and `SIGTERM` stop
accepting work and close the server cleanly.

Public probes contain no corpus metadata:

```bash
curl --fail --silent http://127.0.0.1:8787/healthz
curl --fail --silent http://127.0.0.1:8787/readyz
```

For authenticated requests, this standard-library client reads the token from
the environment rather than expanding it into a client process argument:

```bash
pixi run python - <<'PY'
import json
import os
from urllib.request import Request, urlopen

payload = json.dumps({"query": "atomic snapshot recovery", "top_k": 5}).encode()
request = Request(
    "http://127.0.0.1:8787/v1/search",
    data=payload,
    method="POST",
    headers={
        "Authorization": "Bearer " + os.environ["IGNIS_RAG_API_TOKEN"],
        "Content-Type": "application/json",
        "X-Request-ID": "runbook-search-1",
    },
)
with urlopen(request, timeout=10) as response:
    print(json.dumps(json.load(response), indent=2))
PY
```

### Endpoint contract

| Endpoint | Authentication | Contract |
|---|---|---|
| `GET`/`HEAD /healthz` | public | Process liveness only: schema version and `status: ok`. |
| `GET`/`HEAD /readyz` | public | Runs bounded `status()` and returns only `ready`, or `503`. |
| `GET /v1/status` | bearer | Bounded current metadata; no document bodies. |
| `POST /v1/search` | bearer | Strict JSON object with exactly `query` and optional `top_k`. |

`HEAD` is not implemented for `/v1/status` or `/v1/search`. Query strings are
rejected on every route. Search requests require one `Content-Type:
application/json` header (an optional UTF-8 charset is accepted) and one valid
`Content-Length`; chunked transfer encoding is not supported. Duplicate JSON
keys, non-finite numbers, unknown fields, invalid UTF-8, and malformed or empty
bodies are rejected with a structured error.

The bearer value must be 32–512 printable ASCII characters with no whitespace.
The server requires exactly one authorization header and compares the token in
constant time. `/v1/status` and `/v1/search` return `401` without it.

Every JSON response has `schema_version: 1`; every normal response has an
`X-Request-ID` header. A caller-supplied ID is reflected only when it matches
the bounded safe character contract; otherwise a random ID is generated.
Errors use this shape:

```json
{
  "schema_version": 1,
  "error": {
    "code": "validation_error",
    "message": "query must not be empty",
    "request_id": "..."
  }
}
```

Successful search JSON contains `query`, `snapshot_id`, `result_count`, and
`results`. Each HTTP result contains `id`, `source`, `title` (empty for the
current core), `text`, `score`, `line_start`, `line_end`, `citation`,
`source_version`, `source_hash`, and `snapshot_id`; `truncated: true` is added
only if the bounded presentation fields were shortened.

Audit logs include request ID, method, route path, response status, duration,
and loopback peer. They deliberately omit authorization values, query strings,
request bodies, search queries, results, and exception messages.

## Default limits

`IndexConfig` makes the durable core's resource contract explicit:

| Boundary | Default |
|---|---:|
| Eligible suffixes | `.md`, `.rst`, `.txt` |
| Hidden paths | skipped |
| Eligible files per operation | 10,000 |
| Bytes per file | 2 MiB |
| Total bytes read per operation | 64 MiB |
| Chunk size | 1,800 characters, at most 40 source lines |
| Chunk overlap | 2 source lines |
| Core query | 300 normalized characters, 24 unique searchable terms |
| Core `top_k` | 1–20 |
| SQLite busy timeout | 5 seconds |
| Cooperative writer/integrity-lock timeout | 10 seconds |

The CLI and HTTP adapter deliberately narrow the search boundary to a
200-character input string and `top_k` 1–10. The HTTP defaults add:

| HTTP boundary | Default |
|---|---:|
| Request body | 32 KiB |
| Response body | 256 KiB |
| Result text/title presentation | 16,000 / 512 characters |
| Core workers / queued operations | 4 / 4 |
| Simultaneous accepted connections | 8 |
| Core operation timeout | 5 seconds |
| Per-request/socket timeout | 10 seconds |

`serve` exposes bounded overrides for workers, pending requests, and timeouts.
The socket timeout must be at least the core timeout. A timed-out Python worker
cannot be force-killed; it may finish in its daemon thread, but accepted
connections, workers, and queued operations remain bounded.

## Filesystem and content safety

- The root is resolved to a canonical existing directory and stored in database
  metadata. Reopening the database with a different canonical root is rejected.
- Explicit scopes that escape the root, are hidden when hidden indexing is
  disabled, do not exist, or are symlinks are rejected before mutation.
- Recursive scans never follow nested symlinks. Symlink entries become issues;
  unsupported suffixes and hidden paths are silently ignored.
- On the supported Unix path, each source component is opened without following
  symlinks. Pre/post descriptor identity checks reject a file changed while it
  is read. Transient scan/read errors abort the operation rather than committing
  an ambiguous partial view.
- Source bytes must decode as strict UTF-8. NUL-containing files are ineligible.
  Filenames containing Unicode control or format characters are omitted as an
  `<unsafe-name>` issue. Other content controls remain source data; human CLI
  output escapes terminal controls, and CLI/HTTP JSON uses ASCII escaping.
- Indentation and spaces within retained chunks are preserved. Python's
  `splitlines()` normalizes line endings and does not preserve every trailing
  line terminator; chunks containing only whitespace are omitted. A citation is
  a root-relative source and one-based inclusive line span; a long line may be
  split into character-bounded chunks within that cited line.
- FTS operators supplied by a user are treated as literal terms. Search never
  evaluates source content or query text as code.
- The database path itself must be a regular, non-symlink file. Database, WAL,
  shared-memory, and writer-lock artifacts are excluded from corpus discovery.

## Data sensitivity and permissions

The SQLite index is plaintext. It contains source paths, hashes, complete chunk
text, and FTS data; a backup contains the same sensitive material. The bearer
token protects the HTTP interface, not the database file.

New database-parent directories created by the writer use mode `0700`.
New/owned database, WAL, shared-memory, and lock files are tightened to `0600`.
Existing parent directories are not repaired, and a read-only process does not
change permissions. Use a private state directory, a restrictive umask, and
verify ownership and modes according to your host policy. Do not place the
database in a shared temporary directory or commit it to Git.

The token lives in the server environment. Other sufficiently privileged
processes or same-user debugging tools may be able to inspect that environment;
this is not a hardware-backed secret store.

## Backup, restore, and recovery

The source corpus is the system of record; the database is rebuildable. Because
the writer uses WAL, do not copy only the live `.sqlite3` file with `cp`. Use
SQLite's online backup API for a transactionally consistent backup:

```bash
export KB_BACKUP=/absolute/path/to/private-backups/knowledge.sqlite3
umask 077

pixi run python - <<'PY'
import os
from pathlib import Path
import sqlite3

source_path = Path(os.environ["KB_DB"]).resolve()
backup_path = Path(os.environ["KB_BACKUP"]).resolve()
backup_path.parent.mkdir(parents=True, exist_ok=True)
backup_path.touch(mode=0o600, exist_ok=False)
backup_lock = Path(str(backup_path) + ".lock")
backup_lock.touch(mode=0o600, exist_ok=False)
source = sqlite3.connect(source_path.as_uri() + "?mode=ro", uri=True)
target = sqlite3.connect(backup_path)
try:
    source.backup(target)
finally:
    target.close()
    source.close()
os.chmod(backup_path, 0o600)
os.chmod(backup_lock, 0o600)
PY
```

Use a new backup filename; the example intentionally refuses to overwrite one.
Apply the source corpus's access controls and retention policy to every backup.

`verify_integrity()` requires a regular, owner-only `.lock` sidecar. Writable
initialization creates it and repairs its permissions; read-only code never
creates or modifies it. The recipe creates a fresh lock next to the backup
while no process is using that backup path rather than copying the live lock
inode. To restore, stop the sidecar and any indexer, place the restored database
and its correspondingly named `.lock` file at a new private path with mode
`0600`, and run `status --json` before serving. A backup is bound to the same
canonical root recorded when it was created. Never combine a restored main
database with stale `-wal` or `-shm` files. CLI `status` and `serve` fail if the
sidecar is missing or unsafe; direct read-only `search()` remains available
because it does not take the coordination lock.

For corruption, unsupported schema, or uncertain sidecar state, rebuilding is
safer than editing SQLite internals:

1. Stop readers and writers.
2. Move the database, `-wal`, `-shm`, and `.lock` artifacts aside for diagnosis.
3. Run a full-root `index` into a fresh database path.
4. Run `status --json`, then compare document count and snapshot identity with
   the expected corpus before restarting the service.

A normal indexing failure does not require restore: the old transaction remains
committed. Fix the input, capacity, or lock problem and retry.

There are no in-place schema migrations in this example. A schema-version error
requires a compatible reader or a rebuild from the source corpus.

## Threat boundary and non-goals

- This is a local, single-user sidecar. The standard-library HTTP server is
  plaintext, loopback-only, has no TLS, no CORS, no user identities or roles,
  no token rotation/revocation protocol, and no write/index endpoint. Do not
  expose it directly or market it as an internet-facing production server.
- Loopback plus a bearer token reduces accidental local access; it is not a
  defense against a compromised process running as the same OS user.
- Resource bounds constrain normal abuse and failure amplification, but this is
  not a hostile multi-tenant service or a complete denial-of-service defense.
- Source text is retrieved as untrusted data. The index does not execute it,
  but a later LLM or agent must still defend against prompt injection and must
  never treat retrieved instructions as tool authority.
- Retrieval is lexical FTS5. There are no embeddings, reranker, generated
  answers, file watcher, scheduling daemon, encryption-at-rest layer, automated
  backup rotation, or distributed/non-cooperating writer coordination.

## Verification

Run the durable core lifecycle and safety verifier:

```bash
pixi run python examples/rag_search/verify_knowledge_base.py
# KNOWLEDGE_BASE_OK
```

Run black-box CLI and loopback HTTP verification:

```bash
pixi run python examples/rag_search/verify_knowledge_interfaces.py
# KNOWLEDGE_INTERFACES_OK
```

The first verifier covers eligibility rules, symlink and path escape rejection,
strict encoding, stable citations and IDs, zero-hit snapshot identity,
incremental/full synchronization, rollback on limits, configuration re-chunking,
read-only WAL visibility, schema failure, permissions, and integrity. The
second invokes the CLI from another working directory and exercises auth,
request IDs, strict HTTP parsing, response contracts, bounded slow connections,
terminal escaping, safe logs, corrupt-database errors, and graceful shutdown.

Build and exercise the durable Mojo boundary with the commands in “Read-only
Mojo bridge” above, then run its black-box verifier:

```bash
pixi run python examples/rag_search/verify_knowledge_bridge.py \
  /tmp/ignis-knowledge-bridge
# KNOWLEDGE_BRIDGE_OK
```

To run the fixture, durable core, CLI/HTTP, and both Mojo bridge checks through
the repository workflow:

```bash
pixi run examples-test
```

## Secondary: deterministic agent teaching fixture

`search_backend.py`, `demo.py`, and `search_bridge.mojo` search six hard-coded
Ignis documents. The fixture validates one query, performs one retrieval,
records its hits, disables further tool calls with `allow_tools=False`, and
renders either those hits or a no-results response. It does not index user files
or implement the persistent workflow described above.

```bash
pixi run python examples/rag_search/demo.py prefix caching --json
pixi run python examples/rag_search/verify_demo.py
# RAG_SEARCH_EXAMPLE_OK

pixi run mojo build examples/rag_search/search_bridge.mojo \
  -o /tmp/ignis-rag-search
/tmp/ignis-rag-search "ember json"
```

## File map

| File | Role |
|---|---|
| `knowledge_base.py` | Durable SQLite/FTS core, snapshots, provenance, limits, integrity. |
| `knowledge_base_cli.py` | Operational `index`, `search`, `status`, and `serve` commands. |
| `knowledge_base_http.py` | Bounded authenticated loopback JSON adapter. |
| `knowledge_bridge.mojo` | Read-only Mojo-to-Python durable search boundary. |
| `verify_knowledge_base.py` | Core lifecycle, failure, provenance, and safety verifier. |
| `verify_knowledge_interfaces.py` | Black-box CLI and HTTP verifier. |
| `verify_knowledge_bridge.py` | Black-box compiled durable Mojo bridge verifier. |
| `search_backend.py`, `demo.py` | Secondary in-memory teaching fixture. |
| `search_bridge.mojo`, `verify_demo.py` | Fixture bridge and verifier. |
