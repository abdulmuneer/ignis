# Durable Knowledge-Base Scenario

This scenario indexes a document tree, queries a committed snapshot, refreshes
selected paths, serves read-only HTTP, and recovers from index failure. Every
search response includes the snapshot ID read in the same transaction as its
hits.

## 1. Establish the authority boundary

The operator selects two absolute locations:

```text
KB_ROOT = canonical directory containing source documents
KB_DB   = private SQLite file containing the derived search index
```

The root is the content authority and the database is rebuildable derived
state. A database records its canonical root and cannot later be opened against
a different one. The database is plaintext, so its directory and backups need
the same confidentiality as the source documents.

Only `.md`, `.rst`, and `.txt` files are eligible by default. Hidden paths and
unsupported extensions are ignored. Recursive traversal does not follow
symlinks; explicit symlink or outside-root scopes are rejected. Strict UTF-8,
NUL, unsafe-name, per-file, file-count, and total-byte rules are applied before
the new database transaction is allowed to commit.

## 2. Build the first snapshot

```bash
pixi run python examples/rag_search/knowledge_base_cli.py index \
  --root "$KB_ROOT" --db "$KB_DB" --json
```

The writer performs this sequence:

```text
acquire cooperative cross-process advisory writer lock
  -> resolve requested scope (no path means the complete root)
  -> deterministically discover eligible files
  -> securely read bounded bytes and verify stable descriptor identity
  -> decode strict UTF-8; reject NUL; hash and chunk changed sources
  -> compute desired corpus and snapshot identity
  -> BEGIN IMMEDIATE
       delete stale records in scope
       insert/update documents and contentless FTS rows
       retain unchanged documents without re-chunking
       write corpus/config/snapshot metadata
       run relational, SQLite, FTS, and fingerprint integrity checks
     COMMIT
  -> publish IndexReport
```

Discovery and content preparation happen before mutation. Readers using WAL can
continue searching the old commit during that work. If scan, read, capacity,
lock, SQLite, or integrity work fails, there is no partial new snapshot.

Ordinary search and metadata reads remain concurrent with the writer.
`verify_integrity()` runs SQLite `PRAGMA quick_check` while inspecting
FTS5-backed state, so it takes the shared side of the writer's owner-only lock.
Across processes, verifiers may share the lock; coordination on the same lock
inode is serialized within one process to account for BSD `flock` behavior.
Read-only verification uses a fresh SQLite connection for one transaction.
Direct search and `KnowledgeBase.status()` remain lock-free, while CLI `status`
and `serve` startup run full verification and can wait for coordination.

An index can commit with issues. Inputs that are deterministically ineligible
in that scan, such as symlinks, invalid UTF-8, NUL-containing files, unsafe
filenames, or files already above the size limit, are omitted and reported.
Inspect `skipped` and `issues`; exit status alone does not mean that every
discovered entry was indexed.

## 3. Search one transactionally consistent view

```bash
pixi run python examples/rag_search/knowledge_base_cli.py search \
  --root "$KB_ROOT" --db "$KB_DB" --top-k 5 --json \
  "rollback recovery"
```

The CLI opens the database read-only. Search normalizes whitespace, extracts
bounded literal word terms, and quotes them before handing them to FTS5, so FTS
operators in user text cannot change query structure. Inside one read
transaction it reads both `snapshot_id` and ranked chunk rows.

Each hit proves where it came from:

```text
chunk_id          stable identity for path + source hash + ordinal + span + text
source/path       safe path relative to KB_ROOT
line range        one-based inclusive source lines
citation          source:start-end
text              indexed chunk text; indentation and intra-line spaces retained
source_version    increments only when that source's bytes change
source_hash       SHA-256 of source bytes
snapshot_id       identity of the committed corpus/config searched
```

Results use BM25 ranking and deterministic path/chunk tie-breakers. This is
lexical retrieval, not semantic similarity.

A zero-hit response still includes `snapshot_id`, identifying the snapshot that
produced no match. A downstream agent must report that absence instead of
substituting an answer from model memory.

## 4. Refresh without losing provenance

A targeted update for an existing source is explicit:

```bash
pixi run python examples/rag_search/knowledge_base_cli.py index \
  --root "$KB_ROOT" --db "$KB_DB" guide.md
```

If `guide.md` changed, its `source_version`, hash, chunk IDs, and the global
snapshot change. Other sources remain untouched. If its bytes did not change,
the existing chunks and source version remain stable.

An existing directory scope also reconciles deletions below that directory.
An explicit missing file or directory is rejected, so deletion reconciliation
outside an existing selected parent requires a full-root sync:

```bash
pixi run python examples/rag_search/knowledge_base_cli.py index \
  --root "$KB_ROOT" --db "$KB_DB"
```

Changing fingerprinted parsing or chunk configuration requires a full-root
rebuild before further partial refreshes. The configuration change always
produces a new snapshot ID. A chunk ID changes only if its path, source hash,
ordinal, line span, or text changes. `source_version` does not increment when
the source bytes are unchanged.

## 5. Failure behavior

| Event | Observable result | Database state |
|---|---|---|
| Nested symlink, bad UTF-8, NUL, unsafe name, initially oversized file | Completed report with an issue | New eligible snapshot commits without that input |
| Explicit symlink, missing, hidden, or outside-root scope | `UnsafePathError` | Prior snapshot unchanged |
| File changes during its secure read | `IndexingError` | Prior snapshot unchanged |
| Total bytes or eligible file count exceeds the configured bound | `LimitExceededError` | Prior snapshot unchanged |
| Another cooperating writer holds the lock past its timeout | `IndexingError` | Prior snapshot unchanged |
| Full verification cannot acquire coordination before its timeout, for example because an indexer is active or another same-process verification is running | `CoordinationError` | No mutation; retry verification |
| Partial refresh after fingerprinted index configuration changed | `ConfigurationError` | Prior snapshot unchanged; full sync required |
| SQLite, FTS, relationship, fingerprint, or snapshot integrity fails | `IntegrityError`/rollback | Prior committed transaction remains |
| Empty, punctuation-only, overlong, over-term, or invalid-`top_k` query | `QueryValidationError` | No mutation |
| HTTP worker queue/connection bound reached | Structured `503` | No mutation |
| HTTP core deadline expires | Structured `504`; bounded worker may finish later | Read-only service; no mutation |

An input that was indexed previously and is ineligible in a later scan is absent
from the next completed full or scoped snapshot, and its old search rows are
removed. This prevents the new snapshot from retaining stale content.

## 6. Serve read-only HTTP on loopback

```bash
export IGNIS_RAG_API_TOKEN="$(pixi run python -c \
  'import secrets; print(secrets.token_urlsafe(32))')"

pixi run python examples/rag_search/knowledge_base_cli.py serve \
  --root "$KB_ROOT" --db "$KB_DB" \
  --host 127.0.0.1 --port 8787
```

Startup opens the core read-only and runs `verify_integrity()`. The server
refuses non-loopback addresses. Public `/healthz` and `/readyz` probes reveal no
corpus metadata; authenticated `GET /v1/status` and strict JSON `POST
/v1/search` are the only versioned data routes. There is no HTTP indexing
capability.

For a search request:

```text
accept within bounded connection slots
  -> enforce absolute request deadline
  -> reject query strings and unsupported method/media/framing
  -> compare exactly one bearer token with compare_digest
  -> parse bounded UTF-8 JSON with duplicate-key rejection
  -> allow only query + optional top_k
  -> validate 200-character / top_k<=10 adapter contract
  -> execute through bounded worker queue with core timeout
  -> validate hit IDs, relative sources, spans, citations, hashes, and snapshot
  -> ASCII-escape bounded JSON response and attach request ID
  -> log metadata only, never token/query/body/result/exception text
```

`SIGINT` or `SIGTERM` initiates graceful shutdown. A timed-out operation cannot
be killed safely inside Python and may finish on its daemon worker, but the
service does not create an unbounded number of connections, parser threads,
workers, or queued core calls.

The server accepts only loopback connections, exposes no indexing route, uses
one bearer token, and bounds request and response work. It uses plaintext HTTP
and is unsuitable for public or multi-tenant deployment. It does not protect
against another compromised process running as the same OS user.

## 7. Recover from operational failure

First distinguish a failed refresh from a damaged index. A failed refresh
leaves the old snapshot intact; correct the source, capacity, or lock problem
and retry. `status` both opens read-only and runs integrity verification:

```bash
pixi run python examples/rag_search/knowledge_base_cli.py status \
  --root "$KB_ROOT" --db "$KB_DB" --json
```

For corruption or unsupported schema, stop the sidecar and indexer. Move the
main database and its `-wal`, `-shm`, and `.lock` companions together, then run
a full sync into a fresh private path. The corpus is the system of record.

For backup, use SQLite's online backup API rather than copying only the live
main file. Full verification also requires a fresh owner-only `.lock`
coordination sidecar; the README backup recipe creates one without copying the
live lock inode. A restore must use the same canonical root recorded in the
backup, must not be mixed with stale WAL/SHM files, and must pass `status --json`
before serving. See [`README.md`](README.md) for the backup command and
permission model.

## 8. Verify the scenario

```bash
pixi run python examples/rag_search/verify_knowledge_base.py
# KNOWLEDGE_BASE_OK

pixi run python examples/rag_search/verify_knowledge_interfaces.py
# KNOWLEDGE_INTERFACES_OK

pixi run mojo build examples/rag_search/knowledge_bridge.mojo \
  -o /tmp/ignis-knowledge-bridge
pixi run python examples/rag_search/verify_knowledge_bridge.py \
  /tmp/ignis-knowledge-bridge
# KNOWLEDGE_BRIDGE_OK

pixi run examples-test
```

These are executable checks for the snapshot lifecycle, provenance, zero-hit
identity, incremental and full syncs, rollback, reconfiguration, read-only WAL
visibility, filesystem boundaries, permissions, corrupt/schema failures, CLI
contracts, authenticated HTTP, strict parsing, bounded slow connections,
redacted logs, terminal escaping, and shutdown.

## Secondary teaching scenario

The older `demo.py` scenario isolates one agent turn:

```text
query -> validate -> retrieve once -> emit evidence
      -> close tool authority (`allow_tools=False`)
      -> render only retrieved hits or a no-results response
```

The fixture validates one query, performs one retrieval, records its hits,
disables further tool calls with `allow_tools=False`, and renders either those
hits or a no-results response. It does not index user files or implement the
persistent workflow described above. Its separate verifier is:

```bash
pixi run python examples/rag_search/verify_demo.py
# RAG_SEARCH_EXAMPLE_OK
```
