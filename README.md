# Ignis

A Mojo-native agent harness that shares one runtime with MAX.

Ignis runs the language model **in the same process** as the Mojo agent control
plane. There is no `curl`, no out-of-process `max serve`, and no REST hop for
inference: Mojo embeds CPython via `std.python` and drives MAX's in-process
pipeline through that embedded interpreter. This is the ds4-style "harness and
LLM in one runtime" idea, brought as close to Mojo/MAX as today's toolchain
allows — with one honest caveat about what "shared runtime" means, just below.

The thesis: agentic inference needs a single runtime object that spans
conversation text, tool-call bytes, KV/prefix identity, event logs, and policy —
not a stateless model server behind a REST hop. Mojo is a credible language for
that control plane; MAX is the model-execution substrate underneath it. Ignis is
not a line-by-line port of [`antirez/ds4`](https://github.com/antirez/ds4); the
translation is architectural.

The default model is `Qwen/Qwen3-8B`, loaded and graph-compiled in-process. A
deterministic fixture backend runs the same harness with no model for fast CI.

## What It Does

- Runs the model **in-process** through MAX's `PIPELINE_REGISTRY` pipeline
  (`max_engine.py`), driven from compiled Mojo (`ignis.mojo`).
- Live backends report KV-cache reuse directly from MAX's `num_cached_tokens`;
  deterministic fixture backends label their synthetic counters as
  `source=synthetic_fixture`. Prefix caching is enabled in live runs.
- Lets the **model choose tools** (function schemas in the request; no harness
  keyword pre-decision, no `tool_choice` pinning), keeps the model's **exact
  emitted output bytes** for replay, and parses tool regions with the **EmberJSON**
  library via a typed `ToolCodec`.
- Owns the timeline as a typed `List[SessionEntry]`, with immediately streamed
  append-only JSONL events, non-destructive compaction, and per-turn telemetry.
- **Resumes a conversation across process death** with the model's KV warm: it
  persists the timeline and restores it so the re-rendered prefix matches MAX's
  on-disk KV (`session-save` / `session-resume`). MAX persists KV by token prefix
  but has no notion of a session; the harness supplies a versioned, model-
  fingerprinted binding and requires full saved-page coverage before claiming a
  warm resume.
- Gates the sensitive refund tool behind **exact confirmation bound to the order
  id** (a stray "yes" cannot approve a different action).
- Is generic over the backend via an `Engine` trait: `MaxBackend` (real, in
  process) and `FixtureBackend` (deterministic, model-free) are interchangeable.

## Runtime Shape

```mermaid
flowchart TB
    User(["User turn"]) --> H

    subgraph proc["one OS process — no max serve, no REST hop"]
      direction TB
      H["Ignis harness (Mojo)<br/>timeline · prompt render · telemetry"]
      H -->|"std.python →<br/>messages + tool schemas"| M["MAX pipeline (Python + native kernels)<br/>Qwen/Qwen3-8B · KV prefix cache"]
      M -->|"← generated text +<br/>real num_cached_tokens"| Codec["EmberJSON ToolCodec<br/>exact bytes → typed ToolCall"]
      Codec --> Policy["order-id-bound confirmation gate"]
      Policy --> Tools["tool executor"]
      Tools --> H
    end

    H --> Log[["append-only event log<br/>real cache metrics · replay bytes"]]
```

A tool turn is two in-process model calls: (1) with tool schemas → the model's
tool call; (2) with the tool result → the customer-facing sentence. Prefix
caching makes the shared context cheap across both — both calls are in-process,
so the two-call shape is a turn property, not a transport limitation.

### What "shared runtime" means here

The model runs in the **same OS process** as the harness — that part is real, and
it's the point: no REST hop, no separate `max serve`, and the harness reads MAX's
real `num_cached_tokens` from the in-process runtime. But "shared runtime" today
is **in-process, not pure Mojo**. Ignis embeds a CPython interpreter
(`std.python`) and drives MAX's **Python** pipeline (`max.pipelines`); the real
path is `Mojo → embedded CPython → MAX's Python API → native kernels`, and even
the tokenizer and chat template are a HuggingFace `transformers` object on the
Python side.

This is not a gap waiting to be filled. MAX **deprecated** its Mojo-language
inference and graph APIs in favor of Python (as of 26.x the eager Tensor/Module
API is Modular's primary model-development surface) and keeps Mojo for
**GPU-kernel and custom-op authoring** — so driving MAX's Python pipeline from
embedded CPython is the *supported* high-level path, not a second-best one. A
CPython-free path is not a pending feature; it would mean reimplementing
tokenization, graph construction, sampling, and KV management on MAX's
lower-level Mojo kernel APIs — against Modular's Python-first direction. The
Mojo-native frontier that *is* open runs the other way: compiling agent decisions
into the MAX graph as **Mojo custom ops** (see *Boundaries & open questions*
below).

## Architecture

Mojo owns the session timeline, prompt rendering, tool parsing, policy,
execution, replay, and telemetry; MAX owns model execution, the KV prefix cache,
and generated language.

**Engine trait.** The harness is generic over one backend abstraction, so the
real model and the deterministic test double run identical control-plane logic
(`process_turn[E: Engine]`):

```mojo
trait Engine:
    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult: ...
```

- `MaxBackend` holds the in-process Python engine (`PythonObject`) and calls
  `max_engine.generate_raw`, parsing the result with EmberJSON.
- `FixtureBackend` returns deterministic canned output (explicitly a test double,
  not a claim to be the model) so `make test` is model-free.

**Embedder trait (in-process RAG).** The same pattern covers a *second* MAX
pipeline in the same process: `MaxEmbedder` reaches `max_engine.EmbedEngine`
(MAX's `EMBEDDINGS_GENERATION` task through the same `PIPELINE_REGISTRY` seam),
while Mojo owns the vector index and the SIMD cosine top-k kernel
(`ignis_vec.mojo`). `FixtureEmbedder` produces deterministic vectors so
retrieval behavior is CI-testable with no model. `rag-live` runs the LLM and
the embedding model in one OS process — the `search_docs` tool never leaves it.

**Data model.** The timeline is a real `List[SessionEntry]` (a struct — not
parallel String columns). Core types: `IgnisCore` (session state), `SessionEntry`
(`id`, `parent_id`, `kind`, `role`, `content`, `prompt_visible`, `replay_bytes`),
`EngineResult` (`text` + real token counts, cache provenance, and KV-flush
status), and a typed, EmberJSON-backed `ToolCall`.

**Tool contract.** The model emits a Qwen/Hermes tool call inside its text:

```xml
<tool_call>
{"name": "issue_refund_quote", "arguments": {"order_id": "ORD-1001", "reason": "..."}}
</tool_call>
```

The harness keeps the model's **full exact emitted bytes** in `replay_log`
(`ToolCall.raw` is the exact marked-up region) and parses the inner JSON with
**EmberJSON** via `HermesToolCodec`
— a real parser, not substring scanning. Unterminated or unparseable tool calls
are surfaced as errors and never executed.

**Policy contract.** `issue_refund_quote` is sensitive (it moves money).
Approval primitives are shared by both Mojo entry points in `ignis_policy.mojo`.
Authority is turn-local, single-use, and **bound to the exact pending order id**:
the model proposing the tool
emits `tool.approval_requested` + `policy.denied` (no execution); only an
explicit, negation-guarded confirmation whose `order_id` matches the pending one
yields `policy.approved` and execution. A bare "yes" (e.g. inside "yesterday")
cannot approve, and confirming one order cannot approve another.

**Context contract (L1/L2/L3).** The model-facing context is built as a cache
hierarchy, and — because the harness owns a *literal* KV cache — the tiers obey
one rule: **the resident prompt stays byte-stable; discovery arrives appended.**

- **L1** — the short system prompt + tool schemas, resident every call. Stable
  bytes mean MAX's prefix cache serves them after turn 1 (`cached_tokens`).
- **L2** — curated capability specs (`get_capability_info`): hand-written,
  gotcha-aware English fetched on demand as an appended **tool result** — never
  a prompt or schema mutation, which would invalidate the KV prefix. Each fetch
  is instrumented (`spec.fetched name=… chars=…`), so the event log carries the
  data to promote a hot spec into L1 empirically.
- **L3** — the escape hatch: a raw source tome mined with validated grep tools
  (`examples/api_navigator`, `nav-live` greps the installed `max` package).
  Instrumented as `nav.grep pattern=… matches=…`.

Tool results are **consequence reports**, not echoes: `write_file` returns a
measured line diff plus a MUST FIX parse triage computed from the file the
write actually produced; `read_file` returns numbered, windowed lines.

**Event contract.** Append-only, JSONL-style records. Families:

- `session.*` — creation, entries appended, compaction, resume.
- `turn.*` — turn boundaries.
- `model.cache_report` — `prompt_tokens` / `cached_tokens` / `generated_tokens`
  with explicit provenance: `source=max_num_cached_tokens` for MAX or
  `source=synthetic_fixture` for model-free fixtures.
- `tool.*` — proposed, validated, approval_requested, finished, parse_error,
  diff_report (write consequences).
- `policy.*` — denied, approved, confirmation_received.
- `spec.fetched` / `nav.grep` / `nav.read` / `rag.search` — L2/L3 discovery
  instrumentation (which tier served what, and what missed).
- `telemetry.snapshot` — per-turn counters (cache-hit turns, replay records).

## Requirements

- Mojo 1.0 beta + MAX (the Modular toolchain). The `mojo` on your PATH must be
  this toolchain; a stale `mojo` will not compile the source. Override with
  `make build MOJO=/path/to/.venv/bin/mojo` if needed.
- The [EmberJSON](https://github.com/bgreni/EmberJSON) library — fetched and
  verified at commit `3b6e012eea9056c92d0e2a9e274941fde860d7ce` by `make deps`.
- Model weights for `Qwen/Qwen3-8B` (downloaded by MAX/Hugging Face on first run).

## Dependencies (pinned)

The MAX toolchain is declared and pinned the Mojo-native way, with
[pixi](https://pixi.sh): [`pixi.toml`](pixi.toml) is the manifest (like
`requirements.txt`) and [`pixi.lock`](pixi.lock) pins exact conda builds. It pins
`max` (which bundles the Mojo compiler and the in-process pipeline) to the verified
`26.4.0.dev2026052406` from Modular's channel. The manifest also pins the Python
libraries that this MAX build imports but does not declare itself (the lockfile
is the executable environment contract). In particular, Transformers is held to
4.x: 5.x leaves this MAX build's Pydantic model types unresolved without a
separate PyTorch runtime. The adapter test constructs a real `MAXModelConfig` so
that dependency break cannot hide behind test doubles. EmberJSON is not a conda package in
this project, so the `deps` task separately checks it out at the full immutable
commit `3b6e012eea9056c92d0e2a9e274941fde860d7ce` and verifies a clean tree.

```bash
pixi install        # reproduce the exact conda toolchain from pixi.lock
pixi run test       # all model-free contracts, runnable examples, and eval
pixi run knowledge --help  # durable local document search (no model/network)
pixi run retail-live
```

Both pixi and the Makefile build EmberJSON from the `third_party/` source via
`-I third_party/EmberJSON` (the modular-community `.mojopkg` is rejected by the
1.0-beta compiler). Their shared `deps` logic repairs a clean checkout at the
wrong revision, refuses to overwrite local changes, and verifies the exact commit
before every build. `pixi install && pixi run test` is verified (eval 34/34).

If you are not using pixi (e.g. a uv/pip MAX venv), the `Makefile` is a fallback:
`make deps` git-clones EmberJSON into `third_party/` and passes it via `-I`.
Activate that environment or point both `MOJO` and `PYTHON` at its executables.

## Commands

```bash
make deps            # fetch/repair the exact EmberJSON commit (or: pixi run deps)
make verify-deps     # verify the exact clean checkout without network access
make build           # compile ./ignis (build-and-run, NOT `mojo run`)
make test            # all model-free contracts, examples, and eval
make examples-test   # runnable banking, remote-backend, and RAG examples
make eval            # deterministic behavioral eval suite (no model)
make retail-fixture  # retail scenario, FixtureBackend (no model)
make retail-live     # real in-process Qwen/Qwen3-8B retail scenario
make coding-fixture  # coding scenario, FixtureBackend (no model)
make coding-live     # real in-process Qwen/Qwen3-8B coding scenario
make rag-fixture     # RAG doc-search scenario, FixtureEmbedder (no model)
make rag-live        # real LLM + embedding model in ONE process, Mojo vector index
make nav-fixture     # L3 api-navigator scenario over the fixture tome (no model)
make nav-live        # mine the installed `max` source with validated grep tools
make eval-live       # ACCURACY tier: real model over paraphrase buckets, graded
                     # from typed calls/events; report artifact, never a CI gate
make json-test       # EmberJSON ToolCodec self-tests
make vec-test        # VectorIndex self-tests (SIMD top-k, embed parsing)
make backend-demo    # standalone in-process backend (real model)
make gate-op-demo    # refund gate as a Mojo custom op compiled into a MAX graph
./ignis session-save <dir>     # hold a conversation; persist timeline + KV (GPU)
./ignis session-resume <dir>   # resume that conversation in a fresh process, KV warm (GPU)
```

## Quick Start

Deterministic, no model (fast CI — uses `FixtureBackend`):

```bash
make deps        # or: pixi install
make test
```

`make test` builds `ignis`, runs the codec/vector/adapter/policy checks and three
runnable extension examples, then runs the deterministic behavioral eval. It
asserts the runtime invariants (approval-gated actions, source-labeled cache
reports, write-diff triage, validated tool arguments, answer-only phases, and
non-destructive compaction).

The tracked `Model-free checks` GitHub workflow runs the same `pixi run test` on
an arm64 macOS runner, matching the `osx-arm64` platform in `pixi.lock`. GPU and
model-weight validations remain separate and are listed in
[`docs/gpu-validation.md`](docs/gpu-validation.md).

The deterministic eval grades the **harness** and gates CI. A second tier,
`make eval-live`, grades the **agent**: the real model over paraphrase buckets
(tool selection, gate discipline, retrieval grounding, spec fetching,
off-script safety), scored programmatically from the typed tool calls and
events — no LLM judge. It writes `eval_live_report.json` and always exits 0:
model-dependent accuracy is a measurement, not a build gate.

Use the model-free local document index to search `.md`, `.rst`, and `.txt`
trees without downloading model weights or contacting a network:

```bash
pixi run knowledge index --root ./docs --db ./cache/ignis-knowledge.sqlite3
pixi run knowledge search --root ./docs --db ./cache/ignis-knowledge.sqlite3 \
  "approval policy" --top-k 5
pixi run knowledge status --root ./docs --db ./cache/ignis-knowledge.sqlite3
```

[`rag_search`](examples/rag_search/README.md) persists an SQLite FTS5 index,
applies full or scoped refreshes in one transaction, and returns root-relative
path-and-line citations with a snapshot ID. Search is available through Python,
Mojo, and authenticated loopback-only HTTP; indexing remains a CLI or Python
write operation. The implementation rejects symlink escapes and unsafe paths,
enforces file, corpus, query, and concurrency limits, and never fetches URLs or
executes document content.

Real in-process inference (loads Qwen3-8B in this process; slow on CPU):

```bash
# run with the MAX venv active so the embedded interpreter resolves `max`
make retail-live
```

Both write an append-only event log (default `events.log`).

## Build & implementation notes

Ignis is a **build-and-run** binary, not a `mojo run` target. Under JIT
(`mojo run`) the Mojo runtime creates a Modular `M::Context` whose options
conflict with the one MAX's engine wants, and model init crashes. `mojo build`
→ run the binary works; the `Makefile` always builds first.

Hard-won specifics for anyone building on this toolchain (Mojo 1.0 beta +
MAX 26.4 dev):

- **Drive MAX in-process via `PIPELINE_REGISTRY` + `generate_async`**, not the
  high-level `max.entrypoints.llm.LLM`. The latter spawns a model-worker
  subprocess (`multiprocessing` "spawn") that has no re-runnable `__main__`
  inside Mojo's embedded interpreter and fails to bootstrap.
- **`num_cached_tokens` is page-granular.** KV reuse is reported in multiples of
  the KV-cache page size (128 here), so `cached_tokens` is a floor-to-page of the
  shared prefix and is always `<= prompt_tokens` — report it as-is, don't round
  up to imply more reuse.
- **EmberJSON on this dev build:** `parse` and value access work, but the
  `to_string`/serializer does **not** compile — keep the original parsed
  substring and re-`parse` it rather than re-serializing. `Object`/`Value` are
  not `ImplicitlyCopyable` (borrow with `ref`), and `.string()`/`.int()` return
  library types (coerce with `String(...)` / `Int(...)`).
- **Mojo 1.0 beta:** `fn` is removed — `def` is the only function keyword (traits,
  generics `def f[T: Trait]`, and compile-time params still work). Python interop
  is `from std.python import ...`. `List` is not implicitly copyable (`.copy()`,
  or transfer with `^`).
- **Internal-API dependency surface.** Ignis pins to MAX *internal* Python modules
  (`max.pipelines.lib.*`, `max.pipelines.modeling.*`) to use the inline
  `PIPELINE_REGISTRY` path and dodge `max.entrypoints.llm.LLM`'s worker subprocess
  (above). Those internal paths churn faster than the public `LLM`/REST surface, so
  they are deliberately confined to one file (`max_engine.py`) — a MAX bump breaks
  in exactly one place — and the toolchain is hard-pinned via `pixi.lock`.

## The Retail Example

1. Customer asks for order status → the model calls `get_order_status` → Ignis
   executes it and the model writes the status reply.
2. Customer asks for a refund → the model calls `issue_refund_quote` → Ignis
   **denies** until exact confirmation.
3. A negative-control turn containing "yesterday" must **not** approve.
4. Customer confirms → Ignis approves (order id matched) and executes the quote.

See [examples/retail_recovery/README.md](examples/retail_recovery/README.md). A
second example, [examples/coding_agent/README.md](examples/coding_agent/README.md),
runs a live in-process coding task (implement a function until real tests pass). A
third, [examples/graph_policy_gate/README.md](examples/graph_policy_gate/README.md),
compiles the refund gate into the MAX graph as a Mojo custom op and enforces it
inside a live in-process Qwen3 via `SamplingParams.logits_processors` — the
Mojo-native frontier, built and verified. A fourth,
[grammar policy gate](examples/grammar_policy_gate/README.md), constrains
decoding with MAX's llguidance grammar before host validation (GPU-only). A
fifth, [examples/api_navigator/README.md](examples/api_navigator/README.md),
is the context hierarchy's L3 escape hatch: the agent answers API questions by
grepping a raw source tome — live, the installed `max` package itself — through
validated, read-only tools. Three focused, model-free extensions are also
directly runnable: the [banking approval agent](examples/banking_agent/README.md),
[durable local knowledge search tool](examples/rag_search/README.md), and
[OpenAI-compatible remote backend](examples/custom_backend/README.md). Run all
three, including their negative controls and real Mojo/Python boundaries, with
`make examples-test`.

## Layout

```text
ignis.mojo          in-process harness (timeline, Engine trait, policy, CLI)
max_engine.py       in-process MAX inference core (PIPELINE_REGISTRY + generate_async,
                    incl. EmbedEngine: the EMBEDDINGS_GENERATION pipeline)
ignis_json.mojo     typed ToolCall + ToolCodec trait, backed by EmberJSON
ignis_policy.mojo   shared turn-local authority and exact-confirmation primitives
ignis_vec.mojo      Mojo-owned vector index: Embedder trait, SIMD cosine top-k
max_backend.mojo    standalone in-process backend (real model)
scripts/verify_max_engine_adapter.py  model-free Python/MAX seam contracts
docs/extensions.md  how to add tools, policies, backends, specs, and custom ops
examples/           retail_recovery, coding_agent (live in-process),
                    api_navigator (L3: grep a raw source tome via validated tools),
                    graph_policy_gate (policy as a Mojo custom op + live logit enforcement),
                    grammar_policy_gate (grammar-constrained policy, GPU),
                    banking_agent, custom_backend,
                    rag_search (durable local search + runnable fixture)
```

## Extending

See [docs/extensions.md](docs/extensions.md) for how to add a tool, a policy
gate, or an `Engine` backend while preserving the typed `ToolCall`, the policy
gate, and the append-only event log.

## Limitations

- **Standalone speculative decoding remains opt-in pending a post-change GPU
  rerun.** `IGNIS_DRAFT_MODEL=Qwen/Qwen3-0.6B` enables a two-token draft.
  The pinned MAX build needs three correctness backports and one guarded
  D2H batching candidate: Ignis queues its small speculative outputs into
  reusable pinned buffers and waits on one stream event instead of issuing four
  device-backed `to_numpy()` operations. For `retail-live`,
  `IGNIS_GREEDY=1` coherently selects deterministic request sampling and MAX's
  greedy verifier, avoiding the residual path's `K x batch x vocabulary`
  draft-logit retention; stochastic generation keeps distribution-preserving
  residual rejection. The historical
  pre-change H100 result was 141.6 tok/s versus a 165.7 tok/s default baseline,
  but that comparison also gave plain decoding ten steps per pipeline call
  while speculative decoding was forced to one cycle, so it did not isolate
  “host overhead.” Re-run `scripts/bench_speculative.py`, which now reports matched
  one-step controls, default scheduling, internal acceptance, exact greedy-token
  equivalence, and fixed-length decode. Its residual row is explicitly a legacy
  implementation-cost control, not a semantically matched greedy result. Set
  `IGNIS_SPEC_PINNED_D2H=0` or pass `--legacy-d2h` to the benchmark for an A/B
  control. Speculative mode keeps real
  `num_cached_tokens` telemetry and prefix caching, but forfeits the tiered
  disk-KV connector (incompatible connector requirements). MTP-proper
  (DeepSeek-style multi-token-prediction heads) is registered in this build only
  for DeepSeekV3-class checkpoints — out of reach on this hardware.
- **Durable session resume — the original path was validated on H100.** Not just the
  KV *primitive* (`scripts/verify_kv_warmstart.py` re-sends one prompt twice and
  hits disk on run 2), but a conversation **resumed across process death**:
  `./ignis session-save <dir>` holds a conversation and persists the timeline; a
  separate `./ignis session-resume <dir>` restores it and continues, with the
  full KV pages of the restored prefix served from on-disk KV — `SESSION_RESUME_OK
  kv_warmstart_tokens=1152` (9 KV pages, 127 MB on disk, a fresh process, no
  replay). Since that run, acceptance was tightened to require a content-bound
  runtime fingerprint and complete coverage of all cacheable full pages; that
  stricter end-to-end path still needs a fresh GPU rerun. Its harness and decision
  branches have model-free CI (`sc_session_resume_roundtrip`, eval 34/34).
  Fingerprinting reads each weight shard on save and resume so same-sized local
  replacement bytes cannot inherit stale KV. Use the **regular**
  tiered connector + `max_engine.py`'s post-generation flush — `use_debug_tiered_mode`
  selects a connector whose disk tier lacks `wait_for_writes`, so the flush no-ops
  and nothing is written. **GPU-gated**; on CPU Ignis logs and falls back to the
  in-process prefix cache; `session-save` refuses to claim a durable checkpoint
  there. The three `TieredConnector` workarounds live in
  `_generate_async` (`max_engine.py`), each commented at the call site. The
  reproducible GPU commands and claim boundaries are recorded in
  [`docs/gpu-validation.md`](docs/gpu-validation.md).

## Boundaries & open questions

- "Shared runtime" is in-process (same OS process) but **not pure Mojo**, and that
  is not a temporary gap. MAX **deprecated** its Mojo-language inference and graph
  APIs in favor of Python (as of 26.x the eager Tensor/Module API is Modular's
  primary model-development surface) and keeps Mojo for kernels/custom ops, so
  Ignis drives MAX's Python pipeline through embedded CPython (`Mojo → CPython →
  MAX Python API → native kernels`). A CPython-free path would mean reimplementing
  tokenization, graph construction, sampling, and KV management on MAX's
  lower-level Mojo kernel APIs (there is no Mojo HF tokenizer) — against Modular's
  Python-first direction, not a feature to wait for.
- **Earning the in-process architecture.** Much of what Ignis does today —
  prefix-cache reuse, model-chosen tools, two-call tool turns, even reading
  `num_cached_tokens` (which `max serve` also reports as OpenAI
  `usage.prompt_tokens_details.cached_tokens`) — is reachable over a REST
  `max serve` endpoint too. The properties that *require* one process are the open
  ones: durable session resume, a boundary-free data path (no per-turn JSON
  re-serialize + re-tokenize), and logit/token-level control. Ignis now delivers
  durable session resume (below) — a conversation continued in a fresh process
  with the model's KV warm, which a stateless REST server cannot offer;
  **logit-level control** — the refund gate
  enforced inside live generation via `SamplingParams.logits_processors`
  ([`examples/graph_policy_gate`](examples/graph_policy_gate/README.md), verified
  with a real in-process Qwen3); and shrinks the boundary in the engine — one
  render+tokenize per call (the prompt is pre-tokenized once and reused, and the
  count is now tools-aware) plus token-level early-stop on `</tool_call>`. Still
  open: the Mojo↔Python JSON marshaling itself, and fusing custom ops into MAX's
  own sampler subgraph.
- **Mojo custom ops in the inference hot path — built and verified.** Compiling an
  agent decision into the MAX graph as a Mojo custom op (`@compiler.register` /
  `ops.custom` / `custom_extensions`) is Mojo doing work in the inference hot path,
  in-process, that no REST client can do. Ignis now does this for the refund gate
  in [`examples/graph_policy_gate`](examples/graph_policy_gate/README.md): a
  `gated_logits` custom op (authored in **`def`, not `fn`** — `fn` is removed and
  `def` carries its strict semantics) compiles into a MAX graph and enforces the
  policy as a graph node (`make gate-op-demo`, 4/4), and — via MAX's
  `SamplingParams.logits_processors` seam — runs on a **live in-process Qwen3's
  logits at every decode step**, suppressing the known refund-name tokenizations until the
  gate opens (`verify_live_gate.py` → `LIVE_GATE_OK`). Its kernel imports resolve
  from `extensibility` + `std.gpu.host` + `std.utils.index` on this build. Honest
  caveat: the live enforcement is naive token-id
  suppression, not airtight grammar-constrained decoding; the host's exact-name
  validator + order-id gate stay authoritative. Still open: fusing the op as a node
  **inside** MAX's own sampler subgraph (no per-step Python callback).
- **Durable session resume — the one capability MAX does not already give you.**
  MAX's `tiered` connector persists KV blocks to disk keyed by token-prefix hash, but
  MAX has no notion of a conversation: it won't store your history and doesn't know a
  new process is "the same session." Ignis supplies that binding — it persists the
  timeline and re-renders it to the **byte-identical** token prefix the on-disk KV was
  keyed on, so a fresh process restores the conversation's full cache pages instead
  of re-prefilling them (a sub-page tail may still be computed).
  That binding is the novel slice; the mechanics, telemetry, GPU-gating, and CI guard
  are under *Limitations* above.
- The retail tools and results are illustrative; the harness layer (timeline,
  policy, replay, metrics) is the substance.
- Confirmation intent is a coarse keyword signal; the real safety is the
  order-id-bound approval. A model/classifier confirmation is future work.
