# Extension Guide

Extensions are source-level Mojo additions that preserve Ignis's contracts:
typed tool calls, append-only events, real cache metrics, and visible policy
decisions.

> The rule: extensions may add behavior, but must not bypass the typed
> `ToolCall`, the policy gate, or the append-only event log.

## Extension Points

```mermaid
flowchart TB
    Author["Extension author"] --> Kind["Choose extension type"]
    Kind --> Tool["Tool"]
    Kind --> Policy["Policy gate"]
    Kind --> Backend["Engine backend"]
    Kind --> Embed["Embedder / retrieval"]
    Kind --> Tier["Context tier (L2 spec / L3 tome)"]
    Kind --> Telemetry["Telemetry sink"]
    Kind --> CustomOp["Custom op (logit/graph)"]
    Tool --> Schema["tools_json schema"]
    Tool --> Exec["execute_tool branch"]
    Tier --> Spec["capability_spec entry"]
    Tier --> Tome["validated grep/read tools"]
    Backend --> Trait["implement trait Engine"]
    Embed --> ETrait["implement trait Embedder"]
    Embed --> Index["Mojo VectorIndex (SIMD top-k)"]
    Policy --> Events["tool.* / policy.* events"]
    Telemetry --> Log["append-only events"]
    CustomOp --> Register["@compiler.register kernel"]
    CustomOp --> Seam["SamplingParams.logits_processors"]
```

## Runnable Reference Extensions

Three runnable reference extensions have regression tests:

- [`banking_agent`](../examples/banking_agent/README.md) implements a typed
  transfer invocation, a full-action-bound single-use approval grant, and a
  deterministic ledger. Its negative controls cover destination and amount
  retargeting, cancellation, malformed calls, and grant reuse.
- [`custom_backend`](../examples/custom_backend/README.md) implements the actual
  `Engine` trait over an OpenAI-compatible endpoint. A recorded transport makes
  schema suppression, exact tool bytes, cache provenance, and failure behavior
  testable without a server or API key.
- [`rag_search`](../examples/rag_search/README.md) provides persistent offline
  document search with SQLite FTS5 indexing, transactional full and scoped
  refreshes, and path-and-line citations. Its CLI indexes and queries the
  corpus; Python and Mojo expose read-only search, and the optional HTTP adapter
  binds only to loopback and requires a bearer token. The in-memory fixture
  tests ranking and runs its answer step with `allow_tools=False`.

Run all three from the repository root:

```bash
make examples-test
# or: pixi run examples-test
```

Each README also gives the individual command and expected success marker.

## Tool Extensions

The model chooses tools from the schema in `tools_json()`. The `ToolCodec`
decodes a `<tool_call>` envelope with EmberJSON, but decoding is not authority:
each domain must lower it into a verified invocation before dispatch. A new tool
needs:

1. A schema entry in `tools_json()` (OpenAI function format).
2. Required-argument and semantic validation that constructs a verified
   invocation (`RetailInvocation` is the reference).
3. An exhaustive execution branch that rejects unverified/unknown values.
4. Policy where the action is consequential.
5. An eval invariant, including schema/dispatcher drift and malformed inputs.

### Example: `lookup_return_window`

Add the schema:

```mojo
'{"type":"function","function":{"name":"lookup_return_window",'
+ '"description":"Days remaining in the return window for an order.",'
+ '"parameters":{"type":"object","properties":{"order_id":{"type":"string"}},'
+ '"required":["order_id"]}}}'
```

Execute it:

```mojo
struct ReturnWindowInvocation(Movable):
    var order_id: String

    def __init__(out self, order_id: String):
        self.order_id = order_id

def verify_return_window(call: ToolCall) raises -> ReturnWindowInvocation:
    if call.name != "lookup_return_window" or not call.has_arg("order_id"):
        raise Error("invalid return-window invocation")
    return ReturnWindowInvocation(call.arg("order_id"))

def execute_return_window(invocation: ReturnWindowInvocation) -> String:
    return "Order " + invocation.order_id + " has 12 days left."
```

The model decides when to call it; the harness parses the model's exact bytes,
validates `order_id`, and executes the typed call — no intent heuristic selects
or bypasses it. Arguments are read with `call.arg("order_id")` (EmberJSON), not
substring scanning; integer JSON arguments (e.g. `{"start": 12}`) are coerced to
decimal strings by `arg()`.

**The tool-result contract: report consequences, deterministically.** A tool
result is everything the model knows about what just happened, so the
bread-and-butter tools return engineered reports, not echoes: `write_file`
returns a *measured* line diff plus a parse triage (`MUST FIX` leads the report
when the written file no longer parses — computed by re-parsing the actual
file, never from intent) and emits `tool.diff_report path=… added=… removed=…
parse=ok|fail`; `read_file` returns numbered lines, windowed with honest counts
for long files. Two rules for any new tool result:

1. **Deterministic bytes.** No timestamps, no unsorted output, no
   machine-specific paths — prompt-visible entries must re-render
   byte-identically or durable-session resume silently loses its KV warm-start.
2. **Validate model-controlled arguments.** Anything that reaches the
   filesystem or a shell passes an allowlist validator first (`safe_rel_path`,
   `safe_grep_pattern`), refuses with `tool.validation_failed` plus a
   self-correction message, and carries a failing-when-broken eval scenario
   (`sc_unsafe_write_path_rejected`, `sc_nav_injection_rejected`).

## Policy Extensions

Policy gates run after verification and before execution. Shared authority
primitives live in `ignis_policy.mojo`, so the main harness and standalone
backend cannot drift. The refund gate uses a turn-local, single-use grant:

```mojo
var confirmation_attempt = is_confirmation(user_text)
var cancelled = is_cancellation(user_text)
var grant = begin_refund_turn(user_text, pending_order)

if invocation.name == "issue_refund_quote":
    if not grant.consume(refund_action_key(invocation.order_id)):
        # emit approval_requested + policy.denied; never execute
        ...
```

Good policy candidates: money-impacting actions, workspace writes, network access,
destructive shell commands. Bind approval to the exact critical argument (here the
`order_id`) so a generic "yes" cannot approve a different action.

## Backend Extensions (the `Engine` trait)

A backend changes how model requests are executed while keeping the harness
identical. Implement the trait:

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

Existing backends:

- `MaxBackend` — real in-process MAX model (`std.python` → `max_engine`): same OS
  process, but via an embedded CPython interpreter driving MAX's Python pipeline,
  not pure Mojo (the supported path — MAX deprecated its Mojo inference API in
  favor of Python, keeping Mojo for kernels/custom ops).
- `FixtureBackend` — deterministic test double (no model), used by `make test`.

A new backend (e.g. a different model, a quantized variant, or a remote engine)
just needs to return an `EngineResult` with real token stats. `process_turn[E:
Engine]` is generic, so nothing else changes.

**Engine-level option — speculative decoding.** `MaxBackend`'s engine accepts a
`draft_model` (env `IGNIS_DRAFT_MODEL` on live runs): MAX's standalone
speculative decoding, where the draft proposes tokens and the target verifies
them in one pass. It needs three correctness backports plus a guarded grouped
pinned-D2H candidate for MAX 26.4 (applied automatically; see
`_patch_speculative_support` in `max_engine.py`). On `retail-live`,
`IGNIS_GREEDY=1` pairs deterministic request sampling with greedy verification;
otherwise residual rejection preserves stochastic semantics. The historical
H100 run predated the D2H change and used an unmatched scheduler baseline, so
rerun `scripts/bench_speculative.py` before enabling. Spec mode keeps real
`num_cached_tokens` telemetry but forfeits the tiered disk-KV connector.

## Embedder / Retrieval Extensions (the second in-process pipeline)

The in-process RAG path mirrors the `Engine` pattern with a second trait
(`ignis_vec.mojo`):

```mojo
trait Embedder:
    def embed(mut self, text: String) raises -> List[Float32]: ...
    def embed_many(mut self, texts: List[String]) raises -> EmbeddingBatch: ...
```

- `MaxEmbedder` (in `ignis.mojo`) bridges to `max_engine.EmbedEngine`, a real MAX
  embeddings pipeline retrieved through the same seam as the LLM —
  `PIPELINE_REGISTRY.retrieve(config, task=PipelineTask.EMBEDDINGS_GENERATION)` —
  so the embedding model shares the OS process with the LLM and the harness
  (verified: both pipelines coexist with no context conflict).
- Corpus construction uses one `embed_many` MAX batch and the full-precision
  compatibility response, rather than one event loop/JSON round-trip per row.
- `FixtureEmbedder` produces deterministic keyword-feature vectors so retrieval
  behavior runs in model-free CI (`sc_rag_*` eval scenarios).
- **Mojo owns the index**: `VectorIndex` stores vectors in a flat `Float32`
  buffer and ranks with a SIMD dot-product top-k kernel (`make vec-test` runs its
  self-tests). Vectors are L2-normalized at the Python boundary (`embed_raw`), so
  the Mojo dot product **is** cosine similarity — keep that invariant if you swap
  embedding models (MAX's pooled embeddings are NOT unit vectors).

To extend: swap the embedding model via `IGNIS_EMBED_MODEL` (any registered
`EMBEDDINGS_GENERATION` architecture — `sentence-transformers/all-mpnet-base-v2`,
`Qwen/Qwen3-Embedding-0.6B/4B/8B`), replace the corpus in `rag_corpus_*()`, or
implement `Embedder` for a different vector source. A retrieval extension is
complete when a crafted query's expected top doc is pinned in a model-free eval
scenario (see `sc_rag_fixture_ranking`) and the `rag.search` event carries the
real hit ids and scores.

## Context-Tier Extensions (L2 specs and L3 tomes)

Model-facing context is a cache hierarchy — L1 is the short resident system
prompt + tool schemas; L2 is curated knowledge fetched on demand; L3 is a raw
escape-hatch corpus — and because Ignis owns a **literal** KV cache, one rule
governs every tier extension:

> **The resident prefix stays byte-stable; discovery arrives appended.**
> Tool schemas render into the chat template's system block (the FRONT of the
> token prefix), so mutating the schema set or system prompt mid-session
> invalidates MAX's KV prefix from that point on — silently, visible only as
> `cached_tokens` collapsing in `model.cache_report`. A fetched spec or grep
> result arrives as an appended tool-result entry; the prefix never moves.

**Adding an L2 spec** (`get_capability_info`): add an entry to
`capability_spec()` (curated, gotcha-aware English — the canonical recipe, not
signatures), list its name in the tool description and the system-prompt
signpost, and keep the text deterministic. Every fetch emits
`spec.fetched name=… chars=…` and unknown names return the spec catalog to the
model (an auditable, self-correcting miss). Counting `spec.fetched` frequency
per session against the spec's token cost is the data for promoting a hot spec
into L1 — make placement decisions from the event log, not taste.

**Adding an L3 tome** (`examples/api_navigator`): point the validated grep/read
tools (`grep_api`, `read_api_lines`) at a raw source tree (`IGNIS_API_ROOT`;
the live default is the installed `max` package) and write the SKILL — a ~10
line system prompt describing the tree's shape and the mining recipe. Searches
are instrumented (`nav.grep pattern=… matches=…`); reads are line-capped. The
results must stay deterministic (the grep pipes through `LC_ALL=C sort`), and
the pattern/path validators are non-negotiable (see the tool-result contract
above).

**Expressive substrates — the line to hold.** A Shortcut-style `execute_code`
tool maximizes expressivity but dissolves Ignis's enforcement: the logit and
grammar gates bind to *tool names*, and code can effect a refund a hundred ways,
none of them named. If you ever add a code substrate, hold this line: **code may
observe; only typed tools may act.** A read-only compute/query tool cannot
violate a policy gate because it cannot act, so enforcement is unaffected — but
"read-only" must be enforced by what the exposed functions can reach, not by
trust: in-process CPython via `std.python` is **not** a sandbox. Consequential
writes stay on named, enumerable, gated tools.

## Custom Op Extensions (the Mojo-native frontier)

This is the one extension type where Mojo does work *in the inference hot path*,
in-process, that a REST client cannot. A worked, **verified** example lives in
[`examples/graph_policy_gate`](../examples/graph_policy_gate/README.md); read it
before writing your own. Two layers:

1. **Author a Mojo custom op.** `@compiler.register("name")` on a struct with a
   `@staticmethod def execute[target: StaticString](output: OutputTensor, ...,
   ctx: DeviceContext) raises:`. It is **`def`, not `fn`** (`fn` is removed in 1.0
   beta; `def` carries the strict semantics). On this toolchain the kernel imports
   are `from extensibility import InputTensor, OutputTensor, foreach`,
   `from std.gpu.host import DeviceContext`, `from std.utils.index import IndexList`
   (the docs' `max.tensor` / `runtime.asyncrt` / `utils.index` do **not** resolve),
   and `InputTensor[dtype=…, rank=…, ...]` needs the trailing `...` to unbind
   `static_spec`.

2. **Run it in a graph.** Python side: `Graph(..., custom_extensions=[kernels_dir])`,
   `ops.custom(name=…, device=…, values=…, out_types=…)[0].tensor`,
   `InferenceSession().load(graph)`, `model.execute(*buffers) -> list[Buffer]`.
   Device tensors are `max.driver.Buffer` (`Buffer.from_numpy`, `.to_numpy()`);
   there is no `max.driver.Tensor`.

**Enforcing a policy during live generation.** MAX exposes a per-request seam,
`SamplingParams.logits_processors: Sequence[Callable[[ProcessorInputs], None]]`.
Each processor gets `inputs.logits` (a `max.driver.Buffer`, shape `(N, vocab)`)
every decode step and mutates it in place via the numpy view
(`inputs.logits.to_numpy()[...] = value` — indexing the Buffer directly raises
"unsupported index type"). `max_engine.py` threads a `suppress_refund` flag into
`SamplingParams(...)`; the example's processor drives known refund tool-name token
logits to `-1e30`, suppressing those tokenizations until the host opens the gate.
This is defense in depth, not structural grammar enforcement. The same processor can route the logits through a custom
op (`model.execute(logits_buffer, mask_buffer)` + `Buffer.inplace_copy_from`) to
keep a Mojo kernel in the live loop.

**Invariants this extension must keep.**

- It does **not** replace the host gate. Logit suppression adds a coarse sampling
  constraint over known tokenizations ("discourage the refund name before confirmation"); the order-id binding
  stays in the host policy (it needs the order id the model names, which is
  post-hoc). The exact-name tool validator remains authoritative.
- Be honest about completeness. Token-id suppression must cover case/separator
  variants of the name (uppercase `REFUND` tokenizes to different ids than
  lowercase), and even then it blocks the name's tokenizations, **not** every
  byte-equivalent path. Airtight enforcement needs grammar/FSM-constrained decoding;
  say so where you claim it.
- Everything else holds: the model still chooses tools, the model's exact bytes are
  still parsed by EmberJSON, and policy/tool events are still emitted.

Verify with `make gate-op-demo` (op compiled into a graph, no model) and
`examples/graph_policy_gate/verify_live_gate.py` (op/processor on a real
in-process Qwen3).

## Context / Timeline Extensions

Append `SessionEntry` values and choose `prompt_visible` explicitly:

```mojo
_ = harness.append_entry(kind, role, content, prompt_visible=True, replay_bytes="")
```

Prompt-visible entries are rendered into the model context; runtime-only state
(cache stats, telemetry, replay bytes) stays in events / `replay_log` and out of
the model-visible bytes.

**Preserve the byte-identical re-render invariant.** Durable session resume
(`save_session` / `resume_session`, `./ignis session-save|session-resume`) works
because `render_messages()` is a pure function of the prompt-visible entries: a
restored timeline reproduces the exact token prefix MAX's on-disk KV was keyed on,
so a fresh process restores its cacheable full pages instead of re-prefilling them.
Any timeline change that
alters the rendered bytes for the same entries (a reworded system prompt,
non-deterministic formatting, a timestamp in `content`) silently breaks the
warm-start — correct output, lost reuse. If you extend the timeline or rendering,
keep `sc_session_resume_roundtrip` (save → resume → assert identical render) green;
it is the guard for this invariant.

## Telemetry Extensions

Events are append-only JSONL records (`seq`, `session_id`, `kind`, `details`).
`attach_event_log` streams each event as it occurs; sequence numbers continue
across process resume from versioned session metadata. Sink failure makes a
checkpoint fail closed. Sinks (JSONL, SQLite, OTel) consume events and must not
become the source of session truth.

## Eval Requirements

An extension is complete when it adds a failing-when-broken invariant to the
`assert_retail_invariants`-style checks (and ideally a `FixtureBackend` branch so
it is testable with no model). Examples:

- A tool extension proves its `tool.finished` / typed-call path is exercised.
- A policy extension proves both denial and approval are observable.
- A backend extension proves `model.cache_report` carries real stats.
- A context-tier extension proves the fetch is instrumented (`spec.fetched` /
  `nav.grep`) and its validators refuse unsafe input.

The deterministic eval gates CI and grades the **harness**. If an extension
changes model-facing behavior (a new tool, a reworded prompt, a new spec), also
add cases to the **accuracy tier** — `./ignis eval-live` — which grades the real
model over paraphrase buckets, scored programmatically from typed calls and
events (no LLM judge). It writes `eval_live_report.json` and always exits 0:
model-dependent accuracy is a measurement to track, not a build gate.

## Security Notes

Compiled extensions run with Ignis's process permissions — treat them as trusted
code. Do not let an extension execute tools without events, approve a sensitive
action without the exact pending argument, or write generated artifacts into
source-controlled paths by default.
