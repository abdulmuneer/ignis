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
    Kind --> Telemetry["Telemetry sink"]
    Kind --> CustomOp["Custom op (logit/graph)"]
    Tool --> Schema["tools_json schema"]
    Tool --> Exec["execute_tool branch"]
    Backend --> Trait["implement trait Engine"]
    Policy --> Events["tool.* / policy.* events"]
    Telemetry --> Log["append-only events"]
    CustomOp --> Register["@compiler.register kernel"]
    CustomOp --> Seam["SamplingParams.logits_processors"]
```

## Tool Extensions

The model chooses tools from the schema in `tools_json()`. The `ToolCodec`
already decodes any `<tool_call>` into a typed `ToolCall` with EmberJSON, so a new
tool needs only:

1. A schema entry in `tools_json()` (OpenAI function format).
2. An execution branch in `execute_tool` (or a registry).
3. Optional validation / policy.
4. An eval invariant.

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
def execute_tool(name: String, order_id: String) -> String:
    if name == "lookup_return_window":
        return "Order " + order_id + " has 12 days left in its return window."
    ...
```

The model decides when to call it; the harness parses the model's exact bytes,
validates `order_id`, and executes the typed call — no intent heuristic selects
or bypasses it. Arguments are read with `call.arg("order_id")` (EmberJSON), not
substring scanning.

## Policy Extensions

Policy gates run after parsing and before execution, inside `process_turn`. They
must emit enough events to audit both paths. The refund gate is the reference:

```mojo
if call.name == "issue_refund_quote":
    if harness.approved_refund_order != order_id:
        harness.add_event("tool.approval_requested", ...)
        harness.add_event("policy.denied", "reason=requires_exact_confirmation")
        # ... return the approval-required reply, do NOT execute
    harness.add_event("policy.approved", "order_id=" + order_id)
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
        mut self, messages_json: String, tools_json: String, max_new_tokens: Int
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
`SamplingParams(...)`; the example's processor drives the refund tool-name token
logits to `-1e30` so the model is structurally unable to name the gated tool until
the host opens the gate. The same processor can route the logits through a custom
op (`model.execute(logits_buffer, mask_buffer)` + `Buffer.inplace_copy_from`) to
keep a Mojo kernel in the live loop.

**Invariants this extension must keep.**

- It does **not** replace the host gate. Logit suppression enforces a coarse
  structural rule ("no refund tool before any confirmation"); the order-id binding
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
so a fresh process warm-starts instead of re-prefilling. Any timeline change that
alters the rendered bytes for the same entries (a reworded system prompt,
non-deterministic formatting, a timestamp in `content`) silently breaks the
warm-start — correct output, lost reuse. If you extend the timeline or rendering,
keep `sc_session_resume_roundtrip` (save → resume → assert identical render) green;
it is the guard for this invariant.

## Telemetry Extensions

Events are append-only JSONL-style records (`seq`, `session_id`, `kind`,
`details`). Sinks (JSONL, SQLite, OTel) consume them and must not become the
source of session truth. Preserve sequence numbers and kinds.

## Eval Requirements

An extension is complete when it adds a failing-when-broken invariant to the
`assert_retail_invariants`-style checks (and ideally a `FixtureBackend` branch so
it is testable with no model). Examples:

- A tool extension proves its `tool.finished` / typed-call path is exercised.
- A policy extension proves both denial and approval are observable.
- A backend extension proves `model.cache_report` carries real stats.

## Security Notes

Compiled extensions run with Ignis's process permissions — treat them as trusted
code. Do not let an extension execute tools without events, approve a sensitive
action without the exact pending argument, or write generated artifacts into
source-controlled paths by default.
