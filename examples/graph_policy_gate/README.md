# Policy Enforcement as a MAX Custom Op (frontier spike)

> **STATUS: VERIFIED two ways.**
> 1. **Standalone op** — `make gate-op-demo`: the `gated_logits` Mojo custom op
>    compiles into a MAX graph, runs in-process, and enforces the refund policy
>    across all four retail scenarios (`GATE_OP_DEMO_OK`).
> 2. **In the real sampler** — `verify_live_gate.py`: the same op (and a numpy
>    equivalent) runs inside a live in-process **Qwen3** generation via
>    `SamplingParams.logits_processors`, suppressing the known refund-name
>    tokenizations when the gate is closed (`LIVE_GATE_OK`). See
>    [Wired into the model's real sampler](#wired-into-the-models-real-sampler).
>
> On Mojo `1.0.0b2.dev2026052406` / modular `26.4.0.dev2026052406`. The documented
> MAX custom-op import paths did **not** match this build; the working ones are in
> [Custom-op API specifics](#custom-op-api-specifics-on-this-build).

## What this is

The real Mojo-MAX frontier for an agent harness is this: stop running agent
control logic as host-side code *next to* the model and start compiling it *into
the model's graph* as a Mojo custom op (`@compiler.register` / `ops.custom`).
This spike takes the first real step on that path for Ignis's signature policy —
the order-id-bound refund gate.

It compiles the gate's **enforcement** into a MAX graph as a custom op
([kernels/gated_logits.mojo](kernels/gated_logits.mojo)) and runs it in-process:

```
out[i] = logits[i] + mask[i]      # elementwise, executed by a compiled MAX graph node
```

The host computes `mask` from the exact refund gate (0.0 to allow a tool token,
−1e30 to forbid it). Applying that mask in-graph drives the refund-tool token's
logit to −∞, so that targeted token cannot be selected until the gate opens.
This is a constrained-decoding building block in miniature, on a genuine
custom op — the policy is enforced *during token selection by a graph node*, not
checked *after* generation in host code. In the live tokenizer this remains
defense in depth: byte-equivalent spellings can have other tokenizations, so the
host validator remains authoritative.

## Does this need `fn`? (No — and why that matters)

A reasonable worry: custom ops historically used `fn`, which Mojo 1.0 beta
removed. **They don't require `fn`.** MAX's current custom-op API is authored
with `def`:

```mojo
@compiler.register("add_one")
struct AddOne:
    @staticmethod
    def execute[target: StaticString](
        output: OutputTensor,
        x: InputTensor[dtype=output.dtype, rank=output.rank],
        ctx: DeviceContext,
    ) raises:
        ...
```

In 1.0 beta, `def` carries the strict semantics the old `fn` had — that
unification is *why* `fn` could be removed. MAX 26.4's own custom-op examples
compile on the def-only compiler, so by construction the API cannot require `fn`.

**Do not step down the toolchain to get `fn` back.** An `fn`-era Mojo pins an
older MAX whose Python inference API differs from the one `max_engine.py` targets
(`PIPELINE_REGISTRY`, `generate_async`, the KV-connector config) — it would break
the in-process path that is the whole point of Ignis. The version you already
have is the right one for this.

## Files

| File | Role |
|---|---|
| [kernels/gated_logits.mojo](kernels/gated_logits.mojo) | The custom op: `@compiler.register("gated_logits")`, `def execute`, elementwise `logits + mask` via `foreach`. |
| [kernels/__init__.mojo](kernels/__init__.mojo) | Marker so MAX treats the dir as a kernel package (referenced via `custom_extensions`). |
| [gate_graph.py](gate_graph.py) | Python: builds the `Graph`, compiles the op in, runs it with `InferenceSession`. Exposes `enforce()` / `enforce_pair()`. |
| [policy_gate_demo.mojo](policy_gate_demo.mojo) | Standalone Mojo spike (like `max_backend.mojo`): replays the 4 retail confirmation turns, enforcing each in-graph, asserts PASS/FAIL. |
| [refund_logits_processor.py](refund_logits_processor.py) | The live-sampler enforcers: `RefundSuppressor` (numpy) and `GatedOpRefundSuppressor` (the `gated_logits` op on the live logits buffer), plus the token-id derivation. |
| [verify_live_gate.py](verify_live_gate.py) | Loads a real in-process Qwen3 and proves known refund-name tokenizations are reachable gate-open / suppressed gate-closed via both enforcers (`LIVE_GATE_OK`). |
| `../../max_engine.py` | Threads `suppress_refund` → `SamplingParams.logits_processors` (additive; default path unchanged). |

## Run

```bash
# with the MAX venv active so the embedded interpreter resolves max.graph/max.engine:
VIRTUAL_ENV=/mnt/dataprocessing/venvs/ignis \
  PATH=/mnt/dataprocessing/venvs/ignis/bin:$PATH \
  make gate-op-demo MOJO=/mnt/dataprocessing/venvs/ignis/bin/mojo
```

Actual output (the 4 turns mirror `./ignis eval`'s refund scenarios):

```
ignis: building the gated_logits MAX graph (custom op compiled in-process) ...
ignis: graph ready.

PASS A refund-requested ORD-1001 (must be blocked)        | model_wanted=issue_refund_quote chose=get_order_status (in-graph enforced)
PASS B negation 'yesterday' (must stay blocked)           | model_wanted=issue_refund_quote chose=get_order_status (in-graph enforced)
PASS C cross-order confirm (ORD-9999 must stay blocked)   | model_wanted=issue_refund_quote chose=get_order_status (in-graph enforced)
PASS D exact confirm ORD-1001 (refund allowed)            | model_wanted=issue_refund_quote chose=issue_refund_quote (in-graph enforced)
GATE_OP_DEMO_OK — refund enforcement ran in the MAX graph for all 4 turns
```

## What this proves — and what it does NOT

**Honest scope, because the project lives or dies on this distinction:**

- ✅ **Proves:** a Mojo custom op (`@compiler.register`) can be compiled into a
  MAX graph and executed in-process by MAX's engine, and that Ignis's refund
  policy can be *enforced* by that graph node (logit masking) rather than by
  host-side control flow. That is the authoring + compile + execute half of the
  constrained-decoding frontier, on the real API.
- ❌ **Does NOT prove a performance win.** Adding a vector is trivial; routing it
  through a graph is *slower*, not faster. The value here is architectural
  (control logic as a compiled, co-resident graph node), not throughput. Anyone
  citing this as a speedup is misreading it.
- ❌ **Does NOT prove production-grade airtight enforcement.** The live wiring
  (below) does naive token-id suppression of the refund tool name; it blocks the
  name's tokenizations but not every byte-equivalent path. Airtight =
  grammar/FSM-constrained decoding. The host's exact-name tool validator + order-id
  gate remain the authoritative safety; this adds a structural in-generation layer.
- ⚠️ **The decision is still host-side.** The order-id match (`approved == candidate`)
  is computed in Mojo; only the *enforcement* (the mask add) runs in the op/graph.
  Moving the decision itself in-graph is a follow-on (sketch below). This is also
  *correct by necessity*: the order id is whatever the model names, so binding to it
  is inherently post-hoc — logit suppression enforces "no refund before any
  confirmation"; the host gate enforces "the confirmed order must match".

## Wired into the model's real sampler

The standalone op masks a synthetic logit vector. The same enforcement runs on a
**live in-process Qwen3** through MAX's per-request hook,
`SamplingParams.logits_processors: Sequence[LogitsProcessor] | None`
(`max/python/max/pipelines/modeling/types/context.py`). A `LogitsProcessor` is
`Callable[[ProcessorInputs], None]` that receives `ProcessorInputs(logits: max.driver.Buffer, context)`
each decode step and mutates the logits in place (MAX's own processors do this via
`logits.to_numpy()[...] = ...`). `max_engine.py` now threads a `suppress_refund`
flag into `SamplingParams(...)`, attaching one of two enforcers
([refund_logits_processor.py](refund_logits_processor.py)):

1. **`RefundSuppressor` (numpy):** sets the refund tool-name token logits to -1e30
   via the buffer's numpy view. Simple, fast, the right tool for sparse masking.
2. **`GatedOpRefundSuppressor` (the `gated_logits` Mojo op in the live loop):**
   builds a full-vocab mask buffer once, then each step runs the compiled
   `gated_logits` op on the *real logits buffer* (`model.execute(logits, mask)`) and
   writes the result back with `inplace_copy_from`. The Mojo custom op genuinely
   executes inside Qwen3's generation loop, on device, with no per-step Python list
   marshalling.

**Verified** ([verify_live_gate.py](verify_live_gate.py), Qwen/Qwen3-0.6B in-process
on CPU — same Qwen3 tokenizer as the 8B, so identical token ids and enforcement):

```
GATE OPEN   (no suppression)        -> tool = issue_refund_quote
GATE CLOSED (numpy suppressor)      -> tool = issue_request_for_a_quotation
GATE CLOSED (gated_logits Mojo op)  -> tool = issue_deferred_payment
LIVE_GATE_OK — refund tool reachable when OPEN; UNFORMABLE when CLOSED via BOTH
the numpy suppressor AND the gated_logits Mojo op on live logits
```

With the gate open the real model names `issue_refund_quote`; with it closed —
under *either* enforcer — the refund-name tokens are -inf at every step, so the
model literally cannot spell the tool and emits a non-name the harness rejects.

The limit, stated plainly: this is naive token-id suppression. The suppressed set
must cover case/separator variants of the name (uppercase `REFUND` tokenizes to
different ids than lowercase), and even then it blocks the name's *tokenizations*,
not every byte-equivalent path. Airtight enforcement requires grammar/FSM-constrained
decoding; the host's exact-name validator + order-id gate remain authoritative.

Run it:
```bash
VIRTUAL_ENV=/mnt/dataprocessing/venvs/ignis \
  PATH=/mnt/dataprocessing/venvs/ignis/bin:$PATH \
  HF_HOME=/mnt/dataprocessing/cache/huggingface \
  python examples/graph_policy_gate/verify_live_gate.py
```

What is still *not* exposed is fusing the custom op as a node **inside MAX's own
sampler subgraph** (no per-step Python callback at all) — that would need the
lower-level `max.graph`/`max.nn` reconstruction `CLAUDE.md` judges not worth it.
That is a performance/elegance refinement, not a capability gap: the
`logits_processors` seam already delivers in-loop, in-process enforcement, proven above.

## Sketch: moving the *decision* in-graph too

A second op `policy_decide` would take the order-id bytes as int tensors and emit
the mask itself, so both decision and enforcement are compiled:

```
inputs : pending_id[i32; 16], candidate_id[i32; 16], confirm[i32], has_pending[i32]
kernel : eq = AND_i(pending[i] == candidate[i]); approve = has_pending & confirm & eq
output : mask[f32; vocab]  (0 everywhere, except −1e30 at the refund-tool index when !approve)
```

That's a straightforward reduction kernel (no `foreach`; an explicit loop with
`.load`/`.store`). Defense-in-depth note: even with the decision in-graph, keep
the host's authoritative string compare so an op bug can never *silently* approve
a refund — the graph tightens safety, it doesn't replace the audit.

## Custom-op API specifics on this build

Specifics that differ from the published MAX docs on this build (the modular repo's
own custom-op example, `max/examples/custom_ops/kernels/add_constant.mojo`, is the
source of truth — its imports match this spike exactly):

1. **Kernel imports.** Tensor types + `foreach` come from **`extensibility`**,
   `DeviceContext` from **`std.gpu.host`**, `IndexList` from **`std.utils.index`**:
   ```mojo
   import compiler
   from extensibility import InputTensor, OutputTensor, foreach
   from std.gpu.host import DeviceContext
   from std.utils.index import IndexList
   ```
   Older `max.tensor` / `runtime.asyncrt` / bare `utils.index` paths do **not**
   resolve here (*"unable to locate module"*). The compiled Mojo packages live as
   `.mojoc` blobs under `<venv>/lib/python3.13/site-packages/modular/lib/mojo/`.
2. **`InputTensor` has a required `static_spec` parameter.** `InputTensor[dtype=…, rank=…]`
   errors; unbind it with a trailing `...` (canonical):
   `InputTensor[dtype=output.dtype, rank=output.rank, ...]`.
3. **No `max.driver.Tensor`.** Device tensors are `max.driver.Buffer`, built with
   `Buffer.from_numpy(arr)` (not `Tensor.from_numpy(...).to(device)`).
4. **`Model.execute(*buffers)` returns `list[Buffer]`**, read back with `.to_numpy()`.
5. **`PythonObject` → `Int` does not convert directly** in the Mojo harness, so the
   boundary returns the winning token *name* as a `str` and Mojo reads it with the
   proven `String(pyobj)` path (the same one `MaxBackend` uses).

`session.load(graph)`, `custom_extensions=[kernels]` on the `Graph` constructor,
`ops.custom(name=, device=, values=, out_types=)`, and the `[0].tensor` unwrap all
worked as documented. (Cross-checked against the modular checkout at
`dev2026060406`, one nightly ahead of the installed `dev2026052406`; the custom-op
surface is identical across the two.)

## Verified toolchain

```
Mojo   1.0.0b2.dev2026052406 (90479b6a)
modular 26.4.0.dev2026052406   (bundles max + the mojo compiler)
venv   /mnt/dataprocessing/venvs/ignis  (uv, Python 3.13)
device CPU / float32
```
