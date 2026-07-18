# Policy-Conditioned Grammar Gate (airtight refund gating, in MAX's sampler)

> **STATUS:** The grammar mechanism was verified with a real in-process
> Qwen3-0.6B on one H100 (`GRAMMAR_GATE_OK`): the refund name is structurally
> unreachable while excluded. The exact-binding, cancellation, and single-use
> host policy is independently model-free verified by `verify_policy.py`.
> Mojo/MAX `1.0.0b2.dev2026052406` / `26.4.0.dev2026052406`.

## What this is, and how it differs from `graph_policy_gate`

[`graph_policy_gate`](../graph_policy_gate/README.md) masked the model's logits
with *our own* Mojo custom op. It is honest about being naive token suppression:
the model evaded an early version with `issue_REFUND_QUOTE`, and only an
FSM/grammar-constrained decoder is complete.

This example *uses that complete thing*. MAX already ships grammar-constrained
decoding: an llguidance bitmask applied in the sampler graph
(`ops.where(bitmask, logits, -inf)` in `max/python/max/pipelines/sampling/sampling.py`).
We reach it through the same in-process `PIPELINE_REGISTRY` pipeline Ignis uses, by
attaching a per-request `response_format` JSON schema whose tool-name `enum` is the
policy:

- gate **closed** → `enum: ["get_order_status"]` → llguidance makes any token path
  that would spell `issue_refund_quote` impossible.
- gate **open** (an explicit confirmation whose order id matches the pending one) →
  `enum: ["get_order_status", "issue_refund_quote"]`.

The decision is the harness's. [`policy.py`](policy.py) retains only a pending
proposal; an approval is a turn-local grant issued when the user names that exact
pending id and no other order id. A generic confirmation, a cross-order or mixed
confirmation, and an identifier-prefix collision all stay closed. Cancellation
clears the proposal. Starting another turn revokes an unconsumed grant, while
building one request schema centrally consumes it (including through a copied
handle), so it cannot authorize a later request; a refund result is accepted only
if its emitted `order_id` still matches the pending id. MAX enforces the resulting
name set.

## Files

| File | Role |
|---|---|
| [policy.py](policy.py) | Model-free exact-confirmation state machine and its ephemeral `ApprovalGrant`. |
| [verify_policy.py](verify_policy.py) | Model-free checks for generic, cross-order, mixed-order, prefix-collision, cancellation, stale/copied grants, mismatched-use, and single-use behavior. |
| [grammar_gate.py](grammar_gate.py) | `GrammarGate`: in-process Qwen3 on GPU with `enable_structured_output`; one tool call per turn constrained to a policy-supplied name set. |
| [verify_grammar_gate.py](verify_grammar_gate.py) | Replays refund / cross-order confirmation / exact confirmation, consumes the grant into the enum, and validates the emitted refund order. |

## Run the policy checks (no model, no GPU)

```bash
python examples/grammar_policy_gate/verify_policy.py
# GRAMMAR_POLICY_OK
```

## Run (needs a GPU)

```bash
VIRTUAL_ENV=/mnt/dataprocessing/venvs/ignis \
  PATH=/mnt/dataprocessing/venvs/ignis/bin:$PATH \
  HF_HOME=/mnt/dataprocessing/cache/huggingface \
  IGNIS_GPU=1 \
  python examples/grammar_policy_gate/verify_grammar_gate.py
```

The success marker is:

```
GRAMMAR_GATE_OK | A(closed)!=refund:True B(cross-order)!=refund:True C(open)==refund:True
```

## What it proves

The refund tool name is constrained to the policy-allowed set by a real grammar
engine (llguidance) inside MAX's sampler graph, reached from Ignis's in-process
path. The **forbidden direction is airtight**: with the enum excluding
`issue_refund_quote`, there is no byte path to it — this is the property the
naive token suppression in `graph_policy_gate` could not guarantee. The separate
model-free checks prove which turns are allowed to place that name in the enum;
the live verifier still rejects an emitted refund whose `order_id` differs.

## What it does NOT prove, and the warts found building it

All of these are real and were found by building this, not theorized:

- **GPU only.** `enable_structured_output` raises on CPU by design
  (`config.py`: "enable_structured_output is not currently supported on CPU"), so
  unlike the rest of Ignis this path needs an accelerator.
- **The bare in-process path needs `runtime.max_batch_size = 1`.** Otherwise the
  sampler's pinned token buffer is sized for the default 512-batch while the actual
  batch is 1, and `inplace_copy_from` raises "Cannot copy buffers of different
  sizes." This is specific to the bare `PIPELINE_REGISTRY.retrieve` path; `max serve`
  sizes it differently.
- **Greedy decoding (`top_k=1`) is required for robustness.** Under sampling, the
  model can pick a padding token above the grammar's vocab range (Qwen3-0.6B pads
  logits to 151936; the grammar covers ~151669), and llguidance aborts with
  "token id ... out of range." Greedy never selects a padding token. It also makes
  the gate deterministic.
- **Enforcement is guaranteed only up to the policy-critical field.** Every request
  logs `Matcher rejected token <EOS> ... disabling enforcement for the rest of the
  request`: the matcher rejects EOS in a non-accepting state and then disables
  itself for the tail. The tool `name` is emitted first and is correctly
  constrained in every case; the tail of the JSON is not grammar-guaranteed.
- **The `tools`/`tool_choice` → tool-call-grammar derivation is `max serve`-only.**
  The bare in-process pipeline does not build a tool-call grammar from `tools`, so
  we supply the schema directly. Output is therefore raw JSON, not Qwen's Hermes
  `<tool_call>` wrap — so this does not drop into the existing `HermesToolCodec`;
  it is a parallel, GPU-only path, not a rewrite of the main harness flow.
- **The open direction is model choice, not a guarantee.** The grammar makes the
  refund tool *reachable* when the gate opens; whether the model then chooses it
  depends on the prompt (turn C asks to issue the refund). A constraint removes
  options; it does not force a pick among those that remain.
- **Verified on Qwen3-0.6B on GPU**, not the 8B.

## Where this leaves the two gates

`graph_policy_gate` is the from-scratch mechanism — a Mojo custom op masking
logits, honest about being incomplete. `grammar_policy_gate` is the airtight
version that rides MAX's production grammar engine, honest about being GPU-only and
about the rough edges of the bare in-process structured-output path. Together they
map the same policy onto two enforcement layers and show exactly what each costs.
