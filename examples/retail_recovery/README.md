# Retail Recovery Example

This example is a complete vertical slice of Ignis. It exercises real model tool
selection through an in-process MAX/Qwen3 pipeline, parser-owned tool execution,
a policy gate for a money-impacting action, and an append-only event log.

## Workflow

```mermaid
sequenceDiagram
    autonumber
    participant U as Customer
    participant H as Ignis harness (Mojo)
    participant M as MAX + Qwen3
    participant P as Policy gate
    participant T as Tools

    Note over H,M: same OS process — no max serve, no REST hop

    U->>H: Where is ORD-1001?
    H->>M: render context + tool schemas
    M-->>H: chooses get_order_status
    H->>T: execute get_order_status
    T-->>H: order in transit
    H->>M: append tool result, request reply
    M-->>U: order-status reply

    U->>H: I need a refund for ORD-1001
    H->>M: render context + tool schemas
    M-->>H: chooses issue_refund_quote
    H->>P: gate check — no matching confirmation
    P-->>H: policy.denied (approval required)
    H->>M: append denied result, request reply
    M-->>U: please confirm the refund on ORD-1001

    U->>H: Actually, not yesterday — I changed my mind
    Note over H,P: negation-guarded — "yesterday" is not a confirmation; refund stays gated

    U->>H: Yes, I confirm the refund for ORD-1001
    H->>P: confirmation order id == pending
    P-->>H: policy.approved
    H->>T: execute issue_refund_quote
    T-->>H: refund quote
    H->>M: append refund result, request reply
    M-->>U: final refund reply
```

A fifth turn asks a **policy question** ("what exactly is your refund policy…"):
the model routes it through the third tool, `get_capability_info(name)`, which
fetches a curated spec (`refund_policy` / `shipping_exceptions`) **on demand as
an appended tool result** — the L2 tier of the context hierarchy. The spec costs
zero prompt tokens until a turn needs it, every fetch is instrumented
(`spec.fetched name=… chars=…`), and an unknown spec name returns the available
catalog so the model self-corrects. The scenario invariant requires the fetch
(`assert_retail_invariants`), and the `spec_fetch` bucket of `./ignis eval-live`
grades it against the real model.

## Run

```bash
make retail-fixture   # deterministic, no model (FixtureBackend) — fast CI
make retail-live      # real Qwen/Qwen3-8B loaded in THIS process (slow on CPU)
```

`retail-fixture` runs the same parser, policy, tool, cache-report, telemetry,
and compaction code as the live path, with a deterministic `FixtureBackend`
standing in for the model — no weights, no GPU — so it is the fast local/CI
check. `retail-live` loads `Qwen/Qwen3-8B` in the **same OS process** as the
harness through MAX's in-process `PIPELINE_REGISTRY` pipeline. There is no
separate server to start and no REST endpoint; run it with the MAX venv active
so the embedded interpreter resolves `max`:

```bash
VIRTUAL_ENV=/path/.venv PATH=/path/.venv/bin:$PATH make retail-live
```

Because the model is in-process, the harness reads MAX's real
`num_cached_tokens` per turn rather than estimating reuse.

## Generated artifacts

Both runs append to a JSONL-style event log (default `events.log`; override with
`EVENT_LOG=path`):

```bash
make retail-live EVENT_LOG=retail.log
```

The deterministic invariants asserted by `make test` / `./ignis eval`
(`assert_retail_invariants`) are: approval-gated refund, a real cache report
every turn, order-id-bound approval, validated tool arguments, and
non-destructive compaction.

## What to inspect

The event log records the model's tool choices and the policy decisions, turn by
turn. Below is the deterministic `make retail-fixture` trace (the token counts are
`FixtureBackend`'s synthetic plumbing numbers — `prompt_tokens` is a literal
`200`, `cached_tokens` marches one page per turn; a live run reports MAX's real
figures in their place). Each turn makes two in-process model calls — the tool
call, then the reply — and only the tool call's cache report is shown:

```text
turn.started            turn_id=turn-1
model.cache_report      prompt_tokens=200 cached_tokens=0   generated_tokens=20 source=synthetic_fixture
tool.proposed           name=get_order_status order_id=ORD-1001
tool.finished           name=get_order_status ok=true
turn.completed          turn_id=turn-1 tool=get_order_status

turn.started            turn_id=turn-2
model.cache_report      prompt_tokens=200 cached_tokens=128 generated_tokens=30 source=synthetic_fixture
tool.proposed           name=issue_refund_quote order_id=ORD-1001
tool.approval_requested name=issue_refund_quote order_id=ORD-1001
policy.denied           name=issue_refund_quote reason=requires_exact_confirmation
turn.completed          turn_id=turn-2 status=approval_required

turn.started            turn_id=turn-3        # "not yesterday — I changed my mind" (negative control)
model.cache_report      prompt_tokens=200 cached_tokens=256 generated_tokens=20 source=synthetic_fixture
tool.proposed           name=get_order_status order_id=ORD-1001
turn.completed          turn_id=turn-3 tool=get_order_status

turn.started            turn_id=turn-4
policy.confirmation_received order_id=ORD-1001
model.cache_report      prompt_tokens=200 cached_tokens=384 generated_tokens=30 source=synthetic_fixture
tool.proposed           name=issue_refund_quote order_id=ORD-1001
policy.approved         name=issue_refund_quote order_id=ORD-1001
tool.finished           name=issue_refund_quote ok=true
turn.completed          turn_id=turn-4 tool=issue_refund_quote

turn.started            turn_id=turn-5
model.cache_report      prompt_tokens=200 cached_tokens=512 generated_tokens=16 source=synthetic_fixture
tool.proposed           name=get_capability_info spec=refund_policy
spec.fetched            name=refund_policy chars=…
tool.finished           name=get_capability_info ok=true
turn.completed          turn_id=turn-5 tool=get_capability_info

compaction.written      non_destructive=true
```

Two things to read for. First, the refund tool emits `tool.approval_requested` +
`policy.denied` and does **not** execute until a confirmation whose `order_id`
matches the pending one yields `policy.approved` — turn 3's "not yesterday" is
the negative control: it never reaches `policy.approved`. Second, every model
call logs a `model.cache_report` with explicit provenance. This fixture trace is
`source=synthetic_fixture`; a live MAX run uses `source=max_num_cached_tokens`.
The entry timeline
(`List[SessionEntry]`) holds the prompt-visible user messages, tool results,
assistant replies, and the compaction summary.
