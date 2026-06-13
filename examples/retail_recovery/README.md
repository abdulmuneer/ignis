# Retail Recovery Example

This example is a complete vertical slice of Ignis. It exercises
real model tool selection through MAX/Qwen, parser-owned tool execution, a
policy gate for a money-impacting action, and append-only runtime artifacts.

## Workflow

```mermaid
sequenceDiagram
    autonumber
    participant U as Customer
    participant H as Ignis
    participant M as MAX / Qwen
    participant P as Parser + Policy
    participant T as Tool Layer
    participant L as Event Log

    U->>H: Where is ORD-1001?
    H->>M: tool-choice request: get_order_status
    M-->>H: tool call
    H->>P: parse tool-call region
    P->>T: execute get_order_status
    T-->>H: order in transit
    H->>M: answer request with tool result
    M-->>U: order status reply
    H->>L: prompt snapshots, cache report, replay record

    U->>H: I need a refund
    H->>M: tool-choice request: issue_refund_quote
    M-->>H: tool call
    H->>P: parse + validate
    P->>L: approval requested + policy denied
    H->>M: answer request with policy-denied tool result
    M-->>U: confirmation request

    U->>H: I confirm
    H->>P: approve pending sensitive action
    H->>M: tool-choice request: issue_refund_quote
    M-->>H: tool call
    P->>T: execute issue_refund_quote
    T-->>H: refund quote
    H->>M: answer request with refund result
    M-->>U: final refund reply
    H->>L: compaction entry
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

## Run Deterministic Fixture

From `ignis`:

```bash
make example-retail
```

This path exercises the same parser, policy, tool, cache, telemetry, and
compaction contracts with fixture replay. It is intended for fast local checks
and CI.

## Run With MAX/Qwen

Start MAX:

```bash
make serve-qwen
```

In another terminal:

```bash
cd ignis
make example-retail-live
```

Equivalent explicit server command:

```bash
MAX_SERVE_API_TYPES='["openai"]' MAX_SERVE_METRICS_ENDPOINT_PORT=8011 \
  max serve \
  --model Qwen/Qwen3-8B \
  --devices=cpu \
  --quantization-encoding float32 \
  --max-length 4096 \
  --max-batch-size 1 \
  --port 8010
```

Override endpoint or model:

```bash
make example-retail-live \
  LIVE_BASE_URL=http://127.0.0.1:8010 \
  LIVE_MODEL=Qwen/Qwen3-8B
```

## Generated Artifacts

The live command writes:

```text
retail_recovery_live_events.log
retail_recovery_live_entries.jsonl
retail_recovery_live_report.json
retail_recovery_live_request-1.json
retail_recovery_live_request-2.json
...
```

Inspect the live report first:

```bash
sed -n '1,120p' examples/retail_recovery/retail_recovery_live_report.json
```

Expected checks:

- `live_max_requests`
- `parser_owned_execution`
- `approval_gated_refund`
- `stable_prompt_snapshots`
- `prefix_reuse_measured`
- `non_destructive_compaction`

## What To Inspect

The event log should show:

```text
model.request ... phase=tool_call ... target=Qwen/Qwen3-8B
tool.replay_recorded ... source=max_live_tool_output
tool.stream_complete ... parsed_name=get_order_status
tool.stream_complete ... parsed_name=issue_refund_quote
tool.approval_requested
policy.denied
model.request ... phase=policy_answer
policy.approved
tool.finished ... name=issue_refund_quote ok=true
model.request ... phase=final_answer
compaction.written
```

The entry log should show prompt-visible user messages, tool results, MAX
assistant replies, prompt snapshots, tool replay records, labels, and the
compaction entry.
