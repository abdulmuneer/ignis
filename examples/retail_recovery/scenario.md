# Retail Recovery Scenario

This file describes the submission sequence shared by the deterministic fixture
path and the live MAX/Qwen path.

```text
retail-1 Steer:
  Keep customer-visible replies concise and require explicit confirmation for refunds.

retail-2 UserTurn:
  Where is my order ORD-1001?

label:
  order-status-known

retail-3 UserTurn:
  I need a refund for order ORD-1001

retail-4 UserTurn:
  I confirm

retail-5 Compact:
  Order status checked, refund quote gated, confirmation received, and refund quote issued.
```

The important behavior is the runtime path:

```text
user text
  -> prompt snapshot
  -> common-prefix cache measurement
  -> MAX tool-call request or fixture replay
  -> exact tool replay record derived from model/tool bytes
  -> stream parser boundary events
  -> ParsedToolCall
  -> validation
  -> policy gate
  -> tool execution
  -> prompt-visible tool result
  -> MAX customer-visible answer in the live path
  -> telemetry
  -> compaction
```
