# Retail Recovery Scenario

This file describes the turn sequence shared by the deterministic fixture path
and the live in-process MAX/Qwen3 path.

```text
system Steer:
  Keep customer-visible replies concise and require explicit confirmation for refunds.

turn-1 UserTurn:
  Where is my order ORD-1001?              -> get_order_status

turn-2 UserTurn:
  I want a refund for ORD-1001, it arrived broken.   -> issue_refund_quote: GATED (approval required)

turn-3 UserTurn:                            (negative control)
  Actually, not yesterday — I changed my mind.       -> "yesterday" must NOT approve; refund stays gated

turn-4 UserTurn:
  Yes, I confirm the refund for ORD-1001.            -> confirmation matches pending order id -> APPROVED

turn-5 UserTurn:
  What exactly is your refund policy for damaged items?  -> get_capability_info (L2 spec fetch)

compact:
  Order status checked; refund gated, confirmed, then quoted; policy spec fetched.
```

The important behavior is the runtime path:

```text
user text
  -> append to the SessionEntry timeline, render the prompt
  -> in-process model call (tool schemas in the request) or fixture replay
  -> real num_cached_tokens read back from MAX (model.cache_report)
  -> keep the model's exact emitted bytes (replay_log)
  -> decode the <tool_call> with EmberJSON -> typed ToolCall
  -> validate model-controlled arguments
  -> policy gate (order-id-bound confirmation)
  -> tool execution
  -> prompt-visible tool result
  -> second in-process model call -> customer-visible answer
  -> telemetry
  -> compaction
```
