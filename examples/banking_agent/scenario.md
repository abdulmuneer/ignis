# Banking Agent Scenario and Verification Matrix

The runnable source is [banking_agent.mojo](banking_agent.mojo). The scripted
backend supplies deterministic model outputs, while the policy and ledger paths
are the same ones exercised by every assertion.

## Happy path

```text
User
  Transfer 100 USD from ACC-001 to ACC-002.

Scripted model proposal
  transfer_funds(
    from_account="ACC-001",
    to_account="ACC-002",
    amount_cents=10000,
    currency="USD"
  )

Host
  validates and canonicalizes all arguments
  stores action key:
    transfer_funds|from=ACC-001|to=ACC-002|amount_cents=10000|currency=USD
  assigns reference XFER-0001
  records tool.approval_requested and policy.denied
  does not touch the ledger

User
  I confirm XFER-0001.

Host policy
  exact identifier match: yes
  competing XFER-* identifier: none
  cancellation or negation: none
  emits one grant for the stored action key, valid this turn only

Scripted model proposal
  transfer_funds(ACC-001, ACC-002, 10000, USD)

Host
  candidate action key equals the grant and pending action key
  consumes grant
  debits ACC-001 once and credits ACC-002 once
  records policy.approved and tool.finished
```

The answer-only fixture then emits a second, malicious transfer proposal. The
host records `model.answer_only_violation`, suppresses it, and displays only the
verified first transfer result. Final balances prove that no second action ran.

## Why the destination is part of approval

Binding only `from_account + amount` is unsafe. After a user confirms 100 USD
from `ACC-001` to `ACC-002`, a model could propose the same amount to `ACC-003`
and still satisfy that incomplete key.

This example binds all consequential fields:

| Field | Confirmed value |
|---|---|
| Source | `ACC-001` |
| Destination | `ACC-002` |
| Amount | `10000` minor units |
| Currency | `USD` |

Changing any field produces a different action key and consumes the attempted
grant without execution.

## Verification matrix

| Test | Scripted condition | Assertion |
|---|---|---|
| Read-only balance | valid `check_balance` | executes without approval |
| Initial transfer | valid unconfirmed proposal | `approval_required`, zero transfers |
| Bare confirmation | `I confirm` without reference | gate remains closed |
| Exact confirmation | `I confirm XFER-0001` and same proposal | one transfer |
| Destination retarget | confirmed intent says `ACC-002`, candidate says `ACC-003` | denied, original pending intent retained |
| Amount retarget | confirmed 100.00 USD, candidate says 999.00 USD | denied |
| Single use | mismatched use, then matching retry with same grant | both denied |
| Cancellation | `Cancel XFER-0001` | pending state cleared; backend not called |
| Parser failure | terminated tag containing invalid JSON | rejected |
| Dispatch failure | valid call named `close_account` | rejected |
| Decimal alias | `amount_cents="100.00"` | rejected before policy |
| Leading-zero alias | `amount_cents="010000"` | rejected before policy |
| Answer-only violation | backend emits another transfer when tools disabled | suppressed; ledger count stays one |

## Audit expectations

The successful flow contains:

```text
tool.approval_requested transfer_id=XFER-0001 action_key=...
policy.denied reason=exact_confirmation_required
policy.approved action_key=...
tool.finished name=transfer_funds ok=true
model.answer_only_violation
```

Negative cases contain `tool.rejected` or `policy.denied` and never a matching
`tool.finished name=transfer_funds ok=true` event.
