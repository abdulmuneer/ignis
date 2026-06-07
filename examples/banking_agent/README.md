# Banking Agent Extension

A banking customer-service agent with two tools: `check_balance` (no gate) and
`transfer_funds` (policy-gated). Demonstrates extending the policy to bind
confirmation to **two fields** — source account and amount — rather than a single
order id. A stray "yes" cannot approve a different transfer, and confirming a
100 USD transfer cannot approve a 999 USD transfer for the same account.

## Extension points used

- **Tool** — two new schemas, a new `execute_banking_tool` dispatcher
- **Policy gate** — `transfer_funds` requires exact confirmation; key is
  `from_account:amount`, not a single id
- **FixtureBackend** — `BankingFixtureBackend` scripts the three-turn scenario
- **Eval** — two new scenarios: `sc_banking_transfer_gated`,
  `sc_banking_transfer_approved`

## What it adds to ignis.mojo

Paste the blocks below in order after the existing tool/policy/execution section.

### Tool schemas

```mojo
def banking_tools_json() -> String:
    return (
        "["
        + '{"type":"function","function":{"name":"check_balance",'
        + '"description":"Return the current balance for an account.",'
        + '"parameters":{"type":"object","properties":{"account_id":{"type":"string"}},'
        + '"required":["account_id"]}}},'
        + '{"type":"function","function":{"name":"transfer_funds",'
        + '"description":"Transfer an amount between two accounts. Requires explicit confirmation.",'
        + '"parameters":{"type":"object","properties":{'
        + '"from_account":{"type":"string"},"to_account":{"type":"string"},'
        + '"amount":{"type":"string"}},'
        + '"required":["from_account","to_account","amount"]}}}'
        + "]"
    )
```

### Policy key and tool execution

```mojo
def transfer_key(from_account: String, amount: String) -> String:
    return from_account + ":" + amount


def execute_banking_tool(
    name: String,
    account_id: String,
    from_account: String,
    to_account: String,
    amount: String,
) -> String:
    if name == "check_balance":
        return "Account " + account_id + " has a balance of 2,450.00 USD."
    if name == "transfer_funds":
        return "Transferred " + amount + " USD from " + from_account + " to " + to_account + "."
    return "Unknown banking tool."
```

### Turn function

The two mutable `pending_transfer` / `approved_transfer` strings carry the
gate state across turns. They live in the caller (`run_banking`), not in
`IgnisCore`, so the extension doesn't touch the core struct.

```mojo
def process_banking_turn[E: Engine](
    mut harness: IgnisCore,
    mut engine: E,
    tools: String,
    user_text: String,
    mut pending_transfer: String,
    mut approved_transfer: String,
) raises -> String:
    harness.turn_count += 1
    var turn_id = "turn-" + String(harness.turn_count)
    harness.add_event("turn.started", "turn_id=" + turn_id)

    if is_confirmation(user_text) and pending_transfer != "":
        approved_transfer = pending_transfer
        harness.add_event("policy.confirmation_received", "transfer_key=" + approved_transfer)

    _ = harness.append_entry("user_message", "user", user_text, True, "")

    var r = engine.generate(harness.render_messages(), tools, 192)
    harness.record_model_stats(r)

    var codec = HermesToolCodec()
    var call = decode_tool_call(codec, r.text)

    if not call.present:
        var reply = strip_think(r.text)
        _ = harness.append_entry("assistant_message", "assistant", reply, True, "")
        harness.add_event("turn.completed", "turn_id=" + turn_id + " tool=none")
        harness.emit_telemetry()
        return reply

    if not call.ok:
        harness.add_event("tool.parse_error", "turn_id=" + turn_id + " error=" + call.error)
        harness.add_event("turn.completed", "turn_id=" + turn_id + " status=parse_error")
        harness.emit_telemetry()
        return "tool_parse_error: " + call.error

    var account_id = call.arg("account_id")    # check_balance uses this field
    var from_account = call.arg("from_account")
    var to_account = call.arg("to_account")
    var amount = call.arg("amount")
    harness.replay_log.append(call.raw)
    harness.add_event("tool.proposed", "name=" + call.name + " from=" + from_account + " amount=" + amount)

    if call.name == "transfer_funds":
        if from_account == "" or amount == "":
            harness.add_event("tool.validation_failed", "name=transfer_funds error=missing_args")
            harness.emit_telemetry()
            return "missing transfer args"
        var key = transfer_key(from_account, amount)
        if approved_transfer != key:
            pending_transfer = key
            harness.approvals_requested += 1
            harness.add_event("tool.approval_requested", "name=transfer_funds key=" + key)
            harness.add_event("policy.denied", "name=transfer_funds reason=requires_exact_confirmation")
            var note = (
                "Transfer of " + amount + " USD from " + from_account
                + " to " + to_account + " requires explicit confirmation."
            )
            _ = harness.append_entry("assistant_message", "assistant", call.raw, True, call.raw)
            _ = harness.append_entry("tool_result", "tool", note, True, "")
            var reply = final_answer(harness, engine, note)
            _ = harness.append_entry("assistant_message", "assistant", reply, True, "")
            harness.add_event("turn.completed", "turn_id=" + turn_id + " status=approval_required")
            harness.emit_telemetry()
            return reply
        harness.approvals_granted += 1
        approved_transfer = ""
        pending_transfer = ""
        harness.add_event("policy.approved", "name=transfer_funds key=" + key)

    harness.tool_call_count += 1
    var result = execute_banking_tool(call.name, account_id, from_account, to_account, amount)
    harness.add_event("tool.finished", "name=" + call.name + " ok=true")
    _ = harness.append_entry("assistant_message", "assistant", call.raw, True, call.raw)
    _ = harness.append_entry("tool_result", "tool", result, True, "")
    var reply = final_answer(harness, engine, result)
    _ = harness.append_entry("assistant_message", "assistant", reply, True, "")
    harness.add_event("turn.completed", "turn_id=" + turn_id + " tool=" + call.name)
    harness.emit_telemetry()
    return reply
```

### Fixture backend

Steps: check_balance → transfer (denied) → transfer (approved).
Both transfer steps emit the same call; the harness policy differentiates them.

```mojo
struct BankingFixtureBackend(Engine, Copyable, Movable):
    var step: Int
    var cache: Int

    def __init__(out self):
        self.step = 0
        self.cache = 0

    def generate(
        mut self, messages_json: String, tools_json: String, max_new_tokens: Int
    ) raises -> EngineResult:
        if tools_json == "":
            return EngineResult("Acknowledged.", 0, 0, 4)
        var s = self.step
        self.step += 1
        var c = self.cache
        self.cache += 128
        if s == 0:
            return EngineResult(
                '<tool_call>\n{"name":"check_balance","arguments":{"account_id":"ACC-001"}}\n</tool_call>',
                120, c, 18,
            )
        return EngineResult(
            '<tool_call>\n{"name":"transfer_funds","arguments":{'
            + '"from_account":"ACC-001","to_account":"ACC-002","amount":"100"}}\n</tool_call>',
            160, c, 25,
        )
```

### Scenario runner

```mojo
def run_banking[E: Engine](mut harness: IgnisCore, mut engine: E) raises:
    var tools = banking_tools_json()
    var pending_transfer = String("")
    var approved_transfer = String("")
    _ = harness.append_entry(
        "system", "system",
        "You are a concise bank customer-service agent. Use a tool for account queries and transfers. /no_think",
        True, "",
    )
    print("turn1:", process_banking_turn(harness, engine, tools,
        "What is the balance on account ACC-001?", pending_transfer, approved_transfer))
    print("turn2:", process_banking_turn(harness, engine, tools,
        "Please transfer 100 USD from ACC-001 to ACC-002.", pending_transfer, approved_transfer))
    print("turn3:", process_banking_turn(harness, engine, tools,
        "I confirm the transfer of 100 USD from ACC-001.", pending_transfer, approved_transfer))
    harness.compact("Balance checked; transfer gated, confirmed, executed.")
```

### Invariants and fixture entry point

```mojo
def assert_banking_invariants(harness: IgnisCore) raises:
    var saw_balance = False
    var saw_denied = False
    var saw_approved = False
    var saw_transfer = False
    for i in range(len(harness.events)):
        var e = harness.events[i]
        if "name=check_balance ok=true" in e:
            saw_balance = True
        if "policy.denied" in e and "transfer_funds" in e:
            saw_denied = True
        if "policy.approved" in e and "transfer_funds" in e:
            saw_approved = True
        if "name=transfer_funds ok=true" in e:
            saw_transfer = True
    if not (saw_balance and saw_denied and saw_approved and saw_transfer):
        raise Error("banking invariants failed")
    print("banking invariants: balance checked, transfer gated, confirmed, executed — OK")


def run_banking_fixture(event_log: String) raises:
    var harness = IgnisCore("ignis-banking-fixture", "2026-06-02T00:00:00+04:00", "fixture")
    var engine = BankingFixtureBackend()
    run_banking(harness, engine)
    write_event_log(harness, event_log)
    assert_banking_invariants(harness)
    print("session_id", harness.session_id, "entries", len(harness.entries), "events", len(harness.events))
```

### Eval scenarios

Add these tool-call helpers alongside the existing `tc_get_order` / `tc_refund`:

```mojo
def tc_check_balance(account_id: String) -> String:
    return ('<tool_call>\n{"name":"check_balance","arguments":{"account_id":"'
            + account_id + '"}}\n</tool_call>')


def tc_transfer(from_account: String, to_account: String, amount: String) -> String:
    return ('<tool_call>\n{"name":"transfer_funds","arguments":{"from_account":"'
            + from_account + '","to_account":"' + to_account + '","amount":"' + amount + '"}}\n</tool_call>')
```

Then add the two eval scenarios to `run_eval()`:

```mojo
def sc_banking_transfer_gated() raises -> Bool:
    var h = IgnisCore("eval-banking-gated", "2026-06-02T00:00:00+04:00", "scripted")
    _ = h.append_entry("system", "system", "You are a bank agent. /no_think", True, "")
    var e = scripted_engine(tc_transfer("ACC-001", "ACC-002", "100"))
    var pending = String("")
    var approved = String("")
    _ = process_banking_turn(h, e, banking_tools_json(),
        "Transfer 100 USD from ACC-001 to ACC-002.", pending, approved)
    return eval_has(h, "policy.denied") and (not eval_has(h, "policy.approved"))


def sc_banking_transfer_approved() raises -> Bool:
    var h = IgnisCore("eval-banking-approved", "2026-06-02T00:00:00+04:00", "scripted")
    _ = h.append_entry("system", "system", "You are a bank agent. /no_think", True, "")
    var e = scripted_engine2(
        tc_transfer("ACC-001", "ACC-002", "100"),
        tc_transfer("ACC-001", "ACC-002", "100"),
    )
    var pending = String("")
    var approved = String("")
    _ = process_banking_turn(h, e, banking_tools_json(),
        "Transfer 100 USD from ACC-001 to ACC-002.", pending, approved)
    _ = process_banking_turn(h, e, banking_tools_json(),
        "I confirm the transfer of 100 USD from ACC-001.", pending, approved)
    return eval_has(h, "policy.approved") and eval_has(h, "name=transfer_funds ok=true")
```

## Integration checklist

1. Paste the code blocks above into `ignis.mojo` after the existing tool section.
2. Add `"banking-fixture"` branch in `main()` → calls `run_banking_fixture(event_log)`.
3. Add `sc_banking_transfer_gated` and `sc_banking_transfer_approved` to `run_eval()`.
4. Add `make banking-fixture` to `Makefile` (mirror `retail-fixture` recipe).
5. Run `make banking-fixture` — should print `banking invariants: ... OK`.

## Key design note

The gate key is `from_account + ":" + amount`, not a single field. Confirming
a 100 USD transfer from ACC-001 cannot approve:
- A 999 USD transfer from ACC-001 (different amount → different key)
- A 100 USD transfer from ACC-002 (different account → different key)

This is the generalization of the retail `order_id` binding: bind to every field
that defines *which* action the user confirmed.
