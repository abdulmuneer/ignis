# SPDX-License-Identifier: Apache-2.0
"""A deterministic, model-free banking agent built on Ignis's tool codec.

This is an executable example, not pseudocode.  It demonstrates the control
plane around a consequential transfer tool:

* parse model output through the same Hermes/EmberJSON boundary as Ignis;
* validate and canonicalize the invocation before policy or execution;
* bind approval to source, destination, integer minor units, and currency;
* require an exact, user-visible transfer reference;
* issue turn-local, single-use authority; and
* reject tool calls emitted during the answer-only phase.

Build from the repository root:

    mojo build -I third_party/EmberJSON -I . \
        examples/banking_agent/banking_agent.mojo \
        -o /tmp/ignis-banking-example
    /tmp/ignis-banking-example
"""

from emberjson import parse
from ignis_json import HermesToolCodec, ToolCall, decode_tool_call


comptime BALANCE = "check_balance"
comptime TRANSFER = "transfer_funds"


def banking_tools_json() -> String:
    """Schemas use integer minor units, never floating-point money."""
    return (
        "["
        + '{"type":"function","function":{"name":"check_balance",'
        + '"description":"Return the available balance for one account.",'
        + '"parameters":{"type":"object","additionalProperties":false,'
        + '"properties":{"account_id":{"type":"string","pattern":"^ACC-[0-9]+$"}},'
        + '"required":["account_id"]}}},'
        + '{"type":"function","function":{"name":"transfer_funds",'
        + '"description":"Transfer integer minor currency units between accounts. '
        + 'The host requires a separate exact confirmation before execution.",'
        + '"parameters":{"type":"object","additionalProperties":false,'
        + '"properties":{"from_account":{"type":"string","pattern":"^ACC-[0-9]+$"},'
        + '"to_account":{"type":"string","pattern":"^ACC-[0-9]+$"},'
        + '"amount_cents":{"type":"integer","minimum":1,"maximum":100000000},'
        + '"currency":{"type":"string","enum":["USD"]}},'
        + '"required":["from_account","to_account","amount_cents","currency"]}}}'
        + "]"
    )


def is_identifier_code(code: Int) -> Bool:
    return (
        (code >= 48 and code <= 57)
        or (code >= 65 and code <= 90)
        or (code >= 97 and code <= 122)
        or code == 45
        or code == 95
    )


def is_confirmation(text: String) -> Bool:
    var lower = text.lower()
    if (
        "don't confirm" in lower or "do not confirm" in lower
        or "cannot confirm" in lower or "can't confirm" in lower
        or "not confirm" in lower or "don't approve" in lower
        or "do not approve" in lower or "don't proceed" in lower
        or "do not proceed" in lower or "not proceed" in lower
    ):
        return False
    return (
        contains_exact_identifier(text, "confirm")
        or "i approve" in lower
        or "go ahead" in lower
        or "yes, proceed" in lower
        or "yes proceed" in lower
    )


def is_cancellation(text: String) -> Bool:
    var lower = text.lower()
    if (
        "do not cancel" in lower or "don't cancel" in lower
        or "not cancel" in lower or "never cancel" in lower
    ):
        return False
    return "cancel" in lower or "never mind" in lower or "nevermind" in lower


def contains_exact_identifier(text: String, identifier: String) -> Bool:
    """Token-aware membership: XFER-0001 never matches XFER-00010."""
    var wanted = identifier.lower()
    var token = String("")
    for ch in text.codepoints():
        var code = Int(ch)
        if is_identifier_code(code):
            token += String(ch).lower()
        else:
            if token == wanted:
                return True
            token = ""
    return token == wanted


def confirmation_binds_only_transfer(text: String, transfer_id: String) -> Bool:
    """Require exactly the pending XFER-* identifier and no competing one."""
    var wanted = transfer_id.lower()
    if not contains_exact_identifier(text, transfer_id):
        return False
    var token = String("")
    var saw_wanted = False
    for ch in text.codepoints():
        var code = Int(ch)
        if is_identifier_code(code):
            token += String(ch).lower()
            continue
        if "xfer-" in token:
            if token != wanted:
                return False
            saw_wanted = True
        token = ""
    if "xfer-" in token:
        if token != wanted:
            return False
        saw_wanted = True
    return saw_wanted


def is_valid_account(account: String) -> Bool:
    var upper = account.upper()
    var index = 0
    for ch in upper.codepoints():
        var code = Int(ch)
        if index == 0 and code != 65:  # A
            return False
        if index == 1 and code != 67:  # C
            return False
        if index == 2 and code != 67:  # C
            return False
        if index == 3 and code != 45:  # -
            return False
        if index >= 4 and (code < 48 or code > 57):
            return False
        index += 1
    return index > 4


def is_canonical_minor_units(text: String) -> Bool:
    """Accept 1..100,000,000 with no sign, decimal point, or leading zero."""
    var index = 0
    var value = 0
    for ch in text.codepoints():
        var code = Int(ch)
        if code < 48 or code > 57:
            return False
        # The declared ceiling has nine digits; reject longer input before an
        # adversarial string can overflow the host integer during accumulation.
        if index >= 9:
            return False
        if index == 0 and code == 48:
            return False
        value = value * 10 + code - 48
        if value > 100000000:
            return False
        index += 1
    return index > 0 and value > 0


def parse_minor_units(text: String) -> Int:
    var value = 0
    for ch in text.codepoints():
        value = value * 10 + Int(ch) - 48
    return value


def money(amount_cents: Int, currency: String) -> String:
    var whole = amount_cents // 100
    var cents = amount_cents % 100
    var suffix = String(cents)
    if cents < 10:
        suffix = "0" + suffix
    return String(whole) + "." + suffix + " " + currency


struct BankingInvocation(Movable):
    """Validated command crossing the untrusted-model/host boundary."""

    var ok: Bool
    var error: String
    var name: String
    var account_id: String
    var from_account: String
    var to_account: String
    var amount_cents: Int
    var currency: String

    def __init__(out self):
        self.ok = False
        self.error = ""
        self.name = ""
        self.account_id = ""
        self.from_account = ""
        self.to_account = ""
        self.amount_cents = 0
        self.currency = ""

    def action_key(self) -> String:
        if not self.ok or self.name != TRANSFER:
            return ""
        return (
            TRANSFER + "|from=" + self.from_account
            + "|to=" + self.to_account
            + "|amount_cents=" + String(self.amount_cents)
            + "|currency=" + self.currency
        )

    def summary(self) -> String:
        return (
            money(self.amount_cents, self.currency)
            + " from " + self.from_account + " to " + self.to_account
        )


def has_exact_argument_count(call: ToolCall, expected: Int) raises -> Bool:
    var parsed = parse(call.inner_json)
    ref root = parsed.object()
    ref args = root["arguments"].object()
    return len(args) == expected


def verify_banking_call(call: ToolCall) raises -> BankingInvocation:
    """Fail closed before policy evaluation or ledger mutation."""
    var inv = BankingInvocation()
    if not call.is_valid():
        inv.error = "invalid_tool_call"
        return inv^
    inv.name = call.name

    if call.name == BALANCE:
        if not call.has_arg("account_id") or not has_exact_argument_count(call, 1):
            inv.error = "check_balance requires exactly account_id"
            return inv^
        var account_id = call.arg("account_id").upper()
        if not is_valid_account(account_id):
            inv.error = "invalid account_id"
            return inv^
        inv.account_id = account_id
        inv.ok = True
        return inv^

    if call.name != TRANSFER:
        inv.error = "unknown banking tool: " + call.name
        return inv^

    if not (
        call.has_arg("from_account") and call.has_arg("to_account")
        and call.has_arg("amount_cents") and call.has_arg("currency")
        and has_exact_argument_count(call, 4)
    ):
        inv.error = "transfer_funds requires exactly from_account, to_account, amount_cents, currency"
        return inv^

    var from_account = call.arg("from_account").upper()
    var to_account = call.arg("to_account").upper()
    var amount_text = call.arg("amount_cents")
    var currency = call.arg("currency").upper()
    if not is_valid_account(from_account) or not is_valid_account(to_account):
        inv.error = "invalid transfer account"
        return inv^
    if from_account == to_account:
        inv.error = "source and destination must differ"
        return inv^
    if not is_canonical_minor_units(amount_text):
        inv.error = "amount_cents must be a canonical positive integer"
        return inv^
    if currency != "USD":
        inv.error = "unsupported currency"
        return inv^

    inv.from_account = from_account
    inv.to_account = to_account
    inv.amount_cents = parse_minor_units(amount_text)
    inv.currency = currency
    inv.ok = True
    return inv^


struct ApprovalGrant(Movable):
    """An opaque, single-use capability valid for one policy turn."""

    var available: Bool
    var turn_id: Int
    var action_key: String

    def __init__(out self):
        self.available = False
        self.turn_id = 0
        self.action_key = ""

    def __init__(out self, turn_id: Int, action_key: String):
        self.available = True
        self.turn_id = turn_id
        self.action_key = action_key


struct TransferPolicy(Movable):
    """Persistent pending intent; authority itself never persists across turns."""

    var turn_id: Int
    var next_transfer_number: Int
    var pending_id: String
    var pending_action_key: String

    def __init__(out self):
        self.turn_id = 0
        self.next_transfer_number = 1
        self.pending_id = ""
        self.pending_action_key = ""

    def has_pending(self) -> Bool:
        return self.pending_id != "" and self.pending_action_key != ""

    def propose(mut self, action_key: String) -> String:
        if action_key == "":
            return ""
        self.pending_id = "XFER-" + four_digits(self.next_transfer_number)
        self.next_transfer_number += 1
        self.pending_action_key = action_key
        return self.pending_id

    def begin_turn(mut self, user_text: String) -> ApprovalGrant:
        self.turn_id += 1
        if is_cancellation(user_text):
            self.pending_id = ""
            self.pending_action_key = ""
            return ApprovalGrant()
        if (
            self.has_pending() and is_confirmation(user_text)
            and confirmation_binds_only_transfer(user_text, self.pending_id)
        ):
            return ApprovalGrant(self.turn_id, self.pending_action_key)
        return ApprovalGrant()

    def authorize(mut self, mut grant: ApprovalGrant, candidate_key: String) -> Bool:
        # Every attempted use consumes the grant, including a mismatch.
        if not grant.available:
            return False
        grant.available = False
        var allowed = (
            grant.turn_id == self.turn_id
            and grant.action_key == candidate_key
            and self.pending_action_key == candidate_key
        )
        grant.action_key = ""
        if allowed:
            self.pending_id = ""
            self.pending_action_key = ""
        return allowed


def four_digits(value: Int) -> String:
    if value < 10:
        return "000" + String(value)
    if value < 100:
        return "00" + String(value)
    if value < 1000:
        return "0" + String(value)
    return String(value)


struct Ledger(Movable):
    """Small deterministic ledger; execution remains host-owned and typed."""

    var acc_001_cents: Int
    var acc_002_cents: Int
    var acc_003_cents: Int
    var transfer_count: Int
    var last_action_key: String

    def __init__(out self):
        self.acc_001_cents = 245000
        self.acc_002_cents = 35000
        self.acc_003_cents = 12500
        self.transfer_count = 0
        self.last_action_key = ""

    def has_account(self, account: String) -> Bool:
        return account == "ACC-001" or account == "ACC-002" or account == "ACC-003"

    def balance(self, account: String) raises -> Int:
        if account == "ACC-001":
            return self.acc_001_cents
        if account == "ACC-002":
            return self.acc_002_cents
        if account == "ACC-003":
            return self.acc_003_cents
        raise Error("unknown account: " + account)

    def set_balance(mut self, account: String, value: Int) raises:
        if account == "ACC-001":
            self.acc_001_cents = value
            return
        if account == "ACC-002":
            self.acc_002_cents = value
            return
        if account == "ACC-003":
            self.acc_003_cents = value
            return
        raise Error("unknown account: " + account)

    def execute_balance(self, inv: BankingInvocation) raises -> String:
        if not inv.ok or inv.name != BALANCE:
            raise Error("refusing unverified balance invocation")
        return "Account " + inv.account_id + " has " + money(self.balance(inv.account_id), "USD") + "."

    def execute_transfer(mut self, inv: BankingInvocation) raises -> String:
        if not inv.ok or inv.name != TRANSFER:
            raise Error("refusing unverified transfer invocation")
        var source_balance = self.balance(inv.from_account)
        if source_balance < inv.amount_cents:
            raise Error("insufficient funds")
        var destination_balance = self.balance(inv.to_account)
        self.set_balance(inv.from_account, source_balance - inv.amount_cents)
        self.set_balance(inv.to_account, destination_balance + inv.amount_cents)
        self.transfer_count += 1
        self.last_action_key = inv.action_key()
        return "Transferred " + inv.summary() + "."


struct ScriptedBackend(Movable):
    """Deterministic Engine-shaped fixture: no model, network, or credentials."""

    var outputs: List[String]
    var cursor: Int
    var tool_enabled_calls: Int
    var answer_only_calls: Int

    def __init__(out self):
        self.outputs = List[String]()
        self.cursor = 0
        self.tool_enabled_calls = 0
        self.answer_only_calls = 0

    def push(mut self, output: String):
        self.outputs.append(output)

    def generate(
        mut self,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> String:
        if tools_json == "" or max_new_tokens <= 0:
            raise Error("invalid backend request")
        if allow_tools:
            self.tool_enabled_calls += 1
        else:
            # A real adapter must remove callable tool metadata in this branch.
            # The host still treats any emitted tool syntax as a violation.
            self.answer_only_calls += 1
        if self.cursor >= len(self.outputs):
            raise Error("scripted backend exhausted")
        var output = self.outputs[self.cursor]
        self.cursor += 1
        return output


struct TurnResult(Movable):
    var status: String
    var display: String
    var executed: Bool

    def __init__(out self, status: String, display: String, executed: Bool = False):
        self.status = status
        self.display = display
        self.executed = executed


struct BankingAgent(Movable):
    var policy: TransferPolicy
    var ledger: Ledger
    var audit: List[String]
    var replay: List[String]

    def __init__(out self):
        self.policy = TransferPolicy()
        self.ledger = Ledger()
        self.audit = List[String]()
        self.replay = List[String]()

    def record(mut self, event: String):
        self.audit.append(event)

    def answer_only(
        mut self,
        mut backend: ScriptedBackend,
        verified_result: String,
    ) raises -> String:
        var raw = backend.generate(banking_tools_json(), 64, False)
        var codec = HermesToolCodec()
        var call = decode_tool_call(codec, raw)
        if call.present:
            self.replay.append(raw)
            self.record("model.answer_only_violation")
            return "Verified result: " + verified_result
        return raw

    def process_turn(
        mut self,
        mut backend: ScriptedBackend,
        user_text: String,
    ) raises -> TurnResult:
        var had_pending = self.policy.has_pending()
        var pending_before = self.policy.pending_id
        var cancelled = is_cancellation(user_text)
        var confirmation_attempt = is_confirmation(user_text)
        var grant = self.policy.begin_turn(user_text)

        if cancelled and had_pending:
            self.record("policy.cancelled transfer_id=" + pending_before)
            return TurnResult("cancelled", "Cancelled " + pending_before + "; no funds moved.")
        if confirmation_attempt and had_pending and not grant.available:
            self.record("policy.confirmation_rejected transfer_id=" + pending_before)

        var raw = backend.generate(banking_tools_json(), 192, True)
        var codec = HermesToolCodec()
        var call = decode_tool_call(codec, raw)
        if not call.present:
            self.record("turn.completed tool=none")
            return TurnResult("answered", raw)
        self.replay.append(raw)
        if not call.ok:
            self.record("tool.rejected error=" + call.error)
            return TurnResult("rejected", "Rejected malformed tool call: " + call.error)

        var inv = verify_banking_call(call)
        if not inv.ok:
            self.record("tool.rejected error=" + inv.error)
            return TurnResult("rejected", "Rejected tool call: " + inv.error)

        if inv.name == BALANCE:
            if not self.ledger.has_account(inv.account_id):
                self.record("tool.rejected error=unknown_account")
                return TurnResult("rejected", "Rejected tool call: unknown account")
            var result = self.ledger.execute_balance(inv^)
            self.record("tool.finished name=check_balance ok=true")
            return TurnResult("executed", self.answer_only(backend, result), True)

        if (
            not self.ledger.has_account(inv.from_account)
            or not self.ledger.has_account(inv.to_account)
        ):
            self.record("tool.rejected error=unknown_account")
            return TurnResult("rejected", "Rejected tool call: unknown account")
        if self.ledger.balance(inv.from_account) < inv.amount_cents:
            self.record("tool.rejected error=insufficient_funds")
            return TurnResult("rejected", "Rejected transfer: insufficient funds")

        var candidate_key = inv.action_key()
        if grant.available:
            if self.policy.authorize(grant, candidate_key):
                var result = self.ledger.execute_transfer(inv^)
                self.record("policy.approved action_key=" + candidate_key)
                self.record("tool.finished name=transfer_funds ok=true")
                return TurnResult("executed", self.answer_only(backend, result), True)
            self.record("policy.denied reason=authorization_mismatch")
            var note = (
                "Transfer proposal did not match " + pending_before
                + "; the one-use approval was consumed and no funds moved."
            )
            return TurnResult("denied", self.answer_only(backend, note))

        if self.policy.has_pending():
            self.record("policy.denied reason=exact_confirmation_required")
            var note = (
                "Pending transfer " + self.policy.pending_id
                + " still requires an exact confirmation; no funds moved."
            )
            return TurnResult("approval_required", self.answer_only(backend, note))

        var transfer_id = self.policy.propose(candidate_key)
        self.record("tool.approval_requested transfer_id=" + transfer_id + " action_key=" + candidate_key)
        self.record("policy.denied reason=exact_confirmation_required")
        var note = (
            "Review " + transfer_id + ": " + inv.summary()
            + ". Reply `confirm " + transfer_id + "` to authorize exactly this transfer."
        )
        return TurnResult("approval_required", self.answer_only(backend, note))


def tool_call(name: String, arguments: String) -> String:
    return '<tool_call>\n{"name":"' + name + '","arguments":' + arguments + "}\n</tool_call>"


def balance_call(account_id: String) -> String:
    return tool_call(BALANCE, '{"account_id":"' + account_id + '"}')


def transfer_call(
    from_account: String,
    to_account: String,
    amount_cents: String,
    currency: String = "USD",
) -> String:
    return tool_call(
        TRANSFER,
        '{"from_account":"' + from_account
        + '","to_account":"' + to_account
        + '","amount_cents":' + amount_cents
        + ',"currency":"' + currency + '"}',
    )


def transfer_string_amount_call(amount: String) -> String:
    return tool_call(
        TRANSFER,
        '{"from_account":"ACC-001","to_account":"ACC-002",'
        + '"amount_cents":"' + amount + '","currency":"USD"}',
    )


def backend2(first: String, second: String) -> ScriptedBackend:
    var backend = ScriptedBackend()
    backend.push(first)
    backend.push(second)
    return backend^


def _check(condition: Bool, name: String) raises:
    if not condition:
        raise Error("FAIL " + name)
    print("PASS " + name)


def audit_has(agent: BankingAgent, text: String) -> Bool:
    for event in agent.audit:
        if text in event:
            return True
    return False


def test_balance() raises:
    var agent = BankingAgent()
    var backend = backend2(balance_call("ACC-001"), "ACC-001 has 2,450.00 USD available.")
    var result = agent.process_turn(backend, "What is my ACC-001 balance?")
    _check(result.executed and result.status == "executed", "read-only balance executes")
    _check(backend.answer_only_calls == 1, "balance response uses answer-only generation")


def test_exact_approval_and_answer_only_suppression() raises:
    var agent = BankingAgent()
    var proposal = backend2(
        transfer_call("ACC-001", "ACC-002", "10000"),
        "Please review and confirm the transfer reference.",
    )
    var first = agent.process_turn(
        proposal, "Transfer 100 USD from ACC-001 to ACC-002."
    )
    _check(first.status == "approval_required", "unconfirmed transfer is denied")
    _check(agent.policy.pending_id == "XFER-0001", "proposal gets a stable reference")
    _check(agent.ledger.transfer_count == 0, "denial does not mutate the ledger")

    var malicious_answer = transfer_call("ACC-001", "ACC-003", "99900")
    var confirmation = backend2(
        transfer_call("ACC-001", "ACC-002", "10000"), malicious_answer
    )
    var second = agent.process_turn(confirmation, "I confirm XFER-0001.")
    _check(second.executed, "exact reference authorizes exact transfer")
    _check(agent.ledger.acc_001_cents == 235000, "source debited exactly once")
    _check(agent.ledger.acc_002_cents == 45000, "destination credited exactly once")
    _check(agent.ledger.transfer_count == 1, "one confirmation executes one transfer")
    _check(confirmation.answer_only_calls == 1, "post-tool generation is answer-only")
    _check(
        audit_has(agent, "model.answer_only_violation")
        and "Verified result:" in second.display,
        "answer-only tool output is suppressed and replaced by verified result",
    )


def test_bare_confirmation_denied() raises:
    var agent = BankingAgent()
    var proposal = backend2(
        transfer_call("ACC-001", "ACC-002", "10000"), "Confirmation required."
    )
    _ = agent.process_turn(proposal, "Transfer 100 USD.")
    var bare = backend2(
        transfer_call("ACC-001", "ACC-002", "10000"), "Name the transfer reference."
    )
    var result = agent.process_turn(bare, "Yes, I confirm.")
    _check(result.status == "approval_required", "bare confirmation stays closed")
    _check(agent.ledger.transfer_count == 0, "bare confirmation moves no funds")

    var prefix = backend2(
        transfer_call("ACC-001", "ACC-002", "10000"), "Use the exact transfer reference."
    )
    var prefix_result = agent.process_turn(prefix, "I confirm XFER-00010.")
    _check(prefix_result.status == "approval_required", "reference prefix collision stays closed")

    var ambiguous = backend2(
        transfer_call("ACC-001", "ACC-002", "10000"), "Confirm only one transfer reference."
    )
    var ambiguous_result = agent.process_turn(
        ambiguous, "I confirm XFER-0001, not XFER-9999."
    )
    _check(ambiguous_result.status == "approval_required", "competing reference stays closed")
    _check(agent.ledger.transfer_count == 0, "ambiguous confirmation moves no funds")


def test_cross_transfer_mismatch() raises:
    var agent = BankingAgent()
    var proposal = backend2(
        transfer_call("ACC-001", "ACC-002", "10000"), "Confirmation required."
    )
    _ = agent.process_turn(proposal, "Transfer 100 USD to ACC-002.")

    var retarget = backend2(
        transfer_call("ACC-001", "ACC-003", "10000"), "Transfer mismatch; denied."
    )
    var result = agent.process_turn(retarget, "I confirm XFER-0001.")
    _check(result.status == "denied", "destination retarget is denied")
    _check(agent.ledger.transfer_count == 0, "retarget moves no funds")
    _check(
        agent.policy.pending_id == "XFER-0001",
        "retarget cannot replace the stored pending intent",
    )



def test_grant_is_single_use() raises:
    var policy = TransferPolicy()
    var key = String(
        "transfer_funds|from=ACC-001|to=ACC-002|amount_cents=10000|currency=USD"
    )
    _ = policy.propose(key)
    var grant = policy.begin_turn("I confirm XFER-0001.")
    var wrong_key = String(
        "transfer_funds|from=ACC-001|to=ACC-003|amount_cents=10000|currency=USD"
    )
    _check(not policy.authorize(grant, wrong_key), "mismatched grant use is denied")
    _check(
        not policy.authorize(grant, key),
        "mismatched use consumes the one-turn grant",
    )


def test_amount_mismatch() raises:
    var agent = BankingAgent()
    var proposal = backend2(
        transfer_call("ACC-001", "ACC-002", "10000"), "Confirmation required."
    )
    _ = agent.process_turn(proposal, "Transfer 100 USD.")
    var changed = backend2(
        transfer_call("ACC-001", "ACC-002", "99900"), "Amount mismatch; denied."
    )
    var result = agent.process_turn(changed, "Confirm XFER-0001.")
    _check(result.status == "denied", "changed amount is denied")
    _check(agent.ledger.transfer_count == 0, "changed amount moves no funds")


def test_cancellation() raises:
    var agent = BankingAgent()
    var proposal = backend2(
        transfer_call("ACC-001", "ACC-002", "10000"), "Confirmation required."
    )
    _ = agent.process_turn(proposal, "Transfer 100 USD.")
    var unused = ScriptedBackend()
    var result = agent.process_turn(unused, "Cancel XFER-0001; do not transfer it.")
    _check(result.status == "cancelled", "cancellation clears pending transfer")
    _check(not agent.policy.has_pending(), "cancellation clears pending authority")
    _check(unused.tool_enabled_calls == 0, "cancellation does not consult the model")


def test_untrusted_tool_outputs() raises:
    var malformed_agent = BankingAgent()
    var malformed = ScriptedBackend()
    malformed.push('<tool_call>\n{"name":"transfer_funds","arguments": }\n</tool_call>')
    var malformed_result = malformed_agent.process_turn(malformed, "Transfer funds.")
    _check(malformed_result.status == "rejected", "malformed tool JSON is rejected")

    var unknown_agent = BankingAgent()
    var unknown = ScriptedBackend()
    unknown.push(tool_call("close_account", '{"account_id":"ACC-001"}'))
    var unknown_result = unknown_agent.process_turn(unknown, "Close my account.")
    _check(unknown_result.status == "rejected", "unknown tool is rejected")

    var decimal_agent = BankingAgent()
    var decimal = ScriptedBackend()
    decimal.push(transfer_string_amount_call("100.00"))
    var decimal_result = decimal_agent.process_turn(decimal, "Transfer 100 USD.")
    _check(decimal_result.status == "rejected", "decimal amount alias is rejected")

    var leading_zero_agent = BankingAgent()
    var leading_zero = ScriptedBackend()
    leading_zero.push(transfer_string_amount_call("010000"))
    var leading_zero_result = leading_zero_agent.process_turn(
        leading_zero, "Transfer 100 USD."
    )
    _check(leading_zero_result.status == "rejected", "leading-zero amount alias is rejected")

    var extra_agent = BankingAgent()
    var extra = ScriptedBackend()
    extra.push(
        tool_call(
            TRANSFER,
            '{"from_account":"ACC-001","to_account":"ACC-002",'
            + '"amount_cents":10000,"currency":"USD","urgent":1}',
        )
    )
    var extra_result = extra_agent.process_turn(extra, "Transfer 100 USD.")
    _check(extra_result.status == "rejected", "extra transfer argument is rejected")

    var account_agent = BankingAgent()
    var unknown_account = ScriptedBackend()
    unknown_account.push(transfer_call("ACC-999", "ACC-002", "10000"))
    var account_result = account_agent.process_turn(
        unknown_account, "Transfer 100 USD from ACC-999."
    )
    _check(account_result.status == "rejected", "unknown ledger account fails cleanly")


def main() raises:
    print("Ignis banking agent — deterministic, model-free verification\n")
    test_balance()
    test_exact_approval_and_answer_only_suppression()
    test_bare_confirmation_denied()
    test_cross_transfer_mismatch()
    test_grant_is_single_use()
    test_amount_mismatch()
    test_cancellation()
    test_untrusted_tool_outputs()
    print("\nBANKING_AGENT_OK")
