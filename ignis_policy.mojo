# SPDX-License-Identifier: Apache-2.0
"""Shared, model-free authority primitives for consequential tool calls."""


def is_identifier_code(code: Int) -> Bool:
    return (
        (code >= 48 and code <= 57)
        or (code >= 65 and code <= 90)
        or (code >= 97 and code <= 122)
        or code == 45
        or code == 95
    )


def contains_exact_identifier(text: String, identifier: String) -> Bool:
    """Token-aware membership (`ORD-1001` does not match `ORD-10010`)."""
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


def is_confirmation(text: String) -> Bool:
    var lower = text.lower()
    var negated = (
        ("don't confirm" in lower) or ("do not confirm" in lower)
        or ("cannot confirm" in lower) or ("can't confirm" in lower)
        or ("won't confirm" in lower) or ("not confirm" in lower)
        or ("don't approve" in lower) or ("do not approve" in lower)
        or ("don't go ahead" in lower) or ("do not go ahead" in lower)
        or ("can't go ahead" in lower) or ("cannot go ahead" in lower)
        or ("not go ahead" in lower) or ("don't proceed" in lower)
        or ("do not proceed" in lower) or ("not proceed" in lower)
    )
    if negated:
        return False
    return (
        contains_exact_identifier(lower, "confirm")
        or ("i approve" in lower) or ("go ahead" in lower)
        or ("yes, proceed" in lower) or ("yes proceed" in lower)
    )


def is_cancellation(text: String) -> Bool:
    var lower = text.lower()
    if (
        "do not cancel" in lower or "don't cancel" in lower
        or "not cancel" in lower or "never cancel" in lower
    ):
        return False
    return "cancel" in lower or "never mind" in lower or "nevermind" in lower


def confirmation_binds_only_order(text: String, order_id: String) -> Bool:
    """Require the pending id and reject ambiguous conventional ORD-* ids."""
    var wanted = order_id.lower()
    if not contains_exact_identifier(text, order_id):
        return False
    # The public schema permits arbitrary identifiers. For conventional ORD-*
    # ids, reject a confirmation that also names a different order.
    if not ("ord-" in wanted):
        return True
    var token = String("")
    var saw_wanted = False
    for ch in text.codepoints():
        var code = Int(ch)
        if is_identifier_code(code):
            token += String(ch).lower()
            continue
        if "ord-" in token:
            if token != wanted:
                return False
            saw_wanted = True
        token = ""
    if "ord-" in token:
        if token != wanted:
            return False
        saw_wanted = True
    return saw_wanted


def refund_action_key(order_id: String) -> String:
    return "issue_refund_quote|order_id=" + order_id.lower()


struct ApprovalGrant(Movable):
    """Turn-local authority for one exact action and at most one use."""

    var available: Bool
    var action_key: String

    def __init__(out self):
        self.available = False
        self.action_key = ""

    def __init__(out self, action_key: String):
        self.available = True
        self.action_key = action_key

    def consume(mut self, action_key: String) -> Bool:
        # Any attempted use consumes authority; a mismatch cannot be retried.
        if not self.available:
            return False
        self.available = False
        if self.action_key != action_key:
            self.action_key = ""
            return False
        self.action_key = ""
        return True


def begin_refund_turn(user_text: String, mut pending_order: String) -> ApprovalGrant:
    """Derive ephemeral authority from an explicit exact confirmation."""
    if is_cancellation(user_text):
        pending_order = ""
        return ApprovalGrant()
    if (
        pending_order != ""
        and is_confirmation(user_text)
        and confirmation_binds_only_order(user_text, pending_order)
    ):
        return ApprovalGrant(refund_action_key(pending_order))
    return ApprovalGrant()
