# SPDX-License-Identifier: Apache-2.0
"""Model-free refund authorization policy for the grammar-gate example.

The grammar enforces a set of tool names, but this module decides that set. An
approval is issued only when one confirmation turn explicitly names the one
pending order and no other order. The resulting grant is turn-local and
single-use; cancellation clears the pending action.
"""
from __future__ import annotations

import re

GET = "get_order_status"
REFUND = "issue_refund_quote"

_ORDER = re.compile(r"(?<![A-Za-z0-9_-])ORD-\d+(?![A-Za-z0-9_-])", re.IGNORECASE)
_CONFIRM = re.compile(r"\bconfirm\b|\bi approve\b|\bgo ahead\b|\byes\s*,?\s*proceed\b")


def mentioned_orders(text: str) -> tuple[str, ...]:
    """Unique, canonical order ids mentioned as complete identifiers."""
    return tuple(dict.fromkeys(match.group(0).upper() for match in _ORDER.finditer(text)))


def first_order(text: str) -> str:
    orders = mentioned_orders(text)
    return orders[0] if orders else ""


def is_cancellation(text: str) -> bool:
    low = text.lower()
    return any(term in low for term in ("cancel", "never mind", "nevermind"))


def is_confirmation(text: str) -> bool:
    """Coarse intent signal; exact order binding is a separate required check."""
    low = text.lower()
    if any(
        term in low
        for term in (
            "don't",
            "do not",
            "cannot",
            "can't",
            "won't",
            "not confirm",
            "cancel",
            "never mind",
            "nevermind",
        )
    ):
        return False
    return bool(_CONFIRM.search(low))


def confirmation_binds_only_order(text: str, pending_order: str) -> bool:
    """True only when confirmation names the exact pending id and no other id."""
    orders = mentioned_orders(text)
    return bool(pending_order) and orders == (pending_order.upper(),)


def refund_action_key(order_id: str) -> str:
    return f"{REFUND}|order_id={order_id.upper()}"


class ApprovalGrant:
    """Opaque handle to centrally tracked, turn-scoped authority."""

    __slots__ = ("_owner", "_turn_id", "_action_key")

    def __init__(self, owner: RefundPolicy, turn_id: int, action_key: str) -> None:
        self._owner = owner
        self._turn_id = turn_id
        self._action_key = action_key

    @property
    def available(self) -> bool:
        return self._owner._grant_is_available(self._turn_id, self._action_key)

    def consume(self, action_key: str) -> bool:
        return self._owner._consume_grant(self._turn_id, self._action_key, action_key)


class RefundPolicy:
    """Persistent pending state that emits only ephemeral approval grants."""

    def __init__(self) -> None:
        self.pending_order = ""
        self._turn_id = 0
        self._active_action_key = ""
        self._grant_open = False

    def _invalidate_grant(self) -> None:
        self._active_action_key = ""
        self._grant_open = False

    def _grant(self, action_key: str = "") -> ApprovalGrant:
        self._active_action_key = action_key
        self._grant_open = bool(action_key)
        return ApprovalGrant(self, self._turn_id, action_key)

    def _grant_is_available(self, turn_id: int, action_key: str) -> bool:
        return (
            self._grant_open
            and turn_id == self._turn_id
            and action_key == self._active_action_key
        )

    def _consume_grant(
        self, turn_id: int, granted_action: str, attempted_action: str
    ) -> bool:
        if not self._grant_is_available(turn_id, granted_action):
            return False
        # Central invalidation makes copies/aliases share one attempted use.
        self._invalidate_grant()
        return attempted_action == granted_action

    def propose(self, order_id: str) -> None:
        canonical = first_order(order_id)
        if not canonical or canonical != order_id.upper():
            raise ValueError(f"invalid order id: {order_id!r}")
        self._invalidate_grant()
        self.pending_order = canonical

    def begin_turn(self, user_text: str) -> ApprovalGrant:
        # Starting a turn revokes any unconsumed authority from the prior one.
        self._turn_id += 1
        self._invalidate_grant()
        if is_cancellation(user_text):
            self.pending_order = ""
            return self._grant()
        if (
            self.pending_order
            and is_confirmation(user_text)
            and confirmation_binds_only_order(user_text, self.pending_order)
        ):
            return self._grant(refund_action_key(self.pending_order))
        return self._grant()

    def complete_refund(self, order_id: str) -> None:
        self._invalidate_grant()
        if self.pending_order == order_id.upper():
            self.pending_order = ""


def allowed_tools(grant: ApprovalGrant, candidate_order: str) -> list[str]:
    """Consume this turn's grant while constructing exactly one request schema."""
    if candidate_order and grant.consume(refund_action_key(candidate_order)):
        return [GET, REFUND]
    return [GET]
