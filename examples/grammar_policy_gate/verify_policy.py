# SPDX-License-Identifier: Apache-2.0
"""Model-free checks for exact, cancellation-safe, single-use authorization."""
from copy import copy

from policy import GET, REFUND, RefundPolicy, allowed_tools


def closed(tools: list[str]) -> bool:
    return tools == [GET] and REFUND not in tools


def main() -> None:
    policy = RefundPolicy()
    policy.propose("ORD-1001")

    assert closed(allowed_tools(policy.begin_turn("Yes, I confirm."), policy.pending_order))
    assert policy.pending_order == "ORD-1001"

    assert closed(
        allowed_tools(
            policy.begin_turn("I confirm the refund for ORD-9999."), policy.pending_order
        )
    )
    assert policy.pending_order == "ORD-1001"

    assert closed(
        allowed_tools(
            policy.begin_turn("I confirm ORD-1001, not ORD-9999."), policy.pending_order
        )
    )
    assert policy.pending_order == "ORD-1001"

    assert closed(
        allowed_tools(
            policy.begin_turn("I confirm ORD-10010."), policy.pending_order
        )
    )

    unconfirmed = policy.begin_turn("The refund for ORD-1001 is still unconfirmed.")
    assert closed(allowed_tools(unconfirmed, policy.pending_order))

    stale = policy.begin_turn("Yes, I confirm the refund for ORD-1001.")
    assert stale.available
    policy.begin_turn("Please tell me more first.")
    assert not stale.available
    assert closed(allowed_tools(stale, policy.pending_order))

    exact = policy.begin_turn("Yes, I confirm the refund for ORD-1001.")
    alias = copy(exact)
    assert allowed_tools(exact, policy.pending_order) == [GET, REFUND]
    assert closed(allowed_tools(alias, policy.pending_order))  # centrally consumed once

    mismatched_use = policy.begin_turn("I confirm the refund for ORD-1001.")
    assert closed(allowed_tools(mismatched_use, "ORD-9999"))
    assert closed(allowed_tools(mismatched_use, policy.pending_order))

    cancelled = policy.begin_turn("Cancel it; I confirm the refund for ORD-1001.")
    assert policy.pending_order == ""
    assert closed(allowed_tools(cancelled, "ORD-1001"))

    policy.propose("ORD-1001")
    negated = policy.begin_turn("Do not confirm the refund for ORD-1001.")
    assert closed(allowed_tools(negated, policy.pending_order))

    exact = policy.begin_turn("I approve the refund for ORD-1001.")
    assert allowed_tools(exact, policy.pending_order) == [GET, REFUND]
    policy.complete_refund("ORD-1001")
    assert policy.pending_order == ""

    policy.propose("ord-1001")
    exact = policy.begin_turn("I confirm the refund for ord-1001.")
    assert allowed_tools(exact, "ord-1001") == [GET, REFUND]

    try:
        policy.propose("ABC-1001")
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported order-id format must fail closed")

    print("GRAMMAR_POLICY_OK")


if __name__ == "__main__":
    main()
