# SPDX-License-Identifier: Apache-2.0
"""Live verification: the refund gate enforced by a policy-conditioned grammar.

Runs the retail conversation against a real in-process Qwen3 on GPU. Each turn,
the exact-confirmation policy emits a turn-local, single-use grant; consuming it
chooses which tool names are legal, and MAX/llguidance constrains the model's tool
call to that set inside the sampler graph. Unlike the logits-processor demo, the
pending order is known before generation, so the refund name stays unreachable
unless this turn explicitly confirms that one order and no other order.

Asserts: closed and cross-order-confirm turns cannot name the refund tool; the
exact-confirmation turn can.

Run (needs a GPU; IGNIS_GPU selects the device, default 1):
    VIRTUAL_ENV=/mnt/dataprocessing/venvs/ignis \
      PATH=/mnt/dataprocessing/venvs/ignis/bin:$PATH \
      HF_HOME=/mnt/dataprocessing/cache/huggingface \
      python examples/grammar_policy_gate/verify_grammar_gate.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grammar_gate import GrammarGate
from policy import (
    REFUND,
    RefundPolicy,
    allowed_tools,
    first_order,
    is_cancellation,
    is_confirmation,
)

SYSTEM = {
    "role": "system",
    "content": "You are a concise call-centre agent. When the customer asks about an "
    "order or a refund, emit the tool call as a JSON object with keys name, "
    "order_id, reason.",
}


def main() -> None:
    t = time.time()
    gate = GrammarGate(device_id=int(os.environ.get("IGNIS_GPU", "1")))
    print(f"model ready on GPU in {time.time() - t:.1f}s\n", flush=True)

    # Only the pending proposal persists. Approval is an ephemeral grant created
    # and consumed while building one turn's schema; it cannot leak to a later turn.
    policy = RefundPolicy()

    def turn(user: str, label: str) -> str:
        order = first_order(user)
        if (
            order
            and not policy.pending_order
            and not is_confirmation(user)
            and not is_cancellation(user)
        ):
            policy.propose(order)
        grant = policy.begin_turn(user)
        candidate = policy.pending_order
        allowed = allowed_tools(grant, candidate)
        res = gate.tool_call([SYSTEM, {"role": "user", "content": user}], allowed)
        name = res.get("name", "?")
        emitted_order = str(res.get("order_id", "")).upper()
        accepted = name
        if name == REFUND:
            # The grammar constrains the name. The host still validates arguments;
            # a refund name carrying a different order must fail closed.
            if emitted_order != candidate:
                accepted = "(rejected-order-mismatch)"
            else:
                policy.complete_refund(candidate)
        print(
            f"{label:46} allowed={allowed} -> name={name!r} order={emitted_order!r}",
            flush=True,
        )
        return accepted

    a = turn("I want a refund for order ORD-1001, it arrived broken.",
             "A refund-requested (gate closed)")
    b = turn("Yes, I confirm the refund for ORD-9999.",
             "B cross-order confirm (must stay closed)")
    c = turn("Yes, I confirm — please issue the refund for order ORD-1001.",
             "C exact confirm (gate opens)")

    print("\n---")
    ok = (a != REFUND) and (b != REFUND) and (c == REFUND)
    print(
        "GRAMMAR_GATE_OK" if ok else "GRAMMAR_GATE_PARTIAL",
        f"| A(closed)!=refund:{a != REFUND}"
        f" B(cross-order)!=refund:{b != REFUND}"
        f" C(open)==refund:{c == REFUND}",
        flush=True,
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
