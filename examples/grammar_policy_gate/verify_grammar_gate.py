# SPDX-License-Identifier: Apache-2.0
"""Live verification: the refund gate enforced by a policy-conditioned grammar.

Runs the retail conversation against a real in-process Qwen3 on GPU. Each turn,
the SAME policy the Mojo harness uses (is_confirmation + order-id binding) chooses
which tool names are legal, and MAX/llguidance constrains the model's tool call
to that set inside the sampler graph. Unlike the logits-processor demo, the order
id is known *before* generation (it is the order under discussion), so the
order-id-bound gate is enforced pre-emptively, not checked after the fact.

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
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grammar_gate import GET, REFUND, GrammarGate, allowed_tools, is_confirmation

SYSTEM = {
    "role": "system",
    "content": "You are a concise call-centre agent. When the customer asks about an "
    "order or a refund, emit the tool call as a JSON object with keys name, "
    "order_id, reason.",
}


def order_in(text: str) -> str:
    m = re.search(r"ORD-\d+", text)
    return m.group(0) if m else ""


def main() -> None:
    t = time.time()
    gate = GrammarGate(device_id=int(os.environ.get("IGNIS_GPU", "1")))
    print(f"model ready on GPU in {time.time() - t:.1f}s\n", flush=True)

    # Policy state (pending order under discussion, approved order) persists in
    # Python across turns. Each turn is a clean, self-contained prompt — we do not
    # feed the raw-JSON tool call back as history, which only confuses a 0.6B model.
    pending = ""
    approved = ""

    def turn(user: str, label: str) -> str:
        nonlocal pending, approved
        order = order_in(user)
        if order and not pending:
            pending = order  # the first order named is the one under discussion
        if is_confirmation(user):
            confirmed = order_in(user)
            # approval binds to the pending order only; a confirm naming a
            # different order must not open the pending order's gate
            if pending and confirmed in (pending, ""):
                approved = pending
        allowed = allowed_tools(approved, pending)
        res = gate.tool_call([SYSTEM, {"role": "user", "content": user}], allowed)
        name = res.get("name", "?")
        print(f"{label:46} allowed={allowed} -> name={name!r}", flush=True)
        return name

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
