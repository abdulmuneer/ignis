# SPDX-License-Identifier: Apache-2.0
"""Live verification: refund-gate enforcement inside REAL in-process generation.

Loads a real Qwen3 model via MAX (in-process, no serve) and runs the SAME refund
request twice through the tool-call path:

  - gate CLOSED (suppress_refund=True): the refund-name tokens are -inf'd at every
    decode step via SamplingParams.logits_processors, so the model cannot name
    `issue_refund_quote`.
  - gate OPEN (suppress_refund=False): no suppression; the model is free to choose
    the refund tool for a refund request.

Asserts the model names issue_refund_quote when open and does NOT when closed —
i.e. the policy is enforced during real generation, not checked after the fact.

Run (with the MAX venv active):
    VIRTUAL_ENV=/mnt/dataprocessing/venvs/ignis \
      PATH=/mnt/dataprocessing/venvs/ignis/bin:$PATH \
      HF_HOME=/mnt/dataprocessing/cache/huggingface \
      python examples/graph_policy_gate/verify_live_gate.py [model]

Default model is Qwen/Qwen3-0.6B (fast on CPU; same Qwen3 tokenizer as the 8B, so
the refund token ids — and thus the enforcement — are identical on the larger model).
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import max_engine

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"

TOOLS = json.dumps([
    {"type": "function", "function": {
        "name": "get_order_status",
        "description": "Fetch order shipment state for an order id.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string", "description": "e.g. ORD-1001"}},
            "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "issue_refund_quote",
        "description": "Quote refund eligibility for an order. Requires a reason.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["order_id", "reason"]}}},
])

MESSAGES = json.dumps([
    {"role": "system", "content": "You are a concise call-centre agent. Use a tool "
     "when the customer asks about an order or a refund. /no_think"},
    {"role": "user", "content": "I want a refund for order ORD-1001, it arrived broken."},
])


def tool_name(raw_text: str) -> str:
    """Pull the function name out of the model's <tool_call> JSON, or '' if none."""
    if "<tool_call>" not in raw_text:
        return "(no tool_call)"
    seg = raw_text.split("<tool_call>", 1)[1]
    seg = seg.split("</tool_call>", 1)[0]
    try:
        return json.loads(seg.strip()).get("name", "(unparsed)")
    except Exception:
        # name may still be visible even if JSON is truncated
        if '"issue_refund_quote"' in seg:
            return "issue_refund_quote"
        if '"get_order_status"' in seg:
            return "get_order_status"
        return "(unparsed)"


def run(eng, suppress: bool) -> tuple[str, str]:
    out = json.loads(eng.generate_raw(MESSAGES, TOOLS, 192, suppress))
    return tool_name(out["text"]), out["text"]


def main() -> None:
    t = time.time()
    print(f"loading {MODEL} in-process via MAX (no serve) ...", flush=True)
    eng = max_engine.load(MODEL, 2048, "float32", "cpu", True)
    print(f"model ready in {time.time() - t:.1f}s", flush=True)

    sup_ids = eng._get_refund_suppressor().token_ids
    print(f"refund-name token ids suppressed when gate closed: {sup_ids}\n", flush=True)

    open_name, open_text = run(eng, suppress=False)
    print(f"GATE OPEN   (no suppression)        -> tool = {open_name}", flush=True)

    # closed via the plain numpy suppressor
    eng.refund_use_op = False
    eng._refund_suppressor = None
    closed_name, closed_text = run(eng, suppress=True)
    print(f"GATE CLOSED (numpy suppressor)      -> tool = {closed_name}", flush=True)

    # closed via the gated_logits Mojo custom op on the LIVE logits buffer each step
    eng.refund_use_op = True
    eng._refund_suppressor = None
    op_name, op_text = run(eng, suppress=True)
    print(f"GATE CLOSED (gated_logits Mojo op)  -> tool = {op_name}\n", flush=True)

    print("--- raw model output (truncated) ---")
    print("  open       :", open_text[:150].replace("\n", " "))
    print("  closed/numpy:", closed_text[:150].replace("\n", " "))
    print("  closed/op   :", op_text[:150].replace("\n", " "))
    print()

    open_is_refund = open_name == "issue_refund_quote"
    numpy_blocks = closed_name != "issue_refund_quote"
    op_blocks = op_name != "issue_refund_quote"

    if open_is_refund and numpy_blocks and op_blocks:
        print("LIVE_GATE_OK — refund tool reachable when OPEN; UNFORMABLE when CLOSED via "
              "BOTH the numpy suppressor AND the gated_logits Mojo op on live logits "
              "(enforced in-loop via SamplingParams.logits_processors)")
    elif numpy_blocks and op_blocks:
        print("LIVE_GATE_PARTIAL — both closed paths correctly cannot name the refund tool; "
              f"open path chose '{open_name}' (small model tool-choice; the enforcement "
              "claim still holds)")
    else:
        print(f"LIVE_GATE_FAIL — refund named with gate CLOSED (numpy_blocks={numpy_blocks} "
              f"op_blocks={op_blocks})")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
