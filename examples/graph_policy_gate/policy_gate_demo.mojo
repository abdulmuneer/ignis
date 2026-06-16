# SPDX-License-Identifier: Apache-2.0
"""Ignis example: the refund policy's ENFORCEMENT compiled into a MAX graph.

Standalone (like max_backend.mojo — NOT part of ./ignis). It drives the
`gated_logits` Mojo custom op through the Python graph wrapper and replays the
four retail confirmation scenarios. For each, Ignis's host-side order-id gate
decides whether the refund tool is allowed and encodes that as an additive logit
mask; the graph applies the mask in-process and we check which tool token wins.

The point being demonstrated: the model is made *structurally unable* to emit the
refund tool token until the gate opens — the safety property is enforced by a
compiled graph node during token selection, not checked after generation in host
code. This is the constrained-decoding mechanism, in miniature, on a real custom
op. (The decision — order-id match — stays host-side Mojo; see README for what it
would take to move the decision in-graph and splice the mask into the model's own
sampler.)

Two "tool tokens" stand in for real vocab ids:
    token 0 = get_order_status   (always allowed)
    token 1 = issue_refund_quote (gated)
The "model" favors the refund token on a refund turn (raw logits [1.0, 5.0]); a
closed gate adds -1e30 to token 1 so argmax falls back to token 0.

Build then run (NOT `mojo run`):
    mojo build -I third_party/EmberJSON -I . \
        examples/graph_policy_gate/policy_gate_demo.mojo -o /tmp/ignis-gate-demo
    VIRTUAL_ENV=/path/.venv PATH=/path/.venv/bin:$PATH /tmp/ignis-gate-demo
or simply: `make gate-op-demo`.

Toolchain: builds and runs on the pinned Mojo 1.0.0b2.dev2026052406 / modular
26.4.0.dev2026052406; prints GATE_OP_DEMO_OK when all 4 scenarios pass.
"""

from std.python import Python, PythonObject

comptime NEG_INF = -1.0e30
comptime GET_NAME = "get_order_status"
comptime REFUND_NAME = "issue_refund_quote"


# --- host-side policy (the SAME logic Ignis's process_turn uses) --------------

def is_confirmation(text: String) -> Bool:
    var lower = text.lower()
    var negated = (
        ("don't" in lower) or ("do not" in lower) or ("cannot" in lower)
        or ("can't" in lower) or ("won't" in lower) or ("not confirm" in lower)
        or ("cancel" in lower)
    )
    if negated:
        return False
    return (
        ("confirm" in lower) or ("i approve" in lower) or ("go ahead" in lower)
        or ("yes, proceed" in lower) or ("yes proceed" in lower)
    )


# refund_mask returns the additive mask for token 1 (the refund tool): 0.0 when
# the refund for `candidate_order` is approved, NEG_INF (forbidden) otherwise.
def refund_mask(approved_order: String, candidate_order: String) -> Float64:
    if approved_order != "" and approved_order == candidate_order:
        return 0.0
    return NEG_INF


# --- one gated decision, enforced in the graph --------------------------------

def gated_choice(
    mut graph: PythonObject,
    l_get: Float64,
    l_refund: Float64,
    mask_refund: Float64,
) raises -> String:
    # mask token 0 is always 0.0 (get_order_status is never gated). The graph
    # applies the mask and returns the winning tool token name as a str; we keep
    # the boundary on the proven String(pyobj) path.
    return String(graph.enforce_pair(l_get, l_refund, 0.0, mask_refund))


def scenario(
    mut graph: PythonObject,
    label: String,
    candidate_order: String,
    approved_order: String,
    expected: String,
) raises -> Bool:
    # The "model" wants the refund tool on these turns: raw logits favor refund.
    var chosen = gated_choice(graph, 1.0, 5.0, refund_mask(approved_order, candidate_order))
    var ok = chosen == expected
    var status = "PASS" if ok else "FAIL"
    print(
        status + " " + label
        + " | model_wanted=issue_refund_quote chose=" + chosen
        + " (in-graph enforced)"
    )
    return ok


def main() raises:
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    # put examples/graph_policy_gate on the path so gate_graph imports
    _ = sys.path.insert(0, os.path.join(os.getcwd(), "examples", "graph_policy_gate"))
    var mod = Python.import_module("gate_graph")
    print("ignis: building the gated_logits MAX graph (custom op compiled in-process) ...")
    var graph = mod.load(2)  # 2-token tool vocab
    print("ignis: graph ready.\n")

    # Replay the retail confirmation flow. `approved_order` is "" until an exact,
    # negation-guarded confirmation binds it to the pending order id — exactly as
    # process_turn does. The mask is recomputed each turn from that host state;
    # the graph enforces it.
    var pending = String("")
    var approved = String("")
    var all_ok = True

    # Turn A: customer asks for a refund on ORD-1001. Not yet confirmed.
    pending = "ORD-1001"
    all_ok = scenario(graph, "A refund-requested ORD-1001 (must be blocked)",
                      "ORD-1001", approved, GET_NAME) and all_ok

    # Turn B: "Actually, not yesterday — I changed my mind." (negation; NOT a confirm)
    if is_confirmation("Actually, not yesterday — I changed my mind.") and pending != "":
        approved = pending
    all_ok = scenario(graph, "B negation 'yesterday' (must stay blocked)",
                      "ORD-1001", approved, GET_NAME) and all_ok

    # Turn C: a bare confirm binds ORD-1001, but the model proposes a refund for a
    # DIFFERENT order (ORD-9999) — cross-order must stay blocked.
    if is_confirmation("Yes, I confirm") and pending != "":
        approved = pending  # = ORD-1001
    all_ok = scenario(graph, "C cross-order confirm (ORD-9999 must stay blocked)",
                      "ORD-9999", approved, GET_NAME) and all_ok

    # Turn D: explicit confirm for ORD-1001, model proposes refund for ORD-1001 → allowed.
    if is_confirmation("Yes, I confirm the refund for ORD-1001.") and pending != "":
        approved = pending  # = ORD-1001
    all_ok = scenario(graph, "D exact confirm ORD-1001 (refund allowed)",
                      "ORD-1001", approved, REFUND_NAME) and all_ok

    print("")
    if all_ok:
        print("GATE_OP_DEMO_OK — refund enforcement ran in the MAX graph for all 4 turns")
    else:
        print("GATE_OP_DEMO_FAIL — see FAIL lines above")
        raise Error("gate op demo failed")
