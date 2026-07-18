# SPDX-License-Identifier: Apache-2.0
#
# gated_logits — a MAX custom op that enforces Ignis's refund policy IN THE GRAPH.
#
# An agent control decision running as a compiled graph node co-resident with
# model tensor ops, not as host-side control flow after generation. Concretely
# it is the *enforcement* half of
# constrained decoding: out = logits + mask, elementwise. The host computes a
# `mask` from the exact order-id refund gate (0.0 to allow a token, a large
# negative to forbid it); applying it in-graph drives a forbidden tool token's
# logit to -inf so that targeted token cannot be selected. With the gate open
# the mask is all-zeros and logits pass through unchanged. Covering a live tool
# name still requires enumerating tokenizer variants plus an authoritative host
# validator; this op alone is not a grammar.
#
# AUTHORED WITH `def`, NOT `fn`: in Mojo 1.0 beta `def` carries the strict
# semantics the old `fn` had, and MAX's own custom-op examples compile on the
# def-only compiler. This is the same elementwise shape as the documented
# `add_one` example (two inputs instead of a constant).
#
# ─────────────────────────────────────────────────────────────────────────────
# TOOLCHAIN NOTES (Mojo 1.0.0b2.dev2026052406 / modular 26.4.0.dev2026052406,
# exercised via `make gate-op-demo`). The imports below match Modular's
# canonical custom-op example verbatim
# (modular/max/examples/custom_ops/kernels/add_constant.mojo): tensor types +
# `foreach` from `extensibility`, `DeviceContext` from `std.gpu.host`, `IndexList`
# from `std.utils.index`. The `InputTensor[..., ...]` trailing `...` unbinds a
# required `static_spec` parameter (also canonical). The `max.tensor` /
# `runtime.asyncrt` / `utils.index` paths in older docs do NOT resolve on this
# build — start from the canonical example, not the docs, when authoring an op.
# ─────────────────────────────────────────────────────────────────────────────

import compiler
from extensibility import InputTensor, OutputTensor, foreach
from std.gpu.host import DeviceContext
from std.utils.index import IndexList


@compiler.register("gated_logits")
struct GatedLogits:
    """Elementwise additive logit mask: out[i] = logits[i] + mask[i]."""

    @staticmethod
    def execute[
        target: StaticString,
    ](
        output: OutputTensor,
        logits: InputTensor[dtype = output.dtype, rank = output.rank, ...],
        mask: InputTensor[dtype = output.dtype, rank = output.rank, ...],
        ctx: DeviceContext,
    ) raises:
        @parameter
        @always_inline
        def apply_mask[
            width: Int
        ](idx: IndexList[output.rank]) -> SIMD[output.dtype, width]:
            # The whole policy enforcement, as a graph node: add the host-built
            # mask to the model's logits. A -inf entry makes that token
            # unreachable by argmax/sampling; a 0 entry is a pass-through.
            return logits.load[width](idx) + mask.load[width](idx)

        foreach[apply_mask, target=target](output, ctx)
