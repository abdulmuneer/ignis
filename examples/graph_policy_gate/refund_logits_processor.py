# SPDX-License-Identifier: Apache-2.0
"""Refund-gate enforcement INSIDE real generation, via MAX's logits_processors seam.

This realizes the step the graph_policy_gate spike stopped short of: instead of
masking a synthetic logit vector in a standalone graph, we hook MAX's per-request
`SamplingParams.logits_processors` so the mask is applied to the *real model's*
logits at every decode step. With the gate closed the tokens that spell the
refund tool name are driven to -inf, so the in-process model is structurally
unable to emit `issue_refund_quote` — it cannot even propose the refund tool
until the host opens the gate.

A `LogitsProcessor` is `Callable[[ProcessorInputs], None]`; `ProcessorInputs`
carries `logits: max.driver.Buffer` of shape (N, vocab) which we mutate in place
(the contract in max/pipelines/modeling/types/logit_processors_type.py — its own
docstring example does `logits[-1, tokens] = -10000`).

Scope/honesty: this is token-id suppression of the refund tool name's canonical
subwords, not full grammar-constrained decoding. It blocks the standard
tokenization of the name (and the standalone word "refund"); a production system
would use an FSM/grammar to block every byte-equivalent path. The order-id
binding stays in the host gate (it needs the order id the model names, which is
inherently post-hoc) — logit suppression enforces "no refund tool before
confirmation"; the host gate enforces "the confirmed order must match".
"""
from __future__ import annotations

# Decisively-negative logit for a forbidden token (float32-representable; large
# enough that no temperature/penalty leaves it sampleable). Matches the spike's
# gated_logits NEG_INF.
FORBIDDEN = -1.0e30


def refund_suppress_ids(delegate) -> list[int]:
    """Token ids that must be blocked so the model can't name `issue_refund_quote`.

    `delegate` is the HuggingFace tokenizer (engine.tokenizer.delegate). We take
    the refund tool name's subwords after the leading common token (so the name
    can't form) plus the standalone "refund" word tokens, minus any token the
    ALLOWED tool name needs (so get_order_status stays fully reachable).
    """
    def enc(s: str) -> list[int]:
        return list(delegate.encode(s, add_special_tokens=False))

    name = enc("issue_refund_quote")           # e.g. [issue, _ref, und, _quote]
    suppress = set(name[1:])                    # drop leading 'issue'; keep _ref/und/_quote
    # block common case/separator variants of the distinguishing words so the model
    # can't trivially route around the lowercase tokenization (e.g. "REFUND").
    # NOTE: this is still naive token suppression, not airtight — there are always
    # more byte-equivalent paths; only an FSM/grammar-constrained decoder is complete.
    for variant in (
        "refund", " refund", "Refund", " Refund", "REFUND", " REFUND",
        "_refund", "_Refund", "_REFUND", "und", "UND",
        "quote", " quote", "Quote", "QUOTE", "_quote", "_Quote", "_QUOTE",
    ):
        suppress |= set(enc(variant))
    suppress -= set(enc("get_order_status"))    # never block the allowed tool
    return sorted(suppress)


class RefundSuppressor:
    """Per-request logits processor: sets the refund-name token logits to -inf."""

    def __init__(self, token_ids: list[int]) -> None:
        self.token_ids = list(token_ids)

    def __call__(self, inputs) -> None:
        # MAX's own processors mutate logits through the numpy view of the buffer
        # (sampling_logits_processor.py: `buffer.to_numpy()[...] = ...`), not by
        # indexing the Buffer directly. to_numpy() is a writable view on host, so
        # this assignment lands back in the logits the sampler reads.
        arr = inputs.logits.to_numpy()  # shape (N, vocab), float32
        arr[:, self.token_ids] = FORBIDDEN


class GatedOpRefundSuppressor:
    """Same enforcement, but the masking runs through the `gated_logits` MAX custom
    op on the *live* logits buffer each decode step — the Mojo op in the real loop.

    A full-vocab mask buffer (0 everywhere, -1e30 at the refund-name token ids) is
    built once; each step the op computes `logits + mask` on-device via
    `model.execute(logits_buffer, mask_buffer)`, and the result is copied back into
    the sampler's logits with `inplace_copy_from`. No per-step Python/list
    marshalling of the 151k-wide vocab — the buffers stay on the device.

    Assumes single-sequence generation (logits row count N == 1); for N != 1 it
    falls back to the numpy suppressor (correct, just not via the op).
    """

    def __init__(self, token_ids: list[int]) -> None:
        self.token_ids = list(token_ids)
        self.model = None  # graph + mask built lazily once the real vocab width is known

    def _build(self, vocab: int) -> None:
        import os
        from pathlib import Path

        import numpy as np
        from max.driver import CPU, Buffer
        from max.dtype import DType
        from max.engine import InferenceSession
        from max.graph import DeviceRef, Graph, TensorType, ops

        self.device = CPU()
        dref = DeviceRef.from_device(self.device)
        kernels = Path(os.path.dirname(os.path.abspath(__file__))) / "kernels"
        # rank-2 [1, vocab] to match ProcessorInputs.logits shape (N, vocab), N==1
        tt = TensorType(DType.float32, shape=[1, vocab], device=dref)
        graph = Graph(
            "gated_logits_inloop",
            forward=lambda logits, mask: ops.custom(
                name="gated_logits",
                device=dref,
                values=[logits, mask],
                out_types=[TensorType(DType.float32, shape=[1, vocab], device=dref)],
            )[0].tensor,
            input_types=[tt, tt],
            custom_extensions=[kernels],
        )
        self.model = InferenceSession(devices=[self.device]).load(graph)
        mask_np = np.zeros((1, vocab), dtype=np.float32)
        mask_np[0, self.token_ids] = FORBIDDEN
        self.mask = Buffer.from_numpy(mask_np)

    def __call__(self, inputs) -> None:
        logits = inputs.logits  # Buffer (N, vocab)
        # build the op + full-vocab mask on first call, sized to the real logits width
        if self.model is None:
            self._build(logits.shape[1])
        if logits.shape[0] != 1:
            arr = logits.to_numpy()
            arr[:, self.token_ids] = FORBIDDEN
            return
        masked = self.model.execute(logits, self.mask)[0]  # gated_logits op on live logits
        logits.inplace_copy_from(masked)


def make_refund_suppressor(delegate, use_op: bool = False):
    """Build the refund suppressor. use_op=True routes masking through the
    `gated_logits` Mojo custom op on the live logits each step; otherwise a plain
    numpy suppressor. Both enforce the same thing."""
    ids = refund_suppress_ids(delegate)
    return GatedOpRefundSuppressor(ids) if use_op else RefundSuppressor(ids)
