# SPDX-License-Identifier: Apache-2.0
"""Python graph wrapper for the `gated_logits` Mojo custom op.

Builds a MAX graph whose single node is the registered `gated_logits` op,
compiles it, and runs it in-process via InferenceSession. The Mojo demo
(policy_gate_demo.mojo) drives this through std.python — the same
embedded-CPython bridge Ignis uses for max_engine.py.

Boundary: enforce(logits, mask) -> list[float], computing logits+mask inside the
compiled graph. The decision (what the mask is) is made by Ignis's host-side
order-id gate; this graph performs the *enforcement*.

Toolchain notes (modular 26.4.0.dev2026052406, exercised via `make gate-op-demo`)
— two facts that differ from the MAX docs on this build: device tensors are
`max.driver.Buffer` (there is no `max.driver.Tensor` here) created with
`Buffer.from_numpy(arr)`, and `Model.execute(*buffers)` returns `list[Buffer]`
read back with `.to_numpy()`. `session.load(graph)` works;
`custom_extensions=[kernels]` is accepted on the `Graph` constructor.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops


class GatedLogitsGraph:
    def __init__(self, vocab: int) -> None:
        self.vocab = vocab
        self.device = CPU()
        dref = DeviceRef.from_device(self.device)
        kernels = Path(__file__).parent / "kernels"
        tensor_type = TensorType(DType.float32, shape=[vocab], device=dref)

        graph = Graph(
            "gated_logits",
            # values are positional; out_types declares the single output tensor.
            forward=lambda logits, mask: ops.custom(
                name="gated_logits",
                device=dref,
                values=[logits, mask],
                out_types=[TensorType(DType.float32, shape=[vocab], device=dref)],
            )[0].tensor,
            input_types=[tensor_type, tensor_type],
            custom_extensions=[kernels],  # dir holding gated_logits.mojo + __init__.mojo
        )

        session = InferenceSession(devices=[self.device])
        # Some MAX versions: model = session.load(graph)
        # Others:           model = session.init(session.compile(graph))
        self.model = session.load(graph)

    def enforce(self, logits, mask) -> list[float]:
        lt = Buffer.from_numpy(np.asarray(logits, dtype=np.float32))
        mt = Buffer.from_numpy(np.asarray(mask, dtype=np.float32))
        out = self.model.execute(lt, mt)[0]
        return out.to_numpy().astype(np.float32).tolist()

    def enforce_pair(self, l0, l1, m0, m1) -> str:
        """Two-token convenience for the Mojo demo: returns the winning tool
        token NAME after the mask is applied in-graph. Returning a str keeps the
        Mojo boundary on the String(pyobj) path (PythonObject does not convert
        directly to Int in this toolchain). Refund only wins on a strict margin;
        a tie favors the always-allowed get_order_status."""
        out = self.enforce([float(l0), float(l1)], [float(m0), float(m1)])
        return "issue_refund_quote" if out[1] > out[0] else "get_order_status"


def load(vocab: int) -> GatedLogitsGraph:
    """Convenience constructor for the Mojo side."""
    return GatedLogitsGraph(vocab)
