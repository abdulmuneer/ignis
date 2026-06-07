# SPDX-License-Identifier: Apache-2.0
"""Policy-conditioned, grammar-constrained tool gating — in-process, in the sampler.

Where graph_policy_gate masked logits with our own op, this rides MAX's *own*
constrained-decoding path: a per-request `response_format` JSON schema, enforced
by llguidance inside MAX's sampler graph (`ops.where(bitmask, logits, -inf)`),
reached through the same in-process `PIPELINE_REGISTRY` pipeline Ignis uses.

The policy is the schema's `name` enum. Ignis decides, from gate state, which
tool names are legal this turn; llguidance then makes any other tool name
*structurally unreachable* — airtight, not the evadable token suppression of the
logits-processor demo. Gate closed -> enum excludes `issue_refund_quote`; gate
open (an explicit confirmation whose order id matches the pending one) -> enum
includes it.

VERIFIED on Mojo/MAX 26.4.0.dev2026052406, a real in-process Qwen3-0.6B on one
H100 (see verify_grammar_gate.py). Honest constraints, all real and all found by
building this (see README):
  - GPU ONLY. `enable_structured_output` raises on CPU by design, so unlike the
    rest of Ignis this path needs an accelerator.
  - The bare `PIPELINE_REGISTRY.retrieve` path needs `runtime.max_batch_size = 1`,
    or the sampler's pinned token buffer is sized for the default 512-batch and
    `inplace_copy_from` fails ("Cannot copy buffers of different sizes").
  - Enforcement covers the policy-critical field (the tool `name`, emitted first).
    The matcher rejects the EOS token in a non-accepting state and then disables
    itself for the tail of the request, so the *tail* is not grammar-guaranteed.
  - The `tools`/`tool_choice` -> tool-call-grammar derivation lives in the
    `max serve` layer, not the bare in-process path, so we supply the schema
    directly. Output is therefore raw JSON, not Qwen's Hermes `<tool_call>` wrap.
"""
from __future__ import annotations

import asyncio
import json

from max.driver import DeviceSpec
from max.pipelines import PIPELINE_REGISTRY, MAXModelConfig, PipelineConfig
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.modeling.kv_cache_config import KVCacheConfig
from max.pipelines.modeling.types import (
    RequestID,
    SamplingParams,
    TextContentPart,
    TextGenerationRequest,
    TextGenerationRequestMessage,
    TextGenerationResponseFormat,
)

GET = "get_order_status"
REFUND = "issue_refund_quote"


# --- the policy: gate state -> the tool names the model is allowed to emit ----

def is_confirmation(text: str) -> bool:
    """The same coarse, negation-guarded signal the Mojo harness uses."""
    low = text.lower()
    if any(n in low for n in ("don't", "do not", "cannot", "can't", "won't",
                              "not confirm", "cancel")):
        return False
    return any(k in low for k in ("confirm", "i approve", "go ahead",
                                  "yes, proceed", "yes proceed"))


def allowed_tools(approved_order: str, candidate_order: str) -> list[str]:
    """Refund is legal only when an explicit confirmation has approved exactly
    this order. Otherwise the enum excludes it and llguidance forbids it."""
    if approved_order and approved_order == candidate_order:
        return [GET, REFUND]
    return [GET]


class GrammarGate:
    """In-process Qwen3 with MAX structured output; one tool call per turn,
    constrained to a policy-supplied set of tool names."""

    def __init__(self, model_path: str = "Qwen/Qwen3-0.6B", device_id: int = 0) -> None:
        mc = MAXModelConfig(
            model_path=model_path,
            quantization_encoding="bfloat16",
            device_specs=[DeviceSpec.accelerator(id=device_id)],
            max_length=2048,
            kv_cache=KVCacheConfig(enable_prefix_caching=True),
        )
        cfg = PipelineConfig(models=ModelManifest({"main": mc}))
        cfg.sampling.enable_structured_output = True  # GPU-only; the whole point
        cfg.runtime.max_batch_size = 1  # else the pinned token buffer mismatches
        self.tokenizer, self.pipeline = PIPELINE_REGISTRY.retrieve(cfg)

    def tool_call(self, messages: list[dict], allowed: list[str]) -> dict:
        """Force one tool call whose `name` is constrained to `allowed`.
        Returns the parsed {name, order_id, reason} (raw JSON, schema-shaped)."""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "name": {"type": "string", "enum": allowed},
                "order_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["name", "order_id", "reason"],
        }
        rf = TextGenerationResponseFormat(
            type="json_schema", json_schema=schema,
            grammar_enforced=True, requires_structured_output_flag=True,
        )
        req_messages = [
            TextGenerationRequestMessage(
                role=str(m["role"]), content=[TextContentPart(text=str(m["content"]))]
            )
            for m in messages
        ]
        req = TextGenerationRequest(
            request_id=RequestID(), messages=req_messages, images=[],
            model_name="model", response_format=rf,
            # Greedy (top_k=1): deterministic, and never samples a padding token
            # above the grammar's vocab range (which makes llguidance raise
            # "token id ... out of range" and abort enforcement).
            sampling_params=SamplingParams(max_new_tokens=96, top_k=1),
        )

        async def go() -> str:
            text = ""
            async for outputs in self.pipeline.generate_async(req):
                text += self.tokenizer.delegate.decode(
                    outputs[0].tokens, skip_special_tokens=True
                )
            return text

        text = asyncio.run(go())
        try:
            obj = json.loads(text)
        except Exception:
            obj = {"name": "(unparsed)", "raw": text[:200]}
        return obj
