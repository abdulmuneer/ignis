# SPDX-License-Identifier: Apache-2.0
"""Honest benchmark: standalone speculative decoding vs plain decode, in-process.

Runs the same prompt through (1) the target model alone, (2) the draft model
alone (to price a draft step), (3) standalone speculative decoding at real
acceptance, and (4) speculative decoding with synthetic 100% acceptance (the
implementation's ceiling — MAX's benchmarking-only knob, never a real result).
All greedy (top_k=1), 3 timed runs each after a warm-up.

Requires a GPU and the MAX venv. Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/bench_speculative.py \
        [target] [draft]      # defaults: Qwen/Qwen3-8B Qwen/Qwen3-0.6B

Measured on one H100 (26.4.0.dev2026052406), Qwen3-8B + Qwen3-0.6B:
    base 8B           165.6 tok/s
    draft 0.6B alone  540   tok/s   (1.85 ms/step -> the draft IS cheap)
    spec k=2 real     141   tok/s   (2.15 tokens/verify-cycle accepted)
    spec k=2 synth1.0 210   tok/s   (ceiling)
    spec k=5 synth1.0 301   tok/s   (ceiling)
Verdict: net slowdown at 8B scale — each verify cycle carries ~5.5 ms of host
overhead in MAX's speculative pipeline, which exceeds the draft's compute
saving. The ceiling shows the machinery can win where target steps are much
slower than the overhead (bigger targets), not at 8B-on-H100.
"""
import asyncio
import sys
import time

sys.path.insert(0, ".")

from max.driver import DeviceSpec
from max.pipelines import PIPELINE_REGISTRY, MAXModelConfig, PipelineConfig
from max.pipelines.lib.config.speculative_config import SpeculativeConfig
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.modeling.types import (
    RequestID,
    SamplingParams,
    TextGenerationRequest,
)

from max_engine import _patch_speculative_support

PROMPT = (
    "Explain in a few sentences why a customer-service refund should require "
    "explicit confirmation bound to the order id."
)


def model_cfg(path: str) -> MAXModelConfig:
    return MAXModelConfig(
        model_path=path,
        quantization_encoding="bfloat16",
        device_specs=[DeviceSpec.accelerator()],
        max_length=2048,
    )


def run(pipe, tok, label: str, max_new: int = 256) -> float:
    async def gen():
        req = TextGenerationRequest(
            request_id=RequestID(),
            prompt=PROMPT,
            model_name="model",
            sampling_params=SamplingParams(max_new_tokens=max_new, top_k=1),
        )
        n, chunks = 0, 0
        async for outputs in pipe.generate_async(req):
            n += len(outputs[0].tokens)
            chunks += 1
        return n, chunks

    _ = asyncio.run(gen())  # warm-up (graph compile)
    rates = []
    for _ in range(3):
        t0 = time.perf_counter()
        n, chunks = asyncio.run(gen())
        rates.append(n / (time.perf_counter() - t0))
    mean = sum(rates) / len(rates)
    print(
        f"[{label}] {n} tokens; "
        + " ".join(f"{r:.1f}" for r in rates)
        + f" tok/s (mean {mean:.1f}, tokens/stream-chunk {n / chunks:.2f})"
    )
    return mean


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-8B"
    draft = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-0.6B"
    _patch_speculative_support()
    results = {}

    for label, path in (("base " + target, target), ("draft " + draft, draft)):
        cfg = PipelineConfig(models=ModelManifest({"main": model_cfg(path)}))
        tok, pipe = PIPELINE_REGISTRY.retrieve(cfg)
        results[label] = run(pipe, tok, label)
        del tok, pipe

    for k, synth in ((2, None), (2, 1.0), (5, 1.0)):
        label = f"spec k={k}" + (f" synth={synth}" if synth else " (real)")
        cfg = PipelineConfig(
            models=ModelManifest(
                {"main": model_cfg(target), "draft": model_cfg(draft)}
            ),
            speculative=SpeculativeConfig(
                speculative_method="standalone",
                num_speculative_tokens=k,
                synthetic_acceptance_rate=synth,
            ),
        )
        tok, pipe = PIPELINE_REGISTRY.retrieve(cfg)
        results[label] = run(pipe, tok, label)
        del tok, pipe

    print("\nBENCH_SPECULATIVE_RESULTS")
    for label, rate in results.items():
        print(f"  {label:28s} {rate:7.1f} tok/s")


if __name__ == "__main__":
    main()
