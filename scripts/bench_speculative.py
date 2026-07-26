# SPDX-License-Identifier: Apache-2.0
"""Benchmark standalone speculative decoding against matched plain decoding.

The benchmark reports both MAX's normal plain-decode configuration and an
apples-to-apples ``max_num_steps=1`` control (speculative decoding requires 1).
It uses fixed-length greedy generation, disables prefix caching, verifies that
real greedy speculation emits the same token sequence as plain greedy decoding,
and reports MAX's internal draft-acceptance counters. The residual row is only a
legacy implementation-cost control: residual rejection is not semantically
matched to a greedy request.

Requires a GPU and the MAX venv. Concise usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/bench_speculative.py [target] [draft]

Use ``--help`` for run-count and output-length controls. End-to-end request
throughput is primary. First-chunk latency is not TTFT when MAX emits multiple
tokens per pipeline call, and the approximate post-first-chunk rates remove
different amounts of work across configurations.
"""
import argparse
import asyncio
import gc
import hashlib
import os
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any

sys.path.insert(0, ".")

from max.driver import DeviceSpec
from max.pipelines import (
    PIPELINE_REGISTRY,
    KVCacheConfig,
    MAXModelConfig,
    PipelineConfig,
)
from max.pipelines.lib.config.speculative_config import SpeculativeConfig
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.lib.pipeline_runtime_config import PipelineRuntimeConfig
from max.pipelines.modeling.types import (
    RequestID,
    SamplingParams,
    TextGenerationRequest,
)

from max_engine import _patch_speculative_support

MODEL_MAX_LENGTH = 2048
MAX_BENCH_TOKENS = 1536
PROMPT = (
    "Write a detailed engineering design review of at least 600 words for a "
    "customer-service refund workflow. Cover the state machine, authorization, "
    "explicit confirmation bound to an order id, idempotency, concurrency, "
    "audit logging, recovery, observability, testing, and rollout. Develop each "
    "section fully and do not conclude early."
)


@dataclass(frozen=True)
class MetricsSnapshot:
    verifications: int
    accepted: int
    generated: int
    accepted_per_position: tuple[int, ...]


@dataclass(frozen=True)
class Sample:
    tokens: int
    token_ids: tuple[int, ...]
    chunks: int
    seconds: float
    first_chunk_seconds: float
    first_chunk_tokens: int
    metrics: MetricsSnapshot | None


@dataclass(frozen=True)
class Result:
    label: str
    resolved_max_num_steps: int
    samples: tuple[Sample, ...]


@dataclass(frozen=True)
class ResultSummary:
    aggregate_rate: float
    run_rates: tuple[float, ...]
    approximate_tail_rate: float
    median_first_chunk_ms: float
    aggregate_tokens_per_chunk: float
    approximate_tail_ms_per_chunk: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", default="Qwen/Qwen3-8B")
    parser.add_argument("draft", nargs="?", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--tokens",
        type=int,
        default=240,
        help="requested output tokens per run (default: 240)",
    )
    parser.add_argument(
        "--runs", type=int, default=5, help="timed runs per configuration (default: 5)"
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=1,
        help="full-request warm-ups per configuration (default: 1)",
    )
    parser.add_argument(
        "--legacy-d2h",
        action="store_true",
        help="disable Ignis's grouped pinned speculative-output copy for A/B testing",
    )
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("--tokens must be at least 2")
    if args.tokens > MAX_BENCH_TOKENS:
        parser.error(
            f"--tokens must not exceed {MAX_BENCH_TOKENS}; the benchmark "
            f"reserves {MODEL_MAX_LENGTH - MAX_BENCH_TOKENS} tokens for its prompt"
        )
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.warmups < 0:
        parser.error("--warmups cannot be negative")
    return args


def model_cfg(path: str) -> MAXModelConfig:
    return MAXModelConfig(
        model_path=path,
        quantization_encoding="bfloat16",
        device_specs=[DeviceSpec.accelerator()],
        max_length=MODEL_MAX_LENGTH,
        # Repeated identical prompts otherwise make the warm-up a possible cache
        # treatment, not just a graph-compilation treatment.
        kv_cache=KVCacheConfig(enable_prefix_caching=False),
    )


def snapshot_metrics(pipe: Any) -> MetricsSnapshot | None:
    getter = getattr(pipe, "spec_decode_metrics", None)
    if not callable(getter):
        return None
    metrics = getter()
    return MetricsSnapshot(
        verifications=metrics.num_verifications,
        accepted=metrics.draft_tokens_accepted,
        generated=metrics.draft_tokens_generated,
        accepted_per_position=tuple(metrics.accepted_per_position or ()),
    )


def subtract_metrics(
    after: MetricsSnapshot | None, before: MetricsSnapshot | None
) -> MetricsSnapshot | None:
    if after is None and before is None:
        return None
    if after is None or before is None:
        raise RuntimeError("speculative metrics appeared or disappeared during a run")
    if len(after.accepted_per_position) != len(before.accepted_per_position):
        raise RuntimeError("speculative metric position count changed during a run")
    delta = MetricsSnapshot(
        verifications=after.verifications - before.verifications,
        accepted=after.accepted - before.accepted,
        generated=after.generated - before.generated,
        accepted_per_position=tuple(
            new - old
            for new, old in zip(
                after.accepted_per_position,
                before.accepted_per_position,
                strict=True,
            )
        ),
    )
    if (
        delta.verifications < 0
        or delta.accepted < 0
        or delta.generated < 0
        or any(value < 0 for value in delta.accepted_per_position)
    ):
        raise RuntimeError("speculative metrics moved backwards during a run")
    return delta


async def run_requests(
    pipe: Any,
    *,
    max_new: int,
    warmups: int,
    timed_runs: int,
    require_spec_metrics: bool,
) -> tuple[Sample, ...]:
    async def gen(timed: bool) -> Sample:
        req = TextGenerationRequest(
            request_id=RequestID(),
            prompt=PROMPT,
            model_name="model",
            sampling_params=SamplingParams(
                max_new_tokens=max_new,
                ignore_eos=True,
                temperature=0.0,
                top_k=1,
                seed=0,
            ),
        )
        before = snapshot_metrics(pipe)
        n = chunks = first_chunk_tokens = 0
        token_ids: list[int] = []
        first_chunk_seconds = 0.0
        started = time.perf_counter()
        async for outputs in pipe.generate_async(req):
            output_tokens = outputs[0].tokens
            token_ids.extend(output_tokens)
            chunk_tokens = len(output_tokens)
            n += chunk_tokens
            chunks += 1
            if chunks == 1:
                first_chunk_tokens = chunk_tokens
                first_chunk_seconds = time.perf_counter() - started
        seconds = time.perf_counter() - started
        after = snapshot_metrics(pipe)
        metric_delta = subtract_metrics(after, before)
        if require_spec_metrics and metric_delta is None:
            raise RuntimeError(
                "speculative pipeline did not expose spec_decode_metrics()"
            )
        return Sample(
            tokens=n,
            token_ids=tuple(token_ids),
            chunks=chunks,
            seconds=seconds if timed else 0.0,
            first_chunk_seconds=first_chunk_seconds,
            first_chunk_tokens=first_chunk_tokens,
            metrics=metric_delta,
        )

    for _ in range(warmups):
        await gen(timed=False)
    return tuple([await gen(timed=True) for _ in range(timed_runs)])


def summarize(result: Result) -> ResultSummary:
    samples = result.samples
    total_tokens = sum(sample.tokens for sample in samples)
    total_seconds = sum(sample.seconds for sample in samples)
    total_chunks = sum(sample.chunks for sample in samples)
    tail_tokens = sum(sample.tokens - sample.first_chunk_tokens for sample in samples)
    tail_seconds = sum(
        sample.seconds - sample.first_chunk_seconds for sample in samples
    )
    tail_chunks = sum(max(sample.chunks - 1, 0) for sample in samples)
    return ResultSummary(
        aggregate_rate=total_tokens / total_seconds,
        run_rates=tuple(sample.tokens / sample.seconds for sample in samples),
        approximate_tail_rate=(
            tail_tokens / tail_seconds if tail_seconds > 0 else float("nan")
        ),
        median_first_chunk_ms=statistics.median(
            sample.first_chunk_seconds * 1000 for sample in samples
        ),
        aggregate_tokens_per_chunk=(
            total_tokens / total_chunks if total_chunks else float("nan")
        ),
        approximate_tail_ms_per_chunk=(
            1000 * tail_seconds / tail_chunks if tail_chunks else float("nan")
        ),
    )


def print_result(result: Result, requested_tokens: int) -> None:
    samples = result.samples
    summary = summarize(result)
    emitted = sorted({sample.tokens for sample in samples})
    emitted_text = str(emitted[0]) if len(emitted) == 1 else str(emitted)
    spread = (
        statistics.stdev(summary.run_rates)
        if len(summary.run_rates) > 1
        else 0.0
    )

    print(
        f"[{result.label}] steps={result.resolved_max_num_steps} "
        f"emitted={emitted_text}/{requested_tokens} "
        f"e2e={summary.aggregate_rate:.1f} tok/s "
        f"(median {statistics.median(summary.run_rates):.1f}, sd {spread:.1f}, "
        f"range {min(summary.run_rates):.1f}-{max(summary.run_rates):.1f}); "
        f"approx-post-first-chunk={summary.approximate_tail_rate:.1f} tok/s; "
        f"TTFC={summary.median_first_chunk_ms:.1f} ms; "
        f"tokens/chunk={summary.aggregate_tokens_per_chunk:.2f}; "
        f"approx-tail-ms/chunk={summary.approximate_tail_ms_per_chunk:.2f}"
    )
    if emitted != [requested_tokens]:
        print(
            "  note: emitted count differs from the requested fixed length; "
            "MAX may commit a multi-token final cycle before observing the limit"
        )

    metric_samples = [sample.metrics for sample in samples if sample.metrics is not None]
    if metric_samples:
        position_counts = {
            len(metric.accepted_per_position) for metric in metric_samples
        }
        if len(metric_samples) != len(samples) or len(position_counts) != 1:
            raise RuntimeError("incomplete or inconsistent speculative metrics")
        verifications = sum(metric.verifications for metric in metric_samples)
        accepted = sum(metric.accepted for metric in metric_samples)
        generated = sum(metric.generated for metric in metric_samples)
        positions = [
            sum(metric.accepted_per_position[i] for metric in metric_samples)
            for i in range(len(metric_samples[0].accepted_per_position))
        ]
        accept_length = accepted / verifications if verifications else 0.0
        accept_rate = accepted / generated if generated else 0.0
        position_rates = (
            ",".join(f"{count / verifications:.3f}" for count in positions)
            if verifications
            else ""
        )
        print(
            f"  internal: verify-cycles={verifications}; "
            f"accepted-draft/cycle={accept_length:.3f}; "
            f"draft-acceptance={accept_rate:.1%}; "
            f"accept-survival-by-position=[{position_rates}]"
        )
        observed_chunks = sum(sample.chunks for sample in samples)
        if verifications != observed_chunks:
            print(
                f"  note: internal verify-cycles ({verifications}) differ from "
                f"stream chunks ({observed_chunks}); do not treat chunks as cycles"
            )


def retrieve_and_run(
    label: str,
    config: PipelineConfig,
    *,
    max_new: int,
    warmups: int,
    timed_runs: int,
    require_spec_metrics: bool,
) -> Result:
    tokenizer, pipe = PIPELINE_REGISTRY.retrieve(config)
    try:
        resolved_steps = pipe.pipeline_config.runtime.max_num_steps
        samples = asyncio.run(
            run_requests(
                pipe,
                max_new=max_new,
                warmups=warmups,
                timed_runs=timed_runs,
                require_spec_metrics=require_spec_metrics,
            )
        )
        result = Result(label, resolved_steps, samples)
        print_result(result, max_new)
        return result
    finally:
        del pipe, tokenizer
        gc.collect()


def plain_config(path: str, max_num_steps: int | None) -> PipelineConfig:
    runtime = (
        PipelineRuntimeConfig(max_num_steps=max_num_steps)
        if max_num_steps is not None
        else PipelineRuntimeConfig()
    )
    return PipelineConfig(
        models=ModelManifest({"main": model_cfg(path)}), runtime=runtime
    )


def spec_config(
    target: str,
    draft: str,
    *,
    k: int,
    rejection_sampling_strategy: str,
    synthetic_acceptance_rate: float | None,
) -> PipelineConfig:
    return PipelineConfig(
        models=ModelManifest(
            {"main": model_cfg(target), "draft": model_cfg(draft)}
        ),
        runtime=PipelineRuntimeConfig(max_num_steps=1),
        speculative=SpeculativeConfig(
            speculative_method="standalone",
            num_speculative_tokens=k,
            rejection_sampling_strategy=rejection_sampling_strategy,
            synthetic_acceptance_rate=synthetic_acceptance_rate,
        ),
    )


def assert_greedy_equivalence(
    results: list[Result], requested_tokens: int
) -> None:
    """Fail the benchmark if the optimized path changes greedy token output."""
    labels = (
        "base target default",
        "base target steps=1",
        "spec k=2 real greedy",
    )
    by_label = {result.label: result for result in results}
    reference: tuple[int, ...] | None = None
    for label in labels:
        result = by_label[label]
        prefixes = []
        for sample in result.samples:
            if len(sample.token_ids) < requested_tokens:
                raise AssertionError(
                    f"{label} emitted only {len(sample.token_ids)} tokens; "
                    f"cannot compare the requested {requested_tokens}-token prefix"
                )
            prefixes.append(sample.token_ids[:requested_tokens])
        if any(prefix != prefixes[0] for prefix in prefixes[1:]):
            raise AssertionError(f"{label} was not deterministic across timed runs")
        if reference is None:
            reference = prefixes[0]
        elif prefixes[0] != reference:
            raise AssertionError(
                f"{label} changed the greedy token sequence; throughput result invalid"
            )

    assert reference is not None
    encoded = ",".join(str(token) for token in reference).encode()
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    print(
        f"GREEDY_OUTPUT_EQUIVALENCE_OK tokens={requested_tokens} sha256={digest}"
    )


def main() -> None:
    args = parse_args()
    os.environ["IGNIS_SPEC_PINNED_D2H"] = "0" if args.legacy_d2h else "1"
    _patch_speculative_support()
    print(
        f"target={args.target} draft={args.draft} tokens={args.tokens} "
        f"runs={args.runs} warmups={args.warmups}; "
        f"greedy requests, ignore_eos, prefix_cache=off, "
        f"pinned_d2h={'off' if os.environ['IGNIS_SPEC_PINNED_D2H'] == '0' else 'on'}"
    )
    print(
        "note: the residual row is a legacy implementation-cost control; "
        "residual rejection is not distribution-correct for this greedy request"
    )

    jobs = [
        (
            "base target default",
            plain_config(args.target, max_num_steps=None),
            False,
        ),
        (
            "base target steps=1",
            plain_config(args.target, max_num_steps=1),
            False,
        ),
        (
            "draft alone default",
            plain_config(args.draft, max_num_steps=None),
            False,
        ),
        (
            "draft alone steps=1",
            plain_config(args.draft, max_num_steps=1),
            False,
        ),
        (
            "spec k=2 real greedy",
            spec_config(
                args.target,
                args.draft,
                k=2,
                rejection_sampling_strategy="greedy",
                synthetic_acceptance_rate=None,
            ),
            True,
        ),
        (
            "spec k=2 residual legacy-cost",
            spec_config(
                args.target,
                args.draft,
                k=2,
                rejection_sampling_strategy="residual",
                synthetic_acceptance_rate=None,
            ),
            True,
        ),
        (
            "spec k=2 synth=1.0",
            spec_config(
                args.target,
                args.draft,
                k=2,
                rejection_sampling_strategy="greedy",
                synthetic_acceptance_rate=1.0,
            ),
            True,
        ),
        (
            "spec k=5 synth=1.0",
            spec_config(
                args.target,
                args.draft,
                k=5,
                rejection_sampling_strategy="greedy",
                synthetic_acceptance_rate=1.0,
            ),
            True,
        ),
    ]
    results = [
        retrieve_and_run(
            label,
            config,
            max_new=args.tokens,
            warmups=args.warmups,
            timed_runs=args.runs,
            require_spec_metrics=require_spec_metrics,
        )
        for label, config, require_spec_metrics in jobs
    ]
    assert_greedy_equivalence(results, args.tokens)

    print("\nBENCH_SPECULATIVE_RESULTS")
    for result in results:
        summary = summarize(result)
        print(
            f"  {result.label:32s} {summary.aggregate_rate:7.1f} tok/s "
            f"steps={result.resolved_max_num_steps:2d} "
            f"tokens/chunk={summary.aggregate_tokens_per_chunk:.2f} "
            f"approx-tail-ms/chunk={summary.approximate_tail_ms_per_chunk:.2f}"
        )


if __name__ == "__main__":
    main()
