# SPDX-License-Identifier: Apache-2.0
"""In-process MAX inference engine for Ignis.

Driven from Mojo via `std.python`, so the model executes inside the *same
process* as the Mojo agent control plane — no `curl`, no REST hop, and no
separate `max serve`.
This is in-process, not pure Mojo: MAX's high-level inference API is Python, so
the path is Mojo -> embedded CPython -> MAX's Python pipeline -> native kernels.
That is the supported path, not a stopgap: MAX deprecated its Mojo-language
inference/graph APIs in favor of Python and keeps Mojo for kernels/custom ops, so
CPython does not "drop out" without reimplementing tokenization/sampling/KV in
Mojo on the lower-level kernel APIs.

Uses the low-level `PIPELINE_REGISTRY.retrieve(...)` + `pipeline.generate_async(...)`
path (the same one `max pipeline generate` uses) rather than
`max.entrypoints.llm.LLM`, because `LLM` spawns a model-worker subprocess via
multiprocessing 'spawn', which re-imports `__main__` and does not survive being
driven from Mojo's embedded interpreter. `retrieve` runs the model inline in the
calling process/thread, so it ports cleanly to Mojo.

This is intentionally a thin inference core: it generates text and reports real
token stats (incl. MAX's `num_cached_tokens` KV reuse). Tool-call parsing, policy,
and the timeline live in the Mojo control plane (see ignis_json.mojo / the harness).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sys
import threading
from dataclasses import dataclass

from max.driver import DeviceSpec
from max.nn.kv_cache.cache_params import KVConnectorType
from max.pipelines import PIPELINE_REGISTRY, MAXModelConfig, PipelineConfig
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.modeling.kv_cache_config import KVCacheConfig, KVConnectorConfig
from max.pipelines.modeling.types import (
    EmbeddingsGenerationInputs,
    PipelineTask,
    RequestID,
    SamplingParams,
    TextContentPart,
    TextGenerationRequest,
    TextGenerationRequestMessage,
)


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _weight_identity(path: os.PathLike[str] | str) -> dict[str, object]:
    """Return content identity for weight bytes, regardless of path shape."""
    declared = os.path.abspath(os.fspath(path))
    resolved = os.path.realpath(declared)
    stat = os.stat(resolved)
    # Snapshot-looking paths are not proof of immutability: a local directory
    # can use the same spelling. Size/mtime are also insufficient. Hash the
    # actual bytes so same-sized replacement weights always invalidate KV.
    return {
        "declared_path": declared,
        "path": resolved,
        "size": stat.st_size,
        "sha256": _file_sha256(resolved),
    }


def _tokenizer_identity(delegate) -> dict[str, object]:
    """Hash tokenizer vocabulary/content, not just its mutable display name."""
    backend = getattr(delegate, "backend_tokenizer", None)
    if backend is not None and callable(getattr(backend, "to_str", None)):
        serialized = backend.to_str()
        vocabulary_digest = hashlib.sha256(serialized.encode()).hexdigest()
        vocabulary_source = "backend_tokenizer"
    else:
        get_vocab = getattr(delegate, "get_vocab", None)
        if not callable(get_vocab):
            raise RuntimeError("cannot establish tokenizer vocabulary identity")
        vocabulary = get_vocab()
        encoded_vocab = json.dumps(
            vocabulary, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
        vocabulary_digest = hashlib.sha256(encoded_vocab).hexdigest()
        vocabulary_source = "get_vocab"

    # These are small semantic maps. `default=str` handles AddedToken objects
    # while retaining their textual/special-token identity deterministically.
    semantic_config = {
        "special_tokens_map": getattr(delegate, "special_tokens_map", {}),
        "init_kwargs": getattr(delegate, "init_kwargs", {}),
    }
    config_bytes = json.dumps(
        semantic_config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode()
    return {
        "class": type(delegate).__qualname__,
        "name": str(getattr(delegate, "name_or_path", "")),
        "chat_template": str(getattr(delegate, "chat_template", "")),
        "vocabulary_source": vocabulary_source,
        "vocabulary_sha256": vocabulary_digest,
        "semantic_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
    }


class _PersistentAsyncRunner:
    """Reuse one asyncio loop for a synchronous, owner-thread adapter.

    `std.python` calls this module synchronously from one Mojo thread.  Keeping
    the loop on that same thread avoids both `asyncio.run()`'s per-request loop
    construction and moving MAX objects across threads.  Cross-thread use fails
    explicitly instead of racing a pipeline whose thread-safety is unspecified.
    """

    def __init__(self, owner: str) -> None:
        self._owner = owner
        self._owner_thread = threading.get_ident()
        self._runner = asyncio.Runner()
        self._lock = threading.RLock()
        self._closed = False

    def run(self, awaitable):
        if threading.get_ident() != self._owner_thread:
            close = getattr(awaitable, "close", None)
            if close is not None:
                close()
            raise RuntimeError(
                f"{self._owner} async runner must be used from the thread that "
                "created the MAX pipeline"
            )
        with self._lock:
            if self._closed:
                close = getattr(awaitable, "close", None)
                if close is not None:
                    close()
                raise RuntimeError(f"{self._owner} async runner is closed")
            return self._runner.run(awaitable)

    def close(self) -> None:
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError(
                f"{self._owner} async runner must be closed from its owner thread"
            )
        with self._lock:
            if not self._closed:
                self._runner.close()
                self._closed = True


class _SpeculativePatchCompatibilityError(RuntimeError):
    """The installed MAX source is neither a known-broken nor known-patched form."""


_SPECULATIVE_PATCH_REPORT: dict[str, str] | None = None


def _known_source_replacement(
    source: str, old: str, new: str, label: str
) -> tuple[str, str]:
    """Return a replacement plus status, failing on unrecognized source drift."""
    old_count = source.count(old)
    new_count = source.count(new)
    if old_count == 1 and new_count == 0:
        return source.replace(old, new, 1), "patched"
    if old_count == 0 and new_count == 1:
        return source, "already_fixed"
    raise _SpeculativePatchCompatibilityError(
        f"MAX compatibility check failed for {label}: expected exactly one "
        "known-broken or one known-fixed source fragment; refusing to monkey-patch "
        "an unrecognized runtime"
    )


def _copy_speculative_outputs_to_host(
    pipeline, buffers, *, pinned_buffer_type=None
) -> tuple[object, ...]:
    """Copy one speculative cycle's outputs with one device synchronization.

    MAX's pinned standalone pipeline calls ``Buffer.to_numpy()`` separately for
    the rejection index, recovered token(s), bonus token, and draft tokens.  A
    device-backed ``to_numpy()`` may synchronize the stream, serializing those
    small transfers.  Queue every D2H copy into reusable pinned buffers first,
    record one event after the copies, and wait once.

    ``pinned_buffer_type`` is injectable so the model-free adapter test can
    verify ordering, synchronization, and cache reuse without a GPU.
    """
    outputs = tuple(buffers)
    if not outputs:
        return ()

    device = pipeline.devices[0]
    if device.is_host or os.environ.get("IGNIS_SPEC_PINNED_D2H", "1") == "0":
        return tuple(output.to_numpy() for output in outputs)

    if pinned_buffer_type is None:
        from max.driver import DevicePinnedBuffer

        pinned_buffer_type = DevicePinnedBuffer

    signature = (
        id(device),
        pinned_buffer_type,
        tuple((tuple(output.shape), output.dtype) for output in outputs),
    )
    cache = getattr(pipeline, "_ignis_speculative_d2h_cache", None)
    if cache is None or cache[0] != signature:
        host_outputs = tuple(
            pinned_buffer_type(
                shape=output.shape,
                dtype=output.dtype,
                device=device,
            )
            for output in outputs
        )
        pipeline._ignis_speculative_d2h_cache = (signature, host_outputs)
    else:
        host_outputs = cache[1]

    # All copies use the default stream. Recording after all of them gives one
    # precise completion point, matching MAX's optimized overlap pipeline.
    for host_output, device_output in zip(host_outputs, outputs, strict=True):
        host_output.inplace_copy_from(device_output)
    copy_event = device.default_stream.record_event()
    copy_event.synchronize()
    return tuple(host_output.to_numpy() for host_output in host_outputs)


@dataclass(frozen=True)
class _SpeculativeHostOutputs:
    first_rejected_tokens: object
    recovered_tokens: object
    bonus_tokens: object | None
    draft_tokens: object


def _copy_speculative_cycle_outputs_to_host(
    pipeline,
    *,
    first_rejected_tokens,
    recovered_tokens,
    bonus_tokens,
    draft_tokens,
    pinned_buffer_type=None,
) -> _SpeculativeHostOutputs:
    """Copy and name a cycle's outputs without relying on positional callers."""
    device_outputs = [
        first_rejected_tokens,
        recovered_tokens,
        draft_tokens,
    ]
    if bonus_tokens is not None:
        device_outputs.append(bonus_tokens)
    host_outputs = _copy_speculative_outputs_to_host(
        pipeline,
        device_outputs,
        pinned_buffer_type=pinned_buffer_type,
    )
    return _SpeculativeHostOutputs(
        first_rejected_tokens=host_outputs[0],
        recovered_tokens=host_outputs[1],
        draft_tokens=host_outputs[2],
        bonus_tokens=host_outputs[3] if bonus_tokens is not None else None,
    )


_SPECULATIVE_D2H_OLD = """\
    _, _, accepted_per_position = (
        update_contexts_and_compute_metrics_standalone(
            context_batch=context_batch,
            first_rejected_tokens=first_rejected_tokens.to_numpy(),
            recovered_tokens=recovered_tokens.to_numpy(),
            bonus_tokens=(
                bonus_tokens.to_numpy()
                if bonus_tokens is not None
                else None
            ),
            draft_tokens=draft_tokens.to_numpy(),
            num_draft_tokens_generated=num_draft_tokens_generated,
        )
    )
"""

_SPECULATIVE_D2H_NEW = """\
    _ignis_host_outputs = _ignis_copy_speculative_cycle_outputs_to_host(
        self,
        first_rejected_tokens=first_rejected_tokens,
        recovered_tokens=recovered_tokens,
        bonus_tokens=bonus_tokens,
        draft_tokens=draft_tokens,
    )
    _, _, accepted_per_position = (
        update_contexts_and_compute_metrics_standalone(
            context_batch=context_batch,
            first_rejected_tokens=_ignis_host_outputs.first_rejected_tokens,
            recovered_tokens=_ignis_host_outputs.recovered_tokens,
            bonus_tokens=_ignis_host_outputs.bonus_tokens,
            draft_tokens=_ignis_host_outputs.draft_tokens,
            num_draft_tokens_generated=num_draft_tokens_generated,
        )
    )
"""


def _standalone_speculative_config(
    num_speculative_tokens: int, *, greedy_decoding: bool
):
    """Build a semantically matched standalone speculative configuration."""
    if num_speculative_tokens < 1:
        raise ValueError("num_speculative_tokens must be at least 1")
    from max.pipelines.lib.config.speculative_config import SpeculativeConfig

    return SpeculativeConfig(
        speculative_method="standalone",
        num_speculative_tokens=num_speculative_tokens,
        # Residual rejection preserves stochastic sampling. For a deliberately
        # deterministic request, greedy verification avoids retaining/copying
        # K x batch x vocabulary logits.
        rejection_sampling_strategy=("greedy" if greedy_decoding else "residual"),
    )


def _patch_speculative_support() -> None:
    """Backport fixes the pinned build needs for standalone speculative
    decoding (draft proposes k tokens, target verifies them in one pass). Each
    patch recognizes one known-broken and one known-fixed source shape. Any
    other source fails loudly before mutation; speculative decoding must never
    run on a partially compatible runtime. Details in docs/upstream-findings.md.

    1. distributed_logits_postprocess: `Dim + TensorValue` TypeError when the
       target graph is built with VARIABLE return_n_logits (fixed upstream
       post-26.4.0.dev2026052406 by wrapping the Dim in a TensorValue).
    2. SpeculativeDecodingPipelineBase builds the DRAFT model against
       pipeline_config.model — the TARGET — so an 8B graph tries to load 0.6B
       weights. Rebuild the draft against a config view whose 'main' is the
       draft config.
    3. The multi-step increment-cache-lengths rebuild drops
       draft_attention_dispatch_metadata from KVCacheInputsPerDevice, leaving
       the next draft step one graph input short.
    4. Standalone output processing performs four independent device-backed
       ``to_numpy()`` calls per verification cycle. Queue reusable pinned D2H
       copies and synchronize one stream event instead.
    """
    global _SPECULATIVE_PATCH_REPORT
    if _SPECULATIVE_PATCH_REPORT is not None:
        return

    import inspect
    import textwrap

    from max.nn.transformer import distributed_transformer as dt

    dt_src = inspect.getsource(dt.distributed_logits_postprocess)
    dt_fixed, dt_status = _known_source_replacement(
        dt_src,
        "last_indices[0].shape[0] + return_n_logits[0],",
        "TensorValue(last_indices[0].shape[0]) + return_n_logits[0],",
        "distributed_logits_postprocess",
    )
    dt_code = None
    if dt_status == "patched":
        dt_code = compile(dt_fixed, dt.__file__ + " (ignis patch)", "exec")

    from max.pipelines.lib.speculative_decoding import base as spec_base

    spec_src = textwrap.dedent(
        inspect.getsource(spec_base.SpeculativeDecodingPipelineBase.__init__)
    )
    spec_anchor = "draft_weight_paths = draft_config.resolved_weight_paths()"
    spec_old = "pipeline_config=self.pipeline_config,"
    spec_fixed_marker = "pipeline_config=_draft_view,"
    if spec_src.count(spec_anchor) != 1:
        raise _SpeculativePatchCompatibilityError(
            "MAX compatibility check failed for speculative draft construction: "
            "draft_weight_paths anchor changed"
        )
    spec_head, spec_tail = spec_src.split(spec_anchor, 1)
    spec_code = None
    spec_old_count = spec_tail.count(spec_old)
    spec_fixed_count = spec_src.count(spec_fixed_marker)
    if spec_old_count == 1 and spec_fixed_count == 0:
        inject = (
            spec_anchor
            + "\n    import copy as _copy"
            + "\n    _draft_view = _copy.copy(self.pipeline_config)"
            + "\n    _draft_view.models = self.pipeline_config.models.with_override("
            + "'main', config=draft_config)\n"
        )
        spec_tail = spec_tail.replace(spec_old, spec_fixed_marker, 1)
        spec_code = compile(
            "from __future__ import annotations\n"
            + spec_head
            + inject
            + spec_tail,
            spec_base.__file__ + " (ignis patch)",
            "exec",
        )
        spec_status = "patched"
    elif spec_old_count == 0 and spec_fixed_count == 1:
        spec_status = "already_fixed"
    else:
        raise _SpeculativePatchCompatibilityError(
            "MAX compatibility check failed for speculative draft construction: "
            "runtime is neither the known-broken nor Ignis-patched form"
        )

    from max.pipelines.kv_cache.paged_kv_cache import increment_cache_lengths as icl

    icl_src = inspect.getsource(icl._execute_ragged_increment_cache_lengths_graph)
    icl_anchor = "kv_scales=kv_scales[gidx],"
    icl_fixed_marker = (
        "draft_attention_dispatch_metadata="
        "all_inputs[gidx].draft_attention_dispatch_metadata,"
    )
    if icl_src.count(icl_anchor) != 1:
        raise _SpeculativePatchCompatibilityError(
            "MAX compatibility check failed for speculative cache-length update: "
            "kv_scales anchor changed"
        )
    icl_code = None
    if "draft_attention_dispatch_metadata=" not in icl_src:
        icl_fixed = icl_src.replace(
            icl_anchor,
            icl_anchor
            + "\n                    draft_attention_dispatch_metadata="
            + "all_inputs[gidx].draft_attention_dispatch_metadata,",
            1,
        )
        icl_code = compile(
            "from __future__ import annotations\n" + icl_fixed,
            icl.__file__ + " (ignis patch)",
            "exec",
        )
        icl_status = "patched"
    elif icl_fixed_marker in icl_src:
        icl_status = "already_fixed"
    else:
        raise _SpeculativePatchCompatibilityError(
            "MAX compatibility check failed for speculative cache-length update: "
            "unrecognized draft metadata wiring"
        )

    from max.pipelines.lib.speculative_decoding import standalone as spec_standalone

    standalone_src = textwrap.dedent(
        inspect.getsource(
            spec_standalone.StandaloneSpeculativeDecodingPipeline.execute
        )
    )
    standalone_fixed, standalone_status = _known_source_replacement(
        standalone_src,
        _SPECULATIVE_D2H_OLD,
        _SPECULATIVE_D2H_NEW,
        "speculative pinned D2H output copy",
    )
    standalone_code = None
    if standalone_status == "patched":
        standalone_code = compile(
            "from __future__ import annotations\n" + standalone_fixed,
            spec_standalone.__file__ + " (ignis patch)",
            "exec",
        )

    # All source forms are compatible and all replacement code compiled;
    # only now mutate the imported MAX modules.
    if dt_code is not None:
        exec(dt_code, dt.__dict__)
    if spec_code is not None:
        spec_ns = dict(spec_base.__dict__)
        exec(spec_code, spec_ns)
        spec_base.SpeculativeDecodingPipelineBase.__init__ = spec_ns["__init__"]
    if icl_code is not None:
        exec(icl_code, icl.__dict__)
    spec_standalone._ignis_copy_speculative_cycle_outputs_to_host = (
        _copy_speculative_cycle_outputs_to_host
    )
    if standalone_code is not None:
        standalone_ns = dict(spec_standalone.__dict__)
        exec(standalone_code, standalone_ns)
        spec_standalone.StandaloneSpeculativeDecodingPipeline.execute = (
            standalone_ns["execute"]
        )

    _SPECULATIVE_PATCH_REPORT = {
        "distributed_logits_postprocess": dt_status,
        "draft_pipeline_config": spec_status,
        "increment_cache_lengths": icl_status,
        "pinned_d2h_outputs": standalone_status,
    }


class MaxEngine:
    """A single-process MAX text-generation pipeline."""

    def __init__(
        self,
        model_path: str,
        max_length: int = 2048,
        quantization_encoding: str = "float32",
        device: str = "cpu",
        enable_prefix_caching: bool = True,
        kv_offload_dir: str | None = None,
        device_memory_utilization: float = 0.9,
        use_debug_tiered_mode: bool = False,
        draft_model: str | None = None,
        num_speculative_tokens: int = 2,
        greedy_decoding: bool = False,
    ) -> None:
        self.device = device
        self.greedy_decoding = bool(greedy_decoding)
        self.kv_offload_requested = bool(kv_offload_dir)
        device_spec = DeviceSpec.cpu() if device == "cpu" else DeviceSpec.accelerator()
        # KV cache config. Baseline: in-process prefix reuse, reported per call as
        # num_cached_tokens. When kv_offload_dir is set AND we are on an
        # accelerator, switch on MAX's *tiered* connector (device -> host -> disk):
        # prefix blocks are written through to disk and survive the process, so a
        # later process resuming the same session skips prefill for restored
        # full cache pages. The connector offloads *device* memory, so it needs a GPU; on
        # CPU the cache is already on host and MAX raises "Unable to allocate
        # host offload buffer for already-on-CPU buffers". Gate on device and fall
        # back (never crash) to the in-process prefix cache on CPU.
        kv_cache = KVCacheConfig(
            enable_prefix_caching=enable_prefix_caching,
            device_memory_utilization=device_memory_utilization,
        )
        self.kv_offload_dir = None
        if kv_offload_dir and device != "cpu":
            os.makedirs(kv_offload_dir, exist_ok=True)
            # Leave use_debug_tiered_mode=False. It selects MAX's
            # DebugTieredConnector, whose DebugDiskTier lacks wait_for_writes —
            # the post-generation flush in _generate_async then fails and
            # NOTHING reaches disk. The regular connector + that flush is the
            # combination that actually persists blocks.
            kv_cache = KVCacheConfig(
                enable_prefix_caching=True,  # the tiered connector requires it
                device_memory_utilization=device_memory_utilization,
                kv_connector=KVConnectorType.tiered,
                kv_connector_config=KVConnectorConfig(
                    disk_offload_dir=kv_offload_dir,
                    use_debug_tiered_mode=use_debug_tiered_mode,
                ),
            )
            self.kv_offload_dir = kv_offload_dir
        elif kv_offload_dir:
            print(
                f"[ignis] disk KV requested ({kv_offload_dir}) but device={device}: "
                "MAX's tiered connector offloads device->host->disk and needs a GPU; "
                "using the in-process prefix cache only (no cross-process warm start)."
            )
        model_config = MAXModelConfig(
            model_path=model_path,
            quantization_encoding=quantization_encoding,
            device_specs=[device_spec],
            max_length=max_length,
            kv_cache=kv_cache,
        )
        if draft_model:
            # Standalone speculative decoding: the draft proposes
            # num_speculative_tokens, the target verifies them in one forward
            # pass. The pinned MAX path needs correctness backports plus grouped
            # pinned output copies; deterministic mode also selects the cheaper
            # greedy verifier. Keep it opt-in and benchmark the actual pair.
            _patch_speculative_support()

            if self.kv_offload_dir:
                # MAX requires every model in the manifest to use the same
                # kv_connector, and a tiered (disk-offload) DRAFT cache is
                # meaningless — the spec pipeline discards the draft KV manager.
                # Speculative mode therefore forfeits durable KV: plain
                # in-process prefix caching on both models.
                print(
                    "[ignis] speculative decoding: disabling the tiered disk-KV "
                    f"connector ({self.kv_offload_dir}); draft+target fall back "
                    "to the in-process prefix cache (no cross-process warm start)."
                )
                self.kv_offload_dir = None
                kv_cache = KVCacheConfig(
                    enable_prefix_caching=enable_prefix_caching,
                    device_memory_utilization=device_memory_utilization,
                )
                model_config = MAXModelConfig(
                    model_path=model_path,
                    quantization_encoding=quantization_encoding,
                    device_specs=[device_spec],
                    max_length=max_length,
                    kv_cache=kv_cache,
                )
            draft_config = MAXModelConfig(
                model_path=draft_model,
                quantization_encoding=quantization_encoding,
                device_specs=[device_spec],
                max_length=max_length,
                kv_cache=KVCacheConfig(
                    enable_prefix_caching=enable_prefix_caching,
                    device_memory_utilization=device_memory_utilization,
                ),
            )
            self.config = PipelineConfig(
                models=ModelManifest(
                    {"main": model_config, "draft": draft_config}
                ),
                speculative=_standalone_speculative_config(
                    num_speculative_tokens,
                    greedy_decoding=self.greedy_decoding,
                ),
            )
        else:
            self.config = PipelineConfig(models=ModelManifest({"main": model_config}))
        self._main_model_config = model_config
        self._draft_model_config = draft_config if draft_model else None
        self.tokenizer, self.pipeline = PIPELINE_REGISTRY.retrieve(self.config)
        self.model_path = model_path
        self.draft_model = draft_model
        self.prefix_caching_enabled = bool(
            enable_prefix_caching or self.kv_offload_dir
        )
        self._request_count = 0
        self._async_runner = _PersistentAsyncRunner("MaxEngine")

    def runtime_fingerprint(self) -> str:
        """Stable identity for session/KV compatibility checks.

        Every resolved weight file is content-hashed, including Hugging Face
        snapshot paths. The tokenizer's serialized vocabulary and semantic
        configuration are hashed as well.
        Failure to establish either identity fails closed: durable KV must never
        resume against merely plausible model bytes.
        """
        delegate = self.tokenizer.delegate
        weights: list[dict[str, object]] = []
        configs = [("main", self._main_model_config)]
        draft_config = getattr(self, "_draft_model_config", None)
        if draft_config is not None:
            configs.append(("draft", draft_config))
        for role, config in configs:
            paths = list(config.resolved_weight_paths())
            if not paths:
                raise RuntimeError(f"cannot establish {role} model weight identity")
            for path in paths:
                weights.append({"role": role, **_weight_identity(path)})
        record = {
            "model_path": self.model_path,
            "draft_model": self.draft_model or "",
            "weights": sorted(
                weights,
                key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
            ),
            "tokenizer": _tokenizer_identity(delegate),
            "device": self.device,
            "quantization_encoding": str(
                getattr(self._main_model_config, "quantization_encoding", "")
            ),
        }
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        return "sha256:" + hashlib.sha256(encoded).hexdigest()

    def close(self) -> None:
        """Release the persistent asyncio loop from its owner thread."""
        self._async_runner.close()

    def _encode_prompt(self, messages, tools=None):
        """Render the chat template (with tool schemas, if any) and tokenize — ONCE.

        The token ids are reused as BOTH the prompt-token metric and the request
        prompt, so the pipeline does not render+tokenize a second time (one pass per
        call instead of two). Rendering *with* tools also makes prompt_tokens
        tools-aware: the chat template injects the tool schemas into the prompt.
        """
        rendered = self.tokenizer.delegate.apply_chat_template(
            list(messages), tools=tools, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer.delegate(rendered)["input_ids"]

    def prefix_token_count(self, messages_json: str, tools_json: str = "") -> int:
        """Token count of a completed timeline prefix, without a new turn.

        Session checkpoints use this after appending the exact assistant bytes.
        Rounding the result down to MAX's page size gives the coverage threshold
        a fresh process must meet before claiming every cacheable full page is warm.
        """
        messages = json.loads(messages_json)
        tools = json.loads(tools_json) if tools_json else None
        rendered = self.tokenizer.delegate.apply_chat_template(
            list(messages),
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
        )
        return len(self.tokenizer.delegate(rendered)["input_ids"])

    def _build_request(
        self, prompt_ids, messages, max_new_tokens: int, tools=None, logits_processors=None
    ) -> TextGenerationRequest:
        # Prefer the pre-tokenized prompt (tool schemas already rendered in) so the
        # pipeline skips its own render+tokenize. Fall back to messages+tools if
        # pre-encoding failed, so a tokenizer hiccup never drops a turn.
        # logits_processors (if any) enforce a policy at sample time — e.g. the
        # refund-gate suppressor that drives the refund tool-name tokens to -inf.
        sampling = SamplingParams(
            max_new_tokens=max_new_tokens,
            logits_processors=logits_processors,
            top_k=1 if self.greedy_decoding else -1,
            temperature=0.0 if self.greedy_decoding else 1.0,
        )
        if prompt_ids is not None:
            return TextGenerationRequest(
                request_id=RequestID(),
                prompt=prompt_ids,
                images=[],
                model_name="model",
                sampling_params=sampling,
            )
        request_messages = [
            TextGenerationRequestMessage(
                role=str(message["role"]),
                content=[TextContentPart(text=str(message["content"]))],
            )
            for message in messages
        ]
        # Real tool-choice: the model decides whether/which tool to call from the
        # schema. No harness keyword pre-decision, no tool_choice pinning.
        return TextGenerationRequest(
            request_id=RequestID(),
            messages=request_messages,
            images=[],
            model_name="model",
            tools=tools,
            sampling_params=sampling,
        )

    def _flush_kv_cache(self) -> dict:
        """Flush configured tiered KV state and return an observable outcome."""
        diagnostic = {
            "attempted": False,
            "ok": True,
            "status": "not_configured",
            "error_type": "",
            "error_message": "",
        }
        if not self.kv_offload_dir:
            return diagnostic

        diagnostic["attempted"] = True
        try:
            for replica in self.pipeline._kv_manager._replica:
                bm = replica.block_manager
                conn = bm.connector
                prev_sync = getattr(conn, "_synchronous_d2h_copy_mode", False)
                conn._synchronous_d2h_copy_mode = True
                try:
                    bm.offload()
                finally:
                    conn._synchronous_d2h_copy_mode = prev_sync
                conn.sync()
                conn._disk_tier.wait_for_writes()
                conn._disk_tier._save_metadata()
        except Exception as exc:
            diagnostic.update(
                ok=False,
                status="failed",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            logging.getLogger(__name__).exception("kv flush failed")
        else:
            diagnostic["status"] = "flushed"
        return diagnostic

    def _cache_provenance(self, cached: int, request_index: int) -> dict:
        """Describe what `num_cached_tokens` can and cannot prove."""
        first_request = request_index == 1
        disk_configured = bool(self.kv_offload_dir)
        cache_hit = cached > 0
        disk_resume_evidence = cache_hit and first_request and disk_configured
        if not cache_hit:
            reuse_evidence = "none"
            cache_source = "none"
        elif disk_resume_evidence:
            # A newly created engine has no process-local prefix history. With a
            # tiered connector configured, a first-request hit is evidence of a
            # restored disk prefix. MAX does not expose the serving tier itself.
            reuse_evidence = "configured_disk_resume"
            cache_source = "disk"
        elif disk_configured:
            reuse_evidence = "memory_or_tiered_disk"
            cache_source = "memory_or_disk"
        elif self.prefix_caching_enabled:
            reuse_evidence = "process_memory"
            cache_source = "memory"
        else:
            reuse_evidence = "runtime_reported_unknown"
            cache_source = "unknown"
        return {
            "engine_request_index": request_index,
            "first_engine_request": first_request,
            "cache_hit": cache_hit,
            "cache_source": cache_source,
            "reuse_evidence": reuse_evidence,
            "disk_resume_evidence": disk_resume_evidence,
            "prefix_caching_enabled": self.prefix_caching_enabled,
            "kv_offload_requested": self.kv_offload_requested,
            "tiered_disk_configured": disk_configured,
        }

    async def _generate_async(
        self,
        messages,
        max_new_tokens: int,
        prompt_tools=None,
        request_tools=None,
        stop_marker=None,
        logits_processors=None,
        request_index: int = 1,
        allow_tools: bool = True,
    ) -> dict:
        # Render + tokenize ONCE; reuse the ids as the prompt and the metric.
        try:
            prompt_ids = self._encode_prompt(messages, prompt_tools)
            prompt_tokens = len(prompt_ids)
            prompt_encoding = {
                "status": "pretokenized",
                "request_path": "token_ids",
                "error_type": "",
                "error_message": "",
            }
        except Exception as exc:
            prompt_ids, prompt_tokens = None, -1  # -1 (never 0) flags "unmeasured"
            prompt_encoding = {
                "status": "fallback",
                "request_path": "messages",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
            logging.getLogger(__name__).exception(
                "prompt pre-encoding failed; falling back to message request"
            )
        request = self._build_request(
            prompt_ids, messages, max_new_tokens, request_tools, logits_processors
        )
        text = ""
        generated = 0
        cached = 0
        stream = self.pipeline.generate_async(request)
        try:
            async for outputs in stream:
                output = outputs[0]
                # num_cached_tokens is a per-request prefill property; take the max
                # across streamed chunks defensively (it should be constant).
                cached = max(cached, int(getattr(output, "num_cached_tokens", 0) or 0))
                generated += len(output.tokens)
                text += self.tokenizer.delegate.decode(
                    output.tokens, skip_special_tokens=True
                )
                # Stop as soon as the tool call is closed. We break AFTER the tag is
                # in `text`, so the closing </tool_call> is preserved and the harness
                # still sees a terminated call — and we avoid generating to
                # max_new_tokens. Done harness-side rather than via a sampler stop
                # string, which would strip the tag and break parsing.
                if stop_marker and stop_marker in text:
                    break
        finally:
            # `asyncio.run()` used to close outstanding async generators when it
            # destroyed the loop. The loop now persists, so close an early-stopped
            # stream explicitly rather than retaining request/device resources.
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()
        # Post-generation flush: the pipeline calls offload() at the START of
        # each step using the previous step's committed blocks. Short sessions
        # need this explicit flush; its success/failure is part of the result.
        kv_flush = self._flush_kv_cache()
        cache_provenance = self._cache_provenance(cached, request_index)
        diagnostics = []
        if prompt_encoding["status"] == "fallback":
            diagnostics.append(
                "prompt_encoding_fallback="
                + prompt_encoding["error_type"]
                + ":"
                + prompt_encoding["error_message"]
            )
        if kv_flush["status"] == "failed":
            diagnostics.append(
                "kv_flush_failed="
                + kv_flush["error_type"]
                + ":"
                + kv_flush["error_message"]
            )
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached,
            "generated_tokens": generated,
            # Flat compatibility fields keep the Mojo adapter simple; the
            # structured objects below retain the full evidence and errors.
            "cache_source": cache_provenance["cache_source"],
            "kv_flush_status": kv_flush["status"],
            "diagnostic": "; ".join(diagnostics),
            "prompt_encoding": prompt_encoding,
            "cache_provenance": cache_provenance,
            "kv_flush": kv_flush,
            "tool_policy": {
                "allow_tools": allow_tools,
                "schemas_supplied": bool(prompt_tools),
                "schemas_preserved_in_prompt": bool(prompt_tools)
                and prompt_ids is not None,
                "request_tool_metadata": bool(request_tools)
                and prompt_ids is None,
            },
        }

    def _get_refund_suppressor(self):
        """Lazily build + cache the refund-gate logits processor.

        Lives in examples/graph_policy_gate, imported on demand so the default
        path is untouched. It reads the refund tool-name token ids off this
        engine's HF tokenizer.
        """
        if getattr(self, "_refund_suppressor", None) is None:
            ex = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "examples",
                "graph_policy_gate",
            )
            if ex not in sys.path:
                sys.path.insert(0, ex)
            from refund_logits_processor import make_refund_suppressor

            # refund_use_op=True routes masking through the gated_logits Mojo custom
            # op on the live logits buffer; default is the plain numpy suppressor.
            use_op = getattr(self, "refund_use_op", False)
            self._refund_suppressor = make_refund_suppressor(
                self.tokenizer.delegate, use_op=use_op
            )
        return self._refund_suppressor

    def generate_raw(
        self,
        messages_json: str,
        tools_json: str = "",
        max_new_tokens: int = 192,
        suppress_refund: bool = False,
        allow_tools: bool = True,
    ) -> str:
        """String-in/string-out boundary for the Mojo control plane.

        messages_json: JSON array of {"role","content"} (timeline owned by Mojo).
        tools_json:    JSON array of OpenAI function schemas, or "" for no tools.
        suppress_refund: when True, attach the refund-gate logits processor so the
        known `issue_refund_quote` tokenizations are suppressed (the gate-closed
        path). This is defense in depth; exact-name and order-id checks remain in
        the authoritative host gate.
        allow_tools: when False, keep schemas in the pretokenized prompt (preserving
        its cache prefix) but omit request-level tool metadata. The caller must also
        include a persisted answer-only instruction until MAX exposes a validated
        native `tool_choice=none` control for this low-level request path.
        Returns compact JSON: {"text", "prompt_tokens", "cached_tokens",
        "generated_tokens", plus diagnostics/provenance}. The model's raw text
        (incl. any <tool_call>) is returned verbatim; the harness parses it with
        EmberJSON.
        """
        messages = json.loads(messages_json)
        tools = json.loads(tools_json) if tools_json else None
        request_tools = tools if allow_tools else None
        # Early-stop the tool-call request once the closing tag is emitted.
        stop_marker = "</tool_call>" if tools and allow_tools else None
        logits_processors = [self._get_refund_suppressor()] if suppress_refund else None
        if suppress_refund and self.draft_model:
            import logging

            logging.getLogger(__name__).warning(
                "suppress_refund with a speculative draft model is UNVALIDATED: "
                "the speculative sampler has not been verified to apply "
                "logits_processors; rely on the host-side gate."
            )
        self._request_count += 1
        result = self._async_runner.run(
            self._generate_async(
                list(messages),
                max_new_tokens,
                prompt_tools=tools,
                request_tools=request_tools,
                stop_marker=stop_marker,
                logits_processors=logits_processors,
                request_index=self._request_count,
                allow_tools=allow_tools,
            )
        )
        return json.dumps(result, separators=(",", ":"))


class EmbedEngine:
    """An in-process MAX embeddings pipeline (same seam pattern as MaxEngine).

    Same PIPELINE_REGISTRY.retrieve() path as text generation, with
    task=EMBEDDINGS_GENERATION — so the embedder shares the OS process with the
    LLM and the Mojo control plane (the two pipelines coexist in one process
    without a context conflict). The harness owns the vector index in Mojo; this
    class only turns text into vectors.
    """

    def __init__(
        self,
        model_path: str = "sentence-transformers/all-mpnet-base-v2",
        max_length: int = 512,
        quantization_encoding: str = "float32",
        device: str = "cpu",
    ) -> None:
        device_spec = DeviceSpec.cpu() if device == "cpu" else DeviceSpec.accelerator()
        model_config = MAXModelConfig(
            model_path=model_path,
            quantization_encoding=quantization_encoding,
            device_specs=[device_spec],
            max_length=max_length,
            # Encoder-only embedding archs (MPNet) require prefix caching off;
            # passing it explicitly avoids the override warning at load.
            kv_cache=KVCacheConfig(enable_prefix_caching=False),
        )
        config = PipelineConfig(models=ModelManifest({"main": model_config}))
        self.tokenizer, self.pipeline = PIPELINE_REGISTRY.retrieve(
            config, task=PipelineTask.EMBEDDINGS_GENERATION
        )
        self.model_path = model_path
        self._async_runner = _PersistentAsyncRunner("EmbedEngine")

    def close(self) -> None:
        """Release the persistent asyncio loop from its owner thread."""
        self._async_runner.close()

    async def _embed_async(self, texts: list[str]):
        batch = {}
        for text in texts:
            request = TextGenerationRequest(
                request_id=RequestID(), prompt=text, model_name="embed"
            )
            batch[request.request_id] = await self.tokenizer.new_context(request)
        outputs = self.pipeline.execute(EmbeddingsGenerationInputs(batches=[batch]))
        return [outputs[request_id].embeddings for request_id in batch]

    def embed_batch(self, texts: list[str]):
        """Return one C-contiguous, normalized float32 matrix for a real batch.

        This is the preferred Python-object boundary: NumPy exposes the buffer
        protocol, so a consumer that understands Python buffers can read the
        matrix without decimal JSON serialization or per-component boxing.
        """
        import numpy as np

        if not texts:
            raise ValueError("embedding batch must contain at least one text")
        vectors = self._async_runner.run(self._embed_async(list(texts)))
        matrix = np.stack(vectors).astype("float32", copy=False)
        if matrix.ndim != 2:
            raise ValueError(
                f"embedding pipeline returned rank {matrix.ndim}; expected rank 2"
            )
        norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
        return np.ascontiguousarray(matrix, dtype="float32")

    def embed_array(self, texts_json: str):
        """JSON-in / NumPy-array-out batch API for `std.python` consumers."""
        texts = json.loads(texts_json)
        return self.embed_batch(list(texts))

    def embed_buffer(self, texts_json: str) -> dict:
        """Return shape/dtype metadata plus a zero-copy Python buffer view.

        The memoryview retains the NumPy exporter. Mojo's current adapter can
        keep using `embed_raw`; a future buffer-aware bridge can consume this
        method without changing MAX execution or normalization.
        """
        matrix = self.embed_array(texts_json)
        return {
            "dim": int(matrix.shape[1]),
            "count": int(matrix.shape[0]),
            "dtype": matrix.dtype.str,
            "buffer": memoryview(matrix),
        }

    def embed_raw_full_precision(self, texts_json: str) -> str:
        """Batch JSON compatibility path without six-decimal quantization."""
        matrix = self.embed_array(texts_json)
        return json.dumps(
            {
                "dim": int(matrix.shape[1]),
                "count": int(matrix.shape[0]),
                "vectors": matrix.tolist(),
            },
            separators=(",", ":"),
        )

    def embed_raw(self, texts_json: str) -> str:
        """String-in/string-out boundary for the Mojo control plane.

        texts_json: JSON array of strings.
        Returns compact JSON: {"dim", "count", "vectors": [[...], ...]}.
        Vectors are L2-normalized here (MAX's pooled embeddings are NOT unit
        vectors), so the Mojo side's SIMD dot product is cosine similarity.
        """
        matrix = self.embed_array(texts_json)
        return json.dumps(
            {
                "dim": int(matrix.shape[1]),
                "count": int(matrix.shape[0]),
                "vectors": [[round(float(x), 6) for x in row] for row in matrix],
            },
            separators=(",", ":"),
        )


def load_embedder(
    model_path: str = "sentence-transformers/all-mpnet-base-v2",
    max_length: int = 512,
    quantization_encoding: str = "float32",
    device: str = "cpu",
) -> EmbedEngine:
    """Convenience constructor for the Mojo side."""
    return EmbedEngine(model_path, max_length, quantization_encoding, device)


def load(
    model_path: str,
    max_length: int = 2048,
    quantization_encoding: str = "float32",
    device: str = "cpu",
    enable_prefix_caching: bool = True,
    kv_offload_dir: str | None = None,
    device_memory_utilization: float = 0.9,
    use_debug_tiered_mode: bool = False,
    draft_model: str | None = None,
    num_speculative_tokens: int = 2,
    greedy_decoding: bool = False,
) -> MaxEngine:
    """Convenience constructor for the Mojo side."""
    return MaxEngine(
        model_path,
        max_length,
        quantization_encoding,
        device,
        enable_prefix_caching,
        kv_offload_dir,
        device_memory_utilization,
        use_debug_tiered_mode,
        draft_model,
        num_speculative_tokens,
        greedy_decoding,
    )
