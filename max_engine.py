# SPDX-License-Identifier: Apache-2.0
"""In-process MAX inference engine for Ignis.

Driven from Mojo via `std.python`, so the model executes inside the *same
process* as the Mojo agent control plane — the ds4-style "harness and LLM share
one runtime" property, with no `curl`, no REST hop, and no separate `max serve`.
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
import json
import os
import sys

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


def _patch_speculative_support() -> None:
    """Backport three fixes the pinned build needs for standalone speculative
    decoding (draft proposes k tokens, target verifies them in one pass). Each
    patch is a no-op if the installed source no longer matches (i.e. fixed
    upstream). Found by building; see docs/upstream-findings.md.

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
    """
    import inspect
    import textwrap

    from max.nn.transformer import distributed_transformer as dt

    src = inspect.getsource(dt.distributed_logits_postprocess)
    bad = "last_indices[0].shape[0] + return_n_logits[0],"
    if bad in src:
        fixed = src.replace(
            bad, "TensorValue(last_indices[0].shape[0]) + return_n_logits[0],"
        )
        exec(compile(fixed, dt.__file__ + " (ignis patch)", "exec"), dt.__dict__)

    from max.pipelines.lib.speculative_decoding import base as spec_base

    src = textwrap.dedent(
        inspect.getsource(spec_base.SpeculativeDecodingPipelineBase.__init__)
    )
    anchor = "draft_weight_paths = draft_config.resolved_weight_paths()"
    if anchor in src and "pipeline_config=self.pipeline_config," in src.split(anchor, 1)[1]:
        head, tail = src.split(anchor, 1)
        inject = (
            anchor
            + "\n    import copy as _copy"
            + "\n    _draft_view = _copy.copy(self.pipeline_config)"
            + "\n    _draft_view.models = self.pipeline_config.models.with_override("
            + "'main', config=draft_config)\n"
        )
        tail = tail.replace(
            "pipeline_config=self.pipeline_config,", "pipeline_config=_draft_view,", 1
        )
        ns = dict(spec_base.__dict__)
        exec(
            compile(
                "from __future__ import annotations\n" + head + inject + tail,
                spec_base.__file__ + " (ignis patch)",
                "exec",
            ),
            ns,
        )
        spec_base.SpeculativeDecodingPipelineBase.__init__ = ns["__init__"]

    from max.pipelines.kv_cache.paged_kv_cache import increment_cache_lengths as icl

    src = inspect.getsource(icl._execute_ragged_increment_cache_lengths_graph)
    anchor = "kv_scales=kv_scales[gidx],"
    if anchor in src and "draft_attention_dispatch_metadata=" not in src:
        fixed = src.replace(
            anchor,
            anchor
            + "\n                    draft_attention_dispatch_metadata="
            + "all_inputs[gidx].draft_attention_dispatch_metadata,",
            1,
        )
        exec(
            compile(
                "from __future__ import annotations\n" + fixed,
                icl.__file__ + " (ignis patch)",
                "exec",
            ),
            icl.__dict__,
        )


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
    ) -> None:
        device_spec = DeviceSpec.cpu() if device == "cpu" else DeviceSpec.accelerator()
        # KV cache config. Baseline: in-process prefix reuse, reported per call as
        # num_cached_tokens (the genuine cache-hit signal). When kv_offload_dir is
        # set AND we are on an accelerator, switch on MAX's *tiered* connector
        # (device -> host -> disk): prefix blocks are written through to disk and
        # warm-restart ACROSS PROCESS LIFETIMES, so a later process resuming the
        # same session skips prefill on the shared prefix — the ds4-style "the
        # session is the on-disk KV cache" property, impossible over a stateless
        # REST endpoint. The connector offloads *device* memory, so it needs a GPU;
        # on CPU the cache is already on host and MAX raises "Unable to allocate
        # host offload buffer for already-on-CPU buffers". Gate on device and fall
        # back (never crash) to the in-process prefix cache on CPU.
        kv_cache = KVCacheConfig(
            enable_prefix_caching=enable_prefix_caching,
            device_memory_utilization=device_memory_utilization,
        )
        self.kv_offload_dir = None
        if kv_offload_dir and device != "cpu":
            os.makedirs(kv_offload_dir, exist_ok=True)
            # use_debug_tiered_mode selects DebugTieredConnector, which does
            # synchronous GPU→host→disk writes so blocks are on disk before the
            # process exits. The regular TieredConnector's shutdown drops
            # pending d2h-complete-but-not-yet-submitted writes, so without
            # this flag the disk dir stays empty for short sessions.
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
            # pass. GPU-measured on H100 (Qwen3-8B target + 0.6B draft): the
            # MAX 26.4 spec pipeline carries ~5.5 ms/cycle of host overhead, so
            # this is a net SLOWDOWN at 8B scale (141 vs 166 tok/s real;
            # 210-300 tok/s at a synthetic 100% acceptance) — opt-in, measure
            # before adopting for a given target/draft pair.
            _patch_speculative_support()
            from max.pipelines.lib.config.speculative_config import SpeculativeConfig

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
                speculative=SpeculativeConfig(
                    speculative_method="standalone",
                    num_speculative_tokens=num_speculative_tokens,
                ),
            )
        else:
            self.config = PipelineConfig(models=ModelManifest({"main": model_config}))
        self.tokenizer, self.pipeline = PIPELINE_REGISTRY.retrieve(self.config)
        self.model_path = model_path
        self.draft_model = draft_model

    def _encode_prompt(self, messages, tools=None):
        """Render the chat template (with tool schemas, if any) and tokenize — ONCE.

        The token ids are reused as BOTH the prompt-token metric and the request
        prompt, so the pipeline does not render+tokenize a second time (one pass per
        call instead of two). Rendering *with* tools also makes prompt_tokens
        tools-aware, which the old count-only path undercounted.
        """
        rendered = self.tokenizer.delegate.apply_chat_template(
            list(messages), tools=tools, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer.delegate(rendered)["input_ids"]

    def _build_request(
        self, prompt_ids, messages, max_new_tokens: int, tools=None, logits_processors=None
    ) -> TextGenerationRequest:
        # Prefer the pre-tokenized prompt (tool schemas already rendered in) so the
        # pipeline skips its own render+tokenize. Fall back to messages+tools if
        # pre-encoding failed, so a tokenizer hiccup never drops a turn.
        # logits_processors (if any) enforce a policy at sample time — e.g. the
        # refund-gate suppressor that drives the refund tool-name tokens to -inf.
        sampling = SamplingParams(
            max_new_tokens=max_new_tokens, logits_processors=logits_processors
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

    async def _generate_async(
        self, messages, max_new_tokens: int, tools=None, stop_marker=None, logits_processors=None
    ) -> dict:
        # C: render + tokenize ONCE; reuse the ids as the prompt and the metric.
        try:
            prompt_ids = self._encode_prompt(messages, tools)
            prompt_tokens = len(prompt_ids)
        except Exception:
            prompt_ids, prompt_tokens = None, -1  # -1 (never 0) flags "unmeasured"
        request = self._build_request(
            prompt_ids, messages, max_new_tokens, tools, logits_processors
        )
        text = ""
        generated = 0
        cached = 0
        async for outputs in self.pipeline.generate_async(request):
            output = outputs[0]
            # num_cached_tokens is a per-request prefill property; take the max
            # across streamed chunks defensively (it should be constant).
            cached = max(cached, int(getattr(output, "num_cached_tokens", 0) or 0))
            generated += len(output.tokens)
            text += self.tokenizer.delegate.decode(
                output.tokens, skip_special_tokens=True
            )
            # B3: stop as soon as the tool call is closed. We break AFTER the tag is
            # in `text`, so the closing </tool_call> is preserved and the harness
            # still sees a terminated call — and we avoid generating to
            # max_new_tokens. Done harness-side (reliable) rather than via a sampler
            # stop string, which would strip the tag and break parsing.
            if stop_marker and stop_marker in text:
                break
        if self.kv_offload_dir:
            # B1 post-generation flush: the pipeline calls offload() at the
            # START of each step using the PREVIOUS step's committed blocks.
            # A short session whose full generation fits in one batch step
            # never triggers a subsequent offload(), so committed blocks are
            # dropped on exit. Fix:
            #   1. Force synchronous d2h so the CUDA event is signaled before
            #      offload() returns (otherwise sync() sees is_ready()=False).
            #   2. Call sync() to process _pending_disk_writes and submit to
            #      the disk write thread pool.
            #   3. wait_for_writes() drains the pool, then _save_metadata()
            #      updates the index so the next process can find the blocks.
            try:
                for replica in self.pipeline._kv_manager._replica:
                    bm = replica.block_manager
                    conn = bm.connector
                    prev_sync = getattr(conn, "_synchronous_d2h_copy_mode", False)
                    conn._synchronous_d2h_copy_mode = True
                    bm.offload()
                    conn._synchronous_d2h_copy_mode = prev_sync
                    conn.sync()
                    conn._disk_tier.wait_for_writes()
                    conn._disk_tier._save_metadata()
            except Exception as exc:
                import logging
                logging.getLogger(__name__).warning("kv flush failed: %s", exc)
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached,
            "generated_tokens": generated,
        }

    def _get_refund_suppressor(self):
        """Lazily build + cache the refund-gate logits processor.

        Lives in examples/graph_policy_gate (a spike feature), imported on demand
        so the default path is untouched. It reads the refund tool-name token ids
        off this engine's HF tokenizer.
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
    ) -> str:
        """String-in/string-out boundary for the Mojo control plane.

        messages_json: JSON array of {"role","content"} (timeline owned by Mojo).
        tools_json:    JSON array of OpenAI function schemas, or "" for no tools.
        suppress_refund: when True, attach the refund-gate logits processor so the
        model is structurally unable to name `issue_refund_quote` (the gate-closed
        path). The order-id binding still lives in the host gate.
        Returns compact JSON: {"text", "prompt_tokens", "cached_tokens",
        "generated_tokens"}. The model's raw text (incl. any <tool_call>) is
        returned verbatim; the harness parses it with EmberJSON.
        """
        messages = json.loads(messages_json)
        tools = json.loads(tools_json) if tools_json else None
        # B3: early-stop the tool-call request once the closing tag is emitted.
        stop_marker = "</tool_call>" if tools else None
        logits_processors = [self._get_refund_suppressor()] if suppress_refund else None
        if suppress_refund and self.draft_model:
            import logging

            logging.getLogger(__name__).warning(
                "suppress_refund with a speculative draft model is UNVALIDATED: "
                "the speculative sampler has not been verified to apply "
                "logits_processors; rely on the host-side gate."
            )
        result = asyncio.run(
            self._generate_async(
                list(messages), max_new_tokens, tools, stop_marker, logits_processors
            )
        )
        return json.dumps(result, separators=(",", ":"))


class EmbedEngine:
    """An in-process MAX embeddings pipeline (same seam pattern as MaxEngine).

    Same PIPELINE_REGISTRY.retrieve() path as text generation, with
    task=EMBEDDINGS_GENERATION — so the embedder shares the OS process with the
    LLM and the Mojo control plane (verified: no context conflict between the two
    pipelines in one process). The harness owns the vector index in Mojo; this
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

    async def _embed_async(self, texts: list[str]):
        batch = {}
        for text in texts:
            request = TextGenerationRequest(
                request_id=RequestID(), prompt=text, model_name="embed"
            )
            batch[request.request_id] = await self.tokenizer.new_context(request)
        outputs = self.pipeline.execute(EmbeddingsGenerationInputs(batches=[batch]))
        return [outputs[request_id].embeddings for request_id in batch]

    def embed_raw(self, texts_json: str) -> str:
        """String-in/string-out boundary for the Mojo control plane.

        texts_json: JSON array of strings.
        Returns compact JSON: {"dim", "count", "vectors": [[...], ...]}.
        Vectors are L2-normalized here (MAX's pooled embeddings are NOT unit
        vectors), so the Mojo side's SIMD dot product is cosine similarity.
        """
        import numpy as np

        texts = json.loads(texts_json)
        vectors = asyncio.run(self._embed_async(list(texts)))
        matrix = np.stack(vectors).astype("float32")
        norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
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
    )
