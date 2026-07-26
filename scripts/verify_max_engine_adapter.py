# SPDX-License-Identifier: Apache-2.0
"""Model-free contract checks for the Python/MAX adapter."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
import tempfile

from max.pipelines import MAXModelConfig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from max_engine import (  # noqa: E402
    MaxEngine,
    _PersistentAsyncRunner,
    _SpeculativePatchCompatibilityError,
    _copy_speculative_cycle_outputs_to_host,
    _copy_speculative_outputs_to_host,
    _known_source_replacement,
    _standalone_speculative_config,
)
import max_engine as max_engine_module  # noqa: E402


async def _loop_identity() -> int:
    return id(asyncio.get_running_loop())


class _FakeModelConfig:
    quantization_encoding = "bfloat16"

    def __init__(self, weight_path: Path | None = None) -> None:
        self.weight_path = weight_path or Path(__file__).resolve()

    def resolved_weight_paths(self):
        return [self.weight_path]


class _FakeDelegate:
    name_or_path = "fixture/tokenizer"
    chat_template = "fixture-template-v1"
    special_tokens_map = {"eos_token": "</s>"}
    init_kwargs = {"clean_up_tokenization_spaces": False}
    vocab = {"fixture": 0, "</s>": 1}

    def get_vocab(self):
        return self.vocab


class _FakeTokenizer:
    delegate = _FakeDelegate()


def _fake_engine(weight_path: Path | None = None) -> MaxEngine:
    engine = object.__new__(MaxEngine)
    engine.model_path = "fixture/model"
    engine.draft_model = None
    engine.device = "gpu"
    engine.greedy_decoding = False
    engine.tokenizer = _FakeTokenizer()
    engine._main_model_config = _FakeModelConfig(weight_path)
    engine._draft_model_config = None
    engine.kv_offload_requested = True
    engine.kv_offload_dir = "/tmp/ignis-fixture-kv"
    engine.prefix_caching_enabled = True
    return engine


class _FakeEvent:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def synchronize(self) -> None:
        self.log.append("sync")


class _FakeStream:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def record_event(self) -> _FakeEvent:
        self.log.append("record")
        return _FakeEvent(self.log)


class _FakeDevice:
    def __init__(self, log: list[str], *, is_host: bool) -> None:
        self.is_host = is_host
        self.default_stream = _FakeStream(log)


class _FakeOutput:
    def __init__(
        self, label: str, log: list[str], shape: tuple[int, ...] = (1,)
    ) -> None:
        self.label = label
        self.log = log
        self.shape = shape
        self.dtype = "int64"

    def to_numpy(self) -> str:
        self.log.append(f"direct:{self.label}")
        return f"direct:{self.label}"


class _FakePinnedOutput:
    def __init__(
        self,
        log: list[str],
        *,
        shape: tuple[int, ...],
        dtype: str,
        device: _FakeDevice,
    ) -> None:
        del dtype, device
        self.log = log
        self.shape = shape
        self.source = ""
        self.log.append(f"allocate:{shape}")

    def inplace_copy_from(self, source: _FakeOutput) -> None:
        self.source = source.label
        self.log.append(f"copy:{source.label}")

    def to_numpy(self) -> str:
        self.log.append(f"host:{self.source}")
        return f"host:{self.source}"


class _FakeSpecPipeline:
    def __init__(self, log: list[str], *, is_host: bool) -> None:
        self.devices = [_FakeDevice(log, is_host=is_host)]


def main() -> None:
    # Exercise Pydantic type resolution in the actual pinned MAX dependency
    # graph. `object.__new__` contract doubles cannot catch an incompatible
    # Transformers major release here.
    config = MAXModelConfig(model_path="fixture/model")
    assert str(config.model_path) == "fixture/model"

    runner = _PersistentAsyncRunner("fixture")
    first = runner.run(_loop_identity())
    second = runner.run(_loop_identity())
    assert first == second, "adapter must reuse one event loop"
    runner.close()

    old = "before"
    new = "after"
    assert _known_source_replacement(old, old, new, "fixture") == (new, "patched")
    assert _known_source_replacement(new, old, new, "fixture") == (
        new,
        "already_fixed",
    )
    try:
        _known_source_replacement("drift", old, new, "fixture")
    except _SpeculativePatchCompatibilityError:
        pass
    else:
        raise AssertionError("unrecognized MAX source drift must fail loud")

    engine = _fake_engine()
    for greedy_decoding, expected_top_k, expected_temperature, expected_strategy in (
        (False, -1, 1.0, "residual"),
        (True, 1, 0.0, "greedy"),
    ):
        engine.greedy_decoding = greedy_decoding
        request = engine._build_request([1, 2], [], 17)
        spec = _standalone_speculative_config(
            2, greedy_decoding=greedy_decoding
        )
        assert request.sampling_params.top_k == expected_top_k
        assert request.sampling_params.temperature == expected_temperature
        assert request.sampling_params.max_new_tokens == 17
        assert spec.speculative_method == "standalone"
        assert spec.num_speculative_tokens == 2
        assert spec.rejection_sampling_strategy == expected_strategy
    try:
        _standalone_speculative_config(0, greedy_decoding=True)
    except ValueError:
        pass
    else:
        raise AssertionError("speculative depth must be positive")

    engine.greedy_decoding = False

    previous_d2h_mode = os.environ.pop("IGNIS_SPEC_PINNED_D2H", None)
    copy_log: list[str] = []
    gpu_pipeline = _FakeSpecPipeline(copy_log, is_host=False)

    def pinned_factory(**kwargs):
        return _FakePinnedOutput(copy_log, **kwargs)

    first_outputs = [_FakeOutput("reject", copy_log), _FakeOutput("draft", copy_log)]
    copied = _copy_speculative_outputs_to_host(
        gpu_pipeline, first_outputs, pinned_buffer_type=pinned_factory
    )
    assert copied == ("host:reject", "host:draft")
    assert copy_log == [
        "allocate:(1,)",
        "allocate:(1,)",
        "copy:reject",
        "copy:draft",
        "record",
        "sync",
        "host:reject",
        "host:draft",
    ]

    # Stable shapes reuse pinned staging allocations.
    copy_log.clear()
    copied = _copy_speculative_outputs_to_host(
        gpu_pipeline,
        [_FakeOutput("reject2", copy_log), _FakeOutput("draft2", copy_log)],
        pinned_buffer_type=pinned_factory,
    )
    assert copied == ("host:reject2", "host:draft2")
    assert not any(item.startswith("allocate:") for item in copy_log)
    assert copy_log[:4] == ["copy:reject2", "copy:draft2", "record", "sync"]

    # The wrapper names the actual MAX output layout so draft and bonus cannot
    # silently swap if the injected source is edited later.
    mapping_log: list[str] = []
    mapping_pipeline = _FakeSpecPipeline(mapping_log, is_host=False)

    def mapping_factory(**kwargs):
        return _FakePinnedOutput(mapping_log, **kwargs)

    mapped = _copy_speculative_cycle_outputs_to_host(
        mapping_pipeline,
        first_rejected_tokens=_FakeOutput("reject", mapping_log),
        recovered_tokens=_FakeOutput("recovered", mapping_log),
        bonus_tokens=_FakeOutput("bonus", mapping_log),
        draft_tokens=_FakeOutput("draft", mapping_log),
        pinned_buffer_type=mapping_factory,
    )
    assert mapped.first_rejected_tokens == "host:reject"
    assert mapped.recovered_tokens == "host:recovered"
    assert mapped.bonus_tokens == "host:bonus"
    assert mapped.draft_tokens == "host:draft"

    mapping_pipeline = _FakeSpecPipeline(mapping_log, is_host=False)
    mapped_without_bonus = _copy_speculative_cycle_outputs_to_host(
        mapping_pipeline,
        first_rejected_tokens=_FakeOutput("reject", mapping_log),
        recovered_tokens=_FakeOutput("recovered", mapping_log),
        bonus_tokens=None,
        draft_tokens=_FakeOutput("draft", mapping_log),
        pinned_buffer_type=mapping_factory,
    )
    assert mapped_without_bonus.first_rejected_tokens == "host:reject"
    assert mapped_without_bonus.recovered_tokens == "host:recovered"
    assert mapped_without_bonus.bonus_tokens is None
    assert mapped_without_bonus.draft_tokens == "host:draft"

    # CPU and the explicit A/B opt-out preserve MAX's original direct path.
    copy_log.clear()
    cpu_pipeline = _FakeSpecPipeline(copy_log, is_host=True)
    direct = _copy_speculative_outputs_to_host(
        cpu_pipeline,
        [_FakeOutput("cpu", copy_log)],
        pinned_buffer_type=pinned_factory,
    )
    assert direct == ("direct:cpu",)
    assert copy_log == ["direct:cpu"]
    os.environ["IGNIS_SPEC_PINNED_D2H"] = "0"
    try:
        copy_log.clear()
        direct = _copy_speculative_outputs_to_host(
            gpu_pipeline,
            [_FakeOutput("optout", copy_log)],
            pinned_buffer_type=pinned_factory,
        )
        assert direct == ("direct:optout",)
        assert copy_log == ["direct:optout"]
    finally:
        if previous_d2h_mode is None:
            os.environ.pop("IGNIS_SPEC_PINNED_D2H", None)
        else:
            os.environ["IGNIS_SPEC_PINNED_D2H"] = previous_d2h_mode

    fingerprint = engine.runtime_fingerprint()
    assert fingerprint.startswith("sha256:") and len(fingerprint) == 71
    engine.tokenizer.delegate.chat_template = "fixture-template-v2"
    template_fingerprint = engine.runtime_fingerprint()
    assert template_fingerprint != fingerprint
    engine.tokenizer.delegate.vocab = {"fixture": 0, "</s>": 1, "new": 2}
    assert engine.runtime_fingerprint() != template_fingerprint

    with tempfile.TemporaryDirectory(prefix="ignis-fingerprint-") as tmp:
        weight = Path(tmp) / "weights.bin"
        weight.write_bytes(b"AAAA")
        local_engine = _fake_engine(weight)
        first_weight_fingerprint = local_engine.runtime_fingerprint()
        weight.write_bytes(b"BBBB")  # identical size, different model bytes
        assert local_engine.runtime_fingerprint() != first_weight_fingerprint

        snapshot_weight = (
            Path(tmp) / "snapshots" / "abcdefabcdef" / "weights.bin"
        )
        snapshot_weight.parent.mkdir(parents=True)
        snapshot_weight.write_bytes(b"CCCC")
        snapshot_engine = _fake_engine(snapshot_weight)
        snapshot_fingerprint = snapshot_engine.runtime_fingerprint()
        snapshot_weight.write_bytes(b"DDDD")
        assert snapshot_engine.runtime_fingerprint() != snapshot_fingerprint

    disk = engine._cache_provenance(cached=128, request_index=1)
    assert disk["disk_resume_evidence"] is True
    memory = engine._cache_provenance(cached=128, request_index=2)
    assert memory["disk_resume_evidence"] is False
    engine.kv_offload_dir = None
    assert engine._flush_kv_cache()["status"] == "not_configured"

    max_engine_module._patch_speculative_support()
    patch_report = max_engine_module._SPECULATIVE_PATCH_REPORT
    assert patch_report is not None
    assert set(patch_report) == {
        "distributed_logits_postprocess",
        "draft_pipeline_config",
        "increment_cache_lengths",
        "pinned_d2h_outputs",
    }
    assert set(patch_report.values()) <= {"patched", "already_fixed"}
    max_engine_module._patch_speculative_support()
    assert max_engine_module._SPECULATIVE_PATCH_REPORT is patch_report

    print("MAX_ENGINE_ADAPTER_OK")


if __name__ == "__main__":
    main()
