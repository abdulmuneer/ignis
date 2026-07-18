# SPDX-License-Identifier: Apache-2.0
"""Model-free contract checks for the Python/MAX adapter."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile

from max.pipelines import MAXModelConfig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from max_engine import (
    MaxEngine,
    _PersistentAsyncRunner,
    _SpeculativePatchCompatibilityError,
    _known_source_replacement,
)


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
    engine.tokenizer = _FakeTokenizer()
    engine._main_model_config = _FakeModelConfig(weight_path)
    engine._draft_model_config = None
    engine.kv_offload_requested = True
    engine.kv_offload_dir = "/tmp/ignis-fixture-kv"
    engine.prefix_caching_enabled = True
    return engine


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

    print("MAX_ENGINE_ADAPTER_OK")


if __name__ == "__main__":
    main()
