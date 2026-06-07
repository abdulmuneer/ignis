# Standalone live check for B1: cross-process on-disk KV warm-start via MAX's tiered
# connector. Exercises the exact engine path added to max_engine.py (kv_offload_dir ->
# tiered). Run it TWICE in separate processes sharing one kv_dir (GPU required):
#
#   rm -rf /tmp/ig-kv
#   for run in 1 2; do
#     IGNIS_KV_DIR=/tmp/ig-kv IGNIS_DEVICE=gpu PYTHONPATH=. .venv/bin/python scripts/verify_kv_warmstart.py
#   done
#
# Expect run 1 -> cached_tokens=0 (cold), run 2 -> cached_tokens>0 (prefill from disk).
# The tiered connector needs a CUDA/ROCm GPU; on CPU the engine logs a fallback and
# reports cached_tokens=0 on every run (no cross-process warm-start).
import json
import os

import max_engine

model = os.environ.get("IGNIS_VERIFY_MODEL", "Qwen/Qwen3-0.6B")
kv_dir = os.environ.get("IGNIS_KV_DIR", "/tmp/ignis-kv-verify")
device = os.environ.get("IGNIS_DEVICE", "gpu")

# A long shared prefix (> 32 KV pages of 128 tokens = >4096 tokens) so the disk tier
# has enough blocks to save meaningful metadata.
para = (
    "The Ignis harness keeps the language model in the same OS process as the "
    "control plane, so the KV cache is shared runtime state rather than a REST "
    "hop across a socket boundary to a stateless model server. "
)
long_prefix = para * 150

engine = max_engine.load(model, 8192, "float32", device, True, kv_dir)
messages = [
    {"role": "system", "content": long_prefix},
    {"role": "user", "content": "In one word, acknowledge."},
]
out = json.loads(engine.generate_raw(json.dumps(messages), "", 4))
print(
    "RESULT model=%s device=%s kv_dir=%s prompt_tokens=%s cached_tokens=%s"
    % (model, device, kv_dir, out["prompt_tokens"], out["cached_tokens"])
)
