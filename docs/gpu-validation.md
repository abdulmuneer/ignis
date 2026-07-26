# GPU Validation Matrix

GitHub CI is deliberately model-free. The checks below validate claims that need
model weights, an accelerator, or cross-process device KV. The recorded results
used the pinned Mojo/MAX build (`1.0.0b2.dev2026052406` /
`26.4.0.dev2026052406`) and one NVIDIA H100 unless a row says otherwise.

| Capability | Command | Success marker / recorded result | Scope |
| --- | --- | --- | --- |
| Policy-conditioned grammar | `IGNIS_GPU=0 python examples/grammar_policy_gate/verify_grammar_gate.py` | `GRAMMAR_GATE_OK` | Qwen3-0.6B, GPU; tool-name field is constrained, JSON tail is not guaranteed. |
| Durable KV primitive | Run `scripts/verify_kv_warmstart.py` twice with the same `IGNIS_KV_DIR` | Run 1 has `cached_tokens=0`; run 2 has `cached_tokens>0`. | GPU-only tiered connector. |
| Durable conversation resume | `./ignis session-save <dir>` in process 1, then `./ignis session-resume <dir>` in process 2 | Historical run: `SESSION_RESUME_OK kv_warmstart_tokens=1152`. Current code accepts this marker only when the content-bound runtime fingerprint matches and disk KV covers every cacheable full page of the saved prefix; a sub-page tail may be re-prefilled. | GPU-only; the stricter current acceptance path has not yet been rerun. |
| Standalone speculative decoding | `CUDA_VISIBLE_DEVICES=0 python scripts/bench_speculative.py` | Historical pre-change result: Qwen3-8B default baseline 165.7 tok/s; Qwen3-8B + 0.6B residual speculation at `k=2` 141.6 tok/s. Post grouped-pinned-D2H/greedy-verifier result pending. | Benchmark, not a pass/fail test; current script includes default and matched one-step controls, internal acceptance, and exact greedy-token equivalence. Its residual row is a legacy-cost control, not a valid greedy-result comparison. Speculation is off by default. |

The custom-op graph smoke test is also available as `make gate-op-demo`. The
live logits-processor check in
`examples/graph_policy_gate/verify_live_gate.py` was recorded on CPU with
Qwen3-0.6B; it proves that the Mojo op can run on live logits, but its token-id
suppression is intentionally not presented as airtight. The grammar check above
is the structural enforcement result.

## Suggested environment

Activate the pinned MAX environment before running any command, keep model
caches outside the repository, and select a single accelerator explicitly:

```bash
export CUDA_VISIBLE_DEVICES=0
export IGNIS_DEVICE=gpu
export HF_HOME=/path/to/huggingface-cache
```

For the durable-KV primitive:

```bash
export IGNIS_KV_DIR=/tmp/ignis-kv-verify
rm -rf "$IGNIS_KV_DIR"
PYTHONPATH=. python scripts/verify_kv_warmstart.py
PYTHONPATH=. python scripts/verify_kv_warmstart.py
```

For a conversation-level resume, use a new directory and two separate
processes:

```bash
./ignis session-save /tmp/ignis-session
./ignis session-resume /tmp/ignis-session
```

New `session-save` checkpoints fail closed on CPU because no disk-KV flush can be
verified; CPU is suitable only for the model-free resume tests. The stricter
full-page-coverage/fingerprint acceptance path was added after the recorded
H100 run and was not rerun on this local macOS host; model-free CI covers its
positive, partial-hit, memory-hit, and fingerprint-mismatch branches.
