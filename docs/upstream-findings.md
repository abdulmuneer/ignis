# MAX 26.4 Upstream Findings

Ignis is pinned to MAX `26.4.0.dev2026052406`. Its in-process path exposed the
issues below. This file records the observed failure and the narrowly scoped
local workaround; it is not an upstream issue tracker, and no issue URLs are
claimed where none were retained.

## Standalone speculative decoding

`max_engine._patch_speculative_support()` preflights all four source shapes
before mutating anything. It accepts either the known-bad pinned form or the
known-fixed form and fails loudly on any unrecognized runtime; an upgrade can
therefore never continue with a silent partial monkey-patch. The behavior must
still be revalidated when the pin moves.

| Finding | Symptom on the pinned build | Local compatibility patch |
| --- | --- | --- |
| `Dim + TensorValue` in `distributed_logits_postprocess` | Target graph construction raises a `TypeError` with variable `return_n_logits`. | Wrap the `Dim` operand in `TensorValue`. This shape was observed fixed in later MAX source. |
| Draft graph built from target configuration | An 8B graph is created and then given 0.6B draft weights. | Build the draft against a shallow pipeline-config view whose `main` model is the draft config. |
| Dropped draft attention metadata | The second draft step reaches the graph one input short. | Preserve `draft_attention_dispatch_metadata` while rebuilding per-device KV inputs. |
| Serialized speculative output copies | Each verification cycle converts rejection, recovery, bonus, and draft buffers with separate device-backed `to_numpy()` calls. | Candidate backport: reuse pinned host buffers, enqueue all D2H copies, record one event, and synchronize once. `IGNIS_SPEC_PINNED_D2H=0` restores the original path for A/B testing; a post-change GPU measurement is still required. |

Reproduce the working path and measure it, rather than assuming a speedup:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/bench_speculative.py \
  Qwen/Qwen3-8B Qwen/Qwen3-0.6B
```

The historical pre-D2H-change H100 run reported about 141.6 tokens/s for `k=2`
versus a 165.7 tokens/s default baseline. That benchmark also compared MAX's
ten-step ordinary GPU scheduler with a speculative pipeline forced to one cycle
per call, and the “greedy” request still used residual rejection internally.
The current benchmark exposes both scheduler settings, selects greedy rejection
explicitly, reports MAX's internal acceptance counters, checks exact greedy-token
equivalence, and uses fixed-length decode. Its residual row is labeled as a
legacy implementation-cost control because residual rejection is not
semantically matched to a greedy request. A post-change H100 result has not yet
been recorded, so speculation remains opt-in through `IGNIS_DRAFT_MODEL`; on
`retail-live`, use `IGNIS_GREEDY=1` only when deterministic generation is
intended.

## Tiered KV persistence

The regular tiered connector needed a post-generation flush for short,
single-batch sessions:

1. explicitly call the block manager's `offload()` because no next generation
   step exists to trigger it;
2. temporarily use synchronous device-to-host copies before `sync()`, otherwise
   the pending event may not yet be ready;
3. drain disk writes and save metadata so a fresh process can discover them.

The workaround intentionally lives in the one Python integration seam. It uses
private MAX fields (`_kv_manager`, `_replica`, `_disk_tier`, `_save_metadata`),
so a MAX upgrade must re-run the GPU checks in [gpu-validation.md](gpu-validation.md).
`use_debug_tiered_mode` is not used: on the pinned build its debug disk tier has
no `wait_for_writes`, and the durable write does not complete.

## Upgrade rule

Do not carry these patches forward blindly. On a MAX upgrade:

1. run the model-free suite;
2. run the speculative benchmark and both durable-KV checks;
3. inspect whether each guarded source pattern still matches;
4. delete any compatibility patch made unnecessary upstream.
