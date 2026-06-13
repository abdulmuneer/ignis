# Coding Agent Example

A real in-process coding agent: the model edits a Python workspace and runs its
tests, all driven by the same Ignis harness as the retail example (same `Engine`
trait, `ToolCodec`, `SessionEntry` timeline, and real cache metrics).

## Task

`workspace/tests/test_calculator.py` imports `multiply` from
`workspace/src/calculator.py`, but `multiply` does not exist yet, so the test
fails. The agent must implement `multiply` so all tests pass.

## Tools (real, harness-owned, consequence-reporting)

- `read_file(path)` — reads a workspace file as **numbered lines** (long files
  are windowed head+tail with honest omission counts).
- `write_file(path, content)` — overwrites a workspace file (the model's `content`
  argument is parsed from its exact tool-call bytes by EmberJSON) and returns a
  **consequence report**: a measured line diff (`+N -M, @ line K`, sampled hunk)
  plus a parse triage — if the written file no longer parses, the result *leads*
  with `MUST FIX: …` so the model fixes it before running tests. Each write also
  emits `tool.diff_report path=… added=… removed=… parse=ok|fail`. Paths are
  validated (`safe_rel_path`): a write to `../anything` is refused with an
  auditable `tool.validation_failed` event before any filesystem touch.
- `run_tests()` — actually runs `python3 tests/test_calculator.py`.

The harness resets `calculator.py` to the known "before" state at the start of
each run, so the example is repeatable. The fixture script deliberately includes
a **broken write** (missing `:`) so the MUST FIX → corrected-write feedback loop
is exercised deterministically in CI.

## Run

```bash
make coding-fixture    # deterministic: read -> BROKEN write (MUST FIX) -> fix -> run -> done
make coding-live       # real in-process Qwen3-8B drives the loop
```

The agentic loop runs until the model stops calling tools (or an 8-step cap). A
verified live run: the model read the file, wrote

```python
def multiply(a, b):
    return a * b
```

ran the tests, saw `Ran 3 tests ... OK`, and replied `DONE` — with real
`num_cached_tokens` reuse across the loop.

See [scenario.md](scenario.md) for the step-by-step contract.
