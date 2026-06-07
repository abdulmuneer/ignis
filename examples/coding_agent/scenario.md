# Coding Agent Scenario

## Setup

- `workspace/src/calculator.py` defines `divide(a, b)` only (the "before" state;
  the harness resets to this each run).
- `workspace/tests/test_calculator.py` has three tests, including
  `test_multiply` which imports and calls `multiply` — so the suite fails until
  the agent implements it.

## Contract

1. The harness sends the task and the three tool schemas; the **model chooses**
   which tool to call (no scripting in the live path).
2. The model reads `src/calculator.py` (`read_file`).
3. The model writes an updated `src/calculator.py` adding `multiply`
   (`write_file`); the new file content is parsed from the model's exact
   `<tool_call>` bytes by EmberJSON.
4. The model runs the tests (`run_tests`) — a real `python3` subprocess.
5. The model sees the passing output and finishes (no further tool call).

## What it demonstrates

- The same generic `process_turn`/`Engine`-trait harness handles a **coding**
  domain, not just retail.
- Tools perform **real** side effects (file I/O, running tests) while the model
  runs **in-process**.
- An agentic loop (multiple tool calls across steps) with the model deciding when
  it is done.
- Real per-step KV-cache reuse (`num_cached_tokens`) as the workspace context
  grows.

## Invariants (deterministic, `coding-fixture`)

- `write_file` was executed.
- `run_tests` was executed.
- the test output contains `OK` (all tests pass).

These are also checked as the `coding_tests_pass` case in `./ignis eval`.
