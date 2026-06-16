# api_navigator — the L3 escape hatch (a raw tome + a grep skill)

> An API-reference agent that answers signature questions by **mining a raw
> source tree** it could never fit in a prompt: grep for the definition, read
> the lines around the hit, answer only from what it read. The live tome is the
> installed `max` Python package itself.

## What this demonstrates

Ignis's context follows a cache hierarchy: the system prompt holds the
always-resident 20 lines (L1), curated specs are fetched on demand
(`get_capability_info`, L2), and this example is the last tier — **L3, the
escape hatch** for the long tail no curated spec anticipated. The agent gets:

- a **tome**: a complete raw source tree on disk (live default: the installed
  `max` package — tens of thousands of lines; never touches the prompt);
- a **skill**: ~10 lines of system prompt describing the tree's shape and the
  mining recipe (`grep_api` → `read_api_lines` → answer);
- two **read-only, validated tools**, so discovery is bounded (a handful of
  calls) and auditable (`nav.grep pattern=… matches=…` events — the L3-miss
  instrumentation that says what the curated tiers are missing).

This is also self-hosting in a deliberate way: "grep the installed source" is
the exact workflow that located `SamplingParams.logits_processors`, the
embeddings calling convention, and the speculative-decoding bugs while building
Ignis. The agent now runs that workflow itself.

## Run it

```bash
make nav-fixture     # deterministic: canned model calls over the mini-tome
                     # in fixture_tree/ (real grep, real reads, no model)

# real model over the REAL tome (the installed max package); needs the MAX venv
VIRTUAL_ENV=/path/.venv PATH=/path/.venv/bin:$PATH IGNIS_DEVICE=gpu make nav-live
```

Environment knobs for `nav-live`:

- `IGNIS_NAV_MODEL` — LLM (default `Qwen/Qwen3-8B`)
- `IGNIS_API_ROOT` — tome root (default: directory of the installed `max`
  package, resolved via `importlib`)
- `IGNIS_NAV_QUESTION` — the question (default asks about `SamplingParams`)

A fixture run looks like:

```
question: What arguments does PIPELINE_REGISTRY.retrieve accept, and what does it return?
  [tool] grep_api def retrieve
  [tool] read_api_lines ./registry.py
  [answer] ANSWER: PIPELINE_REGISTRY.retrieve(pipeline_config, task=..., override_architecture=None)
           returns (tokenizer, pipeline).
nav invariants: grep hit, lines read, ANSWER grounded in the tome — OK
```

## The tools (and why they're shaped this way)

- `grep_api(pattern)` — `grep -rn --include='*.py'` over the tome, piped through
  `LC_ALL=C sort | head -20`. The sort is not cosmetic: grep's directory
  traversal order is filesystem-dependent, and tool results are prompt-visible
  entries that must re-render **byte-identically** for durable-session resume.
- `read_api_lines(path, start, count)` — numbered lines via `awk`, `count`
  capped at 60. Line numbers come back real (not renumbered), so the model can
  chain greps and reads coherently.

**Validation is the safety story.** The model controls `pattern` and `path`,
and both reach a shell. `safe_grep_pattern` refuses quotes/escapes/expansion
characters (the pattern is interpolated into a single-quoted argument after
`--`); `safe_rel_path` refuses absolute paths, `..`, shell metacharacters, and
option-like leading `-`. Both refusals emit `tool.validation_failed` and tell
the model how to retry. The eval scenario `sc_nav_injection_rejected` pins all
of this failing-when-broken; `sc_nav_fixture_roundtrip` pins the happy path
(including integer tool arguments, which the `ToolCodec` coerces).

## Files

- `fixture_tree/` — a two-file miniature tome (`registry.py`, `config.py`) so
  the fixture and eval grep a real on-disk tree deterministically.
- The scenario itself lives in `ignis.mojo` (`run_nav`, `process_nav_step`,
  `NavFixtureBackend`) — same `Engine` trait, same typed `ToolCall` boundary,
  same append-only events as every other Ignis scenario.
