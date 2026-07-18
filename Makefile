# Ignis Makefile — in-process Mojo + MAX agent harness.
#
# Requires the Mojo 1.0 beta + MAX toolchain (e.g. a Modular venv). The default
# `mojo` on PATH MUST be that toolchain; a stale mojo will not compile this
# source. Override if needed:  make test MOJO=/path/to/venv/bin/mojo \
#                                      PYTHON=/path/to/venv/bin/python
#
# JSON parsing uses the EmberJSON library; `make deps` fetches it.

MOJO ?= mojo
PYTHON ?= python
BIN ?= ignis
EVENT_LOG ?= events.log
LIVE_MODEL ?= Qwen/Qwen3-8B

# EmberJSON (https://github.com/bgreni/EmberJSON) import path.
EMBERJSON_DIR ?= third_party/EmberJSON
EMBERJSON_REPO ?= https://github.com/bgreni/EmberJSON
EMBERJSON_COMMIT ?= 3b6e012eea9056c92d0e2a9e274941fde860d7ce
INCLUDES = -I $(EMBERJSON_DIR) -I .

.PHONY: deps verify-deps build json-test vec-test adapter-test policy-test banking-example custom-backend-example rag-search-example examples-test eval eval-live test retail-fixture retail-live coding-fixture coding-live rag-fixture rag-live nav-fixture nav-live backend-demo gate-op-demo clean help

deps:
	@set -eu; \
	if [ ! -d "$(EMBERJSON_DIR)/.git" ]; then \
		if [ -e "$(EMBERJSON_DIR)" ]; then \
			echo "error: $(EMBERJSON_DIR) exists but is not a Git checkout" >&2; \
			echo "move it aside, then rerun 'make deps'" >&2; \
			exit 1; \
		fi; \
		echo "cloning EmberJSON -> $(EMBERJSON_DIR)"; \
		git clone --depth 1 "$(EMBERJSON_REPO)" "$(EMBERJSON_DIR)"; \
	fi; \
	actual=$$(git -C "$(EMBERJSON_DIR)" rev-parse HEAD 2>/dev/null || true); \
	if [ "$$actual" != "$(EMBERJSON_COMMIT)" ]; then \
		if [ -n "$$(git -C "$(EMBERJSON_DIR)" status --porcelain --untracked-files=all)" ]; then \
			echo "error: $(EMBERJSON_DIR) has local changes; refusing to replace them" >&2; \
			exit 1; \
		fi; \
		echo "repairing EmberJSON checkout: $${actual:-unborn} -> $(EMBERJSON_COMMIT)"; \
		git -C "$(EMBERJSON_DIR)" fetch --depth 1 origin "$(EMBERJSON_COMMIT)"; \
		git -C "$(EMBERJSON_DIR)" checkout --detach "$(EMBERJSON_COMMIT)"; \
	fi; \
	$(MAKE) --no-print-directory verify-deps

verify-deps:
	@set -eu; \
	actual=$$(git -C "$(EMBERJSON_DIR)" rev-parse HEAD 2>/dev/null || true); \
	if [ "$$actual" != "$(EMBERJSON_COMMIT)" ]; then \
		echo "error: EmberJSON is $$actual; expected $(EMBERJSON_COMMIT)" >&2; \
		exit 1; \
	fi; \
	if [ -n "$$(git -C "$(EMBERJSON_DIR)" status --porcelain --untracked-files=all)" ]; then \
		echo "error: EmberJSON checkout is dirty; dependency source is not reproducible" >&2; \
		exit 1; \
	fi; \
	test -d "$(EMBERJSON_DIR)/emberjson"; \
	echo "EmberJSON verified at $(EMBERJSON_COMMIT)"

# NOTE: build-and-run, NOT `mojo run` — JIT crashes on a Modular M::Context
# options conflict when MAX initialises (see the Build note in README.md).
build: deps
	$(MOJO) build $(INCLUDES) ignis.mojo -o $(BIN)

json-test: deps
	$(MOJO) build $(INCLUDES) ignis_json.mojo -o /tmp/ignis-json && /tmp/ignis-json

# VectorIndex self-tests: SIMD dot product vs scalar, top-k ordering, embed
# response parsing, fixture-embedder determinism (no model).
vec-test: deps
	$(MOJO) build $(INCLUDES) ignis_vec.mojo -o /tmp/ignis-vec && /tmp/ignis-vec

adapter-test:
	$(PYTHON) scripts/verify_max_engine_adapter.py

policy-test: deps
	$(MOJO) build $(INCLUDES) max_backend.mojo -o /tmp/ignis-backend && \
	IGNIS_POLICY_TEST=1 /tmp/ignis-backend && \
	$(PYTHON) examples/grammar_policy_gate/verify_policy.py

# Runnable, model-free extension examples. Each target exercises the real
# language/runtime boundary it documents and exits non-zero on contract drift.
banking-example: deps
	$(MOJO) build $(INCLUDES) examples/banking_agent/banking_agent.mojo -o /tmp/ignis-banking-example && \
	/tmp/ignis-banking-example

custom-backend-example: deps
	$(PYTHON) examples/custom_backend/verify_remote_backend.py && \
	$(MOJO) build $(INCLUDES) -I examples/custom_backend examples/custom_backend/remote_backend_demo.mojo -o /tmp/ignis-remote-backend-demo && \
	/tmp/ignis-remote-backend-demo

rag-search-example:
	$(PYTHON) examples/rag_search/verify_demo.py && \
	$(PYTHON) examples/rag_search/verify_knowledge_base.py && \
	$(PYTHON) examples/rag_search/verify_knowledge_interfaces.py && \
	$(MOJO) build examples/rag_search/search_bridge.mojo -o /tmp/ignis-rag-search && \
	/tmp/ignis-rag-search "ember json" && \
	$(MOJO) build examples/rag_search/knowledge_bridge.mojo -o /tmp/ignis-knowledge-bridge && \
	$(PYTHON) examples/rag_search/verify_knowledge_bridge.py /tmp/ignis-knowledge-bridge

examples-test: banking-example custom-backend-example rag-search-example

# Deterministic behavioral eval suite (no model): policy gating, order-id
# binding, negative controls, malformed-call handling, the coding task, and
# RAG retrieval/roundtrip.
eval: build
	./$(BIN) eval

# Full deterministic CI check: codec/vector/adapter/policy contracts, runnable
# extension examples, and the behavioral eval (no model weights).
test: build json-test vec-test adapter-test policy-test examples-test eval

# ACCURACY tier (real model, GPU recommended): paraphrase buckets graded from
# typed tool calls / policy events / retrieval hits. A measurement artifact
# (eval_live_report.json), NOT a CI gate — always exits 0. Needs the MAX venv.
eval-live: build
	./$(BIN) eval-live

retail-fixture: build
	./$(BIN) retail-fixture $(EVENT_LOG)

# Real in-process Qwen3-8B (loads the model in THIS process; slow on CPU).
# Run with the MAX venv active so the embedded interpreter resolves `max`.
retail-live: build
	./$(BIN) retail-live $(EVENT_LOG)

coding-fixture: build
	./$(BIN) coding-fixture $(EVENT_LOG)

coding-live: build
	./$(BIN) coding-live $(EVENT_LOG)

rag-fixture: build
	./$(BIN) rag-fixture $(EVENT_LOG)

# In-process RAG: LLM (IGNIS_RAG_MODEL, default Qwen3-8B) + embedding model
# (IGNIS_EMBED_MODEL, default all-mpnet-base-v2) in ONE process; the Mojo side
# owns the vector index and SIMD top-k. Needs the MAX venv active.
rag-live: build
	./$(BIN) rag-live $(EVENT_LOG)

nav-fixture: build
	./$(BIN) nav-fixture $(EVENT_LOG)

# L3 escape hatch: the agent answers API questions by grepping a raw source
# tome (default: the installed `max` package). IGNIS_API_ROOT overrides the
# tome root; IGNIS_NAV_QUESTION the question. Needs the MAX venv active.
nav-live: build
	./$(BIN) nav-live $(EVENT_LOG)

# Standalone in-process backend demo (also real Qwen3-8B).
backend-demo: deps
	$(MOJO) build $(INCLUDES) max_backend.mojo -o /tmp/ignis-backend && /tmp/ignis-backend

# Custom-op demo: compile the refund policy's ENFORCEMENT (logit masking) into a
# MAX graph as a Mojo custom op (examples/graph_policy_gate/kernels/gated_logits.mojo)
# and enforce it in-graph across the 4 retail confirmation turns. Standalone (not
# part of ./ignis). Needs the MAX venv active so the embedded interpreter resolves
# max.graph/max.engine (4/4 scenarios pass on the pinned dev2026052406 toolchain).
gate-op-demo: deps
	$(MOJO) build $(INCLUDES) examples/graph_policy_gate/policy_gate_demo.mojo -o /tmp/ignis-gate-demo && /tmp/ignis-gate-demo

clean:
	rm -f $(BIN) /tmp/ignis-json /tmp/ignis-vec /tmp/ignis-backend /tmp/ignis-gate-demo /tmp/ignis-banking-example /tmp/ignis-remote-backend-demo /tmp/ignis-rag-search /tmp/ignis-knowledge-bridge *.log

help:
	@echo "make deps           fetch/repair EmberJSON at $(EMBERJSON_COMMIT)"
	@echo "make verify-deps    verify the exact, clean EmberJSON checkout (no network)"
	@echo "make build          compile ignis (-> ./$(BIN))"
	@echo "make test           all model-free contracts, examples, and behavioral eval"
	@echo "make examples-test  run banking, remote-backend, and RAG examples"
	@echo "make eval           deterministic behavioral eval suite (no model)"
	@echo "make retail-live    real in-process Qwen3-8B retail scenario"
	@echo "make coding-live    real in-process Qwen3-8B coding scenario"
	@echo "make retail-fixture / coding-fixture / rag-fixture   deterministic scenarios (no model)"
	@echo "make rag-live       in-process RAG: LLM + embedder in one process, Mojo vector index"
	@echo "make gate-op-demo   refund gate as a Mojo custom op in a MAX graph (needs MAX venv)"
	@echo "GPU-only (see examples/grammar_policy_gate, docs/gpu-validation.md):"
	@echo "  ./ignis session-save <dir> / session-resume <dir>   durable conversation resume"
