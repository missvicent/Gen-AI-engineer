include ../../_lesson.mk

.PHONY: test test-integration
test:  ## fast, offline tests (FakeStore only)
	uv run pytest -q tests -m "not integration"

test-integration:  ## same contract against Mem0 + LangMem (needs Ollama for Mem0)
	uv run pytest -q tests -m integration
