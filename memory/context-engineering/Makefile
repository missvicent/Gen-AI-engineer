include ../../_lesson.mk

.PHONY: test test-integration
test:  ## fast, offline tests
	uv run pytest -q -m "not integration" tests

test-integration:  ## real tiktoken o200k_base count (downloads the BPE file once)
	uv run pytest -q -m integration tests
