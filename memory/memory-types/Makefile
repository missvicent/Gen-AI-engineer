include ../../_lesson.mk

.PHONY: test test-integration
test:  ## fast, offline tests
	uv run pytest -q -m "not integration" tests

test-integration:  ## real fastembed embeddings (downloads an ONNX model)
	uv run pytest -q -m integration tests
