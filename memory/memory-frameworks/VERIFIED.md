# Verified versions

Verified 2026-12-30: `make check` clean, `make test` 10 passed,
`make test-integration` 14 passed (7 mem0 + 7 langmem).

| Package | Ran | Released | Latest on PyPI (2026-12-30) |
|---|---|---|---|
| mem0ai | 2.0.5 | 2026-06-10 | 2.2.1 (2026-09-25) |
| langmem | 0.0.30 | 2025-10-27 | 0.0.30, no release in 14 months |
| langgraph | 1.2.11 | 2026-08-11 | 1.3.6 (2026-12-22) |
| langchain-core | 1.9.7 | | |
| qdrant-client | 1.19.0 | | |

Local models: Ollama server 0.40.26, `nomic-embed-text` (768 dims) for Mem0's
embedder. Mem0's LLM (`qwen2.5:7b-instruct`) is unused because `infer=False`.
LangMem runs offline on the adapter's hashed embedder (96 dims).

## What the installed versions do differently from the docs

- mem0ai 2.0.5 has no expiry: `add()` rejects `expiration_date`, and
  `get_all()` silently ignores `show_expired`. The adapter keeps `expires_at`
  in `metadata` and `recall` enforces it.
- mem0ai `search` / `get_all` take `filters={"user_id": ...}` and `top_k`; the
  1.x `user_id=` keyword raises `ValueError`.
- langmem's manage tool returns the id only inside a sentence
  (`"created memory <uuid>"`). The adapter writes with `store.put` under its
  own `uuid4` instead of parsing it.
