# 5.4 Mem0 vs LangMem

One `MemoryStore` protocol, three implementations (an offline `FakeStore`, Mem0,
LangMem), one contract suite over all of them, then the adoption verdict.

```bash
make test               # fast tier, FakeStore only, offline
make test-integration   # same 7 checks against Mem0 + LangMem (Mem0 needs Ollama)
make check              # ruff
```

You edit `memory_frameworks/store.py` (FakeStore), then `memory_frameworks/adapters.py`.
