# 5.4 Mem0 vs LangMem

One `MemoryStore` protocol, three implementations (an offline `FakeStore`, Mem0,
LangMem), one contract suite over all of them, then the adoption verdict.

```bash
make test               # fast tier, FakeStore only, offline
make test-integration   # same 7 checks against Mem0 + LangMem (Mem0 needs Ollama)
make check              # ruff
```

You edit `memory_frameworks/store.py` (FakeStore), then `memory_frameworks/adapters.py`.

## Adoption verdict

I would ship Mem0, because what I am learning here is how memory runs in
production, not how to wire up a local project. Its real advantage is
`infer=True`: on every write an LLM compares the new text with what is stored
and adds, updates or deletes, so "I moved to Madrid" replaces "I live in Lima"
instead of sitting next to it. That consolidation is the hard part of a memory
system and the part I would not want to rebuild. It also swaps vector store,
embedder and LLM through config, scopes memories by user, agent and run, has a
hosted platform, and is maintained (2.2.1 in September 2026, while LangMem has
not released in 14 months). The contract run showed the costs: mem0ai 2.0.5
has no expiry despite the docs, so the adapter keeps `expires_at` in metadata
and enforces it in `recall`; and I ran it with `infer=False`, which keeps
writes exact and free but switches off the very feature I am choosing it for.
In production that means budgeting one LLM call per write and accepting that
the stored text is a rewrite of what the user said. I would change my mind if
write latency or cost mattered more than automatic consolidation; then a small
store of our own behind the same protocol would do, and because of the
adapter, switching is one line in `build_store`.
