# EX.4 Framework bakeoff: same agent, three frameworks

One tool-using agent (look note 2 up with `read_note`, answer "call dentist"),
built three times: LangGraph, Pydantic AI, CrewAI. Every runner returns the same
`Result(answer, tool_calls, framework, tokens_in, tokens_out)`, and
`used_the_tool()` reads the tool calls, never the answer.

Live: `qwen3.5:9b` on Ollama, 5 runs each, 2026-11-28 (`results/bench.json`).
Offline: the tests in `tests/` (scripted models, no network).

## Not distinguished by this test (read these first)

| Row | Why it is undecided | The numbers |
|---|---|---|
| recovery | LangGraph and Pydantic AI both recovered from a lookup that crashes once; CrewAI was not measured offline (no ready-made test model) | `test_recovery.py`: 2 of 2 passed |
| complexity | 29 vs 30 glue lines between the two smallest is 3%, under the 20% bar | LangGraph 41, Pydantic AI 30, CrewAI 29 |
| observability | LangGraph and Pydantic AI both have a ready-made test model and readable tool calls | CrewAI has neither (see below) |
| latency | the two fastest medians are 0.2 s apart; the faster one's own spread is 1.6 s | Pydantic AI 4.95 s, LangGraph 5.15 s, CrewAI 10.33 s |
| cost | a local model costs $0 for everyone | all runs $0.00 |

## Where the gap is real

| Row | Winner | Evidence |
|---|---|---|
| durability | **LangGraph** | `test_the_run_survives_in_the_checkpointer`: a second app, built only over the same SQLite file, read the finished run back with `get_state`. Pydantic AI and CrewAI (`agent.kickoff`) have no checkpointer. |

All 15 live runs called `read_note("2")` and answered "call dentist":
`used_the_tool()` was True 5/5 for every framework.

## Live runs

| | ok | median latency | min – max | tokens in / out (median) |
|---|---|---|---|---|
| LangGraph | 5/5 | 5.15 s | 4.58 – 13.73 s | 729 / 109 |
| Pydantic AI | 5/5 | 4.95 s | 4.64 – 6.20 s | 687 / 101 |
| CrewAI | 5/5 | 10.33 s | 5.71 – 11.82 s | 557 / 187 |

- LangGraph's 13.7 s is its first run, the first of the whole bench: probably the
  model loading into memory. It widens LangGraph's spread, not Pydantic AI's.
- CrewAI's median is about twice the others and it writes more output tokens.
  The scoring rule only compares the two fastest, so this is an observation, not
  a scored result; 5 runs is too few to call it.
- CrewAI sends fewer input tokens even with its required role/goal/backstory.

## What each framework made me write

| | LangGraph | Pydantic AI | CrewAI |
|---|---|---|---|
| the loop | built by hand: 2 nodes, edges, `tools_condition` | built in: `Agent(...).run_sync` | built in: `agent.kickoff` |
| tool calls | read from `AIMessage.tool_calls` (dicts) | read from `ToolCallPart` in `all_messages()` | none kept: my own `calls` list inside the tool |
| a crashing tool | one flag: `ToolNode(handle_tool_errors=True)` | a wrapper that raises `ModelRetry` | nothing: CrewAI calls the tool again itself, same args, up to 3 times |
| tokens | summed over every `AIMessage.usage_metadata` | `result.usage` (already summed) | `out.usage_metrics` (a dict, or None) |
| test model | a `BaseChatModel` subclass (conftest) | `FunctionModel`, ready-made | none ready-made; a `BaseLLM` subclass is possible but you write it |
| extra prompt | none | none | `role`, `goal`, `backstory` are required |

## Traps hit on the way

- `bind_tools(read_note)` with the plain function crashed on its docstring
  (`Returns {"text"...` parsed as an argument). `tool(lookup)` fixed it; the
  fake model hid it because its `bind_tools` ignores the tools.
- Pydantic AI: no `from __future__ import annotations` in the runner; in 2.x
  `result.usage` is a property, not a method.
- CrewAI with a local model: `"openai/qwen3.5:9b"` falls back to LiteLLM (not
  installed), because CrewAI only uses its own OpenAI client for model names it
  knows. `provider="openai"` forces it.
- CrewAI rejected an empty qwen reply in 1 of its first 2 live test runs
  (`Invalid response from LLM call - None or empty`); all 5 bench runs were fine.

## Verdict

On this task the frameworks are close: same answers, same tool use, latencies
inside each other's noise for the two fastest. The one measured difference is
durability, and only LangGraph has it. So the choice depends on the job, not on
this table: if a run must pause or survive a restart, LangGraph; for one question
and one answer, Pydantic AI does it with the least ceremony and the best test
model; CrewAI's strength (crews of roles) is not what this test measures.

## Reproduce

```
make test                                          # offline, 25 tests
make live                                          # asks first: CrewAI test + 15 runs, then ollama stop
PYTHONPATH=.:../tools uv run python verdict.py     # the matrix above
```
