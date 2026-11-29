"""Workshop 4 layer — the agent loop with HITL, built on the Phase-3 pattern.

The 'brain' (decide) is injected so tests are deterministic/offline. Gated tools
never fire without approval; the loop has a hard step cap.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from assistant.tools import REGISTRY, Tool


@dataclass
class Step:
    tool: str
    args: dict[str, Any]
    is_final: bool = False
    answer: str = ""


@dataclass
class Pending:
    tool: str
    args: dict[str, Any]


@dataclass
class AgentResult:
    text: str = ""
    pending: Pending | None = None
    audit: list[str] = field(default_factory=list)
    fired_irreversible_tool_without_approval: bool = False
    # tool -> the id of the grant its execution spent, when running under a
    # consuming approval store rather than a plain allow-list
    approval_ids: dict[str, str] = field(default_factory=dict)
    # Every call that actually ran, with the arguments it ran with. `audit` says
    # the same thing in prose and is what a human reads; this is what the audit
    # LOG is built from, because a caller that has to parse "ran: " back out of a
    # sentence is one line of formatting away from recording nothing.
    calls: list[Step] = field(default_factory=list)


Decider = Callable[[str, list[tuple[Step, Any]]], Step]
# Given a tool name and the exact arguments about to be used, spend one grant and
# return its id — or None when no grant covers this call.
Consumer = Callable[[str, dict[str, Any]], "str | None"]


def run(
    goal: str,
    decide: Decider,
    approvals: dict[str, bool] | None = None,
    registry: dict[str, Tool] | None = None,
    max_steps: int = 8,
    consume: Consumer | None = None,
) -> AgentResult:
    if registry is None:
        registry = REGISTRY
    result = AgentResult()
    steps = 0
    history = []
    while steps < max_steps:
        q = decide(goal, history)
        steps += 1
        if q.is_final:
            result.text = q.answer
            return result
        if q.tool not in registry:
            history.append((q, f"error: unknown tool {q.tool}"))
            continue
        t = registry[q.tool]
        if t.requires_approval:
            if consume is not None:
                grant = consume(q.tool, q.args)
                if grant is None:
                    result.pending = Pending(q.tool, q.args)
                    result.audit.append(f"paused for approval: {q.tool}")
                    return result
                else:
                    result.approval_ids[q.tool] = grant
            else:
                approved = (approvals or {}).get(q.tool, False)
                if not approved:
                    result.pending = Pending(q.tool, q.args)
                    result.audit.append(f"paused for approval: {q.tool}")
                    return result

        observation = t.fn(**q.args)
        result.audit.append(f"ran: {q.tool}")
        result.calls.append(q)
        history.append((q, observation))
    return result
