"""Workshop 4 layer — the agent loop with HITL, built on the Phase-3 pattern.

The 'brain' (decide) is injected so tests are deterministic/offline. Gated tools
never fire without approval; the loop has a hard step cap.
"""

from __future__ import annotations

import time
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


def is_approved(
    q: Step,
    approvals: dict[str, bool] | None,
    consume: Consumer | None,
    result: AgentResult,
) -> bool:
    """True when this exact call may run; a spent grant lands in approval_ids."""
    if consume is None:
        return (approvals or {}).get(q.tool, False)
    grant = consume(q.tool, q.args)
    if grant is None:
        return False
    result.approval_ids[q.tool] = grant
    return True


def call_tool(
    q: Step, registry: dict[str, Tool], approved: Callable[[Step], bool]
) -> tuple[str, Any]:
    """Run one step. Returns ("ran" | "error" | "paused", observation)."""
    t = registry.get(q.tool)
    if t is None:
        return "error", f"error: unknown tool {q.tool}"
    if t.requires_approval and not approved(q):
        return "paused", None
    try:
        return "ran", t.fn(**q.args)
    except Exception as e:
        return "error", f"error: {q.tool} failed: {e}"


def run(
    goal: str,
    decide: Decider,
    approvals: dict[str, bool] | None = None,
    registry: dict[str, Tool] | None = None,
    max_steps: int = 8,
    consume: Consumer | None = None,
    timeout_s: float | None = None,
) -> AgentResult:
    registry = REGISTRY if registry is None else registry
    result = AgentResult()
    history: list[tuple[Step, Any]] = []
    start = time.monotonic()
    for _ in range(max_steps):
        time_passed = time.monotonic() - start
        if timeout_s is not None and time_passed >= timeout_s:
            result.audit.append("stopped: timeout")
            return result
        q = decide(goal, history)
        if q.is_final:
            result.text = q.answer
            return result
        outcome, observation = call_tool(
            q, registry, lambda s: is_approved(s, approvals, consume, result)
        )
        if outcome == "paused":
            result.pending = Pending(q.tool, q.args)
            result.audit.append(f"paused for approval: {q.tool}")
            return result
        if outcome == "ran":
            result.audit.append(f"ran: {q.tool}")
            result.calls.append(q)
        history.append((q, observation))
    result.audit.append("stopped: step cap")
    return result
