"""Print the bakeoff matrix from results/bench.json plus the offline probes.

Run: PYTHONPATH=.:../tools uv run python verdict.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from bakeoff.score import matrix, undecided

HERE = Path(__file__).parent


def glue_lines(path: Path) -> int:
    """Code lines in the runner function: no blanks, comments or docstrings."""
    fn = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
    )
    lines = path.read_text().splitlines()[fn.lineno - 1 : fn.end_lineno]
    docs = {
        i
        for n in ast.walk(fn)
        if isinstance(n, ast.Expr)
        and isinstance(getattr(n, "value", None), ast.Constant)
        for i in range(n.lineno, n.end_lineno + 1)
    }
    return sum(
        1
        for i, line in enumerate(lines, fn.lineno)
        if line.strip() and not line.strip().startswith("#") and i not in docs
    )


# From the offline tests (tests/), not from the live runs.
PROBES = {
    # durability: test_the_run_survives_in_the_checkpointer (LangGraph only has one)
    # recovery: test_recovery.py (CrewAI: no offline test, so not measured)
    # observability: a ready-made test model AND tool calls readable from the run
    "langgraph": {"durability": True, "recovery": True, "observability": True},
    "pydantic_ai": {"durability": False, "recovery": True, "observability": True},
    "crewai": {"durability": False, "recovery": None, "observability": False},
}

if __name__ == "__main__":
    for fw in PROBES:
        PROBES[fw]["glue_lines"] = glue_lines(HERE / "bakeoff" / f"run_{fw}.py")
    runs = json.loads((HERE / "results" / "bench.json").read_text())
    m = matrix(runs, PROBES)
    print("glue lines:", {fw: p["glue_lines"] for fw, p in PROBES.items()})
    for row, winner in m.items():
        print(f"{row:14} {winner}")
    print("undecided:", undecided(m))
