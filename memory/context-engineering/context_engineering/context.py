"""Context engineering: the window is a budget, not a bag.

A long agent run does not fail because the model is weak. It fails because by step
twelve the window is a landfill of stale tool output and the actual instruction is
buried. Four moves, applied deliberately at every step:

    keep      pin the constraints and the task — they never get evicted
    compress  fold finished turns into a summary you have TESTED
    evict     drop what a newer line supersedes
    park      leave the bulk in the store, recall it on demand

Given: the `Line` and `Context` records, both counters, the summary-drift check and
the poison-removal helper. Yours: the four moves and the assembly that spends the
budget. Run `make test` first — the failures are the spec.

Two design decisions carry the whole lesson:

  * every line names its `source`, so a wrong answer is traceable to the line that
    caused it — and that line is deletable. This is the only real defence against
    context poisoning.
  * the token counter is injected. Production counts with the model's own tokenizer;
    tests count with a deterministic stand-in and stay hermetic.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace

from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

#: Anything that turns text into a token count. `tiktoken_counter()` in production.
Counter = Callable[[str], int]

#: Anything that turns many lines of text into one shorter line.
Summarizer = Callable[[str], str]

_WORD = re.compile(r"[\w']+|[^\w\s]")


class BudgetError(ValueError):
    """Pinned content alone exceeds the budget: a design bug, not a runtime hiccup."""


@dataclass(frozen=True)
class Line:
    """One unit of context, with the provenance that makes it auditable."""

    id: str
    text: str
    source: str
    pinned: bool = False
    score: float = 0.0
    supersedes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Context:
    """The assembled prompt context, plus the receipt for how it was spent."""

    lines: list[Line]
    tokens: int
    budget: int
    parked: list[Line]

    @property
    def sources(self) -> list[str]:
        return [line.source for line in self.lines]

    def render(self) -> str:
        """What actually goes in the prompt. The source travels with the claim."""
        return "\n".join(f"[{line.source}] {line.text}" for line in self.lines)

    def from_source(self, source: str) -> list[Line]:
        """Every line that came from one place — how you trace a poisoned claim."""
        return [line for line in self.lines if line.source == source]


# ------------------------------------------------------------------- counters
def word_counter(text: str) -> int:
    """A deterministic stand-in for a real tokenizer: words and punctuation.

    It is not the model's tokenizer and does not pretend to be. It is stable across
    machines and needs no network, which is what a fast tier requires. Anywhere the
    number is used to spend real money, use `tiktoken_counter()`.
    """
    return len(_WORD.findall(text))


def tiktoken_counter(encoding: str = "o200k_base") -> Counter:
    """The real thing (GPT-4o/5.x encoding). Downloads the BPE file on first use."""
    import tiktoken

    enc = tiktoken.get_encoding(encoding)
    return lambda text: len(enc.encode(text))


# -------------------------------------------------------------------- the moves
def dedupe(lines: Iterable[Line], threshold: float = 92.0) -> list[Line]:
    """Drop repeats of the same claim, keeping the first (highest-ranked) copy.

    Each line is compared with every line already kept, using
    `fuzz.token_set_ratio(..., processor=default_process)`. A score of `threshold`
    or more (0-100) counts as a duplicate, so the line is skipped. Input order is
    kept, so pass lines best-first.

    Near-duplicates, not just exact ones: the same fact recalled from two sessions
    almost never matches character for character. `default_process` (lowercase,
    no punctuation) matters: without it, one comma drops a true duplicate below
    the threshold — the Phase 3 golden set learned this too.

    Duplicate context is worse than useless: it spends budget AND makes a claim look
    corroborated when it was merely stored twice.

    Cost is O(n²) comparisons; fine for a context window of a few dozen lines.
    """
    kept: list[Line] = []
    for line in lines:
        if not any(
            fuzz.token_set_ratio(line.text, k.text, processor=default_process)
            >= threshold
            for k in kept
        ):
            kept.append(line)
    return kept


def evict_superseded(lines: Sequence[Line]) -> list[Line]:
    """Remove every line that a later line explicitly replaces.

    A correction has to *delete*, not outrank. Two versions of one fact in the
    window is how a model ends up choosing the stale one.
    """
    replaced: set[str] = set()
    for line in lines:
        replaced.update(line.supersedes)

    return [line for line in lines if line.id not in replaced]


def compress(
    lines: Sequence[Line], summarize: Summarizer, keep_last: int = 2
) -> list[Line]:
    """Fold all but the last `keep_last` lines into one summary line.

    The summary's id and source name the lines it came from, so a wrong summary
    can be traced back to its turns.
    """
    if len(lines) <= keep_last:
        return list(lines)
    recent_lines = lines[-keep_last:]
    old_lines = lines[:-keep_last]
    summary = summarize(" ".join(line.text for line in old_lines))
    old_ids = [line.id for line in old_lines]
    joined_ids = ",".join(old_ids)
    summary_line = Line(
        id="sum(" + joined_ids + ")",
        text=summary,
        source="summary of " + joined_ids,
    )
    return [summary_line, *recent_lines]


def facts_preserved(summary: str, facts: Sequence[str]) -> list[str]:
    """Which hard facts the summarizer dropped. Empty list means it behaved.

    Run this on every summarizer you deploy. Summary drift is invisible in a demo
    and expensive in production.
    """
    return [fact for fact in facts if fact not in summary]


def drop_source(lines: Sequence[Line], source: str) -> list[Line]:
    """Remove everything that came from one source — the poison-removal path."""
    return [line for line in lines if line.source != source]


# ----------------------------------------------------------------- the assembly
def assemble(
    task: str,
    pinned: Sequence[Line],
    candidates: Sequence[Line],
    budget_tokens: int,
    count: Counter = word_counter,
) -> Context:
    """Fill the window under a hard cap. Never exceeds it; never truncates a claim.

    Order matters: the task and pins go in first because they are non-negotiable, so
    if they alone blow the budget you get a `BudgetError` instead of an agent that
    silently lost its own instructions.
    """
    if budget_tokens <= 0:
        raise BudgetError(f"budget_tokens must be > 0, got {budget_tokens}")
    pins = [replace(line, pinned=True) for line in pinned]
    used = count(task) + sum(count(line.text) for line in pins)
    if used > budget_tokens:
        raise BudgetError(
            f"task + pinned need {used} tokens but the budget is {budget_tokens}: "
            "raise the budget or pin less"
        )
    kept = evict_superseded(candidates)
    kept = dedupe(kept)
    ranked = sorted(kept, key=lambda line: line.score, reverse=True)
    lines = pins
    parked: list[Line] = []
    for line in ranked:
        if used + count(line.text) <= budget_tokens:
            lines.append(line)
            used += count(line.text)
        else:
            parked.append(line)
    return Context(lines=lines, tokens=used, budget=budget_tokens, parked=parked)


def report(context: Context) -> str:
    """The receipt. Long-run rot shows up here long before it shows up in an answer."""
    filled = 100 * context.tokens / context.budget if context.budget else 0.0
    pins = sum(line.pinned for line in context.lines)
    return (
        f"tokens {context.tokens}/{context.budget} ({filled:.0f}% full)   "
        f"lines {len(context.lines)} (pinned {pins})   parked {len(context.parked)}"
    )


# ------------------------------------------------------------------------ demo
def _demo_lines() -> list[Line]:
    return [
        Line(
            "m1",
            "Lu works in UTC-5 and prefers meetings after 10:00",
            "turn-3",
            score=0.9,
        ),
        Line("m2", "Dana is my manager for budget threads", "turn-4", score=0.5),
        Line(
            "m3",
            "Ravi is my manager for budget threads",
            "turn-91",
            score=0.8,
            supersedes=("m2",),
        ),
        Line(
            "m4", "The calendar tool needs an end time or it 400s", "run-12", score=0.7
        ),
        Line(
            "m5",
            "Lu works in UTC-5, prefers meetings after 10:00",
            "turn-58",
            score=0.4,
        ),
    ]


def main() -> None:
    pins = [
        Line("p1", "Never send email without explicit approval", "policy", pinned=True)
    ]
    context = assemble(
        "Draft the Q3 budget note", pins, _demo_lines(), budget_tokens=40
    )
    print(report(context))
    print(context.render())
    if context.parked:
        print("\nparked (recall on demand):")
        for line in context.parked:
            print(f"  {line.id}  {line.text}")


if __name__ == "__main__":
    main()
