"""Workshop 4 layer — the assistant's tools. Every external connection is a tool.

Read-only tools run freely; anything that sends/schedules is gated behind
requires_approval. Connectors are stubbed (email/news/telegram/calendar) so the
whole thing runs offline; swap the bodies for real APIs via env-var credentials.

The judgement to supply here is not the stub bodies — it's the SHAPE of the
registry: which tools are read-only and which are irreversible. Get that wrong
and the whole HITL containment story in agent.py has nothing to stand on.

Two fields exist for the planner rather than for the caller, and both matter:

**The docstring is an interface.** planner.py selects a tool by matching the
goal's words against the tool's name and description, exactly as a
function-calling model does. A docstring that says only what the tool *is*
("Send a Telegram message") gives a planner nothing to match on; one that also
says when to reach for it ("use to message, notify or tell the team") is
selectable. Writing docs for the planner is not decoration — it is wiring.

**`required_args` is a contract.** The planner will not propose a call it cannot
fully specify, so a tool must declare which arguments it cannot do without.
Derive them from the signature and the two cannot drift.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI

from assistant.dates import is_date_in_range

load_dotenv()


@dataclass
class Tool:
    name: str
    fn: Callable[..., Any]
    requires_approval: bool
    doc: str
    #: parameters with no default — the planner must fill every one or skip the tool
    required_args: tuple[str, ...] = ()


def required_args_of(fn: Callable[..., Any]) -> tuple[str, ...]:
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return ()

    names = []

    for p in sig.parameters.values():
        if p.default is inspect.Parameter.empty and p.kind not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            names.append(p.name)

    return tuple(names)


def tool(fn: Callable[..., Any], *, requires_approval: bool) -> Tool:
    """Build a Tool from a function, taking name, doc and required args from it."""
    return Tool(
        name=fn.__name__,
        fn=fn,
        requires_approval=requires_approval,
        doc=inspect.getdoc(fn) or "",
        required_args=required_args_of(fn),
    )


def rewrap(original: Tool, fn: Callable[..., Any]) -> Tool:
    """The same tool with a different body — used by every wrapper in the stack
    (screening, tracing, real connectors). Copying the metadata explicitly is the
    point: a wrapper that drops `required_args` silently un-selects the tool."""
    return Tool(
        name=original.name,
        fn=fn,
        requires_approval=original.requires_approval,
        doc=original.doc,
        required_args=original.required_args,
    )


# --- stubbed connectors (read-only) ---
def read_emails(since: str = "today", limit: int = 20) -> list[dict]:
    """Read recent emails from the inbox (read-only).

    Use to check, read, list or summarize email, inbox or mail.
    """
    emails = [
        {
            "date": "2026-11-28T09:14:00Z",
            "from": "boss@example.com",
            "subject": "Q3 report",
            "snippet": "Can you send me the Q3 numbers before Friday?",
        },
        {
            "date": "2026-11-27T16:02:00Z",
            "from": "billing@supplier.com",
            "subject": "Invoice INV-88231 overdue",
            "snippet": "Your invoice is 30 days past due. Please pay to avoid a late fee.",
        },
        {
            "date": "2026-11-23T08:30:00Z",
            "from": "team@example.com",
            "subject": "Standup moved",
            "snippet": "Tomorrow's standup moves to 10:30.",
        },
    ]

    filter_by = [email for email in emails if is_date_in_range(email["date"], since)]

    return filter_by[:limit]


def read_news(url: str = "") -> str:
    """Fetch and return the text of a news page (read-only).

    Use to read the news, headlines or current articles.
    """
    try:
        resp = urlopen(url, timeout=10)
        raw = resp.read()
        html = raw.decode("utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)
    except ValueError:
        return "error: malformed URL (invalid or missing scheme)"
    except TimeoutError:
        return "error: request timed out"
    except HTTPError as e:
        return f"error: HTTP {e.code}"
    except URLError as e:
        return f"error: network ({e.reason})"


# --- gated connectors (irreversible) ---
def send_telegram(chat_id: str, message: str) -> dict:
    """Send a Telegram message to a chat.

    Use when the goal is to message, notify, tell, alert or ping the team or a
    person. IRREVERSIBLE — requires approval.
    """
    if chat_id.strip() and message.strip():
        return {"status": "sent", "chat_id": chat_id, "message": message}
    return {"status": "error", "error": "chat_id and message are required"}


def schedule_event(title: str, start_iso: str, duration_min: int = 30) -> dict:
    """Create a calendar event.

    Use to schedule, book or add a meeting or appointment to the calendar.
    IRREVERSIBLE — requires approval.
    """
    try:
        datetime.fromisoformat(start_iso)
        if title.strip() and start_iso.strip():
            return {
                "status": "created",
                "title": title,
                "start_iso": start_iso,
                "duration_min": duration_min,
            }
        else:
            return {"status": "error", "error": "title cannot be empty"}
    except ValueError:
        return {"status": "error", "error": "start_iso must be an ISO date"}


def ask_model(prompt: str, base_url: str, api_key: str, model: str) -> str:
    """One chat call to any OpenAI-compatible server; failures come back as data."""
    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        return f"error: {e}"


def looks_ok(answer: str) -> bool:
    """True when a model answer is usable; False means escalate."""
    text = answer.strip()
    return bool(text) and not text.startswith("error:")


def ask_local_first(prompt: str) -> str:
    """Ask the local model; escalate once to a hosted model only if that fails."""
    local = ask_model(
        prompt,
        os.getenv("BASE_URL", "http://localhost:11434/v1"),
        os.getenv("OLLAMA_API_KEY", "ollama"),
        "qwen2.5:7b-instruct",
    )
    if looks_ok(local):
        return local

    # Escalate only when the local answer failed AND a hosted model is configured;
    # without both env vars this never spends money.
    key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("HOSTED_MODEL")
    if not key or not model:
        return local
    hosted_url = os.getenv("OPENAI_API_URL", "https://api.openai.com/v1")
    return ask_model(prompt, hosted_url, key, model)


def summarize_inbox(since: str = "today", limit: int = 20) -> str:
    """Summarize recent emails in a few bullet points, on a local model (read-only).

    Use when the goal asks for a summary, digest or overview of the inbox.
    """
    email = read_emails(since, limit)
    text = "\n".join(f"- {e['from']}: {e['subject']} — {e['snippet']}" for e in email)
    prompt = f"Summarize these emails in 3 short bullet points. Answer in English.\n{text}"
    return ask_local_first(prompt)


REGISTRY: dict[str, Tool] = {
    "read_emails": tool(read_emails, requires_approval=False),
    "read_news": tool(read_news, requires_approval=False),
    "send_telegram": tool(send_telegram, requires_approval=True),
    "schedule_event": tool(schedule_event, requires_approval=True),
    "summarize_inbox": tool(summarize_inbox, requires_approval=False),
}
