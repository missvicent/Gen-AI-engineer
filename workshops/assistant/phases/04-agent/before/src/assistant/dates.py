"""Turn the words a planner may pass for a date into a `date`."""

from __future__ import annotations

from datetime import date, datetime, timedelta


def to_day(word: str) -> date:
    """Accepts "today", "yesterday", "last week" or YYYY-MM-DD; else ValueError."""
    if word == "today":
        return date.today()
    if word == "yesterday":
        return date.today() - timedelta(days=1)
    if word == "last week":
        return date.today() - timedelta(days=7)
    return date.fromisoformat(word)


def is_date_in_range(email_date: str, since: str) -> bool:
    """True when an ISO email date falls on or after the `since` day."""
    return datetime.fromisoformat(email_date).date() >= to_day(since)
