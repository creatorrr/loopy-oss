"""What time it is for people: this computer's clock, in its own zone. Everything else in the app counts seconds and knows no hours."""
import time
from datetime import datetime, timedelta

_pretended = None  # the moment it is to be, since when, and how many times as fast


def pretend(text):
    """For trials: from now on it is that moment, as in 2026-12-26T23:58, or "2026-12-26T23:58 x10" for ten times as fast. "" ends it."""
    global _pretended
    moment, _, rate = text.partition(" x")
    _pretended = (datetime.fromisoformat(moment).astimezone(), time.monotonic(), float(rate or 1)) if moment else None


def wall():
    """Now, with the offset that holds here at this moment of the year."""
    if _pretended is None:
        return datetime.now().astimezone()
    moment, since, rate = _pretended
    return (moment + timedelta(seconds=rate * (time.monotonic() - since))).astimezone()


def short(t):
    """8:05 AM, Saturday"""
    return f"{t:%-I:%M %p, %A}"


def exact(t):
    """8:05 AM, Saturday, 26 December 2026 (2026-12-26T08:05:12-08:00)"""
    return f"{short(t)}, {t:%-d %B %Y} ({t.isoformat(timespec='seconds')})"
