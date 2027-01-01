"""Which days somebody means by "yesterday evening", "last week", "on Monday" or 2026-05-04. A day goes on until four in the morning."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

NIGHT_H = 4
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
MONTHS = "january february march april may june july august september october november december".split()
FEASTS = {"christmas eve": (12, 24), "christmas": (12, 25), "boxing day": (12, 26), "new year's eve": (12, 31), "new years eve": (12, 31), "new year": (1, 1), "halloween": (10, 31), "valentine": (2, 14)}
PARTS = {"morning": (4, 12), "noon": (11, 14), "afternoon": (12, 18), "evening": (17, 28), "night": (18, 28)}
NUMBERS = dict(a=1, an=1, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10)
_MONTH = "(" + "|".join(f"{m[:3]}(?:{m[3:]})?" if len(m) > 3 else m for m in MONTHS) + r")\b"


def day_of(at):
    return (datetime.fromtimestamp(at) - timedelta(hours=NIGHT_H)).date()


def part_of(at):
    hour = datetime.fromtimestamp(at).hour
    return "at night" if hour < NIGHT_H or hour >= 23 else "in the morning" if hour < 12 else "in the afternoon" if hour < 17 else "in the evening"


def told(at, now):
    """As somebody would say it who isn't reading it off: with the date only when the weekday alone could be another one."""
    day, today = day_of(at), day_of(now)
    ago = (today - day).days
    part = part_of(at)
    if ago == 0:
        return "earlier today"
    if ago == 1:
        return "late last night" if part == "at night" else "yesterday " + part.removeprefix("in the ")
    named = f"on {day:%A}" + {"at night": " night"}.get(part, " " + part.removeprefix("in the "))
    return named if ago < 7 else f"{named}, {day.day} {day:%B}" + (f" {day.year}" if ago > 300 else "")


def _day(year, month, day):
    try:
        return date(year, month, day)
    except ValueError:
        return None


def span(words, now):
    """(from, to) in seconds since 1970, or None if these words name no time."""
    text, today = f" {words.casefold().replace('’', chr(39))} ", day_of(now)
    first = last = None
    days = [d for y, m, n in re.findall(r"\b(\d{4})-(\d\d)-(\d\d)\b", text) if (d := _day(int(y), int(m), int(n)))]

    def ago(month, n):
        found = _day(today.year, month, n)
        return found if found is None or found <= today else _day(today.year - 1, month, n)
    if days:
        first, last = min(days), max(days)
    elif "day before yesterday" in text:
        first = last = today - timedelta(2)
    elif re.search(r"\byesterday\b|\blast night\b|\blast evening\b", text):
        first, last = today - timedelta(1), today - timedelta(datetime.fromtimestamp(now).hour >= NIGHT_H)  # just after midnight it may be either
    elif found := re.search(r"\b(\d+|" + "|".join(NUMBERS) + r"|a couple of|a few) (day|night|evening|week|month)s? ago\b", text):
        n = NUMBERS.get(found[1]) or (int(found[1]) if found[1].isdigit() else 0)
        size = dict(week=7, month=30).get(found[2], 1)
        middle, wide = today - timedelta((n or 3) * size), {1: 0, 7: 3, 30: 12}[size] + 2 * (n == 0)
        first, last = middle - timedelta(wide), min(today, middle + timedelta(wide))
    elif re.search(r"\blast weekend\b|\bthe weekend\b|\bthis weekend\b", text):
        saturday = today - timedelta((today.weekday() - 5) % 7)
        first, last = saturday - timedelta(7 * (saturday == today and "last" in text)), saturday + timedelta(1)
    elif re.search(r"\blast week\b", text):
        first, last = today - timedelta(today.weekday() + 7), today - timedelta(today.weekday() + 1)
    elif re.search(r"\bthis week\b", text):
        first, last = today - timedelta(today.weekday()), today
    elif re.search(r"\b(?:last|this) month\b", text):
        start = today.replace(day=1)
        first, last = (start, today) if "this month" in text else ((start - timedelta(1)).replace(day=1), start - timedelta(1))
    elif found := next((row for name, row in FEASTS.items() if name in text), None):
        first = last = ago(*found)
    elif found := re.search(rf"\b(\d\d?)(?:st|nd|rd|th)?(?: of)? {_MONTH}|\b{_MONTH} (\d\d?)(?:st|nd|rd|th)?\b", text):
        month = next(n for n, m in enumerate(MONTHS, 1) if m.startswith((found[2] or found[3])[:3]))
        first = last = ago(month, int(found[1] or found[4]))
    elif re.search(r"\btoday\b|\btonight\b|\bthis (?:morning|afternoon|evening)\b", text):
        first = last = today
    if first is None:
        found = next((n for n, name in enumerate(DAYS) if re.search(rf"\b{name}\b", text)), None)
        if found is None:
            return None
        first = last = today - timedelta((today.weekday() - found) % 7 or 7)
    begins, ends = datetime(first.year, first.month, first.day, 0 if days else NIGHT_H), datetime(last.year, last.month, last.day, NIGHT_H) + timedelta(1)
    part = next((hours for name, hours in PARTS.items() if re.search(rf"\b{name}\b", text)), None)
    if part and first == last:
        midnight = datetime(first.year, first.month, first.day)
        begins, ends = midnight + timedelta(hours=part[0]), midnight + timedelta(hours=part[1])
    return begins.timestamp(), ends.timestamp()
