"""Spoken control of personal MemStore rollups. No recipient or free-form tool input."""
import re
from dataclasses import dataclass

from loopy.providers.gpt_context import excerpt

_DIGEST = r"(?:roll[ -]?up|digest)"
_DAY = "sunday monday tuesday wednesday thursday friday saturday".split()
_HOUR = "one two three four five six seven eight nine ten eleven twelve".split()
_WHEN = r"(?:daily|every day|weekdays|every weekday|(?:every |on )?(?:" + "|".join(_DAY) + r")s?)"
_TIME = r"at (\d{1,2}|" + "|".join(_HOUR) + r")(?::(\d{2}))? ?([ap])\.? ?m\.?"
_CLOCK = rf"({_WHEN}) {_TIME}"
_DELIVERY = {"by email": "email", "email": "email", "without email": "none", "no email": "none"}


def _schedule(value):
    """MemStore evaluates cron in the store timezone. Never convert through UTC."""
    match = re.fullmatch(_CLOCK, value, re.I)
    if not match:
        return None
    when, hour, minute, half = match.groups()
    hour = int(hour) if hour.isdigit() else _HOUR.index(hour.lower()) + 1
    minute = int(minute or 0)
    if not 1 <= hour <= 12 or minute >= 60:
        return None
    day = when.lower().removeprefix("every ").removeprefix("on ").removesuffix("s")
    weekday = "*" if day in ("daily", "day") else "1-5" if day == "weekday" else _DAY.index(day)
    return f"{minute} {hour % 12 + 12 * (half.lower() == 'p')} * * {weekday}"


def rollup_request(text):
    """Select a named topic. An omitted target is only allowed for a read."""
    text = re.sub(rf"\bmem(?:ory)?[ -]?store +(?={_DIGEST}s?\b)", "", text, flags=re.I)
    text = re.sub(r"([ap])\. ?m\.?(?=,| |$)", r"\1m", text, flags=re.I)
    text = re.sub(r", (?=(?:by|without|no) email$)", " ", text, flags=re.I)
    if re.fullmatch(rf"confirm (?:the )?{_DIGEST}(?: change)?", text, re.I):
        return {"action": "confirm"}
    if re.search(r"[!?;]|\.(?:\s|$)|\b(?:instead|actually|unless)\b", text, re.I):
        return None
    if re.fullmatch(rf"(?:(?:list|read|show me|give me|what are|what's in) )?(?:(?:my|our|the|latest) )*"
                    rf"(?:work ?space|team) {_DIGEST}s?", text, re.I):
        # A workspace overview is a different source from a stored issue.
        return {"action": "workspace"}
    if re.fullmatch(rf"(?:(?:show|tell|read|give) me|check|list|read|what are) "
                    rf"(?:(?:all|my|the|personal) )*{_DIGEST}s|"
                    rf"(?:what|which) (?:personal )?{_DIGEST}s (?:do I have|am I subscribed to)|"
                    rf"(?:do I have|are there) any {_DIGEST}s(?: for me)?", text, re.I):
        return {"action": "list"}
    create = re.fullmatch(
        rf"(?:create|schedule|set up) (?:a )?(?:(daily|weekday) )?{_DIGEST} (?:on|for|about) (.+?) "
        rf"((?:{_WHEN} )?{_TIME})(?: (?P<delivery>by email|without email|no email))?", text, re.I)
    if create:
        frequency, topic, timing = create.group(1, 2, 3)
        delivery = create["delivery"]
        if frequency:
            timing = frequency.lower() + ("s " if frequency.lower() == "weekday" else " ") + timing
        schedule = _schedule(timing)
        if schedule and 1 <= len(topic.strip()) <= 120:
            return dict(action="create", topic=topic.strip(), schedule=schedule, timing=timing,
                        delivery=_DELIVERY.get((delivery or "").lower(), "none"))
        return None
    change = re.fullmatch(rf"(change|update|move|reschedule|rename) (?:(?:my|the) )?(.+?) {_DIGEST} to (.+)", text, re.I)
    if change:
        verb, topic, value = change.groups()
        if verb.lower() == "rename":
            return dict(action="update", topic=topic, new_topic=value)
        if value.lower() in _DELIVERY:
            return dict(action="update", topic=topic, delivery=_DELIVERY[value.lower()])
        if schedule := _schedule(value):
            return dict(action="update", topic=topic, schedule=schedule, timing=value)
        return None
    text = re.sub(r"^(?:read (?:me|out)|give me|what(?:'s| is) in) ", "read ", text, flags=re.I)
    text = re.sub(rf"^what did (.+?{_DIGEST}) say$", r"read \1", text, flags=re.I)
    target = re.fullmatch(
        rf"(read|open|show me|summarize|pause|resume|cancel|run|preview) (?:(?:my|the|latest|last) )*"
        rf"(?:(.+?) )?{_DIGEST}(?: (?:on|about|for) (.+?))?(?: now)?", text, re.I)
    if not target:
        return None
    verb, before, after = target.groups()
    verb = verb.lower()
    topic = before or after or ""
    if before and after or len(topic) > 120:
        return None
    if verb in ("open", "read", "show me", "summarize"):
        return dict(action="read", topic=topic)
    if not topic or re.search(r"\b(?:and|or|then)\b", topic, re.I):
        return None
    if verb in ("run", "preview"):
        return dict(action="run_now", topic=topic, preview=verb == "preview")
    return dict(action=verb, topic=topic)


@dataclass(frozen=True)
class RollupChange:
    """A locally constructed proposal. No MCP identifiers enter spoken context."""
    request: tuple
    previous: tuple | None
    summary: str


def _selected(items, topic):
    normalized = " ".join(topic.casefold().split())
    return [item for item in items if item.get("status") not in ("canceled", "cancelled")
            and (not normalized or " ".join(item["topic"].casefold().split()) == normalized)]


def _snapshot(item):
    return tuple(item.get(k) for k in ("subscription_id", "topic", "status", "schedule", "delivery",
                                       "kind", "teammate_news", "instructions", "last_run_at", "next_run_at"))


async def rollups(request, call, current):
    """Resolve names on the store. Recheck a single-use proposal before submitting."""
    proposal = request if isinstance(request, RollupChange) else None
    args = dict(proposal.request) if proposal else request
    action = args["action"]
    listed = await call(action="list")
    if not current():
        return None
    items = listed["subscriptions"]
    if action == "list":
        rows = [f"{item['topic']} ({item['status']}, {item['delivery']})" for item in items]
        return dict(status="listed" if rows else "no_rollups", text=excerpt("\n".join(rows), 1300))
    topic = args["topic"]
    matches = _selected(items, topic)
    if action == "create":
        if matches:
            return dict(status="already_exists")
        previous = None
        delivery = args["delivery"]
        payload = dict(action=action, topic=topic, schedule=args["schedule"], delivery=delivery)
    else:
        if len(matches) != 1:
            return dict(status="ambiguous_topic" if matches else "not_found")
        item = matches[0]
        previous = _snapshot(item)
        delivery = args.get("delivery", item["delivery"])
        payload = dict(action=action, subscription_id=item["subscription_id"])
        if action == "read":
            issue = await call(**payload)
            if not current():
                return None
            if issue.get("subscription_id") != item["subscription_id"]:
                return dict(status="unavailable")
            if issue.get("status") == "pending":
                return dict(status="preparing")
            if issue.get("nothing_new") is True:
                return dict(status="nothing_new")
            body = issue.get("body_md")
            if not body:
                return dict(status="no_content_yet")
            return dict(status="latest_issue", text=excerpt(body, 1800))
        if action == "update":
            payload.update({k: args[k] for k in ("schedule", "delivery") if k in args})
            if "new_topic" in args:
                payload["topic"] = args["new_topic"]
        elif action == "run_now":
            payload["preview"] = bool(args.get("preview"))
        elif action not in ("pause", "resume", "cancel"):
            return dict(status="invalid_request")
    if not proposal:
        verb = ("permanently cancel" if action == "cancel" else "run a preview of" if args.get("preview")
                else "run now" if action == "run_now" else action)
        summary = f"{verb} the {topic} rollup"
        if "timing" in args:
            summary += f", {args['timing']} in the store time zone"
        if "new_topic" in args:
            summary += f", renaming it to {args['new_topic']}"
        if action not in ("cancel", "pause"):
            summary += ", with email to the store contact" if delivery == "email" else ", without email"
        return RollupChange(tuple(args.items()), previous, summary)
    if proposal.previous != previous:
        return dict(status="subscription_changed")
    if not current():
        return None
    result = await call(**payload)
    if not current():
        return None
    if (not result.get("subscription_id") or action != "create"
            and result["subscription_id"] != payload["subscription_id"]):
        return dict(status="change_unconfirmed")
    if action == "run_now":
        return dict(status="preparing" if result.get("status") == "pending" else "run_requested")
    expected = {"pause": "paused", "resume": "active", "cancel": "canceled"}.get(action)
    if ((expected and result.get("status") != expected)
            or any(result.get(k) != payload[k] for k in ("topic", "schedule", "delivery") if k in payload)):
        return dict(status="change_unconfirmed")
    return dict(status="confirmed", text=excerpt(result.get("next_fire_local"), 140))
