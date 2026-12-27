"""Small, attributed snapshots for the ordered Live data channel."""
import json
from datetime import UTC, datetime

from loopy.contracts.situation import freeze

# A conservative UTF-8 bound per runtime append, independent of the tokenizer.
APPEND_BYTES = 500


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def excerpt(text, limit):
    raw = str(text or "").encode()
    if len(raw) > limit:
        return raw[:limit-3].decode("utf-8", "ignore").rstrip() + "…"
    return raw.decode()


def saved_report(record, zone=UTC):
    """Preserve who supplied a claim, and when. Never expose local IDs or embeddings. ``zone`` None writes the day it was here, for a voice that
    knows what day it is: west of Greenwich, what was saved in the evening may have tomorrow's date in UTC."""
    source = record.get("source")
    attribution = {"user_report": "user report", "user_transcript": "user speech transcript",
                   "consolidation": "inference", "user_correction": "user correction"}.get(source, "local note")
    report = dict(source=attribution, text=record["text"])
    at = record.get("observedAt") or record.get("createdAt")
    if type(at) in (int, float) and 0 < at < 253402300800000:
        report["date"] = datetime.fromtimestamp(at / 1000, zone).date().isoformat()
    if record.get("media"):
        report["view_saved"] = True
    return report


def saved_selection(memory, zone=UTC):
    if memory.get("invalidation_pending"):
        return []
    reports = []
    for record in reversed(memory.get("records", ())):
        text = record.get("text")
        if (not text or record.get("content_truncated") or text.endswith(" [truncated]")
                or len(text.encode()) > 480 or any(r["text"] == text for r in reports)):
            continue
        reports.append(saved_report(record, zone))
        if len(reports) >= 6:
            break
    return reports[::-1]


def memory_update(reports, previous):
    """Complete, newly available reports only. No notebook speculation or tool history."""
    selected = []
    for report in reversed(reports):
        if report in previous or report["source"] not in ("user report", "user correction"):
            continue
        candidate = [report, *selected]
        if len(encode({"newly_available_saved_reports": candidate}).encode()) <= APPEND_BYTES:
            selected = candidate
    if selected:
        return encode({"newly_available_saved_reports": selected})
    return None


def evidence_parts(text):
    """Preserve a Chord answer and its sources in one ordered response opportunity."""
    if len(text.encode()) <= APPEND_BYTES:
        return (text,)
    try:
        envelope = json.loads(text)
        content = envelope["content"]
        if envelope.get("kind") != "response_opportunity" or not isinstance(content, dict):
            return ()
        if len(encode(content).encode()) <= APPEND_BYTES:
            return (encode(content),)
        body = content["text"]
        sources = content.get("sources", [])
        if not isinstance(body, str) or not body or not isinstance(sources, list) or len(sources) > 4:
            return ()
    except (ValueError, KeyError, TypeError):
        return ()
    # The coordinator owns identity and stale-result checks. Keep only
    # factual fields here. An ordered sequence has a single final invitation.
    fields = {k: content[k] for k in ("kind", "status") if k in content}
    fragments = []
    for source in sources:
        if not isinstance(source, dict) or not isinstance(source.get("url"), str):
            return ()
        part = encode({"evidence_source": source["url"]})
        if len(part.encode()) > APPEND_BYTES:
            return ()
        fragments.append(part)
    while body:
        packet = dict(fields, part=len(fragments) + 1 - len(sources), more=True, text="")
        size = min(len(body), APPEND_BYTES)
        while size and len(encode(dict(packet, text=body[:size])).encode()) >= APPEND_BYTES:
            size = int(size * .85)
        if not size or len(fragments) >= 24:
            return ()
        if size < len(body):
            boundary = body.rfind(" ", size // 2, size)
            if boundary > 0:
                size = boundary + 1
        fragments.append(encode(dict(packet, text=body[:size], more=size < len(body))))
        body = body[size:]
    return tuple(fragments)


def notebook(view):
    """Return the projection and its exact local evidence for the initiative gate."""
    state = view.data()
    threads = [] if state.get("memory", {}).get("invalidation_pending") else state.get("occupation", ())
    selected, payload = [], {"private_thoughts": []}
    for t in reversed(threads):
        if not isinstance(t, dict) or not t.get("id") or type(t.get("revision")) is not int:
            continue
        item = dict(kind=t.get("kind", "imagination"), subject=excerpt(t.get("subject"), 55),
                    thought=excerpt(t.get("account") or t.get("resume"), 95), revision=t["revision"])
        if not item["subject"] and not item["thought"]:
            continue
        payload["private_thoughts"].append(item)
        if len(encode(payload).encode()) > APPEND_BYTES:
            payload["private_thoughts"].pop()
            continue
        selected.append(dict(id=t["id"], revision=t["revision"]))
    return encode(payload), freeze(view.epoch, dict(occupation=selected))


def sensor_report(controls, speakers):
    # Identities are voice matches only. Do not link a voice to a face by
    # temporal coincidence, or copy the face gallery into remote context.
    voices = []
    if speakers and speakers.spans:
        active = {span.speaker for span in speakers.spans}
        voices = [excerpt(match.name, 40) for match in speakers.identities if match.speaker in active][:2]
        if len(active) > len(voices):
            voices.append("unidentified")
    report = {"local": controls, "recent_voice_matches": voices, "face_association": "unknown"}
    if len(encode(report).encode()) > APPEND_BYTES:
        report["recent_voice_matches"] = []
    if len(encode(report).encode()) > APPEND_BYTES and controls.get("target"):
        report["local"] = dict(controls, target={"state": controls["target"]["state"]})
    return encode(report)
