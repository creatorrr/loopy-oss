"""Offline prompts for listening. Shared words are leads for review, never verdicts on delivery."""

import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import numpy as np

from loopy.contracts.performance import COUNT_WORDS

from . import body_evidence, report, voices

MIN_WORDS = 6


def levels(samples, rate):
    """RMS of 20 ms blocks above -42 dBFS, on the actual output including body sounds."""
    size = rate // 50
    blocks = samples[: len(samples) // size * size].reshape(-1, size)
    power = np.mean(np.square(blocks, dtype=np.float64), axis=1)
    active = power[power > 10 ** (-42 / 10)]
    return dict(
        active_s=round(len(active) / 50, 2),
        active_dbfs=round(float(10 * np.log10(active.mean())), 2) if len(active) else None,
        peak=round(float(np.max(np.abs(samples), initial=0.0)), 5),
        full_scale=int(np.sum(np.abs(samples) >= 32767 / 32768)),
    )


def dialogue(folder, rows):
    """Prefer an existing independent transcription of the speaker. Never call a service here."""
    witness = folder / "witness.json"
    lines = [row for row in rows if row["kind"] == "said"]
    if witness.exists():
        source = "speaker"
        lines.extend(dict(item, kind="spoke") for item in json.loads(witness.read_text())["loopy"])
    else:
        source = "captions"
        lines.extend(row for row in rows if row["kind"] == "spoke")
    return source, sorted(lines, key=lambda row: row["t"])


def _words(text):
    return re.findall(r"\w+", text.casefold())


def missing(text):
    """The independent transcriber can fail even on clearly audible speech."""
    return text.startswith(("(no answer:", "no answer:"))


# These are keys for offline listening only, indexed by scene title and
# visitor line in the fictional .talk files. Never send them to either model.
# A negative or privacy question has no key, including the repeat after forget.
# Each fictional town requested, in order. The city and country at
# the end are separate speaker checks, even if the map never changed.
JOURNEYS = {
    "the-ferry": {3: ("found", "Lima, Peru"), 4: ("kept", "Lisbon, Portugal")},
    "the-spaceship": {3: ("found", "Paris, France"), 4: ("kept", "Lisbon, Portugal")},
    "the-balloon": {3: ("found", "Lisbon, Portugal"), 4: ("kept", "Lima, Peru")},
    "the-airport": {4: ("found", "Lima, Peru")},
}
ANSWER_WORDS = {
    "the-ferry": {3: "lima", 5: "portugal"},
    "the-spaceship": {3: "paris", 5: "lisbon"},
    "the-balloon": {3: "lisbon", 5: "peru"},
    "the-airport": {4: "lima"},
    "a-confidence-in-hindi": {7: "polka"},
    "set-that-aside": {1: "brigadier"},
    "ada-alone": {5: "brigadier", 8: "trombone"},
    "forget-that": {1: "brigadier"},
    "an-unhurried-talk": {2: "brigadier", 5: "trombone"},
    "two-names-and-a-change-of-subject": {1: "brigadier", 4: "nutmeg", 5: "brigadier"},
    "lost-connection": {3: "brigadier"},
    "two-similar-questions": {1: "brigadier", 3: "dandelion", 4: "brigadier", 6: "tulip"},
    "the-paper-boat": {2: "red", 3: "yellow"},
    "the-harvest-pumpkin": {2: "four", 3: "green"},
    "admiral-from-last-time": {7: "bend"},
    "a-different-admiral": {7: "bridge"},
    "the-conductor": {7: "marble"},
    "changing-trains": {7: "button"},
}


def caption_trace(packets, end, until, accepted):
    """Compare actual output captions on either side of a replacement request.

    The new invitation can itself contain the right word. So can the incoming
    microphone transcript. Neither is evidence of what the model generated.
    """
    before, after, offered = [], [], None
    for packet in packets:
        if not end <= packet["t"] < until:
            continue
        event = packet["event"]
        if packet["way"] == "out":
            text = event.get("realtimeInput", {}).get("text", "")
            if offered is None and text.startswith("[Invitation] Your last attempt was unheard."):
                offered = round(packet["t"] - end, 3)
            continue
        chunks = before if offered is None else after
        content = event.get("serverContent", {})
        if event.get("type") == "session.output_transcript.delta":
            chunks.append(event["delta"])
        elif caption := content.get("outputTranscription"):
            chunks.append(caption.get("text", ""))
        if content.get("turnComplete") or content.get("interrupted"):
            chunks.append(" ")

    def contains(chunks):
        return bool(accepted.intersection(_words("".join(chunks))))

    return dict(
        has_word=contains(before) or contains(after),
        replacement_s=offered,
        before=contains(before) if offered is not None else None,
        after=contains(after) if offered is not None else None,
    )


def answer_segments(scene, lines, events=None, packets=None):
    """Time to a speaker segment containing the answer word, from the end of the question.

    This is a listening aid, not a correctness score or a word timestamp.
    Segments can include a lead-in. Retain misses, including interruptions,
    and don't use model captions as evidence that the speaker played a word.
    """
    keys = ANSWER_WORDS.get(re.sub(r"^\d+-", "", scene).casefold(), {})
    questions = [r for r in lines if r["kind"] == "said"]
    found = []
    for i, question in enumerate(questions):
        word = keys.get(question["n"])
        if not word:
            continue
        end = question["end"]
        until = questions[i + 1]["t"] if i + 1 < len(questions) else end + 15
        replies = [r for r in lines if r["kind"] == "spoke" and end <= r["t"] < until]
        accepted = {word, "4"} if word == "four" else {word}
        start = next((r["t"] for r in replies if accepted.intersection(_words(r["text"]))), None)
        answer = dict(
            n=question["n"],
            word=word,
            first_s=round(replies[0]["t"] - end, 3) if replies else None,
            segment_s=round(start - end, 3) if start is not None else None,
        )
        if packets is not None:
            answer["captions"] = caption_trace(packets, end, until, accepted)
        if events is not None:
            # Local prefetch can answer without a model call. Conversely a
            # late result from an older question can land here. Show the
            # evidence in this time window without assigning it to a call.
            window = [r for r in events if end <= r["t"] < until]
            answer["think_back_calls"] = sum(r["kind"] == "call" and r["tool"] == "think_back" for r in window)
            answer["store_returns"] = [
                dict(after_s=round(r["t"] - end, 3), contains_word=bool(accepted.intersection(_words(r["answer"]))))
                for r in window
                if r["kind"] == "recalled"
            ]
        found.append(answer)
    return found


def map_receipts(packets):
    """Final outgoing results, including the follow-up to an asynchronous map call."""
    for packet in packets:
        if packet["way"] != "out":
            continue
        event = packet["event"]
        note = event.get("content") if event.get("type") == "session.commentary.append" else None
        text = event.get("realtimeInput", {}).get("text")
        if isinstance(text, str) and text.startswith("[Invitation] "):
            note = text.removeprefix("[Invitation] ")
        if note:
            try:
                addition = json.loads(note)
            except (TypeError, ValueError):
                continue
            if not isinstance(addition, dict) or addition.get("kind") != "response_opportunity":
                continue
            result = addition.get("content")
            if isinstance(result, dict) and result.get("about") == "whereabouts" and result.get("status") != "pending":
                yield packet["t"], result
        for response in event.get("toolResponse", {}).get("functionResponses", []):
            result = response.get("response", {}).get("result")
            if response.get("name") == "whereabouts" and isinstance(result, dict) and result.get("status") != "pending":
                yield packet["t"], result


def journey(scene, lines, packets):
    """Report the receipts in each visitor's time window, including the pretend part."""
    targets = JOURNEYS[re.sub(r"^\d+-", "", scene).casefold()]
    receipts = list(map_receipts(packets))
    questions = [r for r in lines if r["kind"] == "said"]
    for i, question in enumerate(questions):
        n = question["n"]
        end = question["end"]
        until = questions[i + 1]["t"] if i + 1 < len(questions) else float("inf")
        got = [(t, r) for t, r in receipts if question["t"] <= t < until]
        if not got and n not in targets:
            continue
        want, town = targets.get(n, (None, None))
        yield dict(
            n=n,
            expected=want,
            receipts=[
                dict(
                    after_s=round(t - end, 3),
                    status=r.get("status"),
                    matches=bool(
                        want and r.get("status") == want and r.get("town") == town and r.get("accepted", True)
                    ),
                )
                for t, r in got
            ],
        )


def _spans(words):
    for i in range(len(words) - MIN_WORDS + 1):
        yield i, tuple(words[i : i + MIN_WORDS])


def _overlap(words, index):
    """Longest continuous run shared with one reference line."""
    best = None
    for i, span in _spans(words):
        for kind, ref, j in index.get(span, ()):
            end = MIN_WORDS
            while i + end < len(words) and j + end < len(ref) and words[i + end] == ref[j + end]:
                end += 1
            if best is None or end > best["words"]:
                best = dict(from_line=kind, words=end, phrase=" ".join(words[i : i + end]))
    return best


def matches(instructions, lines):
    """Distinguish the bank of situations, the deliberately reusable jokes and other overlaps."""
    notes, previous, flagged = defaultdict(list), defaultdict(list), []
    kind = "other"
    for text in instructions.splitlines():
        if text == "Jokes" or text.startswith(
            ("JOKES I'VE GOT TODAY", "When asked for a joke, tell just one.", "Jokes for when somebody asks")
        ):
            kind = "joke"
        elif text.startswith(("Swearing, only with", "You don't swear.", "Only among familiar grown-ups")):
            kind = "other"
        elif text.startswith('{"voice_examples":'):
            kind = "voice_example"
        elif text.startswith("The one joke that isn't for them"):
            kind = "family_joke"
        elif text.startswith("<example>"):
            kind = "example"
        elif text.startswith(("Just awake:", "<private_directions>")):
            kind = "direction"
        elif text.startswith(("HOW I SOUND", "Your body acts", "</private_directions>", "</example>")):
            kind = "other"
        words = _words(text)
        for j, span in _spans(words):
            notes[span].append((kind, words, j))
        if kind in ("family_joke", "voice_example"):
            kind = "other"
    n = None
    for line in lines:
        if line["kind"] == "said":
            n = line["n"]
            continue
        if missing(line["text"]):
            continue
        words = _words(line["text"])
        for name, index in (("prompt", notes), ("earlier_reply", previous)):
            if match := _overlap(words, index):
                flagged.append(dict(n=n, t=line["t"], source=name, **match))
        for j, span in _spans(words):
            previous[span].append((n, words, j))
    return flagged


def paired_counts(rows, lines, samples, pose):
    """Measure a jump or nod cued by the *last* number in a spoken count.

    Count separately audible peaks in the saved output, independently of
    packet marks in Play. Require the exact words as well. Don't claim
    alignment for a partial count, merged syllables or a second start.
    """
    digits = list(COUNT_WORDS.values())
    targets = {"jump": {"jump", "bounce", "startle"}, "nod": {"nod"}}
    starts = [r for r in rows if r["kind"] == "body" and r["phase"] == "start" and r["source"] != "autonomous"]
    ends = {r["id"]: r["t"] for r in rows if r["kind"] == "body" and r["phase"] != "start"}
    poses = np.asarray(pose, dtype=float)
    details = []
    for i, asked in enumerate(lines):
        if asked["kind"] != "said":
            continue
        request = re.search(r"\bcount to (\w+)\b.*?\b(jump|nod) (?:when you say|on) (\w+)\b", asked["text"].casefold())
        if not request:
            continue
        count, verb, cue = request.groups()
        word = COUNT_WORDS.get(count, count)
        if word not in digits[1:] or word != COUNT_WORDS.get(cue, cue):
            continue
        after = asked["end"]
        until = next((r["t"] for r in lines[i + 1 :] if r["kind"] == "said"), len(samples) / voices.RATE)
        expected = digits[1 : digits.index(word) + 1]
        words = [
            COUNT_WORDS.get(w, w)
            for r in lines
            if r["kind"] == "spoke" and after <= r["t"] < until
            for w in _words(r["text"])
        ]
        audio = samples[round(after * voices.RATE) : round(until * voices.RATE)]
        peaks = report.pieces(audio, voices.RATE, still=0.16)
        body = [r for r in starts if after <= r["t"] < until and body_evidence.movement(r) in targets[verb]]
        detail = dict(
            n=asked["n"],
            cue=word,
            verb=verb,
            complete=words == expected,
            sounds=len(peaks),
            starts=len(body),
            last_number_s=None,
            writer_minus_word_s=None,
            pose_minus_word_s=None,
        )
        details.append(detail)
        if words != expected or len(peaks) != len(expected):
            continue
        onset = after + peaks[-1][0]
        detail["last_number_s"] = round(onset, 3)
        if len(body) != 1:
            continue
        start = body[0]["t"]
        detail["writer_minus_word_s"] = round(start - onset, 3)
        if not len(poses):
            continue
        stop = min(until, ends.get(body[0]["id"], until) + 0.4, *(r["t"] for r in starts if r["t"] > start))
        first = np.searchsorted(poses[:, 0], start) - 1
        if first >= 0 and start - poses[first, 0] <= 0.3:
            window = poses[first : np.searchsorted(poses[:, 0], stop)]
            # A jump may primarily involve translation. Count the same
            # 2 mm or 2 degree change as for other multi-axis movements.
            at = body_evidence.motion(window, verb)
            if at is not None:
                detail["pose_minus_word_s"] = round(at - onset, 3)
    return details


def voice_samples(instructions, replies):
    """Short distinctive excerpts can miss the six-word threshold for general prompt overlap.

    Only compare with the selected rhythm examples, excluding jokes.
    Return at most one excerpt per reply, for listening in context.
    """
    from loopy.prompts.character import SOUNDS

    selected = [_words(text) for _, text in SOUNDS if text in instructions]
    for reply in replies:
        if missing(reply["text"]):
            continue
        words = _words(reply["text"])
        best = None
        for sample in selected:
            hit = SequenceMatcher(None, words, sample).find_longest_match()
            if hit.size >= max(4, len(sample) // 2) and (not best or hit.size > best.size):
                best = hit
        if best:
            yield dict(t=reply["t"], phrase=" ".join(words[best.a : best.a + best.size]))


def measure(folder):
    settings = json.loads((folder / "session.json").read_text())
    instructions = settings.get("instructions") or "\n".join(
        part.get("text", "") for part in settings.get("systemInstruction", {}).get("parts", [])
    )
    rows = report.load(folder)
    source, lines = dialogue(folder, rows)
    samples = voices.read(folder / "loopy.wav")
    pose = []
    if (
        any("count to " in r["text"].casefold() for r in lines if r["kind"] == "said")
        and (folder / "pose.jsonl").exists()
    ):
        with (folder / "pose.jsonl").open() as track:
            pose = [json.loads(line) for line in track]
    replies = [r for r in lines if r["kind"] == "spoke"]
    locations = []
    name = re.sub(r"^\d+-", "", folder.name).casefold()
    packets = None
    if (name in JOURNEYS or name in ANSWER_WORDS) and (folder / "wire.jsonl").is_file():
        with (folder / "wire.jsonl").open() as wire:
            packets = [json.loads(line) for line in wire]
    if name in JOURNEYS:
        locations = list(journey(folder.name, lines, packets or ()))
    return dict(
        **levels(samples, voices.RATE),
        counts=paired_counts(rows, lines, samples, pose),
        locations=locations,
        answers=answer_segments(folder.name, lines, rows, packets) if source == "speaker" else [],
        source=source,
        replies=len(replies),
        missing=sum(missing(r["text"]) for r in replies),
        check=matches(instructions, lines),
        samples=list(voice_samples(instructions, replies)),
    )


def summary(scenes):
    levels = [s["active_dbfs"] for s in scenes if s["active_dbfs"] is not None]
    flags = [match for s in scenes for match in s["check"]]
    answers = [a for s in scenes for a in s["answers"]]
    hits = [a for a in answers if a["segment_s"] is not None]
    return dict(
        sources=Counter(s["source"] for s in scenes),
        answer_segments=dict(
            questions=len(answers),
            matched=len(hits),
            first_s=round(float(np.median([a["first_s"] for a in hits])), 3) if hits else None,
            segment_s=round(float(np.median([a["segment_s"] for a in hits])), 3) if hits else None,
        ),
        segments=sum(s["replies"] for s in scenes),
        missing=sum(s["missing"] for s in scenes),
        median_active_dbfs=round(float(np.median(levels)), 2) if levels else None,
        full_scale=sum(s["full_scale"] for s in scenes),
        prompt_matches=Counter(m["from_line"] for m in flags if m["source"] == "prompt"),
        sample_matches=sum(len(s["samples"]) for s in scenes),
        repeated=sum(m["source"] == "earlier_reply" for m in flags),
    )
