"""Short utterances with known timing and ambiguity checks."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..panel import audio
from .clauses import speech_scenes
from .prefix import build
from .scenes import Scene, place

WORDS = [
    ("yes", "Yes."),
    ("no", "No."),
    ("yes", "Yep."),
    ("no", "Nope."),
    ("yes", "Correct."),
    ("no", "Incorrect."),
    ("unsure", "Maybe."),
    ("unsure", "Perhaps."),
    ("curiosity", "Why?"),
    ("curiosity", "Where?"),
    ("wait", "Thursday."),
    ("wait", "Purple."),
    ("wait", "Four."),
    ("wait", "Rain."),
    ("wait", "Tuesday."),
    ("wait", "West."),
]


def fresh(driver, obs, *, early=False):
    """One chance when a short utterance and the word timestamp straddle a decision."""
    from body_gym.streaming_speech import audible_prefix

    age = float(obs.get("playback_turn_age", 0))
    body = driver.body
    if (
        not obs.get("playback_turn")
        or obs.get("playback_words_tail")
        or obs.get("playback_phrase") != 0
        or obs.get("playback_gesture_done")
        or obs.get("playback_previous_gesture")
        or len(obs.get("playback_words", "").split()) != 1
        or not 0 <= obs.get("playback_words_age", 1) < 0.24
        or not 0.38 <= age <= 1.44
        or obs.get("system2_directed")
        or obs.get("system2_first_observation")
        or obs["remaining"][0] > 0.03
        or driver.hold
        or body.hold_until > driver.now()
        or body.effect is not None
        or body.active_cue is not None
        or body.precise_request is not None
        or driver.now() - driver.extra.last_interruption < age
        or any(
            e.get("status") == "admitted" or e.get("late_read")
            for e in driver.events
            if e["t"] >= driver.tick - age * 50
        )
    ):
        return False
    wave = audible_prefix(obs)[-min(round(16000 * age), 7040) :]
    if early:
        from .perform import unfinished_word

        return (unfinished_word(obs) or closed(obs, obs)) and bool(
            np.max(abs(wave), initial=0) > 0.008
        )
    return bool(
        np.max(abs(wave[-3200:]), initial=0)
        <= 0.008
        < np.max(abs(wave[:-3200]), initial=0)
    )


def closed(before, now):
    """Require the same heard word, now punctuated, before accepting a late read."""
    import re

    if (
        not before.get("playback_turn")
        or now.get("playback_turn") != before["playback_turn"]
        or before.get("playback_phrase") != 0
        or now.get("playback_phrase") != 0
        or now.get("playback_words_tail")
        or now.get("playback_gesture_done")
        or now.get("playback_previous_gesture")
    ):
        return False
    prior = (before.get("playback_words") or "").strip()
    latest = (now.get("playback_words") or "").strip()
    match = re.fullmatch(r"([\w’'-]+)[.?!]", latest)
    return match is not None and prior in (match[1], latest)


def boundary(driver):
    """Spend at most one additional read on a short opening that just ended."""
    p = driver.extra
    b, t = driver.body, driver.now()
    if (
        driver.hold
        or b.hold_until > t
        or b.effect
        or b.active_cue
        or b.precise_request
        or b.pending_cue
        or b.directive_token
        or p.end > t + 0.03
        or t - p.hearing.last_room < 0.32
        or driver.tick <= driver.previous_tick
    ):
        return False
    obs = b.marked_playback.observation(t)
    turn = obs.get("playback_turn")
    age = obs.get("playback_turn_age", 0)
    words = obs.get("playback_words", "").strip()
    if (
        not turn
        or turn in driver.endings
        or obs.get("playback_phrase") != 0
        or obs.get("playback_previous_gesture")
        or obs.get("playback_words_tail")
        or obs.get("playback_gesture_done")
        or not 0.38 <= age <= 2.40
        or not 2 <= len(words.split()) <= 4
        or not words.endswith((".", "?", "!"))
        or not 0
        <= obs.get("playback_words_age", 1)
        < min(0.16, (driver.tick - driver.previous_tick) / 50 - 1e-6)
        or t - p.last_interruption < age
    ):
        return False
    driver.endings.add(turn)
    driver.next_boundary = driver.tick
    return True


def wake(driver):
    """Consult the audible marks only between predictions. At most once per turn."""
    from .perform import unfinished_word

    b = driver.body
    if (
        driver.hold
        or b.hold_until > driver.now()
        or b.effect
        or b.active_cue
        or b.precise_request
    ):
        return False
    o = b.marked_playback.observation(driver.now())
    age = o.get("playback_turn_age", 0.0)
    if (
        not 0.38 <= age <= 1.44
        or o.get("playback_phrase") != 0
        or o.get("playback_previous_gesture")
        or o.get("playback_gesture_done")
        or not unfinished_word(o)
        or driver.now() - driver.extra.last_interruption < age
        or o.get("playback_words_age", 1) > 0.14
        or o["playback_turn"] in driver.woken
    ):
        return False
    driver.woken.add(o["playback_turn"])
    return True


def confirm(driver, obs, event):
    """Let the writer keep running, dropping the proposal on change or timeout."""
    b = driver.body
    key = obs["playback_turn"], obs["playback_phrase"]
    end = event["t"] + 12
    initial = driver.tick
    rev = b.playback_revision
    while driver.tick < min(end, len(driver.scene.pair) // 320):
        current = b.marked_playback.observation(driver.now())
        if (
            driver.hold
            or b.hold_until > driver.now()
            or b.effect
            or b.active_cue
            or b.precise_request
            or b.pending_cue
            or b.playback_revision != rev
            or (current.get("playback_turn"), current.get("playback_phrase")) != key
            or current.get("playback_words_tail")
            or current.get("playback_gesture_done")
            or current.get("playback_words", "").strip()
            != obs["playback_words"].strip()
            or closed(obs, current)
            or (
                len(driver.extra.recent_rms) >= 3
                and min(driver.extra.recent_rms) > 0.006
            )
        ):
            break
        driver.advance(1)
    event.update(start=driver.tick, wait_ms=(driver.tick - initial) * 20)


VOICES = ("af_heart", "am_fenrir")
PARTS = (
    "Certainly.",
    "Absolutely.",
    "I agree with the idea.",
    "Not in a million years.",
)


def scripts():
    for j, v in enumerate(VOICES):
        for i, (goal, text) in enumerate(WORDS):
            yield f"word-{i:02d}-{j}", text + "|", v, goal, "word"
        for i, text in enumerate(PARTS):
            yield f"part-{i}-{j}", text + "|", v, "wait", "part"


def catalog(root):
    folder = root / "brief"
    for scene in speech_scenes(folder, len(VOICES) * (len(WORDS) + len(PARTS))):
        if scene.key.startswith("word-"):
            yield scene
    items = {r["id"]: r for r in json.loads((folder / "catalog.json").read_bytes())}
    for j in range(len(VOICES)):

        def part(i, voice=j):
            k = f"part-{i}-{voice}"
            return audio(dict(id=k, path=folder / (k + ".wav"))), items[k]["marks"]

        for i in (0, 1):
            first, marks = part(i)
            # Same audio and unpunctuated marks until the second utterance.
            cut = round(marks[0]["audio_received_s"] * 16000)
            if cut > len(first) or marks[0]["text"].strip() != PARTS[i][:-1]:
                raise ValueError("Unexpected first token")
            resume = ((cut + 319) // 320 + 30) * 320
            for k, target in enumerate(("nod", "shake")):
                tail, ends = part(k + 2)
                pair = np.zeros(
                    (((resume + len(tail) + 319) // 320 + 130) * 320, 2), np.float32
                )
                a = first[:cut].copy()
                a[-160:] *= np.linspace(1, 0, 160)
                place(pair, a, 0, 1)
                place(pair, tail, resume // 320, 1)
                shifted = [
                    dict(
                        m,
                        text=(" " if idx == 0 else "") + m["text"],
                        since_first_audio_s=m["since_first_audio_s"] + resume / 16000,
                        audio_received_s=m["audio_received_s"] + resume / 16000,
                    )
                    for idx, m in enumerate(ends)
                ]
                yield Scene(
                    f"gap-{i}-{j}-{k}",
                    pair,
                    [(0, resume + len(tail), [marks[0], *shifted])],
                    "own",
                    target,
                    direct_marks=True,
                    cue=shifted[0]["audio_received_s"],
                    onset=resume // 320,
                )


def interrupted(root):
    """Revoke each extra read that previously resulted in a short-answer gesture."""
    from .prefix import catalog as prefixes

    for panel, group in [("prefix", prefixes), ("brief", catalog)]:
        for scene in group(root):
            if not scene.key.startswith(("word-", "simple-00-", "simple-01-")):
                continue
            row = json.loads(
                (root / panel / "late" / (scene.key + ".json")).read_bytes()
            )
            admitted = [
                e
                for e in row["events"]
                if e.get("late_read")
                and e["status"] == "admitted"
                and e["action"].get("playback_gesture")
            ]
            if not admitted:
                continue
            at = admitted[0]["t"] + 3
            if at >= admitted[0]["start"]:
                raise ValueError("Must intervene before the proposed action")
            x = scene.pair.copy()
            x[at * 320 :, 1] = 0
            yield replace(scene, key=scene.key + "-cut", role="cut", cut=at, pair=x)
            yield replace(
                scene, key=scene.key + "-hold", role="hold", hold=(at, len(x) // 320)
            )


def word_stops(root, arm="word"):
    """Replay accepted isolated gestures, revoking on both sides of admission."""
    scenes = (scene for scene in catalog(root) if scene.key.startswith("word-"))
    yield from stop_cases(root, arm, "brief", scenes, "late_read")


def stop_cases(root, arm, source, scenes, flag):
    for scene in scenes:
        log = json.loads((root / source / arm / (scene.key + ".json")).read_bytes())
        for act in log["events"]:
            if not (
                act.get(flag)
                and act["status"] == "admitted"
                and act["action"].get("playback_gesture")
            ):
                continue
            samples = {"pending": act["t"] + 3, "moving": act["start"] + 19}
            if act.get("wait_ms", 0) >= 40:
                samples["waiting"] = act["t"] + log["delay"] + 1
            for phase, at in samples.items():
                for kind in ("cut", "hold"):
                    x = scene.pair.copy()
                    if kind == "cut":
                        x[at * 320 :, 1] = 0
                    yield replace(
                        scene,
                        pair=x,
                        key=f"{scene.key}-{phase}-{kind}",
                        role=kind,
                        onset=at,
                        cut=at if kind == "cut" else None,
                        hold=(at, len(x) // 320 + 1) if kind == "hold" else None,
                    )
            break


def measure_words(root, arm="word"):
    return measure_stops(root, arm, "brief", "word-stops", word_stops(root, arm))


def measure_stops(root, arm, source, panel, cases):
    results = []
    for s in cases:
        trial = root / panel / arm / s.key
        key, phase, kind = s.key.rsplit("-", 2)
        item = json.loads(trial.with_suffix(".json").read_bytes())
        at = s.onset
        with (
            np.load(root / source / arm / (key + ".npz")) as full,
            np.load(trial.with_suffix(".npz")) as stopped,
        ):
            u = stopped["commands"]
            results.append(
                dict(
                    id=key,
                    phase=phase,
                    kind=kind,
                    at=at,
                    same_prefix=bool(np.array_equal(u[:at], full["commands"][:at])),
                    drift=float(abs(u[at:] - u[at - 1]).max()),
                    accepted=sum(
                        e["status"] == "admitted" and e["start"] >= at
                        for e in item["events"]
                    ),
                    rejected=sum(e["status"] == "rejected" for e in item["events"]),
                )
            )
    return results


def audit_words(root, arm="word"):
    results = measure_words(root, arm)
    name = "word-stops.json" if arm == "word" else f"word-stops-{arm}.json"
    (root / name).write_text(json.dumps(results, indent=2))
    print(
        len(results),
        sum(
            r["same_prefix"]
            and r["drift"] < 1e-6
            and not r["accepted"]
            and not r["rejected"]
            for r in results
        ),
    )


def audit(root, arm="late"):
    checks = []
    path = root / "brief-stops" / arm
    for s in interrupted(root):
        item = json.loads((path / (s.key + ".json")).read_bytes())
        at = s.cut if s.cut is not None else s.hold[0]
        prefix = s.key.rsplit("-", 1)[0]
        base = root / ("prefix" if prefix.startswith("simple") else "brief") / arm
        with (
            np.load(base / (prefix + ".npz")) as a,
            np.load(path / (s.key + ".npz")) as b,
        ):
            track = b["commands"]
            same = bool(np.array_equal(track[:at], a["commands"][:at]))
            drift = float(np.max(abs(track[at:] - track[at - 1])))
        events = item["events"]
        checks.append(
            dict(
                id=s.key,
                same_prefix=same,
                drift=drift,
                in_flight=any(
                    e["t"] < at < e["start"] and e.get("late_read") for e in events
                ),
                admitted=sum(
                    e["start"] >= at and e["status"] == "admitted" for e in events
                ),
            )
        )
    filename = "brief-stops.json" if arm == "late" else f"brief-stops-{arm}.json"
    (root / filename).write_text(json.dumps(checks, indent=2))
    print(
        len(checks),
        sum(
            r["same_prefix"]
            and r["in_flight"]
            and r["admitted"] == 0
            and r["drift"] < 1e-6
            for r in checks
        ),
    )


if __name__ == "__main__" and "--words" in sys.argv:
    audit_words(Path(sys.argv[1]), *sys.argv[3:])
elif __name__ == "__main__" and "--audit" in sys.argv:
    audit(Path(sys.argv[1]), "closed" if "--closed" in sys.argv else "late")
elif __name__ == "__main__":
    build(Path(sys.argv[1]), "brief", scripts)
