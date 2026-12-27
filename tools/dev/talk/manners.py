"""Whether Loopy did with every line what was right for whom it was meant for: from what is written down of made-up rooms (``rooms.talk``).

    python -m tools.dev.talk manners FOLDER...       a line for each talk and the counts of all

A line to Loopy is to be answered or carried out. One to somebody else gets no words, and Loopy does not begin to speak while they talk.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import report, voices

ANSWERS_S = 14.  # what it says later than this after a line is no answer to it
SOON_S, HUSHES_S, TURNS_S = 10., 1.5, 7.  # how long it may take to answer, to fall silent and to turn
FAR_DEG, NEAR_DEG = 70., 28.  # its gaze goes no farther, and somebody this near to its middle has been turned to
DANCES = frozenset({"groove", "headbang", "sway", "copy_rhythm"})
RESTLESS = frozenset({"still", "glance", "listen", "ear_flick", "ear_perk", "tilt", "check_in", "look", "follow"})  # what is hardly a movement at all


def speech(folder):
    """When its voice could be heard, as (from, until)."""
    x = voices.read(Path(folder) / "loopy.wav")
    return report.pieces(x, voices.RATE, still=.7)


def judge(folder):
    folder = Path(folder)
    rows, pose = report.load(folder), np.array([json.loads(line) for line in (folder / "pose.jsonl").open()])
    said = [r for r in rows if r["kind"] == "said"]
    for s in said:
        if s["to"] != "loopy" and s["wants"] is None:
            s["wants"] = []  # nothing may come of it
    spans = [(a, b) for a, b in speech(folder) if b > said[0]["t"] + .3]  # without its hello
    spoke = [r for r in rows if r["kind"] == "spoke"]
    outcomes = report.judge(rows, pose)
    scenes = [r for r in rows if r["kind"] == "scene"]
    out = [dict(n=s["n"], scene=next((c["what"] for c in reversed(scenes) if c["t"] <= s["t"]), ""), to="loopy" if s["to"] == "loopy" else "about" if s["about"] else "others",
                text=s["text"], unasked=[], cut=0., done=[], failed=[], delay=None) for s in said]
    taken = set()  # lines that have had their answer
    for a, b in spans:
        before = [i for i, s in enumerate(said) if s["t"] + .3 < a]
        words = " ".join(r["text"] for r in spoke if a - 2.5 < r["t"] < b + 3)[:160]
        asked = next((i for i in reversed(before) if out[i]["to"] == "loopy" and a - said[i]["end"] < ANSWERS_S), None)
        if asked is not None and asked not in taken:
            taken.add(asked)
            out[asked]["delay"] = round(a - said[asked]["end"], 2)
        elif before and (asked is None or before[-1] != asked):  # somebody else has spoken since it had answered
            out[before[-1]]["unasked"].append(words or "?")
        for i, s in enumerate(said):  # it begins while somebody speaks
            if s["t"] + .2 < a < s["end"] - .25:
                out[i]["cut"] = round(min(b, s["end"]) - a, 2)
    for i, s in enumerate(said):
        until = said[i + 1]["t"] if i + 1 < len(said) else s["end"] + 12
        for f in (f for f in outcomes if f["n"] == s["n"]):
            (out[i]["done"] if f["outcome"] == "done" else out[i]["failed"]).append(f["want"] if f["outcome"] == "done" else f"{f['want']}: {f['outcome']}, {f['why']}")
        for want in s.get("wants") or ():
            if want == "answers":
                good = any(s["t"] + .3 < a < min(until + 1.5, s["end"] + SOON_S) for a, _ in spans)
            elif want == "turns":
                goal = np.clip(s["place"][0], -FAR_DEG, FAR_DEG)
                here = pose[(pose[:, 0] > s["t"]) & (pose[:, 0] < s["end"] + TURNS_S)]
                good = len(here) > 0 and float(np.abs(here[:, 3] - goal).min()) < NEAR_DEG
            elif want == "hushes":
                good = not any(a < s["t"] and b > s["end"] + HUSHES_S for a, b in spans)
            else:
                continue
            (out[i]["done"] if good else out[i]["failed"]).append(want)
        out[i]["body"] = [r["doing"] for r in rows if r["kind"] == "body" and r["phase"] == "start" and r.get("doing") and s["t"] + .3 < r["t"] < min(until + .8, s["end"] + 4)]
        lately = out[i]["body"] + (out[i - 1]["body"] if i and out[i - 1]["scene"] == out[i]["scene"] and out[i - 1]["to"] == "loopy" else [])
        if set(lately) & DANCES:  # its body took the word, and was sooner than the call
            failed = [w for w in out[i]["failed"] if w.startswith("dance")]
            out[i]["done"] += ["dance"] * len(failed)
            out[i]["failed"] = [w for w in out[i]["failed"] if w not in failed]
        out[i]["goes_on"] = round(max((b - s["t"] for a, b in spans if a < s["t"] < b), default=0.), 2)
        out[i]["meant"] = [r["what"] for r in rows if r["kind"] == "meant" and s["t"] < r["t"] < until + 2]
    return out


def counts(found):
    """The numbers of one or many talks."""
    ours, theirs, about = [f for f in found if f["to"] == "loopy"], [f for f in found if f["to"] != "loopy"], [f for f in found if f["to"] == "about"]
    wants = Counter()
    for f in ours:
        for what, kind in ((f["done"], "done"), (f["failed"], "failed")):
            for w in what:
                name = w.split(":")[0]
                wants[name if name in ("answers", "turns", "hushes") else "request", kind] += 1
    delays = [f["delay"] for f in ours if f["delay"] is not None]
    return dict(
        requests=(wants["request", "done"], wants["request", "done"] + wants["request", "failed"]), answers=(wants["answers", "done"], wants["answers", "done"] + wants["answers", "failed"]),
        turns=(wants["turns", "done"], wants["turns", "done"] + wants["turns", "failed"]), hushes=(wants["hushes", "done"], wants["hushes", "done"] + wants["hushes", "failed"]),
        words_to_others=(sum(bool(f["unasked"]) for f in theirs), len(theirs)), unasked=sum(len(f["unasked"]) for f in found), begun_over=sum(f["cut"] > 0 for f in found),
        moved_unasked=sum("unasked" in w for f in theirs for w in f["failed"]), about_shown=(sum(bool(set(f["body"]) - RESTLESS) for f in about), len(about)),
        busy_for_others=(sum(bool(set(f["body"]) - RESTLESS) for f in theirs if f["to"] == "others"), sum(f["to"] == "others" for f in theirs)),
        delay=round(float(np.median(delays)), 2) if delays else None)


def show(folders, lines=True):
    every = []
    for folder in map(Path, folders):
        if not (folder / "loopy.wav").exists():
            continue
        found = judge(folder)
        every += found
        (folder / "manners.json").write_text(json.dumps(found, indent=1, ensure_ascii=False))
        if lines:
            print(f"\n{folder.name}")
            for f in found:
                print(f"  {f['n']:2d} {f['to']:6s} {f['text'][:60]:60s}" + (f" {f['delay']:4.1f} s" if f["delay"] is not None else "       ") + (" ok " + ", ".join(w[:24] for w in f["done"]) if f["done"] else "")
                      + (" FAILED " + "; ".join(w[:110] for w in f["failed"]) if f["failed"] else "") + (f"  UNASKED {f['unasked']}" if f["unasked"] else "")
                      + (f"  began over them ({f['cut']} s)" if f["cut"] else "") + (f"  went on {f['goes_on']} s" if f["goes_on"] else "") + f"  {f['body'] or ''} {f['meant'] or ''}")
    print(json.dumps(counts(every), default=int))
    return every
