"""Combine recording-level outcomes and canonical motor regression gates."""

import argparse
import json
from pathlib import Path

import numpy as np


def clock_ceiling(corpus, split, latency_s, *, teacher_travel=False, deadline_s=0.6):
    from .event_rewards import SEMANTIC, gestures

    delay = int(np.ceil(50 * latency_s))
    deadline = int(np.floor(deadline_s * 50))
    cadence = max(12, delay + 1)
    counts = {}
    for p in sorted((corpus / split).glob("*-own/episode.json")):
        meta = json.loads(p.read_bytes())
        teacher = json.loads((p.parent / "teacher.json").read_bytes())
        cue = teacher["audio"][0]
        if cue["act"] not in ("yes", "no", "unsure"):
            continue
        cell = counts.setdefault(cue["act"], [0, 0])
        cell[1] += 1
        if cue["word_end"] is None:
            continue
        # Optimistic first decision that has the whole word in the scheduled
        # playback prefix. A later decision can beat an anticipatory movement.
        t = cue["word_end"]
        earliest = int(np.ceil((t - meta["preview"]) / cadence)) * cadence + delay
        if teacher_travel:
            kind = SEMANTIC[cue["act"]]
            recipe = "uncertain" if kind == "retreat" else kind
            issued = next(
                (d["tick"] for d in teacher["decisions"] if d["kind"] == recipe), None
            )
            start = cue["at"]
            stop = max(cue["end"] + 80, t + 150)
            motion = np.load(p.parent / "measured.npy", mmap_mode="r")
            onset = next(
                (
                    offset
                    for name, offset in gestures(motion[max(0, start - 1) : stop])
                    if name == kind
                ),
                None,
            )
            if issued is None or onset is None:
                continue
            earliest += max(0, start + onset - issued)
        cell[0] += earliest <= t + deadline
    return counts


def report(speech, legacy):
    s = json.loads(speech.read_text())
    summary = s["summary"]
    motor = json.loads(legacy.read_text())
    if s["split"] != motor.get("split", "test"):
        raise ValueError("different speech and motor splits")
    rows = motor["rollouts"]["records"]
    tilts = [r for r in rows if r["task"] == "tilt"]
    hits = [r for r in tilts if r.get("reached_80pct") is True]
    trajectories = [r for r in rows if r.get("matched_motion") is not None]
    count = sum(r["matched_motion"] for r in trajectories)
    own = {}
    for act in ("yes", "no", "unsure"):
        cases = [r for r in s["rows"] if r["condition"] == "own" and r["act"] == act]
        completed = [r for r in cases if r["success"]]
        latencies = [r["latency_s"] for r in completed if r["latency_s"] is not None]
        own[act] = dict(
            episodes=len(cases),
            correct_gesture=len(completed),
            early=sum(t < 0 for t in latencies),
            on_time=sum(0 <= t <= 0.6 for t in latencies),
            late=sum(t > 0.6 for t in latencies),
            unaligned=len(completed) - len(latencies),
            no_admitted_motion=sum(not r["admissions"].get("accepted") for r in cases)
            if s["mode"] == "model" and all("admissions" in r for r in cases)
            else None,
        )
    return dict(
        speech=summary,
        own_gestures=own,
        admissions=s.get("admissions"),
        tilts=[len(hits), len(tilts)],
        tilts_with_measurable_travel=sum("reached_80pct" in r for r in tilts),
        trajectories=[count, len(trajectories)],
        passes=bool(
            summary["speech_pass"]
            and len(hits) == 6
            and len(tilts) == 6
            and count >= 22
            and len(trajectories) == 90
        ),
    )


def accompaniment(run, corpus):
    """Secondary outcomes for correct gestures beginning after an aligned cue."""
    counts = {}
    for act in ("yes", "no", "unsure"):
        rows = [r for r in run["rows"] if r["act"] == act and r["condition"] == "own"]
        scored = [
            r
            for r in rows
            if r["success"] and r["latency_s"] is not None and r["latency_s"] >= 0
        ]
        before_end = 0
        near_end = 0
        for row in scored:
            end = row.get("utterance_end_tick")
            if end is None:
                teacher = corpus / run["split"] / row["key"] / "teacher.json"
                end = json.loads(teacher.read_bytes())["audio"][0]["end"]
            before_end += row["onset_tick"] < end
            near_end += row["onset_tick"] <= end + 15
        counts[act] = dict(
            recordings=len(rows),
            correct_shape=sum(r["success"] for r in rows),
            by_deadline_s={
                str(t): sum(r["latency_s"] <= t for r in scored)
                for t in (0.6, 0.8, 1.0, 1.2)
            },
            began_during_own_playback=before_end,
            began_by_playback_end_plus_300ms=near_end,
        )
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("speech", "legacy", "corpus", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    card = report(args.speech, args.legacy)
    run = json.loads(args.speech.read_text())
    card["accompaniment"] = accompaniment(run, args.corpus)
    if run.get("worker_timings"):
        card["worker_timings"] = run["worker_timings"]
    else:
        card["optimistic_timing_ceiling"] = clock_ceiling(
            args.corpus, run["split"], run["latency_s"]
        )
        card["timing_with_teacher_travel"] = clock_ceiling(
            args.corpus, run["split"], run["latency_s"], teacher_travel=True
        )
    args.out.write_text(json.dumps(card, indent=2))
    print(card)
