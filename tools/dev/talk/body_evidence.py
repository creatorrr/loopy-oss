"""Match a narrow set of scripted wishes to the actual simulator writer and measured pose.

This is independent of the tool scorer. It measures onset, not completion,
accuracy of the final position, repeated cycles or character.
"""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from loopy.contracts.performance import FREEZES

DANCE = {"groove", "headbang", "copy_rhythm", "sway", "little_giant", "torso_twist", "level_up"}
# Trace columns are time, roll, pitch, yaw, torso, ears, xyz. Positive yaw is left.
AXIS = {
    "nod": 2,
    "shake": 3,
    "look_left": 3,
    "look_right": 3,
    "look_up": 2,
    "look_down": 2,
    "tilt_left": 1,
    "tilt_right": 1,
}
SIDE = {"look_left": 1, "look_right": -1, "look_up": -1, "look_down": 1}
OPPOSITE = {
    f"{action}_{side}": f"{action}_{other}"
    for action, a, b in (("look", "left", "right"), ("look", "up", "down"), ("tilt", "left", "right"))
    for side, other in ((a, b), (b, a))
}


def simple(want):
    """Only explicit movement labels. Don't infer the requested action from the model call."""
    if want in {"dance/perform", "perform/dance"}:
        return "dance"
    if match := re.match(r"move\(movement=(\w+)[ )]", want):
        return match[1] if match[1] in AXIS else None
    return None


def movement(event):
    name = event["movement"].split()[0]
    if name in ("look", "tilt") and event.get("about") in ("left", "right", "up", "down"):
        return f"{name}_{event['about']}"
    return "dance" if name in DANCE else name


def replaces(verb, wants):
    """A new look replaces the previous look. A nod can follow it in the same phrase.

    A separately requested open movement (e.g. "do that three times")
    may legally repeat the last movement. Stop counting at that request.
    """
    return any(
        w == "still"
        or w in {"move", "perform", "move/perform", "perform/move"}
        or w.startswith("body_action(action=stop")
        or (other := simple(w)) is not None
        and other.partition("_")[0] == verb.partition("_")[0]
        for w in wants or ()
    )


def handled_locally(rows, asked, tool):
    """A cloud receipt is allowed to say that the body was there first.

    Only when the writer confirms a matching start. Don't confuse a refusal
    or unrelated movement with a response.
    """
    names = {simple(w) for w in asked["wants"] if tool in w} - {None}
    if not names:
        return None
    for result in reversed(rows):
        if result["t"] <= asked["t"]:
            break
        if (
            result["kind"] == "answer"
            and result["tool"] == tool
            and result["output"].get("status") == "already_handled"
            and any(
                r["kind"] == "body"
                and r["phase"] == "start"
                and r["source"] != "autonomous"
                and asked["t"] <= r["t"]
                and movement(r) in names
                for r in rows
            )
        ):
            return result["t"]
    return None


def motion(samples, verb):
    """First measured change since the last sample before the writer start."""
    if len(samples) < 2:
        return None
    if verb in ("dance", "jump"):
        # Include a dance with quiet ears, or a translation with quiet angles.
        change = np.max(np.abs(samples[:, 1:7] - samples[0, 1:7]), axis=1)
        if samples.shape[1] > 7:
            change = np.maximum(change, 1000 * np.max(np.abs(samples[:, 7:10] - samples[0, 7:10]), axis=1))
    else:
        axis = AXIS[verb]
        delta = samples[:, axis] - samples[0, axis]
        change = SIDE[verb] * delta if verb in SIDE else np.abs(delta)
    hits = np.flatnonzero(change >= 2.0)
    return float(samples[hits[0], 0]) if len(hits) else None


def evidence(rows, results, pose):
    """One credit per writer id. A side conversation cannot take a request away.

    A replacement or a stop *can*. Report unverified calls and extra
    starts too, leaving the tool scorer's original result intact.
    """
    pose = np.asarray(pose, dtype=float)
    times = pose[:, 0] if len(pose) else np.empty(0)
    lines = {r["n"]: r for r in rows if r["kind"] == "said"}
    starts = sorted(
        (r for r in rows if r["kind"] == "body" and r["phase"] == "start" and r["source"] != "autonomous"),
        key=lambda r: r["t"],
    )
    ends = {r["id"]: r for r in rows if r["kind"] == "body" and r["phase"] != "start"}
    seen, details = set(), []
    for result in results:
        verb = simple(result["want"])
        if verb is None:
            continue
        said = lines[result["n"]]
        end = said["end"]
        until = min(
            [end + said["within"]]
            + [r["t"] for r in lines.values() if r["t"] > said["t"] and replaces(verb, r.get("wants"))]
        )
        wishes = [s for s in starts if s["id"] not in seen and said["t"] < s["t"] < until and movement(s) == verb]
        detail = dict(n=said["n"], verb=verb, tool=result["outcome"], writer_s=None, measured_s=None, extra_starts=0)
        # A wrong turn can interrupt a correct local one. The overall
        # displacement may even cross the threshold before it does.
        detail["opposite_s"] = [
            round(s["t"] - end, 3) for s in starts if said["t"] < s["t"] < until and movement(s) == OPPOSITE.get(verb)
        ]
        # A tilt and a turn to the same side can start on one request.
        # Count only the gap after the line and before the next visitor.
        # Keep compound instructions available for separate review.
        detail["other_axis_s"] = []
        if verb in OPPOSITE and len(said.get("wants") or ()) == 1:
            gap = min([until] + [r["t"] for r in lines.values() if r["t"] > said["t"]])
            detail["other_axis_s"] = [
                round(s["t"] - end, 3)
                for s in starts
                if end <= s["t"] < gap and (other := movement(s)) in OPPOSITE and AXIS[other] != AXIS[verb]
            ]
        details.append(detail)
        for s in wishes:
            seen.add(s["id"])
            if detail["writer_s"] is None:
                detail["writer_s"] = round(s["t"] - end, 3)
            else:
                detail["extra_starts"] += 1
            # End before the next writer takes over. Allow the simulated
            # servos to follow the commanded pose for up to 0.4 s after an end.
            stop = min(
                until,
                ends.get(s["id"], {}).get("t", until) + 0.4,
                next((r["t"] for r in starts if r["t"] > s["t"]), until),
            )
            begin = np.searchsorted(times, s["t"]) - 1
            if begin < 0 or s["t"] - times[begin] > 0.3:
                continue
            at = motion(pose[begin : np.searchsorted(times, stop)], verb)
            if at is not None and detail["measured_s"] is None:
                detail["measured_s"] = round(at - end, 3)
    return details


def measure(folder):
    from . import report

    folder = Path(folder)
    with (folder / "pose.jsonl").open() as samples:
        rows = report.load(folder)
        results = json.loads((folder / "outcomes.json").read_text())
        pose = [json.loads(line) for line in samples]
    return evidence(rows, results, pose) + stops(rows, results, pose)


def stops(rows, results, pose):
    """Keep the existing 3 degree criterion, requiring an observed 1.5 s window.

    Did a writer actually own a live request at speech onset? Was it moving?
    Score from the end of the stop cue, up to the next scripted line. This
    avoids treating a short trace, or a later unrelated pause, as a stop.
    """
    lines = [r for r in rows if r["kind"] == "said"]
    body = [r for r in rows if r["kind"] == "body" and r["source"] != "autonomous"]
    ends = {r["id"]: r for r in body if r["phase"] != "start"}
    trace = np.asarray(pose, dtype=float)
    times = trace[:, 0] if len(trace) else np.empty(0)

    def excursion(start, end):
        window = trace[np.searchsorted(times, start) : np.searchsorted(times, end, side="right")]
        if (
            len(window) < 4
            or window[0, 0] - start > 0.2
            or end - window[-1, 0] > 0.2
            or np.diff(window[:, 0]).max() > 0.3
        ):
            return None
        return float(np.ptp(window[:, 1:5], axis=0).max())

    details = []
    for result in results:
        if result["want"] != "still":
            continue
        line = next(r for r in lines if r["n"] == result["n"])
        start, end = line["t"], line["end"]
        until = min((r["t"] for r in lines if r["t"] > start), default=float("inf"))
        active = [
            r for r in body if r["phase"] == "start" and r["t"] <= start < ends.get(r["id"], {}).get("t", float("inf"))
        ]
        before = excursion(start - 1.5, start)
        quiet = next(
            (
                round(float(delay), 2)
                for delay in np.arange(0, line["within"] + 0.001, 0.1)
                if end + delay + 1.5 <= until
                and (change := excursion(end + delay, end + delay + 1.5)) is not None
                and change < 3
            ),
            None,
        )
        started = [movement(r) for r in body if r["phase"] == "start" and end < r["t"] < until]
        details.append(
            dict(
                n=line["n"],
                verb="still",
                tool=result["outcome"],
                active=[movement(r) for r in active],
                moving=before >= 3 if before is not None else None,
                still_s=quiet,
                holds=[name for name in started if name in FREEZES],
                restarted=[name for name in started if name not in FREEZES],
            )
        )
    return details


def summary(details):
    stop = [d for d in details if d["verb"] == "still"]
    details = [d for d in details if d["verb"] != "still"]
    times = [d["measured_s"] for d in details if d["measured_s"] is not None]
    return dict(
        stop_requests=len(stop),
        active_at_stop=sum(bool(d["active"]) for d in stop),
        moving_at_stop=sum(d["moving"] is True for d in stop),
        still_on_time=sum(d["still_s"] is not None for d in stop),
        stopped_moving=sum(d["moving"] is True and d["still_s"] is not None for d in stop),
        starts_after_stop=sum(len(d["restarted"]) for d in stop),
        requests=len(details),
        starts=sum(d["writer_s"] is not None for d in details),
        measured=len(times),
        median_s=round(float(np.median(times)), 3) if times else None,
        extra_starts=sum(d["extra_starts"] for d in details),
        opposite_starts=sum(len(d["opposite_s"]) for d in details),
        other_axis_starts=sum(len(d["other_axis_s"]) for d in details),
        by_tool=Counter(d["tool"] for d in details if d["measured_s"] is not None),
        done_unverified=sum(d["tool"] == "done" and d["measured_s"] is None for d in details),
    )
