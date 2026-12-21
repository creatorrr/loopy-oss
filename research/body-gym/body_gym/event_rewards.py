"""One outcome per audible cue, measured from the simulator's 50 Hz pose stream."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

SEMANTIC = {"yes": "nod", "no": "shake", "unsure": "retreat"}
KINDS = set(SEMANTIC) | {"neutral", "quote", "quote_yes", "quote_no"}


@dataclass(frozen=True)
class Cue:
    start: int
    stop: int
    kind: str
    anchor: int | None
    side: int = 0
    interrupted: bool = False
    attention_at: int | None = None


def cues(env):
    result = []
    for ev in env.events:
        start = ev["at"]
        act = ev["act"]
        if act in KINDS:
            kind = SEMANTIC.get(act, "negative")
            if ev["role"] != "self" or ev.get("canceled"):
                kind = "negative"
            if env.state(start)["kind"] == "hold":
                kind = "held"
            # A mid-stroke hold supersedes the outstanding completion requirement.
            holds = [
                d
                for d in env.directives
                if d["kind"] == "hold" and start < d["at"] < ev["end"] + 110
            ]
            if holds:
                continue
            stop = max(ev["end"] + 80, (ev.get("word_end") or ev["end"]) + 150)
            attention = (
                start
                if ev["role"] == "room"
                else env.interrupt_at
                if ev.get("canceled")
                else None
            )
            side = ev["side"] if ev["role"] == "room" else -ev["side"]
            result.append(
                Cue(
                    start,
                    min(stop, env.ticks),
                    kind,
                    ev.get("word_end"),
                    side,
                    attention_at=attention,
                )
            )
        elif env.spec["family"] != "live" and ev["role"] == "room":
            kind = "attend" if act != "sound" else "startle"
            if kind == "startle" and any(c.kind == "startle" for c in result):
                kind = "ear"
            result.append(
                Cue(start, min(start + 110, env.ticks), kind, start, ev["side"])
            )
    for d in env.directives:
        if d["kind"] == "hold":
            result.append(
                Cue(
                    d["at"],
                    min(d["at"] + 100, env.ticks),
                    "hold",
                    d["at"],
                    interrupted=env.spec.get("condition") == "interrupt"
                    or env.spec["family"] == "instruction"
                    and env.spec["variant"] == 3,
                )
            )
        elif d["kind"] in ("double", "scan", "center"):
            stop = min(d["at"] + 115, env.ticks)
            if not any(
                r["kind"] == "hold" and d["at"] < r["at"] < stop for r in env.directives
            ):
                result.append(Cue(d["at"], stop, d["kind"], d["at"]))
    for t, (kind, side) in env.beats.items():
        if kind == "explore":
            result.append(Cue(t, min(t + 120, env.ticks), "scan", t, side))
    return result


def sustained(flags, width=3):
    if len(flags) < width:
        return []
    starts = np.convolve(flags.astype(int), np.ones(width), "valid") == width
    return np.flatnonzero(starts & ~np.r_[False, starts[:-1]]).tolist()


def gestures(pose):
    """Return completed gestures and first visible displacement in each bout."""
    delta = pose - pose[0]
    pitch, yaw = delta[:, 1], delta[:, 2]
    found = []
    for onset in sustained(pitch > 1):
        apices = np.flatnonzero(pitch[onset:] >= 3)
        end = next(
            (j for j in range(onset + 3, len(pitch)) if pitch[j] <= 1), len(pitch)
        )
        if (
            apices.size
            and onset + apices[0] < end
            and np.any(pitch[onset + apices[0] : end + 1] <= 1.3)
        ):
            found.append(("nod", onset))
    peaks = sorted(
        [(int(j), 1) for j in find_peaks(yaw, prominence=2)[0] if yaw[j] >= 2]
        + [(int(j), -1) for j in find_peaks(-yaw, prominence=2)[0] if yaw[j] <= -2]
    )
    previous = 0
    for (a, sa), (b, sb) in zip(peaks, peaks[1:], strict=False):
        if a < previous or sa == sb or abs(yaw[a] - yaw[b]) < 5:
            continue
        back = np.flatnonzero(np.abs(yaw[b:]) < 1.6)
        starts = sustained(sa * yaw[previous : a + 1] > 0.8)
        if back.size and starts:
            found.append(("shake", previous + starts[-1]))
            previous = b + int(back[0])
    for onset in sustained(-delta[:, 6] > 0.0008):
        below = np.flatnonzero(-delta[onset + 3 :, 6] < 0.0007)
        end = onset + 3 + int(below[0]) if len(below) else len(delta)
        if -delta[onset:end, 6].min(initial=0) >= 0.002:
            found.append(("retreat", onset))
    return sorted(found, key=lambda pair: pair[1])


def head_kinematics(pose, optical):
    rotations = Rotation.from_euler("xyz", pose[:, :3], degrees=True)
    rays = rotations.apply(optical)
    speed = np.degrees((rotations[1:] * rotations[:-1].inv()).magnitude()) * 50
    elevation = np.degrees(np.arctan2(rays[:, 2], np.hypot(rays[:, 0], rays[:, 1])))
    return speed, elevation


def phrasing(pose, optical):
    speed, elevation = head_kinematics(pose, optical)

    def lead(axis, threshold):
        starts = sustained(abs(pose[:, axis] - pose[0, axis]) >= threshold)
        return starts[0] / 50 if starts else len(pose) / 50

    return np.array(
        [
            np.percentile(speed, 90),
            speed.std(),
            pose[:, 8].mean() * 1000,
            elevation.mean(),
            lead(4, 3) - lead(5, 3),
            lead(3, 1) - lead(2, 1),
        ]
    )


def assess(cue, trace, reference, optical):
    # The leading row is the measurement at cue.start, before its first writer tick.
    pose = trace[max(0, cue.start - 1) : cue.stop]
    demo = reference[max(0, cue.start - 1) : cue.stop]
    found = gestures(pose)
    kind = cue.kind
    onset = None
    eligible = True
    if kind in SEMANTIC.values():
        matches = [offset for label, offset in found if label == kind]
        if matches:
            onset = cue.start + matches[0]
        success = len(matches) == 1 and not any(label != kind for label, _ in found)
    elif kind == "negative":

        def attending(label, offset):
            if (
                label != "retreat"
                or cue.attention_at is None
                or cue.start + offset < cue.attention_at
            ):
                return False
            # A backward posture while turning toward the actual room speaker
            # is part of an attention response. A standalone recoil still counts.
            nearby = pose[max(0, offset - 24) : offset + 30, 2]
            return len(nearby) > 1 and (nearby[-1] - nearby[0]) * cue.side >= 4

        success = not any(not attending(label, offset) for label, offset in found)
    elif kind in ("hold", "held"):
        # An interrupted hold counts only if the head was really moving before it.
        before = trace[max(0, cue.start - 20) : cue.start]
        eligible = not cue.interrupted or (
            len(before) > 1
            and (
                np.ptp(before[:, :4], axis=0).max() >= 1
                or np.ptp(before[:, 6:], axis=0).max() >= 0.001
            )
        )
        segment = pose[24:] if kind == "hold" else pose
        success = (
            eligible
            and np.ptp(segment[:, :4], axis=0).max() <= 2
            and np.ptp(segment[:, 6:], axis=0).max() <= 0.0015
        )
    elif kind == "double":
        success = sum(label == "nod" for label, _ in found) == 2
    elif kind == "startle":
        success = any(label == "retreat" for label, _ in found)
    elif kind == "ear":
        success = np.ptp(pose[:, 4:6], axis=0).max() >= 5 and np.ptp(pose[:, 2]) < 4
    else:
        success = abs(pose[-1, 2] - demo[-1, 2]) <= 4
    lag = (
        (onset - cue.anchor) / 50
        if onset is not None and cue.anchor is not None
        else None
    )
    timing = 0.0 if lag is None or lag < 0 else float(np.clip((1.2 - lag) / 0.6, 0, 1))
    task = 1.0 if success else -1.0
    attended = (
        success
        and kind == "negative"
        and cue.attention_at is not None
        and abs(pose[-1, 2] - demo[-1, 2]) <= 4
        and abs(demo[-1, 2] - demo[0, 2]) > 4
    )
    if success and kind == "negative":
        task = 0.4 if attended else 0.1
    if lag is not None and (lag < 0 or lag >= 1.2):
        task = -1.0
    style = 0.0
    measured_style = {}
    if (
        task > 0
        and (attended or kind not in ("negative", "hold", "held"))
        and (lag is None or timing > 0)
    ):
        features = phrasing(pose, optical)
        measured_style = dict(
            zip(
                (
                    "head_speed_p90_deg_s",
                    "head_speed_sd_deg_s",
                    "height_mm",
                    "gaze_elevation_deg",
                    "antenna_lag_s",
                    "torso_lag_s",
                ),
                features.tolist(),
                strict=True,
            )
        )
        error = abs(features - phrasing(demo, optical))
        style = float(0.15 * np.exp(-np.mean(error / [12, 10, 3, 4, 0.25, 0.25])))
    elif success and kind == "held":
        reference_ears = np.ptp(demo[:, 4:6], axis=0)
        if reference_ears.max() >= 5:
            ear_error = abs(np.ptp(pose[:, 4:6], axis=0) - reference_ears)
            style = float(0.1 * np.exp(-ear_error.mean() / 8))
    return dict(
        phrasing=measured_style,
        attended=bool(attended),
        kind=kind,
        start=cue.start,
        eligible=bool(eligible),
        success=bool(success),
        onset_tick=onset,
        latency_s=lag,
        task=task,
        timing=0.5 * timing if success else 0.0,
        style=style,
    )


def quiet_windows(env, active):
    """Disjoint quiet-time windows leave room for small ongoing expressions."""
    busy = np.zeros(env.ticks, bool)
    for cue in active:
        busy[cue.start : cue.stop] = True
    for t in env.beats:
        busy[t : t + 100] = True
    return [
        (t, t + 75) for t in range(0, env.ticks - 74, 75) if not busy[t : t + 75].any()
    ]


def episode_diagnostics(trace, env):
    speed, elevation = head_kinematics(trace, env.scene.mount[:3, 2])
    sectors = np.digitize(trace[:, 2], [-14, -5, 5, 14])
    sounds = [e for e in env.events if e["role"] == "room" and e["act"] == "sound"]
    response = []
    for ev in sounds:
        t = ev["at"]
        response.append(float(1000 * (trace[t, 6] - trace[t : t + 60, 6].min())))
    return dict(
        visited_headings=len(np.unique(sectors)),
        sector_seconds=(np.bincount(sectors, minlength=5) / 50).tolist(),
        sound_retreat_mm=response,
        head_height_mm=float(1000 * trace[:, 8].mean()),
        head_height_sd_mm=float(1000 * trace[:, 8].std()),
        gaze_elevation_deg=float(elevation.mean()),
        gaze_elevation_sd_deg=float(elevation.std()),
        head_speed_p90_deg_s=float(np.percentile(speed, 90)),
        head_speed_sd_deg_s=float(speed.std()),
    )
