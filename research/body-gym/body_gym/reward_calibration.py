"""Measure cue-aligned motion on the matched first room utterance of each episode."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from .scene import FLIP, backdrop


def vertical_beats(height_mm, hz=50):
    """Locate distinct lifts with a subsequent descent in a measured height trace."""
    height = np.asarray(height_mm, dtype=float)
    if height.ndim != 1 or not np.isfinite(height).all() or not np.isfinite(hz) or hz <= 0:
        raise ValueError("expected finite height samples and a positive sample rate")
    if len(height) < 3:
        return np.empty(0, dtype=int)
    return find_peaks(
        height, prominence=max(1.5, .16 * np.ptp(height)),
        distance=max(1, round(.20 * hz)), width=max(1, .08 * hz),
    )[0]


def cue_motion(trace, cue, optical):
    # Samples record the end of each 20 ms step. Use a pre-cue median as rest.
    rest = np.median(trace[cue - 25 : cue], axis=0)
    response = trace[cue : cue + 125]
    delta = response - rest
    thresholds = np.array([1, 1, 1, 1, 3, 3, 0.001, 0.001, 0.001])
    moved = np.any(np.abs(delta) > thresholds, axis=1)
    # Require four successive samples; credit the first sample of the crossing.
    sustained = np.flatnonzero(np.convolve(moved.astype(int), np.ones(4), "valid") == 4)
    rotations = Rotation.from_euler("xyz", response[:, :3], degrees=True)
    rays = rotations.apply(optical)
    angles = np.degrees(np.arctan2(rays[:, 2], np.hypot(rays[:, 0], rays[:, 1])))
    speed = np.degrees((rotations[5:] * rotations[:-5].inv()).magnitude()) / 0.1
    beats = vertical_beats(response[:, 8] * 1000)
    return dict(
        onset_ms=(int(sustained[0]) + 1) * 20 if len(sustained) else None,
        head_speed_p90_deg_s=float(np.percentile(speed, 90)),
        mean_height_above_rest_mm=float(delta[:, 8].mean() * 1000),
        vertical_beat_count=len(beats),
        vertical_beat_interval_ms=float(np.median(np.diff(beats)) * 20) if len(beats) > 1 else None,
        mean_optical_elevation_deg=float(angles.mean()),
        peak_roll_from_rest_deg=float(np.abs(delta[:, 0]).max()),
        # Right and left antenna motor coordinates have opposite anatomical signs.
        mean_antenna_asymmetry_deg=float(np.abs(delta[:, 4] + delta[:, 5]).mean()),
    )


def describe(rows):
    out = {"episodes": len(rows)}
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] is not None]
        out[key] = dict(
            observed=len(values),
            p10_p50_p90=np.round(np.percentile(values, [10, 50, 90]), 3).tolist()
            if values
            else None,
        )
    return out


def measure(corpus, bakes, split):
    by_style, factorial = defaultdict(list), defaultdict(list)
    for path in sorted((corpus / split).glob("*/teacher.json")):
        spec = json.loads((path.parent / "episode.json").read_bytes())
        cue = json.loads(path.read_bytes())["audio"][0]
        if cue["role"] != "room" or cue["act"] != "talk":
            raise ValueError(f"unexpected first room cue in {path}")
        data, _ = backdrop(bakes / spec["room"] / spec["perch"])
        mount = np.asarray(data["camera"]["head_from_optical_rub"]) @ FLIP
        row = cue_motion(np.load(path.parent / "measured.npy"), cue["at"], mount[:3, 2])
        by_style[spec["profile"]].append(row)
        if "affect_probe" in spec and spec["variant"] == 0:
            factorial[(spec["profile"], spec["affect_probe"])].append(row)
    if not by_style:
        raise ValueError(f"missing personality episodes for {split}")
    return dict(
        split=split,
        observation="First 2.5 s after the audible onset of the first room utterance.",
        by_personality={p: describe(rows) for p, rows in sorted(by_style.items())},
        matched_affect={
            f"{p}/{s}": describe(rows) for (p, s), rows in sorted(factorial.items())
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "bakes", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="train"
    )
    args = parser.parse_args()
    report = measure(args.corpus, args.bakes, args.split)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2))
