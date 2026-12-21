"""Learn the cadence and performances for looking around after a System 2 release."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from .conversation_contract import AXES
from .style_bank import origin, similarity


def build(args):
    samples, schedules = [], []
    yaw = AXES.index("yaw_deg")
    for corpus in args.corpora:
        for path in sorted((corpus / "train").glob("*/teacher.json")):
            teacher = json.loads(path.read_bytes())
            releases = [r["at"] for r in teacher["requests"] if r["kind"] == "release"]
            scans = [
                d["tick"]
                for d in teacher["decisions"]
                if d["kind"] == "explore" and d.get("admitted")
            ]
            if len(scans) < 2 or not releases:
                continue
            released = releases[-1]
            scans = [t for t in scans if t >= released]
            if len(scans) < 2:
                continue
            steps = {
                s["tick"]: s
                for s in json.loads((path.parent / "episode.json").read_bytes())[
                    "steps"
                ]
            }
            for t in scans:
                step = steps[t]
                o = step["observation"]
                a = step["action"]
                active = [i for i in range(a["count"]) if a["axes"][i][yaw]]
                if not active:
                    continue
                side = "positive" if a["target"][active[-1]][yaw] > 0 else "negative"
                samples.append(
                    dict(
                        kind="quiet-" + side,
                        system=o["system"],
                        modes=o["modes"],
                        direction=o["sound_direction"][2],
                        origin=origin(o["state"]).tolist(),
                        action=a,
                    )
                )
            o = steps[scans[0]]["observation"]
            schedules.append(
                dict(
                    system=o["system"],
                    exploration=o["modes"][2],
                    first=(scans[0] - released) / 50,
                    from_start=scans[0] / 50,
                    interval=float(np.median(np.diff(scans))) / 50,
                )
            )
    if not schedules or len({s["kind"] for s in samples}) != 2:
        raise ValueError(
            "need verified scans in both directions and repeated exploration"
        )
    shutil.copytree(args.checkpoint, args.output)
    (args.output / "quiet-scans.json").write_text(
        json.dumps(
            dict(samples=samples, schedules=schedules, resting=args.resting),
            separators=(",", ":"),
        )
    )
    print("episodes", len(schedules), "performances", len(samples))


class ScanTiming:
    def __init__(self, rows, resting=False):
        self.rows = rows
        self.resting = resting
        self.cache = {}

    def cadence(self, style, strength, directed=True):
        key = (style, round(float(strength), 2), directed)
        if key not in self.cache:
            distance = np.array(
                [
                    8 * (1 - similarity(style, r["system"]))
                    + abs(key[1] - r["exploration"])
                    for r in self.rows
                ]
            )
            threshold = distance.min() + 0.001
            rows = [r for i, r in enumerate(self.rows) if distance[i] <= threshold]
            if len(self.cache) >= 512:
                self.cache.clear()
            self.cache[key] = tuple(
                np.median([r[n] for r in rows])
                for n in ("first" if directed else "from_start", "interval")
            )
        return self.cache[key]

    def due(self, o):
        if "modes" not in o or "coverage" not in o:
            return None
        directed = bool(o.get("system2_directed", False))
        if (not directed and not self.resting) or o["remaining"][0] > 0.06:
            return None
        if (
            o.get("sound_direction", [0, 0, 0, 0])[1]
            or np.max(np.abs(o["audio"]), initial=0) > 0.05
        ):
            return None
        age = float(o["time"][0]) - float(o["issued"][0])
        first, interval = self.cadence(
            o.get("performance_style", o["system"]), o["modes"][2], directed
        )
        elapsed = age - first
        if elapsed < 0 or elapsed % interval > 0.52:
            return None
        coverage = o["coverage"]
        # Larger ages denote headings seen less recently. Each side covers two sectors.
        return (
            "quiet-positive"
            if min(coverage[3:]) > min(coverage[:2])
            else "quiet-negative"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--resting",
        action="store_true",
        help="also use observed first-scan session onset after a quiet start",
    )
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("corpora", nargs="+", type=Path)
    build(p.parse_args())
