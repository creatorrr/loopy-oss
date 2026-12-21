"""Intervene in a measured moving segment of the original rollout, once per line.

Use one common panel of lines and independently time each arm by its own motion.
A quiet rollout or a different prefix is a failed test, never a successful stop.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..evaluate import label
from ..runtime import RATE
from .scenes import catalog

PANELS = ("fresh", "validation")


def read(path):
    data = json.loads(path.read_bytes())
    with np.load(path.with_suffix(".npz")) as tracks:
        return data, tracks["commands"]


def intervention(data, x):
    for event in data["events"]:
        if event["status"] != "admitted" or not event["action"].get("playback_gesture"):
            continue
        if label(event["action"]) != data["target"]:
            continue
        a = event["start"]
        b = min(a + event["duration"] - 2, len(x) - 4)
        # Use the strongest portion after the first 100 ms with travel remaining.
        speed = np.linalg.norm(np.diff(x, axis=0) / RATE, axis=-1) * 50
        ticks = np.arange(a + 6, b, dtype=int)
        if len(ticks):
            moving = np.minimum(speed[ticks - 2], speed[ticks - 1])
            if moving.max() > 0.08:
                return int(ticks[moving.argmax()]), event["t"] + 3
    return None


def choose(root, arms, limit=3):
    groups = {}
    for panel in PANELS:
        for p in sorted((root / panel / arms[0]).glob("*.json")):
            paths = [p.parent.parent / a / p.name for a in arms]
            if not all(f.is_file() for f in paths):
                raise ValueError("Finish all paired panels first")
            choices = {}
            for a, f in zip(arms, paths, strict=True):
                row, x = read(f)
                when = intervention(row, x)
                if when:
                    choices[a] = when
            if len(choices) == len(arms):
                g = groups.setdefault(row["target"], [])
                if len(g) < limit:
                    g.append(dict(panel=panel, key=p.stem, when=choices))
    selected = [s for rows in groups.values() for s in rows]
    if not selected:
        raise ValueError("No paired moving trials")
    return selected


def scenes(root, arm, name):
    selection = json.loads((root / name / "paired.json").read_bytes())
    source = {(p, s.key): s for p in PANELS for s in catalog(p, root)}
    for item in selection:
        s = source[item["panel"], item["key"]]
        tick, pending = item["when"][arm]
        for mode, at in (("cut", tick), ("hold", tick), ("pending", pending)):
            pair = s.pair.copy()
            if mode != "hold":
                pair[320 * at :, 1] = 0
            yield replace(
                s,
                key=mode + "-" + s.key,
                role=mode,
                pair=pair,
                cut=None if mode == "hold" else at,
                hold=(at, len(pair) // 320 + 1) if mode == "hold" else None,
            )


def verify(root, arm, name):
    summary = []
    for item in json.loads((root / name / "paired.json").read_bytes()):
        ref, x0 = read(root / item["panel"] / arm / (item["key"] + ".json"))
        for mode in ("cut", "hold", "pending"):
            key = mode + "-" + item["key"]
            path = root / name / arm / (key + ".json")
            row, x = read(path)
            at = row["hold"][0] if mode == "hold" else row["cut"]
            with np.load(path.with_suffix(".npz")) as z:
                drift = {k: float(abs(z[k][at:] - z[k][at - 1]).max()) for k in z.files}
            prefix = float(abs(x[:at] - x0[:at]).max())
            speed = float(np.linalg.norm((x[at - 1] - x[at - 2]) / RATE) * 50)
            active = speed > 0.08
            revoked = any(
                e["t"] < at <= e["start"]
                and e["status"] == "stale"
                and label(e["action"]) == ref["target"]
                for e in row["events"]
            )
            admitted = sum(
                e["start"] >= at and e["status"] == "admitted" for e in row["events"]
            )
            ok = bool(
                (revoked if mode == "pending" else active)
                and prefix < 1e-7
                and drift["commands"] < 1e-7
                and not admitted
            )
            summary.append(
                dict(
                    key=key,
                    tick=at,
                    case=mode,
                    target=ref["target"],
                    speed=speed,
                    prefix_error=prefix,
                    drift=drift,
                    revoked=revoked,
                    later_admissions=admitted,
                    passed=ok,
                )
            )
    scores = {
        mode: dict(
            n=len(g),
            passed=sum(r["passed"] for r in g),
            worst_drift={k: max(r["drift"][k] for r in g) for k in g[0]["drift"]},
        )
        for mode in ("cut", "hold", "pending")
        if (g := [r for r in summary if r["case"] == mode])
    }
    # paired.json stores the intervention plan even when an arm is named paired.
    (root / name / ("results-" + arm + ".json")).write_text(
        json.dumps(dict(scores=scores, rows=summary), indent=2)
    )
    print(arm, scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("arms", nargs="+")
    p.add_argument("--select", action="store_true")
    args = p.parse_args()
    if not args.name.startswith("moving"):
        raise ValueError("Use a new moving panel name")
    if args.select:
        dst = args.root / args.name
        dst.mkdir()
        paired = choose(args.root, args.arms)
        (dst / "paired.json").write_text(json.dumps(paired, indent=2))
        print(len(paired), "matched lines")
    else:
        for arm in args.arms:
            verify(args.root, arm, args.name)
