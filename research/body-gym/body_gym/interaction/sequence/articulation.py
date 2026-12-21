"""Audit named speech hits against observed nod and shake trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from body_gym.event_rewards import gestures

from .dynamics import Physics


def detected(track):
    return [
        [str(act), int(frame)]
        for act, frame in gestures(track)
        if act in ("nod", "shake")
    ]


def audit(root, results, panels, arms):
    reader = Physics()
    out = {}
    for panel in panels:
        out[panel] = {}
        for arm in arms:
            info = []
            for row in results["rows"][panel][arm]:
                if row["role"] != "own" or row["target"] not in ("nod", "shake"):
                    continue
                log = root / panel / arm / row["id"]
                with np.load(log.with_suffix(".npz")) as z:
                    command = detected(z["commands"])
                    actual = reader.run(z["controls"], warmup=1500)
                rotation = detected(actual)
                info.append(
                    dict(
                        id=row["id"],
                        goal=row["target"],
                        first_label=row["first"],
                        commanded=command,
                        simulated=rotation,
                        excursion_deg=np.ptp(actual[:, :3], axis=0).round(3).tolist(),
                    )
                )

            def stats(group):
                def hit(r, key):
                    return bool(r[key]) and r[key][0][0] == r["goal"]

                return dict(
                    n=len(group),
                    tagged=sum(r["first_label"] == r["goal"] for r in group),
                    command=sum(hit(r, "commanded") for r in group),
                    simulation=sum(hit(r, "simulated") for r in group),
                    untagged_matches=sum(
                        not r["first_label"] and hit(r, "simulated") for r in group
                    ),
                    wrong_first=sum(
                        bool(r["simulated"]) and not hit(r, "simulated") for r in group
                    ),
                )

            out[panel][arm] = dict(summary=stats(info), rows=info)
            print(panel, arm, stats(info), flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("report")
    p.add_argument("arms", nargs="+")
    p.add_argument("--panels", nargs="+", default=["prefix"])
    p.add_argument("--out", default="articulation")
    args = p.parse_args()
    results = json.loads((args.root / (args.report + ".json")).read_bytes())
    report = audit(args.root, results, args.panels, args.arms)
    (args.root / (args.out + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
