"""Check what the optional styles changed, including controls and interrupted movements."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .brief import measure_stops
from .dynamics import Physics
from .scenes import catalog
from .score import measure, statistics


def stops(root, arm, source=None):
    if source is None:
        source = "extras" if arm == "revise" else "palette"
    if source not in ("palette", "extras"):
        raise ValueError("Unsupported stop set")
    panel = "revision-stops" if source == "extras" else "style-stops"
    cases = catalog(panel, root, arm)
    rows = measure_stops(root, arm, source, panel, cases)
    return dict(
        n=len(rows),
        same=sum(r["same_prefix"] for r in rows),
        drift=max((r["drift"] for r in rows), default=None),
        admitted=sum(r["accepted"] for r in rows),
        rejected=sum(r["rejected"] for r in rows),
        rows=rows,
    )


def compare(root, panel, arms, reference="tempo"):
    renderer = Physics()
    targets = {}
    if panel in ("palette", "registers"):
        for item in json.loads((root / panel / "catalog.json").read_bytes()):
            if item["goal"] == "delight":
                targets[item["id"]] = item["group"]
    ids = sorted(c.key for c in catalog(panel, root))
    out = {}
    for arm in arms:
        info = []
        rows = []
        for key in ids:
            folder = root / panel
            path = folder / arm / (key + ".json")
            measured = measure(path)
            info.append(measured)
            log = json.loads(path.read_bytes())
            ref = json.loads((folder / reference / path.name).read_bytes())

            def marks(x):
                return [
                    (e["start"], e["action"]["playback_gesture"])
                    for e in x["events"]
                    if e["status"] == "admitted" and e["action"].get("playback_gesture")
                ]

            admitted = [
                e
                for e in log["events"]
                if e["status"] == "admitted" and e.get("interpretation")
            ]
            planned = [e for e in log["events"] if e.get("accent")]
            accents = [e["accent"] for e in admitted if e.get("accent")]
            with (
                np.load(path.with_suffix(".npz")) as z,
                np.load(folder / reference / (key + ".npz")) as orig,
            ):
                same = np.array_equal(z["commands"], orig["commands"])
                turn = {}
                if accents:
                    trajectory = renderer.run(z["controls"], warmup=1500)
                    turn = dict(
                        excursion_deg=np.ptp(trajectory[:, :6], axis=0)
                        .round(2)
                        .tolist()
                    )
            rows.append(
                dict(
                    id=key,
                    expected=targets.get(key),
                    labels=measured["labels"],
                    first_s=measured["start"],
                    quiet=measured["quiet"],
                    interpretations=[e["interpretation"] for e in admitted],
                    attempted=len(planned),
                    withheld=sum(bool(e.get("withheld_accent")) for e in log["events"]),
                    changed=not same,
                    same_marks=marks(log) == marks(ref),
                    accents=accents,
                    **turn,
                )
            )
        out[arm] = dict(
            decisions=statistics(info),
            summary=dict(
                n=len(rows),
                same_marks=sum(i["same_marks"] for i in rows),
                attempts=sum(i["attempted"] for i in rows),
                changed=sum(i["changed"] for i in rows),
                controls_changed=sum(i["changed"] and i["quiet"] for i in rows),
                withheld=sum(i["withheld"] for i in rows),
                chosen=sum(bool(i["accents"]) for i in rows),
                read=sum(bool(i["interpretations"]) for i in rows),
                assigned=len(targets),
                matched=sum(
                    bool(i["accents"]) and i["accents"][0] == i["expected"]
                    for i in rows
                ),
                counts=dict(Counter(a for i in rows for a in i["accents"])),
            ),
            rows=rows,
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arms", nargs="+")
    p.add_argument("--stops", action="store_true")
    p.add_argument("--panel")
    args = p.parse_args()
    if args.stops:
        result = {arm: stops(args.root, arm, args.panel) for arm in args.arms}
        name = "stops-" + "-".join(args.arms) + ("-" + args.panel if args.panel else "")
        for k, r in result.items():
            print(k, {x: y for x, y in r.items() if x != "rows"})
    else:
        result = compare(args.root, args.panel or "palette", args.arms)
        name = "styles-" + (args.panel or "palette")
        for k, r in result.items():
            print(k, r["summary"])
    (args.root / (name + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
