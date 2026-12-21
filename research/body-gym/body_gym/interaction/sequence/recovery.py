"""Retiming experiment. Keep the gesture's source, sign and existing owned axes."""

import numpy as np


def score(act, delta, t, h):
    z = delta.copy()
    if act == "shake":
        # One broad sweep leaves more time for the reversal than two short ones.
        z = z[[0, 1, 3]]
        z[:, 2] *= 0.90
        z[:, 0] *= 0.78
        z[:, 4:6] *= 1.32
        return z, [0.52, 0.88, 0.56], [0, 0, 0]
    if act == "uncertain" and len(z) == 3:
        # Let the head start thinking while the antenna tips approach each other.
        z[0, :3] = 0.60 * z[1, :3] + 0.40 * z[0, :3]
        z[0, 4:6] = 0.44 * z[1, 4:6]
        z[2, :3] *= 0.82
        return z, [0.48, 0.76, 0.68], [0, 0.04, 0.04]
    if act == "delivery-curiosity":
        z[0, :2] = 0.48 * z[1, :2]
        return z, [0.44, 0.48, 0.40, 0.36], [0, 0.16, 0.04, 0.04]
    if act == "delivery-delight":
        z[0, :2] = 0.51 * z[1, :2]
        z[1, 4:6] *= 1.45
        z[2, :2] = 0.22 * z[1, :2] + 0.78 * z[2, :2]
        z[2:, 4:6] *= 1.27
        return z, [0.52, 0.60, 0.48, 0.28], [0, 0.08, 0, 0.04]
    if act == "warm":
        z[:, 4:6] *= 1.53
        z[0, :2] = 0.5 * (z[0, :2] + z[1, :2])
        z[2, 4:6] = (z[2, 4:6] + z[1, 4:6]) * 0.50
        return z, [0.56, 0.48, 0.48, 0.36], [0, 0.08, 0, 0.04]
    if act == "nod":
        z[:, 1] *= 0.93
        return z, [0.48, 0.48, 0.48, 0.48], [0, 0.04, 0.04, 0]
    return z, t, h


def cuts(sim, controls, origin, stop, stride=5):
    """Freeze at a grid of command times. Report simulated travel after that instant."""
    from .dynamics import angles

    if stride < 1 or not 0 <= origin < stop <= len(controls):
        raise ValueError("Invalid cut interval")
    rows = []
    for tick in range(origin + stride, stop, stride):
        u = np.concatenate(
            (controls[:tick], np.repeat(controls[tick - 1 : tick], 100, axis=0))
        )
        path = sim.run(u)[tick - 1 :]
        rows.append(
            dict(
                tick=tick,
                head_deg=float(angles(path, path[0]).max()),
                antenna_deg=float(abs(path[:, 4:6] - path[0, 4:6]).max()),
            )
        )
    return rows


def compare(root, other):
    import json

    from ..evaluate import label
    from ..runtime import jerk
    from ..shape import SCALE
    from .dynamics import Physics

    sim = Physics()
    arms = ("inflection", other)
    output = []
    omitted = []
    for panel in ("turns", "fresh"):
        for path in sorted((root / panel / arms[0]).glob("*.json")):
            tracks = []
            pair = []
            for arm in arms:
                file = path.parent.parent / arm / path.name
                row = json.loads(file.read_bytes())
                if any(e["status"] == "rejected" for e in row["events"]):
                    raise ValueError(f"Rejected gesture in {arm}/{file.name}")
                pair.append(
                    [
                        e
                        for e in row["events"]
                        if e["status"] == "admitted" and label(e["action"])
                    ]
                )
                with np.load(file.with_suffix(".npz")) as data:
                    tracks.append(data["controls"])
            if not any(pair):
                continue
            a_events, b_events = [
                [(e["start"], label(e["action"])) for e in seq] for seq in pair
            ]
            if a_events != b_events:
                omitted.append(path.stem)
                continue
            # Identical wall-clock cuts in the two seconds after each admission.
            for idx, a in enumerate(pair[0]):
                origin = a["start"]
                stop = min(
                    origin + 101,
                    len(tracks[0]),
                    pair[0][idx + 1]["start"] + 1
                    if idx + 1 < len(pair[0])
                    else len(tracks[1]),
                )
                record = dict(
                    panel=panel, key=path.stem, act=label(a["action"]), start=origin
                )
                for arm, u in zip(arms, tracks, strict=True):
                    motion = sim.run(u, warmup=1500)[origin:stop]
                    record[arm] = dict(
                        cuts=cuts(sim, u, origin, stop),
                        amplitude=float(
                            np.linalg.norm((motion - motion[:1]) / SCALE, axis=1).max()
                        ),
                        jerk=jerk(motion),
                    )
                output.append(record)
                print(panel, path.stem, record["act"], origin, flush=True)
    summary = {}
    for act in [*sorted({r["act"] for r in output}), "all"]:
        cases = [r for r in output if act == "all" or r["act"] == act]
        summary[act] = {}
        for arm in arms:
            q = [s for r in cases for s in r[arm]["cuts"]]

            def quant(k, trials=q):
                return np.round(
                    np.percentile([z[k] for z in trials], [50, 95, 100]), 4
                ).tolist()

            summary[act][arm] = dict(
                n=len(cases),
                positions=len(q),
                head=quant("head_deg"),
                antenna=quant("antenna_deg"),
                amplitude=float(np.median([r[arm]["amplitude"] for r in cases])),
            )
    return dict(arms=arms, omitted=omitted, summary=summary, records=output)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--other", default="try-recovery")
    args = p.parse_args()
    info = compare(args.root, args.other)
    (args.root / ("sweep-" + args.other + ".json")).write_text(
        json.dumps(info, indent=2, allow_nan=False)
    )
    print(info["summary"]["all"], info["omitted"])
