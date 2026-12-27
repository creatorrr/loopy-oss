"""How well Loopy rides along with somebody who rolls about on an office chair, and how often it does so with somebody who does not.

    python -m body_gym.v70.riding chairs --first 20300 --many 4 --jobs 8      every kind of ``situation.CHAIRS``
    python -m body_gym.v70.riding ordinary --first 20000 --many 40 --jobs 8   whole families of ordinary scenes, walkers among them

Everything is measured on the plant's pose against where the person really was. ``late`` is the delay at which head or torso match
them best, ``share`` how large the movement was at that delay, 1 being all of theirs, and ``over`` how many degrees the head
goes past them when they stop. ``then`` is the same from their third turn on, when Loopy can expect them back.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .contract import HZ
from .episodes import assets, play
from .situation import CHAIRS, chair_visit, generate, long_visit

YAW, BODY, ROLL, RIGHT, LEFT = 2, 3, 0, 4, 5
REACH = 43.0  # degrees to either side that a gaze can go
WALKS = 0.35  # metres to the side within a second, on no chair


def places(situation, who="p1"):
    """(n, 2) bearing and distance of somebody on every tick."""
    path = np.asarray(next(a.path for a in situation.actors if a.id == who), float)
    t = np.arange(round(situation.seconds * HZ)) / HZ
    return np.stack([np.interp(t, path[:, 0], path[:, k]) for k in (1, 3)], axis=1)


def along(them, us, moving, most=1.2):
    """(delay in seconds, share) at which ``us`` matches ``them`` best while they move."""
    best = (-1.0, 0.0, 0.0)
    for late in range(0, round(most * HZ), 2):
        a, b = them[: len(them) - late][moving[: len(them) - late]], us[late:][moving[: len(them) - late]]
        a, b = a - a.mean(), b - b.mean()
        much = np.sqrt((a @ a) * (b @ b)) + 1e-9
        best = max(best, (float(a @ b / much), late / HZ, float(a @ b / (a @ a + 1e-9))))
    return best[1], best[2]


def told(trace):
    """[(when, what)] of everything the body has noticed about chairs."""
    return [(r["t"], n.what) for r in trace.doing for n in r.get("rides", ())]


def rides(situation, trace):
    """One row of numbers about a scene from ``chair_visit``."""
    place, pose = places(situation), trace.measured
    there, speed = np.clip(place[:, 0], -REACH, REACH), abs(np.gradient(place[:, 0])) * HZ
    n = min(len(there), len(pose))
    there, speed, pose = there[:n], speed[:n], pose[:n]
    moving = np.convolve(speed > 4, np.ones(HZ), "full")[:n] > 0  # and for a second after
    who = next(a for a in situation.actors if a.id == "p1")
    spins = [(a, b) for a, b, name in who.actions if name.startswith("spin")]
    out = dict(id=situation.id, kind=situation.family.split("/")[1], told=Counter(what for _, what in told(trace)),
               labels=Counter(r["note"] for r in trace.labels if r["note"]), skills=Counter(r["skill"] for r in trace.issued if r["phase"] == "start"))
    if moving.sum() > HZ:
        out["head late"], out["head share"] = along(there, pose[:, YAW], moving)
        out["torso late"], out["torso share"] = along(there, pose[:, BODY], moving)
        out["off"] = float(np.sqrt(((pose[:, YAW] - there)[moving] ** 2).mean()))
        stops = [i for i in range(10, n - 2 * HZ) if speed[i - 1] > 4 >= speed[i] and np.ptp(there[i : i + HZ]) < 1.5]
        out["over"] = float(np.mean([max(0.0, (np.sign(there[i] - there[i - 10]) * (pose[i : i + 2 * HZ, YAW] - there[i])).max()) for i in stops])) if stops else None
        way = np.sign(np.where(speed > 4, np.gradient(there), 0.0))
        turns = [i for i, w in enumerate(way) if w and w == -next((v for v in way[:i][::-1] if v), 0.0)]
        if len(turns) > 4:
            late = np.arange(n) > turns[2]
            out["then late"], out["then share"] = along(there, pose[:, YAW], moving & late)
        same = (pose[:, RIGHT] + pose[:, LEFT]) / 2  # both ears to one side
        out["ears"] = float(np.percentile(abs(same[moving] - np.median(same)), 90))
        out["lean"] = float(np.percentile(abs(pose[moving, ROLL]), 90))
    if spins:
        dizzy = [r["t"] for r in trace.issued if r["skill"] == "recover" and r["phase"] in ("start", "continue")]
        found = [min((t - b for t, what in told(trace) if what == "spin" and a < t < b + 2), default=None) for a, b in spins]
        out["spins"], out["found"], out["dizzy"] = len(spins), [f for f in found if f is not None], sum(any(a < t < b + 2 for t in dizzy) for a, b in spins)
        out["round"] = [float(np.ptp(pose[round((a + 0.7) * HZ) : round((b + 0.9) * HZ), ROLL])) for a, b in spins]
    return out


def ordinary(situation, trace):
    """What a scene without any chair was taken for, and whether somebody walks in it."""
    walks = 0
    for a in situation.actors:
        if a.kind == "person" and a.asset:
            t = np.arange(0, situation.seconds, 0.1)
            path = np.asarray(a.path, float)
            side = np.radians(np.interp(t, path[:, 0], path[:, 1])) * np.interp(t, path[:, 0], path[:, 3])
            walks += bool((abs(side[10:] - side[:-10]) > WALKS).any())
    return dict(id=situation.id, kind=situation.family.split("/")[0], seconds=situation.seconds, walks=walks, told=Counter(what for _, what in told(trace)),
                when=[(round(t, 1), what) for t, what in told(trace)], rolling=float(np.mean([bool(r.get("rolls")) for r in trace.doing] or [0])),
                labels=Counter(r["note"] for r in trace.labels if r["note"] == "rolling along with you"))


def _one(job):
    from .watch import RulesController

    what, seed, k = job
    catalog = assets()[0]
    if what == "chairs":
        scenes = [chair_visit("dev", seed, catalog, CHAIRS[k])]
    else:
        scenes = [long_visit("dev", seed, catalog)] if what == "long" else generate("dev", seed, catalog)[:2]
    out = []
    for s in scenes:
        trace = play(s, RulesController())[2]
        out.append((rides if what == "chairs" else ordinary)(s, trace))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("chairs", "ordinary", "long"))
    p.add_argument("--first", type=int, default=20000)
    p.add_argument("--many", type=int, default=4)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    jobs = [(a.what, seed, k) for seed in range(a.first, a.first + a.many) for k in (range(len(CHAIRS)) if a.what == "chairs" else (0,))]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for part in pool.map(_one, jobs) for r in part]
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f)
    show(rows, a.what)


def show(rows, what):
    if what != "chairs":
        minutes = sum(r["seconds"] for r in rows) / 60
        for name, some in (("all", rows), ("with walkers", [r for r in rows if r["walks"]])):
            m = sum(r["seconds"] for r in some) / 60
            counts = sum((Counter(r["told"]) for r in some), Counter())
            print(f"{name}: {len(some)} scenes, {m:.1f} minutes, taken for a ride {dict(counts)}, {sum(counts.values()) / max(m, 1e-9):.2f} a minute, "
                  f"rolling {np.average([r['rolling'] for r in some] or [0], weights=[r['seconds'] for r in some] or [1]):.3f} of the time")
        for r in rows:
            if r["told"]:
                print("  ", r["id"], r["kind"], "walks" * bool(r["walks"]), r["when"])
        return minutes
    for kind in CHAIRS:
        some = [r for r in rows if r["kind"] == kind]
        cells = []
        for key in ("head late", "head share", "then late", "then share", "torso late", "torso share", "off", "over", "lean", "ears"):
            values = [r[key] for r in some if r.get(key) is not None]
            cells.append(f"{key} {np.median(values):.2f}" if values else "")
        counts = sum((Counter(r["told"]) for r in some), Counter())
        print(f"{kind:16} n{len(some)}", "  ".join(c for c in cells if c), dict(counts))
        if any(r.get("spins") for r in some):
            found = [f for r in some for f in r.get("found", ())]
            print(f"{'':16} spins {sum(r['spins'] for r in some)}, found {len(found)}, {np.median(found or [np.nan]):.2f} s after they were round, dizzy {sum(r['dizzy'] for r in some)}, "
                  f"head rolled through {np.median([v for r in some for v in r['round']]):.0f} degrees")
    return None


if __name__ == "__main__":
    main()
