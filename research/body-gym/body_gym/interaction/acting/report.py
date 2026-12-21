"""Score complete simulated performances and track the time to visible movement.

Audio, timing and the single motor writer are common to all arms. A synthetic
voice is a repeated measure of a script, never a second independent script.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import answer, curtain, finals, forks, fresh, second

SCRIPTS = {
    "audition": fresh,
    "encore": second,
    "answer": answer,
    "forks": forks,
    "finals": finals,
    "curtain": curtain,
}
COUNTS = {
    "audition": 64,
    "encore": 64,
    "answer": 48,
    "forks": 48,
    "finals": 40,
    "curtain": 56,
    "generated-test": 60,
    "generated-prospective": 24,
    "story-120": 2,
}
ARMS = ("playful", "actor", "handoff", "reply", "evidence", "aligned", "finished")
CATEGORIES = {
    "bright": "delivery-pleased",
    "delivery-delight": "delivery-pleased",
    "wonder": "delivery-curiosity",
    "disappointed": "delivery-disappointment",
    "answer-yes": "nod",
    "answer-no": "shake",
    "uncertain-aside": "uncertain",
}


def semantic(name):
    if name and name.startswith("quotation"):
        return "quotation"
    return CATEGORIES.get(name, name)


def accent(e):
    if e["status"] != "admitted" or e["action"].get("celebration_phase", 0) > 0:
        return None
    name = e["action"].get("playback_gesture")
    if not name and e.get("decision") in ("quotation", "double-take"):
        return e["decision"]
    return name


def stats(seq):
    values = [x for x in seq if x is not None]
    if not values:
        return {"n": 0}
    med, p95 = np.percentile(values, [50.0, 95.0])
    return {
        "n": len(values),
        "median": round(float(med), 4),
        "p95": round(float(p95), 4),
    }


def visible(track, start, end):
    # A change relative to the pose at admission, through at most 1 s of
    # the performance. This includes any residual motion from the prior plan.
    delta = np.abs(track[start + 1 : min(start + 51, end + 1)] - track[start])
    where = np.flatnonzero(
        (delta[:, :3] >= 3.0).any(1) | (delta[:, 4:6] >= 10.0).any(1)
    )
    if not len(where):
        return None
    return int(where[0]) + 1


def describe(panel, file, *, timed=False):
    d = json.loads(file.read_bytes())
    timing = (
        d.get("local") and d["delay"] >= 1 and d["cadence_ms"] == 250
        if timed
        else d["delay"] == 6 and d["cadence_ms"] == 240
    )
    if d["id"] != file.stem or not timing:
        raise ValueError(f"Incompatible playback in {file}")
    if panel in SCRIPTS:
        module = SCRIPTS[panel]
        key, i, j = file.stem.split("-")
        goal, _, kind = module.CASES[int(i)]
        if key != panel or semantic(goal) != semantic(d["target"]):
            raise ValueError(f"Mismatched target in {file}")
        script = f"{key}-{i}"
        voice = module.VOICES[int(j)]
    else:
        kind = "story" if panel == "story-120" else file.stem.split("-")[3]
        script = file.stem
        voice = None
    with np.load(file.with_suffix(".npz"), allow_pickle=False) as z:
        track = z["measured"]
        if track.shape != (d["frames"] + 1, 9) or not np.isfinite(track).all():
            raise ValueError(f"Invalid track in {file}")
    selected = [e for e in d["events"] if accent(e)]
    moves = []
    for index, event in enumerate(selected):
        start = event["start"]
        end = selected[index + 1]["start"] if index + 1 < len(selected) else d["frames"]
        lag = visible(track, start, end)
        moves.append(
            dict(
                name=accent(event),
                family=semantic(accent(event)),
                t=start / 50,
                requested=event["t"] / 50,
                phrase=event["phrase"],
                observed=None if lag is None else (start + lag) / 50,
                delay_ms=None if lag is None else 20 * (lag + start - event["t"]),
            )
        )
    families = [m["family"] for m in moves]
    goal = semantic(d["target"])
    hit = bool(families and families[-1] == goal)
    quiet = goal == "wait"
    cue = d["cue"]
    new_voice = (
        kind in ("answer", "adopt", "fork", "clear", "last") and panel in SCRIPTS
    )
    cue_hit = hit and (cue is None or moves[-1]["t"] >= cue)
    if panel in ("forks", "finals", "curtain") and cue is not None:
        cue_hit = hit and moves[-1]["requested"] >= cue
    paired = (
        cue_hit
        and len(moves) == 2
        and families[0] == "quotation"
        and cue is not None
        and moves[0]["t"] < cue
    )
    faults = Counter(e["reason"] for e in d["events"] if e["status"] == "rejected")
    return dict(
        id=file.stem,
        panel=panel,
        script=script,
        kind=kind,
        voice=voice,
        early=panel in ("forks", "finals", "curtain")
        and cue is not None
        and any(m["family"] != "quotation" and m["requested"] < cue for m in moves),
        target=goal,
        cue=cue,
        moves=moves,
        last_hit=hit,
        any_hit=goal in families,
        exact_label=bool(moves and moves[-1]["name"] == d["target"]),
        quiet=quiet,
        extra=quiet and bool(moves),
        quiet_stance=quiet and any(v != "quotation" for v in families),
        repeat=len(set(families)) < len(families),
        new_voice=new_voice,
        paired=paired,
        after_cue=cue_hit,
        cue_lag_s=round(moves[-1]["t"] - cue, 4) if hit and cue is not None else None,
        stale=sum(e["status"] == "stale" for e in d["events"]),
        rejections=dict(faults),
    )


def summary(rows):
    scored = [r for r in rows if r["target"] != "observe"]
    positive = [r for r in scored if not r["quiet"]]
    cases = defaultdict(list)
    for r in positive:
        cases[r["script"]].append(r["last_hit"])
    rejections = Counter()
    for row in rows:
        rejections.update(row["rejections"])
    return dict(
        clips=len(rows),
        expressive=len(positive),
        last=sum(x["last_hit"] for x in positive),
        literal=sum(x["exact_label"] for x in positive),
        any=sum(x["any_hit"] for x in positive),
        scripts=len(cases),
        all_voices=sum(all(a) for a in cases.values()),
        any_voice=sum(any(a) for a in cases.values()),
        quiet=len(scored) - len(positive),
        extra=sum(x["extra"] for x in rows),
        assertion_on_quiet=sum(x["quiet_stance"] for x in rows),
        repeat=sum(x["repeat"] for x in rows),
        multiple=sum(len(x["moves"]) > 1 for x in rows),
        handoffs=sum(x["new_voice"] for x in rows),
        paired=sum(x["paired"] for x in rows if x["new_voice"]),
        premature=sum(x["early"] for x in rows),
        after_cue=sum(x["after_cue"] for x in positive),
        cue_to_admission_s=stats(x["cue_lag_s"] for x in positive),
        first_admission_s=stats(x["moves"][0]["t"] for x in rows if x["moves"]),
        first_motion_s=stats(x["moves"][0]["observed"] for x in rows if x["moves"]),
        gestures=sum(len(x["moves"]) for x in rows),
        request_to_motion_ms=stats(m["delay_ms"] for x in rows for m in x["moves"]),
        rejections=dict(rejections),
        stale=sum(x["stale"] for x in rows),
    )


def compare(a, b):
    if [(r["id"], r["target"]) for r in a] != [(r["id"], r["target"]) for r in b]:
        raise ValueError("Unpaired panels")
    gains = []
    losses = []
    changes = defaultdict(list)
    for old, new in zip(a, b, strict=True):
        if old["quiet"] or old["target"] == "observe":
            continue
        diff = int(new["last_hit"]) - int(old["last_hit"])
        changes[old["script"]].append(diff)
        if diff > 0:
            gains.append(new["id"])
        if diff < 0:
            losses.append(new["id"])
    result = dict(gained=gains, lost=losses)
    if changes:
        deltas = np.array([np.mean(v) for v in changes.values()])
        boot = (
            np.random.default_rng(937).choice(deltas, size=(5000, len(deltas))).mean(1)
        )
        result.update(
            delta=float(np.mean(deltas)),
            resampled_by_script=np.percentile(boot, [2.5, 97.5]).tolist(),
        )
    return result


def run(root, *, partial=False):
    reports = {}
    data = {}
    for panel, n in COUNTS.items():
        rows = {}
        arms = tuple(
            a
            for a in ARMS
            if not (panel in ("answer", "forks") and a == "actor")
            and not (panel == "forks" and a == "handoff")
            and not (panel == "curtain" and a not in ("playful", "aligned", "finished"))
            and not (panel == "finals" and a not in ("evidence", "aligned", "finished"))
        )
        for arm in arms:
            files = sorted((root / panel / arm).glob("*.json"))
            if len(files) != n:
                if partial:
                    continue
                raise ValueError(f"{panel}/{arm} has {len(files)} of {n} records")
            rows[arm] = [describe(panel, f) for f in files]
        data[panel] = rows
    for key, panels in (
        ("scripts", ("audition", "encore")),
        ("generated", ("generated-test", "generated-prospective")),
    ):
        data[key] = {
            a: sum((data[p][a] for p in panels), [])
            for a in ARMS
            if all(a in data[p] for p in panels)
        }
    for panel, rows in data.items():
        reports[panel] = {}
        for arm, items in rows.items():
            result = summary(items)
            result["by_kind"] = {
                k: summary([r for r in items if r["kind"] == k])
                for k in sorted({x["kind"] for x in items})
            }
            if "playful" in rows and arm != "playful":
                result["vs_playful"] = compare(rows["playful"], items)
            print(
                panel,
                arm,
                *(
                    result[k]
                    for k in (
                        "last",
                        "expressive",
                        "extra",
                        "quiet",
                        "repeat",
                        "paired",
                        "handoffs",
                    )
                ),
            )
            if arm == "aligned" and "evidence" in rows:
                result["vs_evidence"] = compare(rows["evidence"], items)
            if arm == "finished" and "aligned" in rows:
                result["vs_aligned"] = compare(rows["aligned"], items)
            reports[panel][arm] = result
    if not partial:
        (root / "acting-results.json").write_text(
            json.dumps(reports, indent=2, allow_nan=False)
        )
        (root / "acting-events.json").write_text(
            json.dumps({p: data[p] for p in COUNTS}, indent=2, allow_nan=False)
        )
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--partial", action="store_true")
    run(**vars(p.parse_args()))
