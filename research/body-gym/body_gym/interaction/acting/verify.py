"""Check Stage C model lineage and final simulations, independently of training.

This never trains or contacts hardware. Supply --native to check full Mac
replays. Use --release for the workstation copy, including the review films.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import scripts
from .report import COUNTS, SCRIPTS, describe, summary


def read(p):
    return json.loads(p.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matched(left, right):
    with (
        np.load(left, allow_pickle=False) as a,
        np.load(right, allow_pickle=False) as b,
    ):
        return set(a.files) == set(b.files) and all(
            np.array_equal(a[k], b[k]) for k in a.files
        )


def checkpoints(root, sequence):
    import torch

    from loopy.perception.mirror_policy import MirrorPolicy

    from .director import Director
    from .mix import inventory, source

    torch.set_num_threads(2)
    picked = read(root / "selected.json")
    for arm, entries in picked["all"].items():
        best = max(entries, key=lambda key: entries[key]["score"])
        check(picked["chosen"][arm] == f"{arm}-{best}", arm)
        for seed, stamp in entries.items():
            check(
                read(root / f"{arm}-{seed}" / "fit.json") == stamp,
                "Changed selection record",
            )
    source_rows = scripts.corpus(sequence / "variety" / "corpus")
    archive = read(root / "extract.json")
    check(scripts.digest(source_rows) == archive["digest"], "Original Gemma corpus")
    check(scripts.describe(source_rows) == archive["inventory"], "Original inventory")
    _, rows = source(root, sequence)
    fit = read(root / "mix" / "fit.json")
    check(
        fit["digest"] == scripts.digest(rows) and inventory(rows) == fit["counts"],
        "Speech training set",
    )
    check(
        fit["selected"] == max(fit["history"], key=lambda e: e["score"]),
        "Speech selection",
    )
    written = {
        scripts.canonical(text.replace("|", ""))
        for module in SCRIPTS.values()
        for _, text, _ in module.CASES
    }
    forbidden = {
        scripts.canonical(r[1])
        for r in rows
        if scripts.BLOCK.search(r[1].replace("’", "'"))
    }
    check(not forbidden, "Owner topic used in speech training")
    overlap = written.intersection(scripts.canonical(r[1]) for r in rows)
    check(not overlap, "Complete scripts seen by director")
    for tag in ("contrast", "response"):
        targets = read(root / (tag + "-labels.json"))
        check(
            not written.intersection(
                scripts.canonical(r["text"]) for r in targets if r["split"] == "train"
            ),
            "Complete script in clause fit",
        )
    director = Director(root / "aligned" / "director.npz")
    check(director.align_end, "Wrong energy gate")
    with (
        np.load(root / "evidence" / "director.npz") as v3,
        np.load(root / "aligned" / "director.npz") as v5,
    ):
        check(
            set(v3) == set(v5)
            and all(np.array_equal(v3[k], v5[k]) for k in v3 if k != "version"),
            "Classifier changed during timing tests",
        )
    with np.load(root / "mix" / "reload.npz") as held, torch.no_grad():
        out = torch.cat(director(torch.from_numpy(held["x"])), dim=-1).numpy()
        np.testing.assert_allclose(out, held["pred"], atol=1e-5, rtol=1e-5)
        error = float(np.max(abs(out - held["pred"])))
    mirror = MirrorPolicy(root / "calibrated" / "policy.npz")
    original = MirrorPolicy(root / "anchored" / "policy.npz")
    for x, y in zip(mirror.w, original.w, strict=True):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(mirror.cut, original.cut)
    blend = read(root / "calibrated" / "amplitude.json")["selected"]
    np.testing.assert_allclose(mirror.blend, [blend["low"], blend["high"]])
    return dict(
        seeds=sum(map(len, picked["all"].values())),
        max_logit_error=error,
        speech_examples=len(rows),
        corpus=archive["digest"],
        complete_script_overlap=len(overlap),
        camera_parameters=sum(int(a.size) for a in mirror.w),
    )


def rehearsal(root):
    scores = read(root / "acting-results.json")
    results = {}
    for name, n in COUNTS.items():
        proofs = read(root / name / "finish-proof.json")
        check(
            len(proofs) == n
            and all("extra" in p and not (p["extra"] or p["skipped"]) for p in proofs),
            name,
        )
        files = sorted((root / name / "finished").glob("*.json"))
        check({p["id"] for p in proofs} == {f.stem for f in files}, name)
        rows = [describe(name, f) for f in files]
        for key, value in summary(rows).items():
            check(scores[name]["finished"][key] == value, (name, key))
        results[name] = dict(
            clips=n, changed=sum(p["changed"] is not None for p in proofs)
        )
        compare = {"curtain": "replayed", "finals": "verified"}.get(name)
        if compare:
            for file in files:
                f = file.with_suffix(".npz")
                check(matched(f, root / name / compare / f.name), file)
            results[name]["matched_worker"] = len(files)
    custody = read(root / "finished-ownership.json")
    check(len(custody) == 240, "Incomplete ownership check")
    for row in custody:
        check(not (row["invalid"] or row["late"] or row["late_admitted"]), row)
        pending = row["case"].endswith("pending")
        check((row["expected"] in row["actions"]) != pending, row)
        if row["sensor"] == "crowd":
            check(not row["lean"] and not row["triggers"], row)
    for split, n in (("audit", 3200), ("stress", 900)):
        report = read(root / "calibrated" / (split + ".json"))
        events = read(root / "calibrated" / (split + "-events.json"))
        check(
            len(events) == report["model"]["n"] == report["reference"]["n"] == n, split
        )
    return dict(panels=results, ownership=len(custody))


def apple(root):
    results = {}
    stats = read(root / "release-results.json")
    for tag in ("release-fixed", "release-timed"):
        seen = {p.stem for p in root.glob("*/" + tag + "/*.json")}
        calls = stats[tag]["cases"]
        check(len(calls) == len(seen) == 109 and seen == {v["key"] for v in calls}, tag)
        info = {k: v for k, v in stats[tag].items() if k != "cases"}
        for name in ("finals", "curtain"):
            files = sorted((root / name / tag).glob("*.json"))
            check(len(files) == COUNTS[name], name)
            rows = [describe(name, f, timed=tag == "release-timed") for f in files]
            positives = [r for r in rows if r["kind"] == "last"]
            info[name] = dict(
                hits=sum(r["paired"] for r in positives),
                opportunities=len(positives),
                early=sum(r["early"] for r in rows),
                controls_with_stance=sum(
                    any(m["family"] != "quotation" for m in r["moves"])
                    for r in rows
                    if r["kind"] != "last"
                ),
            )
        results[tag] = info
    for movie in ("performance", "four"):
        key = read(root / movie / "key.json")
        matched_films = []
        for scene in key:
            folder = root / scene["panel"]
            path = scene["id"] + ".npz"
            if matched(folder / scene["Y"] / path, folder / "release-fixed" / path):
                matched_films.append(scene["id"])
        results[movie] = dict(equal=len(matched_films), total=len(key))
    return results


FILES = {
    "director.npz": "aligned/director.npz",
    "mirror.npz": "calibrated/policy.npz",
    "speech.mp4": "performance/loopy.mp4",
    "mirror.mp4": "camera/loopy.mp4",
    "four.mp4": "four/loopy.mp4",
    "endings.mp4": "outcomes/loopy.mp4",
}


def run(root, sequence, native=False, release=None):
    data = dict(models=checkpoints(root, sequence), simulation=rehearsal(root))
    if native:
        data["mac"] = apple(root)
    if release:
        for name, local in FILES.items():
            check(sha(release / name) == sha(root / local), name)
        data["release"] = {name: sha(release / name) for name in FILES}
    result = json.dumps(data, indent=2, allow_nan=False)
    print(result)
    (
        root / ("verification.json" if native and release else "preflight.json")
    ).write_text(result + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("sequence", type=Path)
    p.add_argument("--native", action="store_true")
    p.add_argument("--release", type=Path)
    run(**vars(p.parse_args()))
