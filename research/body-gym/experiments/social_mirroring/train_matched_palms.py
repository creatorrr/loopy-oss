"""Compare two palm-versus-wave timing fits on the frozen v57 suite."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import wave_crops
import wave_hands
from train_cutout_views import report_at
from train_generated_scenes import samples
from train_wave_events import (
    FPS,
    calibrate,
    desk_training_examples,
    evaluate,
    fit,
    load_annotations,
    measure,
    prepare,
    scores,
    windows,
)


def intervals(value):
    return [tuple(map(int, span.split("-"))) for span in value.split("|") if span]


def additions(root):
    rows = []
    with (root / "reviewed.csv").open() as stream:
        for label in csv.DictReader(stream):
            actor, action = label["actor"], label["action"]
            video = root / "videos" / actor / (action + ".mp4")
            digest = hashlib.sha256(video.read_bytes()).hexdigest()
            if digest != label["sha256"]:
                raise ValueError(video)
            if label["wave"] == "unclear":
                continue
            spans, palms = intervals(label["wave"]), intervals(label["palm"])
            row = dict(
                path=str(video),
                cache=f"{actor}-{action}-{digest[:12]}.npz",
                positive=bool(spans),
                split="test" if actor in ("k", "l") else "train",
                domain="matched",
                action=action,
                actor=actor,
                palm_intervals=palms,
            )
            wave_crops.extract((row, root / "features"), max_ticks=None)
            wave_hands.extract((root, row))
            bag = windows(root, row)
            if any(not 0 <= lo <= hi < bag[2] for lo, hi in spans + palms):
                raise ValueError(video)
            rows.append((row, spans, bag))
    return rows


def predict(model, suite):
    return [(r, labels, scores(model, bag)) for r, labels, bag in suite]


def run(public, desk, source, out):
    added = additions(out)
    original = samples(
        source, Path(__file__).with_name("generated_wave_intervals.csv"), True
    )
    public_rows = prepare(
        public, load_annotations(Path(__file__).with_name("public_wave_intervals.csv"))
    )
    data = public_rows + desk_training_examples(desk) + original + added
    training = [x for x in data if x[0]["split"] == "train"]
    valid = [x for x in public_rows if x[0]["split"] == "val"]
    desk_row = dict(cache="acceptance.npz", split="test", domain="desk", positive=True)
    suite = [x for x in public_rows + original if x[0]["split"] == "test"]
    suite.append(
        (
            desk_row,
            json.loads((desk / "acceptance-intervals.json").read_text()),
            windows(desk, desk_row),
        )
    )
    holdout = [x for x in added if x[0]["split"] == "test"]
    teacher = joblib.load(public / "clean/checkpoints/hand-first-real-255.joblib")[
        "model"
    ]
    frozen = joblib.load(source / "rgb-mesh-255.joblib")
    checkpoints = {"v57": frozen}
    ranks = {}
    for name, weighted in (("matched", False), ("weighted-palm", True)):
        model = fit(training, teacher, True, 255, emphasize_palm=weighted)
        preds = predict(model, valid)
        thresh = calibrate(preds)
        per_domain = evaluate(preds, thresh, "val").values()
        ranks[name] = (
            sum(s["hits"] / s["events"] for s in per_domain),
            -sum(s["false"] for s in per_domain),
            -sum(s["p90_s"] if s["p90_s"] is not None else 5 for s in per_domain),
        )
        checkpoints[name] = dict(model=model, threshold=thresh, fps=FPS)
        joblib.dump(checkpoints[name], out / (name + "-255.joblib"), compress=3)
    selected = max(ranks, key=ranks.get)
    (out / "selection.json").write_text(
        json.dumps(
            dict(
                selected=selected,
                validation_ranks=ranks,
                sha256=hashlib.sha256(
                    (out / (selected + "-255.joblib")).read_bytes()
                ).hexdigest(),
                reviewed_sha256=hashlib.sha256(
                    (out / "reviewed.csv").read_bytes()
                ).hexdigest(),
            ),
            indent=2,
        )
    )
    results = {}
    for name, ck in checkpoints.items():
        preds, held = predict(ck["model"], suite), predict(ck["model"], holdout)
        results[name] = dict(
            calibrated=report_at(preds, ck["threshold"]),
            shared=report_at(preds, frozen["threshold"]),
            held_actors=measure(held, ck["threshold"]),
        )
    reference = json.loads((source / "wave-results.json").read_text())["rgb-mesh"]
    if any(
        results["v57"]["calibrated"][key] != reference[key]
        for key in ("desk", "public", "actor_d")
    ):
        raise ValueError("Frozen suite failed to reproduce v57")
    (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("public", "desk", "source", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.public, args.desk, args.source, args.out)
