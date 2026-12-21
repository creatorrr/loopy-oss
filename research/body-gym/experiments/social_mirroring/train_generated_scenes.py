"""Compare RGB and reconstruction additions against the saved desk-adapted reader."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import wave_crops
import wave_hands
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


def samples(root, labels, include_mesh):
    rows = []
    with labels.open() as stream:
        for item in csv.DictReader(stream):
            if item["wave_ticks"] == "unclear" or (
                item["view"] != "rgb" and not include_mesh
            ):
                continue
            source = "videos" if item["view"] == "rgb" else "renders"
            path = root / source / item["actor"] / (item["clip"] + ".mp4")
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Wave annotation and video differ: {path}")
            intervals = [
                tuple(map(int, s.split("-")))
                for s in item["wave_ticks"].split("|")
                if s
            ]
            row = dict(
                path=str(path),
                cache=f"{source}/{item['actor']}-{path.stem}.npz",
                positive=bool(intervals),
                split="test" if item["actor"] == "d" else "train",
                domain="generated",
                action=item["clip"],
                view=item["view"],
            )
            wave_crops.extract((row, root / "features"), max_ticks=None)
            wave_hands.extract((root, row))
            bag = windows(root, row)
            if any(not 0 <= lo <= hi < bag[2] for lo, hi in intervals):
                raise ValueError((path, intervals, bag[2]))
            rows.append((row, intervals, bag))
    return rows


def run(public, desk, root, labels, mesh):
    ann = load_annotations(Path(__file__).with_name("public_wave_intervals.csv"))
    data = prepare(public, ann)
    training = data + desk_training_examples(desk)
    teacher = joblib.load(public / "clean/checkpoints/hand-first-real-255.joblib")[
        "model"
    ]
    previous = joblib.load(desk / "models/timed-desk-255.joblib")
    generated = samples(root, labels, mesh)
    desk_row = {
        "cache": "acceptance.npz",
        "positive": True,
        "split": "test",
        "domain": "desk",
    }
    held = (
        desk_row,
        json.loads((desk / "acceptance-intervals.json").read_text()),
        windows(desk, desk_row),
    )
    suite = [
        entry for entry in data + generated + [held] if entry[0]["split"] != "train"
    ]
    rgb = [x for x in generated if x[0]["view"] == "rgb"]
    hands_only = [
        x for x in rgb if x[0]["action"] in ("hold", "wrist", "stop", "finger")
    ]
    arms = [
        ("baseline", previous["model"]),
        ("rgb-hands", fit(training + hands_only, teacher, True, 255)),
        ("rgb", fit(training + rgb, teacher, True, 255)),
    ]
    if mesh:
        if not any(x[0]["view"] != "rgb" for x in generated):
            raise ValueError("No approved mesh views")
        arms.append(("rgb-mesh", fit(training + generated, teacher, True, 255)))
    report = {}
    for name, model in arms:
        rec = [(row, spans, scores(model, bag)) for row, spans, bag in suite]
        threshold = previous["threshold"] if name == "baseline" else calibrate(rec)
        public_rec = [x for x in rec if x[0]["domain"] in ("utd", "natural")]
        phone = [
            x
            for x in public_rec
            if x[0]["domain"] == "natural" and x[0]["split"] == "test"
        ]
        report[name] = dict(
            threshold=threshold,
            public=evaluate(public_rec, threshold, "test"),
            public_controls={
                k: measure([x for x in phone if x[0]["action"] == k], threshold)[
                    "false"
                ]
                for k in sorted({x[0]["action"] for x in phone if not x[0]["positive"]})
            },
            desk=measure([x for x in rec if x[0]["domain"] == "desk"], threshold),
            actor_d=measure(
                [x for x in rec if x[0]["domain"] == "generated"], threshold
            ),
        )
        if name != "baseline":
            joblib.dump(
                dict(model=model, threshold=threshold, fps=FPS),
                root / f"{name}-255.joblib",
                compress=3,
            )
    (root / "wave-results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "desk", "root", "labels"):
        p.add_argument(name, type=Path)
    p.add_argument("--mesh", action="store_true")
    a = p.parse_args()
    run(a.public, a.desk, a.root, a.labels, a.mesh)
