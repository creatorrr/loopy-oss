"""Fit two equal-weight wave readers and replay the frozen v57 comparison suite."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import wave_crops
import wave_hands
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
    triggers,
    windows,
)


def aligned_views(source, out, labels):
    with labels.open() as stream:
        original = {
            r["clip"]: r
            for r in csv.DictReader(stream)
            if r["actor"] == "a" and r["view"] == "rgb"
        }
    files = []
    examples = {}
    for view, suffix in (("cutout", "cutout0"), ("depth-cutout", "depth-cutout18")):
        examples[view] = []
        folder = source / f"renders-{view}" / "a"
        for action in ("finger", "wrist", "hold", "stop"):
            stem = f"{action}-{suffix}"
            meta = json.loads((folder / f"{action}-projection.json").read_text())[stem]
            first = meta["first_source_tick"]
            video = folder / f"{stem}.mp4"
            digest = hashlib.sha256(video.read_bytes()).hexdigest()
            # Use exactly the same source ticks, including the causal warm-up.
            aligned = out / "clips" / f"{stem}-{digest[:12]}.mkv"
            aligned.parent.mkdir(exist_ok=True, parents=True)
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(video),
                    "-map",
                    "0:v:0",
                    "-vf",
                    f"trim=start_frame={5 - first}:end_frame={35 - first},setpts=PTS-STARTPTS",
                    "-c:v",
                    "ffv1",
                    str(aligned),
                ],
                check=True,
            )
            interval = original[action]["wave_ticks"]
            spans = [
                tuple(int(t) - 5 for t in part.split("-"))
                for part in interval.split("|")
                if part
            ]
            row = dict(
                path=str(aligned),
                cache=aligned.stem + ".npz",
                positive=bool(spans),
                split="train",
                domain="generated",
                action=action,
                view=view,
            )
            wave_crops.extract((row, out / "features"), max_ticks=None)
            wave_hands.extract((out, row))
            bag = windows(out, row)
            if (
                first > 5
                or bag[2] != 30
                or any(not 0 <= lo <= hi < 30 for lo, hi in spans)
            ):
                raise ValueError(f"Invalid source clock or labels for {video}")
            examples[view].append((row, spans, bag))
            files.append(
                dict(
                    actor="a",
                    action=action,
                    source=str(video),
                    sha256=digest,
                    source_ticks=[5, 34],
                    local_wave_ticks=spans,
                    view=view,
                )
            )
    (out / "views.json").write_text(json.dumps(files, indent=2))
    return examples


def report_at(predictions, threshold):
    public = [x for x in predictions if x[0]["domain"] in ("natural", "utd")]
    phone = [
        x for x in public if x[0]["domain"] == "natural" and x[0]["split"] == "test"
    ]
    desk = [x for x in predictions if x[0]["domain"] == "desk"]
    actor_d = [x for x in predictions if x[0]["domain"] == "generated"]
    cue_ticks = triggers(desk[0][2], threshold)
    return dict(
        threshold=threshold,
        public=evaluate(public, threshold, "test"),
        phone_controls={
            action: measure([x for x in phone if x[0]["action"] == action], threshold)[
                "false"
            ]
            for action in sorted(
                {x[0]["action"] for x in phone if not x[0]["positive"]}
            )
        },
        desk=measure(desk, threshold),
        desk_cues=cue_ticks,
        desk_intervals=desk[0][1],
        actor_d=measure(actor_d, threshold),
    )


def run(public, desk, source, out):
    out.mkdir(parents=True, exist_ok=True)
    labels = Path(__file__).with_name("generated_wave_intervals.csv")
    generated = samples(source, labels, include_mesh=True)
    extra = aligned_views(source, out, labels)
    data = prepare(
        public, load_annotations(Path(__file__).with_name("public_wave_intervals.csv"))
    )
    training = [
        x
        for x in data + desk_training_examples(desk) + generated
        if x[0]["split"] == "train"
    ]
    desk_row = dict(cache="acceptance.npz", positive=True, split="test", domain="desk")
    suite = [x for x in data + generated if x[0]["split"] != "train"]
    suite.append(
        (
            desk_row,
            json.loads((desk / "acceptance-intervals.json").read_text()),
            windows(desk, desk_row),
        )
    )
    teacher = joblib.load(public / "clean/checkpoints/hand-first-real-255.joblib")[
        "model"
    ]
    frozen = joblib.load(source / "rgb-mesh-255.joblib")
    historical = json.loads((source / "wave-results.json").read_text())["rgb-mesh"]
    report = {}
    for name, addition in (
        ("v57", None),
        ("frontal-repeat", extra["cutout"] + extra["cutout"]),
        ("frontal-oblique", extra["cutout"] + extra["depth-cutout"]),
    ):
        model = (
            frozen["model"]
            if addition is None
            else fit(training + addition, teacher, True, 255)
        )
        predictions = [(row, spans, scores(model, bag)) for row, spans, bag in suite]
        threshold = frozen["threshold"] if addition is None else calibrate(predictions)
        calibrated = report_at(predictions, threshold)
        if addition is None:
            for metric in ("public", "desk", "actor_d", "threshold"):
                if calibrated[metric] != historical[metric]:
                    raise ValueError(f"v57 replay differs on {metric}")
        else:
            joblib.dump(
                dict(model=model, threshold=threshold, fps=FPS),
                out / f"{name}-255.joblib",
                compress=3,
            )
        report[name] = dict(
            calibrated=calibrated, shared=report_at(predictions, frozen["threshold"])
        )
        print(name, threshold, calibrated["desk_cues"], flush=True)
    (out / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "desk", "source", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.public, args.desk, args.source, args.out)
