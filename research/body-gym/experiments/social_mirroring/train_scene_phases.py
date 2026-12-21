"""Fit tilt and approach phase readers from causal face tracks and reviewed intervals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix


def track_features(rows):
    reference = []
    previous = []
    vectors = []
    for row in rows:
        current = row["face"]
        if current is None:
            previous.clear()
            vectors.append([0.0] * 8)
            continue
        x, y, roll, size = current
        if len(reference) < 3:
            reference.append(current)
        base = np.median(reference, axis=0)
        previous.append(
            [x - base[0], y - base[1], roll - base[2], np.log(size / base[3])]
        )
        smooth = np.median(previous[-3:], axis=0)
        delta = smooth - previous[max(len(previous) - 5, 0)]
        vectors.append(
            [
                1,
                abs(smooth[0]),
                smooth[1],
                abs(smooth[2]),
                smooth[3],
                delta[1],
                abs(delta[2]),
                delta[3],
            ]
        )
    return np.array(vectors)


def interval_mask(text, n):
    mask = np.zeros(n, bool)
    for span in text.split("|"):
        if span:
            lo, hi = map(int, span.split("-"))
            if not 0 <= lo <= hi < n:
                raise ValueError(span)
            mask[lo : hi + 1] = True
    return mask


def annotate(root, annotations):
    clips, tracks = [], []
    with annotations.open() as stream:
        for label in csv.DictReader(stream):
            actor, name = label["actor"], label["clip"]
            video = root / "videos" / actor / (name + ".mp4")
            if hashlib.sha256(video.read_bytes()).hexdigest() != label["sha256"]:
                raise ValueError(f"Scene annotation and video differ: {video}")
            rows = json.loads((root / "review" / f"{actor}-{name}.json").read_text())
            n = len(rows)
            masks = {
                k: interval_mask(label[k], n)
                for k in ("tilt", "near", "face_absent", "ball_visible")
            }
            x = track_features(rows)
            clips.append((actor, name, x, masks))
            last_face = last_ball = None
            for row in rows:
                t = row["tick"]
                if row["face"] is not None:
                    last_face = [t, *row["face"][:2]]
                if row["ball"] is not None:
                    last_ball = [t, *row["ball"]]
                tracks.append(
                    dict(
                        video=f"videos/{actor}/{name}.mp4",
                        tick=t,
                        fps=8,
                        split="test" if actor == "d" else "train",
                        face_xy_roll_width=row["face"],
                        ball_xy=row["ball"],
                        last_detected_face=last_face,
                        last_detected_ball=last_ball,
                        reviewed={k: bool(v[t]) for k, v in masks.items()},
                    )
                )
    with (root / "scene-observations.jsonl").open("w") as stream:
        for r in tracks:
            stream.write(json.dumps(r) + "\n")
    return clips, tracks


def run(root, labels):
    clips, tracks = annotate(root, labels)
    report = {}
    for cue in ["tilt", "near"]:
        train = [(x, m[cue]) for actor, _, x, m in clips if actor != "d"]
        model = ExtraTreesClassifier(
            n_estimators=96,
            random_state=57,
            min_samples_leaf=3,
            class_weight="balanced",
        )
        model.fit(
            np.concatenate([x for x, _ in train]), np.concatenate([y for _, y in train])
        )
        joblib.dump(model, root / (cue + "-phase.joblib"))
        result = {}
        for actor, name, x, masks in clips:
            if actor != "d":
                continue
            result[name] = confusion_matrix(
                masks[cue], model.predict(x), labels=[False, True]
            ).tolist()
        report[cue] = dict(
            held_ticks=np.sum(list(result.values()), axis=0).tolist(),
            clips=result,
            matrix_order=["negative", "positive"],
        )
    for field, cue, name in [
        ("face_xy_roll_width", "face_absent", "pursuit"),
        ("ball_xy", "ball_visible", "object"),
    ]:
        subset = [
            r
            for r in tracks
            if r["split"] == "test" and r["video"].endswith("/" + name + ".mp4")
        ]
        report[cue] = confusion_matrix(
            [r["reviewed"][cue] for r in subset],
            [
                (r[field] is None) if cue == "face_absent" else (r[field] is not None)
                for r in subset
            ],
            labels=[False, True],
        ).tolist()
    (root / "scene-phase-results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("labels", type=Path)
    a = p.parse_args()
    run(a.root, a.labels)
