"""Replay the preselected wave reader and v57 on the same sealed desk takes."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
from train_wave_events import FPS, measure, scores, triggers, windows


def compare(root, pilot):
    selection = json.loads((root / "selection.json").read_text())
    selected = selection["selected"]
    report = {}
    for name, path in (
        ("v57", pilot / "rgb-mesh-255.joblib"),
        (selected, root / (selected + "-255.joblib")),
    ):
        if (
            name == selected
            and hashlib.sha256(path.read_bytes()).hexdigest() != selection["sha256"]
        ):
            raise ValueError("Selected checkpoint changed since calibration")
        saved = joblib.load(path)
        report[name] = {}
        for take, kinds in (
            ("desk1", ("wrist", "finger")),
            ("desk2", ("finger", "wrist")),
        ):
            data = root / "desk"
            intervals = json.loads((data / (take + "-intervals.json")).read_text())
            clock = json.loads((data / (take + "-clock.json")).read_text())
            row = dict(cache=take + ".npz", positive=True)
            bag = windows(data, row)
            seq = scores(saved["model"], bag)
            cues = triggers(seq, saved["threshold"])
            events = []
            for kind, (lo, hi) in zip(kinds, intervals, strict=True):
                hits = [t for t in cues if lo <= t <= hi + 2]
                events.append(
                    dict(
                        kind=kind,
                        interval=[lo, hi],
                        delay_s=(hits[0] - lo) / FPS if hits else None,
                        one_tick_early=lo - 1 in cues,
                        missing_camera_ticks=sum(
                            c["source_index"] is None for c in clock[lo : hi + 1]
                        ),
                    )
                )
            report[name][take] = dict(
                cues=cues,
                events=events,
                control_replies={
                    entry["action"]: [
                        t
                        for t in cues
                        if entry["interval"][0] <= t <= entry["interval"][1]
                    ]
                    for entry in json.loads(
                        (data / "control-intervals.json").read_text()
                    )[take]
                },
                summary=measure([(row, intervals, seq)], saved["threshold"]),
            )
    (root / "fresh-desk.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    compare(args.root, args.pilot)
