"""Check correction labels, sensor availability, paired media and train/evaluation separation."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan

from .actions import empty_action
from .audio import RATE
from .corpus import restore
from .spatial_corrections import REPEATS, Trial, specs


def audit(root):
    summary = {}
    seeds = set()
    for split, n in REPEATS.items():
        counters = Counter()
        rooms = set()
        seen = set()
        for g in range(n):
            sounds = set()
            sensory = {}
            for spec in specs(split, g):
                folder = root / split / f"{spec['index']:05d}"
                e = json.loads((folder / "episode.json").read_bytes())
                assert all(e[k] == v for k, v in spec.items())
                seen.add(e["seed"])
                rooms.add(e["room"])
                rate, wav = wavfile.read(folder / "audio.wav")
                assert rate == RATE and len(wav) == 120000 and np.isfinite(wav).all()
                current = Pose(**e["initial_pose"])
                last_command = current
                assert len(e["steps"]) == 30
                if e["correction_task"] == "sound_side":
                    sounds.add(hashlib.sha256(wav.tobytes()).hexdigest())
                for i, r in enumerate(e["steps"]):
                    o = r["observation"]
                    assert not (
                        {"desired_side", "source_offset_deg", "behind", "case", "seed"}
                        & o.keys()
                    )
                    np.testing.assert_allclose(
                        o["state"],
                        [getattr(current, f.name) for f in fields(Pose)],
                        atol=1e-5,
                    )
                    assert all(t <= o["time"][0] + 1e-5 for t in o["exposure"])
                    tr = decode_plan(r["proposal"], current, last_command)
                    lab = tr[1] if tr else r["proposal"]
                    for k, v in lab.items():
                        np.testing.assert_allclose(v, r["action"][k], atol=1e-5)
                    assert not r["receipt"]["invalid"]
                    current = Pose(*r["receipt"]["measured"])
                    last_command = Pose(*r["receipt"]["commanded"])
                    src = restore(folder, o, wav)
                    assert src["rgb"].shape == (6, 180, 320, 3) and src[
                        "audio"
                    ].shape == (32000,)
                    if "sound_direction" in o:
                        valid, speech, left, age = o["sound_direction"]
                        assert (
                            valid in (0, 1)
                            and speech in (0, 1)
                            and -1 <= left <= 1
                            and 0 <= age <= 1
                        )
                        if not valid:
                            assert not any(o["sound_direction"])
                        if not speech:
                            assert left == 0
                        counters[
                            "fresh_voice"
                            if speech
                            else "fresh_quiet"
                            if valid
                            else "missing_or_stale"
                        ] += 1
                        # This dataset uses E2B, which cannot see the added cue. Its quartet
                        # must have identical causal inputs and student actions modulo the cue.
                        h = hashlib.sha256(
                            src["rgb"].tobytes() + src["audio"].tobytes()
                        ).hexdigest()
                        context = {k: v for k, v in o.items() if k != "sound_direction"}
                        pair = (h, context, r["executed_student_action"])
                        previous = sensory.setdefault(i, pair)
                        assert previous == pair
                    counters["decisions"] += 1
                    counters["corrective_plans"] += bool(r["action"]["count"])
                    counters["teacher_continue_student_reissues"] += bool(
                        not r["action"]["count"]
                        and r["executed_student_action"]["count"]
                    )
                counters["episodes"] += 1
            assert len(sounds) == 1
        assert not seeds & seen
        seeds |= seen
        summary[split] = dict(
            **counters, rooms=sorted(rooms), unique_seeds=len(seen), paired_quartets=n
        )
    assert not (set(summary["train"]["rooms"]) & set(summary["test"]["rooms"]))
    return summary


def replay(root, bakes, corpus):
    curves = json.loads((corpus / "design.json").read_bytes())["teacher"]["curves"]
    verified = 0
    for split, n in REPEATS.items():
        for g in range(n):
            for ep in specs(split, g):
                path = root / split / f"{ep['index']:05d}"
                rows = json.loads((path / "episode.json").read_bytes())["steps"]
                _, audio = wavfile.read(path / "audio.wav")
                tr = Trial(bakes, ep, curves)
                try:
                    for row in rows:
                        obs, proposal, side = tr.observe()
                        recorded = restore(path, row["observation"], audio)
                        for k in (
                            "rgb",
                            "audio",
                            "state",
                            "poses",
                            "exposure",
                            "time",
                            "issued",
                        ):
                            np.testing.assert_allclose(
                                obs[k], recorded[k], rtol=0, atol=1e-5
                            )
                        assert (
                            obs["instruction"] == recorded["instruction"]
                            and side == row["desired_side"]
                        )
                        np.testing.assert_allclose(
                            obs.get("sound_direction", []),
                            recorded.get("sound_direction", []),
                        )
                        for k, v in proposal.items():
                            np.testing.assert_allclose(v, row["proposal"][k], atol=1e-5)
                        student = empty_action()
                        for k, v in row["executed_student_action"].items():
                            student[k] = (
                                int(v)
                                if k == "count"
                                else np.asarray(v, dtype=student[k].dtype)
                            )
                        _, _, _, _, receipt = tr.env.step(student)
                        np.testing.assert_allclose(
                            receipt["measured"], row["receipt"]["measured"], atol=1e-5
                        )
                        verified += 1
                finally:
                    tr.env.close()
    return verified


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", nargs=2, metavar=("BAKES", "CORPUS"), type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    stats = audit(args.root)
    if args.replay:
        stats["replayed_decisions"] = replay(args.root, *args.replay)
    args.out.write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)
