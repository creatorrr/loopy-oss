"""Evidence for the conversion conventions. Offline; uses the SDK's own IK, never a robot.

    python research/motion-library/conventions.py [-n 20000]

1. Euler order. The dataset's roll/pitch/yaw rebuilt with the SDK's
   create_head_pose convention (scipy extrinsic "xyz") versus intrinsic "XYZ":
   the generator projected every frame onto the reachable set, so the right
   convention should almost never fail the SDK's analytical IK.
2. Direction words. Astra ideas carry machine-written "Direction phases"
   (e.g. "tilts right, turns left"); their recipe signs, and the trajectory
   signs the generator produced from the recipes, fix the sign conventions.
"""

from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))

import motion_library as ml  # noqa: E402


def ik_failures(lib: ml.Library, n: int, seq: str, seed: int = 0) -> tuple[int, int]:
    from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics

    kin = AnalyticalKinematics(automatic_body_yaw=False)
    idx = np.random.default_rng(seed).choice(len(lib.states), n, replace=False)
    bad = 0
    for i in idx:
        s = lib.states[i]
        head = np.eye(4)
        head[:3, :3] = Rotation.from_euler(seq, s[3:6]).as_matrix()
        head[:3, 3] = s[:3]
        try:
            joints = np.asarray(kin.ik(head, float(s[8])))
            bad += not np.isfinite(joints).all()
        except Exception:
            bad += 1
    return bad, n


def direction_words(lib: ml.Library) -> dict:
    words = {"tilts right": "r", "tilts left": "r", "turns left": "y", "turns right": "y",
             "head lowers": "p", "looks up": "p"}
    recipe = collections.Counter()
    for row in lib.rows:
        if "Direction phases:" not in row["idea"]:
            continue
        phases = row["idea"].split("Direction phases:")[1].split(";")
        segments = [s for s in row["recipe"].split("|") if s.strip().startswith("go")]
        for phase, seg in zip(phases, segments, strict=False):  # phases and go-segments align only roughly
            values = dict(re.findall(r"\b([rypez])=(-?[\d.]+)", seg))
            for word, key in words.items():
                if word in phase and key in values and float(values[key]) != 0:
                    recipe[(word, "+" if float(values[key]) > 0 else "-")] += 1
    agree = {}
    for key, col in (("r", 3), ("y", 5)):
        hits = total = 0
        for ep, row in enumerate(lib.rows):
            m = re.search(rf"\b{key}=(-?[\d.]+)", row["recipe"])
            if not m or abs(float(m.group(1))) < (5 if key == "r" else 10):
                continue
            s = lib.episode(ep)[:, col] - lib.episode(ep)[0, col]
            peak = s[np.argmax(np.abs(s))]
            hits += np.sign(peak) == np.sign(float(m.group(1)))
            total += 1
        agree[key] = (int(hits), total)
    return {"phase_word_recipe_sign": dict(recipe), "first_recipe_sign_matches_trajectory_peak": agree}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=20000)
    args = ap.parse_args(argv)
    lib = ml.load_library()
    for seq, label in (("xyz", "extrinsic xyz (SDK create_head_pose)"), ("XYZ", "intrinsic XYZ")):
        bad, n = ik_failures(lib, args.n, seq)
        print(f"IK failures, {label}: {bad}/{n} frames ({100 * bad / n:.2f}%)")
    d = direction_words(lib)
    print("Direction-phase word vs recipe sign:")
    for (word, sign), count in sorted(d["phase_word_recipe_sign"].items()):
        print(f"  {word:12s} {sign} {count}")
    for key, (hits, total) in d["first_recipe_sign_matches_trajectory_peak"].items():
        print(f"First recipe {key}= sign matches the trajectory's peak {'roll' if key == 'r' else 'yaw'} sign: "
              f"{hits}/{total} ({100 * hits / total:.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
