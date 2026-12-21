"""Compare frozen wave motors at postures sampled from other published Reachy moves."""

import argparse
import hashlib
import json
from dataclasses import astuple
from pathlib import Path

import numpy as np
from body_gym.social_gestures import SocialGestures
from scipy.spatial.transform import Rotation
from train_elevated_wave import score_action

from loopy.motion.body import Pose
from loopy.motion.generated import validate_path
from loopy.motion.reach import WriterCheck


def source_states(data):
    samples = data["set_target_data"]
    matrix = np.asarray([s["head"] for s in samples])
    angles = Rotation.from_matrix(matrix[:, :3, :3]).as_euler("xyz", degrees=True)
    indices = np.unique(
        np.r_[
            np.linspace(0, len(samples) - 1, 7, dtype=int),
            np.argmin(angles[:, 1]),
            np.argmax(angles[:, 1]),
        ]
    )
    for i in indices:
        # Gaze and platform posture are the test variables. Hold the ears at
        # the same pair throughout, including in sources with expressive ears.
        yield (
            int(i),
            np.array(
                [
                    *angles[i],
                    np.degrees(samples[i]["body_yaw"]),
                    -12.0,
                    12.0,
                    *matrix[i, :3, 3],
                ]
            ),
        )


def support(origin):
    try:
        p = Pose(*origin)
        validate_path((p,), p, WriterCheck(), {})
    except ValueError:
        return False
    return True


def audit(args):
    index = json.loads((args.output / "anne-charlotte-index.json").read_text())
    moves = {r["name"]: r for r in index["moves"]}
    heads = [
        SocialGestures(args.baseline),
        SocialGestures(args.output / "selected/social-gestures.npz"),
    ]
    center = np.array(astuple(Pose(right=-12.0, left=12.0)))
    results = {}
    for file in sorted((args.output / "published").glob("*.json")):
        name = file.stem
        rows = []
        for i, state in source_states(json.loads(file.read_text())):
            row = {"source_index": i, "raw_supported": support(state)}
            if name != "waiting":
                # Full scale first. For an unsupported authored start, take the
                # largest fixed fractional scale toward awake neutral that passes.
                for gain in (1.0, 0.8, 0.6, 0.4, 0.2):
                    origin = center + gain * (state - center)
                    if not support(origin):
                        continue
                    case = {"command": origin, "measured": origin}
                    row["gain"] = gain
                    for key, model in zip(("v53", "v60"), heads, strict=True):
                        action = model.propose(
                            "wave",
                            origin,
                            8,
                            [0.45, 0.85, 0.90],
                            commanded_state=origin,
                        )
                        row[key] = score_action(action, case)
                    break
            rows.append(row)
        results[name] = {
            "source": moves[name]["source_url"],
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "starts": rows,
        }
    (args.output / "published-starts.json").write_text(json.dumps(results, indent=2))
    for name, data in results.items():
        rows = data["starts"]
        print(
            name,
            len(rows),
            sum(r["raw_supported"] for r in rows),
            sum("gain" in r for r in rows),
            *(
                sum(r.get(k, {}).get("shape", False) for r in rows)
                for k in ("v53", "v60")
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    audit(parser.parse_args())
