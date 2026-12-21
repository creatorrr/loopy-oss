"""Generate three constrained SOMA takes; the renderer adds a finger-only fourth."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from kimodo import load_model
from kimodo.constraints import FullBodyConstraintSet
from kimodo.tools import seed_everything
from scipy.spatial.transform import Rotation

MODEL = "Kimodo-SOMA-RP-v1.2"
PROMPTS = {
    "broad": "A seated person waves hello with their raised right forearm while facing forward.",
    "wrist": "Sitting still, a person waves hello by rocking their raised right hand side to side at the wrist.",
    "hold": "A seated person holds up their right palm facing forward and keeps the hand still.",
}


def rotation(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def keyframes(skel, gesture, spacing=9, amplitude=24.0, elbow=52.0):
    """Full-body anchors in SOMA's right-handed Y-up, forward-Z coordinate system."""
    frames = [0, 15, *range(15 + spacing, 102, spacing), 105, 119]
    parents = skel.joint_parents.tolist()
    poses = []
    for i, frame in enumerate(frames):
        beat = (-1) ** i if 15 < frame < 102 else 0
        arm = amplitude * beat if gesture == "broad" else 0
        wrist = amplitude * beat if gesture == "wrist" else 0
        absolute = {
            "LeftLeg": rotation("x", -84),
            "RightLeg": rotation("x", -84),
            "LeftShin": rotation("x", 5),
            "RightShin": rotation("x", 5),
            "LeftArm": rotation("z", -70),
            "LeftForeArm": rotation("y", -72) @ rotation("z", -25),
            "RightArm": rotation("z", elbow + arm / 3),
            "RightForeArm": rotation("z", -83 + arm),
            "RightHand": rotation("z", wrist + arm)
            @ rotation("y", 82)
            @ rotation("z", -90),
        }
        world, local = [], []
        for name, parent in zip(skel.bone_order_names, parents, strict=True):
            prev = np.eye(3) if parent < 0 else world[parent]
            current = absolute.get(name, prev)
            world.append(current)
            local.append(prev.T @ current)
        poses.append(local)
    device = skel.device
    rots = torch.tensor(np.asarray(poses), dtype=torch.float32, device=device)
    roots = torch.zeros((len(poses), 3), device=device)
    roots[:, 1] = 0.57
    global_rots, joints, _ = skel.fk(rots, roots)
    return FullBodyConstraintSet(
        skel, torch.tensor(frames, device=device), joints, global_rots
    )


def generate(model, out, seed, vary):
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed)
    params = (
        dict(
            spacing=int(rng.integers(7, 14)),
            amplitude=float(rng.uniform(16, 34)),
            elbow=float(rng.uniform(38, 61)),
        )
        if vary
        else {}
    )
    for gesture, prompt in PROMPTS.items():
        seed_everything(seed)
        constraint = keyframes(model.skeleton, gesture, **params)
        with torch.inference_mode():
            result = model(
                [prompt],
                [120],
                num_samples=1,
                num_denoising_steps=100,
                constraint_lst=[constraint],
                multi_prompt=True,
                post_processing=False,
                return_numpy=True,
            )
        np.savez_compressed(
            out / f"{gesture}.npz",
            **{k: result[k][0] for k in ("posed_joints", "global_rot_mats")},
        )
        print(gesture, result["posed_joints"].shape, flush=True)
    (out / "generation.json").write_text(
        json.dumps(
            dict(
                model=MODEL,
                prompts=PROMPTS,
                seed=seed,
                anchor_parameters=params,
                fps=30,
                steps=100,
                frames=120,
                post_processing=False,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    model = load_model(MODEL, device="cuda")
    if args.seeds:
        for seed in args.seeds:
            generate(model, args.output / str(seed), seed, vary=True)
    else:
        generate(model, args.output, 1103, vary=False)
