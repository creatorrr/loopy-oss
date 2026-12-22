"""Build short, motion-only Reachy performances from Anne-Charlotte/pollen-dance."""
import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

SOURCE = "Anne-Charlotte/pollen-dance"
REVISION = "5e877d7d0a996f850f1c6107ffb5245e254dbd9a"
# Source seconds and amplitude. Each cut lasts five seconds.
CUTS = {
    "torso_twist": ("reachy-halloween", 0.457, 0.70),
    "little_giant": ("little-giant", 53.225, 0.86),
    "level_up": ("little-robot-level-up", 53.220, 0.96),
}


def excerpt(source, name, start, gain):
    frames = source["set_target_data"]
    head = np.array([row["head"] for row in frames])
    angles = Rotation.from_matrix(head[:, :3, :3]).as_euler("xyz")
    body = [row["body_yaw"] for row in frames]
    ears = [row["antennas"] for row in frames]
    # Smooth the marionette sampling jitter before resampling at 25 Hz.
    raw = np.c_[angles, head[:, :3, 3], body, ears]
    times = np.arange(126) / 25
    smooth = gaussian_filter1d(raw, sigma=5, axis=0)
    values = np.array([np.interp(start + times, source["time"], c) for c in smooth.T]).T
    values = (values - values[0]) * gain
    # Preserve the rhythm while fitting translation to Loopy's desk workspace.
    xyz = values[:, 3:6]
    xyz *= min(1, 0.008 / np.abs(xyz).max())
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, :3] = Rotation.from_euler("xyz", values[:, :3]).as_matrix()
    poses[:, :3, 3] = xyz
    return {
        "description": f"{SOURCE}/{name} at {start}s. Smoothed, scaled, relative motion only.",
        "time": times.tolist(),
        "set_target_data": [
            dict(head=h.tolist(), body_yaw=float(v[6]), antennas=v[7:].tolist())
            for h, v in zip(poses.round(7), values.round(7), strict=True)
        ],
    }


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[2] / "assets/dances"
    for dance, (name, start, gain) in CUTS.items():
        path = hf_hub_download(SOURCE, f"data/{name}.json", revision=REVISION, repo_type="dataset")
        clip = excerpt(json.loads(Path(path).read_text()), name, start, gain)
        (dest / f"{dance}.json").write_text(json.dumps(clip, separators=(",", ":")) + "\n")
