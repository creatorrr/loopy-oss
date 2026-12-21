"""Create an inspectable contact sheet from saved predictions, without inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="loop-64")
args = parser.parse_args()
root = Path(__file__).resolve().parent / "results" / args.name
metrics = json.loads((root / "metrics.json").read_text())
source_label = "camera" if metrics.get("source_kind") == "browser_camera" else "public office"
with np.load(root / "predictions.npz", allow_pickle=False) as saved:
    first = saved["images"][0].transpose(1, 2, 0)
    last = saved["images"][-1].transpose(1, 2, 0)
    depth = saved["depth"][0, ..., 0]
    extrinsic = saved["extrinsic"]
with np.load(root / "cloud.npz", allow_pickle=False) as saved:
    xyz, rgb = saved["points"][::3], saved["colors"][::3] / 255
camera_positions = -np.einsum("nji,nj->ni", extrinsic[:, :3, :3], extrinsic[:, :3, 3])
fig, axs = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
fig.suptitle(
    f"LingBot-Map on M5 Max · {len(extrinsic)} {source_label} frames · "
    f"{metrics['inference_seconds']:.1f} s / {metrics['inference_fps']:.2f} FPS\n"
    "Native MPS · FP32 · room scale not calibrated", fontsize=15,
)
axs[0, 0].imshow(first)
axs[0, 0].set_title("First input view")
axs[0, 1].imshow(last)
axs[0, 1].set_title("Last input view")
for ax in axs[0]:
    ax.axis("off")
im = axs[1, 0].imshow(depth, cmap="magma", vmin=np.percentile(depth, 2), vmax=np.percentile(depth, 98))
axs[1, 0].set_title("Predicted depth · relative units")
axs[1, 0].axis("off")
fig.colorbar(im, ax=axs[1, 0], shrink=0.7)
axs[1, 1].scatter(xyz[:, 0], xyz[:, 2], c=rgb, s=0.5, alpha=0.45, rasterized=True)
axs[1, 1].plot(camera_positions[:, 0], camera_positions[:, 2], color="#e82c69", linewidth=2, label="Estimated camera path")
axs[1, 1].scatter(camera_positions[0, 0], camera_positions[0, 2], c="#10b981", s=40, label="Start")
low, high = np.percentile(xyz[:, [0, 2]], [1, 99], axis=0)
low = np.minimum(low, camera_positions[:, [0, 2]].min(axis=0))
high = np.maximum(high, camera_positions[:, [0, 2]].max(axis=0))
pad = (high - low) * 0.05
axs[1, 1].set_xlim(low[0] - pad[0], high[0] + pad[0])
axs[1, 1].set_ylim(low[1] - pad[1], high[1] + pad[1])
axs[1, 1].set_aspect("equal", adjustable="box")
axs[1, 1].set_title("Point cloud projected onto initial camera X/Z plane")
axs[1, 1].legend(fontsize=8)
fig.savefig(root / "preview.png", dpi=140)
print(root / "preview.png")
