"""Inspect a saved reconstruction without reloading the model or occupying MPS."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

import numpy as np
from lingbot_map.vis import PointCloudViewer

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="loop-64")
parser.add_argument("--port", type=int, default=8765)
args = parser.parse_args()
result = ROOT / "results" / args.name
with np.load(result / "predictions.npz", allow_pickle=False) as saved:
    predictions = {key: saved[key] for key in saved.files}
metrics = json.loads((result / "metrics.json").read_text())
source_label = "Camera scan" if metrics.get("source_kind") == "browser_camera" else "Public example reconstruction"
viewer = PointCloudViewer(
    pred_dict=predictions, port=args.port, downsample_factor=8,
    init_conf_threshold=50.0, show_camera=True,
)
viewer.server.gui.add_markdown(
    f"**Local Mac trial: {args.name}**\n\n"
    f"{metrics['input_shape'][0]} frames · "
    f"{metrics['inference_seconds']:.1f} s inference · "
    f"{metrics['inference_fps']:.2f} FPS on MPS.\n\n"
    f"{source_label}. Scale is not calibrated to meters. "
    "The model has been unloaded; this viewer reads saved results."
)
print(f"Saved reconstruction viewer: http://localhost:{args.port}", flush=True)
viewer.run()
