"""Local comparison of saved geometry and display settings; no inference."""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

os.umask(0o077)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
import numpy as np
import viser
import viser.transforms as tf
from lingbot_map.utils.geometry import unproject_depth_map_to_point_map
from lingbot_map.vis.presentation import orient_scene, apply_orientation

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--variant")
parser.add_argument("--name-label", default="Original reconstruction")
parser.add_argument("--port", type=int, default=8769)
args = parser.parse_args()
data = {}
orientation = None
for label, name in [(args.name_label, args.name), ("Longer context", args.variant)]:
    if not name:
        continue
    with np.load(ROOT / "results" / name / "predictions.npz") as z:
        depth, confidence = z["depth"], z["depth_conf"]
        extrinsic, intrinsic = z["extrinsic"], z["intrinsic"]
        images = (z["images"].transpose(0, 2, 3, 1) * 255).clip(0, 255).astype(np.uint8)
    points = list(unproject_depth_map_to_point_map(depth, extrinsic, intrinsic))
    rotations = extrinsic[:, :3, :3].transpose(0, 2, 1).copy()
    translations = -np.einsum("nij,nj->ni", rotations, extrinsic[:, :3, 3])
    cameras = {"R": list(rotations), "t": list(translations)}
    if orientation is None:
        rot, center, info = orient_scene(points, cameras, None)
        orientation = (rot, center)
    else:
        apply_orientation(points, cameras, *orientation)
    data[label] = dict(name=name, points=points, images=images, confidence=confidence,
                       cameras=cameras, intrinsic=intrinsic,
                       footprint=float(np.median(depth) / np.median(intrinsic[:, 0, 0])))

server = viser.ViserServer(host="127.0.0.1", port=args.port)
server.gui.configure_theme(control_layout="collapsible")
server.scene.set_up_direction("-y")
server.gui.add_markdown("## Room detail comparison\nSame saved capture. Orbit with drag; scroll to zoom.")
source = server.gui.add_dropdown("Reconstruction", tuple(data), initial_value=next(iter(data)))
style = server.gui.add_dropdown("Display", ("Fine points", "Previous coarse display"))
status = server.gui.add_markdown("")
overview = server.gui.add_button("Room overview")
with server.gui.add_folder("Surface inspection"):
    discard = server.gui.add_slider("Filter weakest points (%)", min=0, max=90, step=5, initial_value=50)
    stride = server.gui.add_slider("Keep one point in", min=1, max=10, step=1, initial_value=3)
    size = server.gui.add_slider("Point size", min=0.25, max=3, step=0.25, initial_value=0.75)
    single = server.gui.add_checkbox("Only selected frame", False)
    frame = server.gui.add_slider("Frame", min=0, max=len(data[source.value]["images"])-1, step=1, initial_value=0)
    from_camera = server.gui.add_button("View from selected camera")
    picture = server.gui.add_image(data[source.value]["images"][0], label="Source image")
lock = threading.Lock()

def render():
    with lock:
        item = data[source.value]
        coarse = style.value == "Previous coarse display"
        threshold = 1.5 if coarse else float(np.percentile(item["confidence"], discard.value))
        step = 10 if coarse else int(stride.value)
        chosen = [int(frame.value)] if single.value else range(len(item["points"]))
        pts, cols = [], []
        for i in chosen:
            p = item["points"][i].reshape(-1, 3)
            c = item["images"][i].reshape(-1, 3)
            valid = np.isfinite(p).all(axis=1) & (item["confidence"][i].ravel() > threshold)
            ids = np.flatnonzero(valid)[::step]
            pts.append(p[ids]); cols.append(c[ids])
        points = np.concatenate(pts)
        server.scene.add_point_cloud("/room", points=points, colors=np.concatenate(cols),
            point_size=0.01078 if coarse else item["footprint"]*size.value,
            point_shape="square" if coarse else "circle")
        picture.image = item["images"][int(frame.value)]
        status.content = (f"**{len(points):,} displayed points** · {len(chosen)} views\n\n"
                          "Filtering and point size change the display, not the saved geometry. "
                          "Distances are not calibrated.")

def set_overview(client):
    item = data[source.value]
    samples = np.concatenate([p.reshape(-1, 3)[::100] for p in item["points"]])
    lo, hi = np.percentile(samples, [5, 95], axis=0)
    center = (lo+hi)/2
    radius = np.linalg.norm(hi-lo)
    client.camera.up_direction = (0, -1, 0)
    client.camera.position = center + radius*np.array([.3, -.65, -.65])
    client.camera.look_at = center

@server.on_client_connect
def connected(client):
    set_overview(client)

@overview.on_click
def reset(event):
    set_overview(event.client)

@from_camera.on_click
def camera_view(event):
    item = data[source.value]; i = int(frame.value)
    event.client.camera.position = item["cameras"]["t"][i]
    event.client.camera.wxyz = tf.SO3.from_matrix(item["cameras"]["R"][i]).wxyz
    event.client.camera.fov = 2*np.arctan(item["images"].shape[1]/(2*item["intrinsic"][i,1,1]))

for handle in [source, style, discard, stride, size, single, frame]:
    handle.on_update(lambda _: render())
render()
print(json.dumps({"url": f"http://localhost:{args.port}", "reconstructions": list(data)}), flush=True)
while True:
    time.sleep(1)
