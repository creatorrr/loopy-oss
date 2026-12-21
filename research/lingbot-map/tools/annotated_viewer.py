"""Read-only comparison of one immutable annotation correction trial."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from annotated_cloud import digest, to_prediction


PALETTE = np.array([[255, 186, 60], [82, 207, 155], [100, 174, 255],
                    [226, 115, 236], [255, 132, 110], [133, 217, 229]], dtype=np.uint8)


def load_trial(trial):
    trial = Path(trial)
    hashes = json.loads((trial / "artifacts.json").read_text())
    for name, sha in hashes.items():
        if Path(name).name != name or digest(trial / name) != sha:
            raise ValueError("Trial artifact hash mismatch: " + name)
    report = json.loads((trial / "report.json").read_text())
    annotations = json.loads((trial / "annotations.json").read_text())
    with np.load(trial / "comparison.npz", allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    with np.load(trial / "cameras.npz", allow_pickle=False) as source:
        cameras = {name: source[name].copy() for name in source.files}
    count = len(arrays["original_points"])
    if (arrays["original_points"].shape != (count, 3) or arrays["corrected_points"].shape != (count, 3)
            or arrays["keep_mask"].shape != (count,) or arrays["region_id"].shape != (count,)
            or arrays["colors"].shape != (count, 3)):
        raise ValueError("Invalid comparison array dimensions.")
    if not np.isfinite(arrays["original_points"]).all() or not np.isfinite(arrays["corrected_points"]).all():
        raise ValueError("Comparison contains nonfinite geometry.")
    return arrays, cameras, annotations, report


def comparison_points(arrays, indexes, enabled, original=False, highlight=False):
    """Region switches undo both movement and suppression from saved originals."""
    labels = arrays["region_id"][indexes]
    active = np.isin(labels, list(enabled)) & (labels >= 0)
    points = arrays["original_points"][indexes].copy()
    colors = arrays["colors"][indexes].copy()
    keep = np.ones(len(indexes), dtype=bool)
    if not original:
        points[active] = arrays["corrected_points"][indexes[active]]
        keep[active] = arrays["keep_mask"][indexes[active]]
        if highlight:
            moved = active & (np.linalg.norm(points - arrays["original_points"][indexes], axis=1) > 1e-7)
            colors[moved] = PALETTE[labels[moved] % len(PALETTE)]
    return points[keep], colors[keep], indexes[~keep]


def serve(trial, port=8775, max_points=2_000_000, objects=None):
    import viser
    import viser.transforms as vtf

    trial = Path(trial).resolve()
    arrays, cameras, annotations, report = load_trial(trial)
    regions = annotations["regions"]
    object_payload = None
    if objects is not None:
        object_path = Path(objects)
        if object_path.is_dir():
            object_path = object_path / "boxes.json"
        object_payload = json.loads(object_path.read_text())
        matching = object_payload.get("correction_sha256", {})
        if (any(matching.get(name) != digest(trial / name) for name in
                ("comparison.npz", "cameras.npz", "report.json", "annotations.json"))
                or object_payload.get("source", {}).get("predictions_sha256") != report["source"]["predictions_sha256"]):
            raise ValueError("Object boxes belong to a different correction trial.")
    if not 1000 <= max_points <= 2_000_000:
        raise ValueError("max_points must be between 1,000 and 2,000,000.")
    # Leave room for at most 100k highlighted suppressed points. Deterministic
    # selection is shared by all comparison modes, preserving viewpoint evidence.
    budget = max(900, max_points - min(100_000, max_points // 10))
    indexes = np.arange(0, len(arrays["original_points"]), max(1, int(np.ceil(len(arrays["original_points"]) / budget))))
    ghost_budget = max_points - len(indexes)
    server = viser.ViserServer(host="127.0.0.1", port=port)
    server.gui.configure_theme(control_layout="collapsible")
    server.scene.set_up_direction(np.asarray(report["up_raw"]))
    server.gui.add_markdown("## Annotated room comparison\nOrbit with drag; scroll to zoom. Switching views preserves the same camera.")
    view = server.gui.add_dropdown("View", ("Original", "Corrected", "Corrected + inferred fills"), initial_value="Corrected")
    highlight = server.gui.add_checkbox("Highlight changed / suppressed points", initial_value=False)
    point_size = server.gui.add_slider("Point size", min=.25, max=2.5, step=.25, initial_value=1.)
    overview = server.gui.add_button("Room overview")
    if report["metres_per_raw_unit"] is None:
        scale_text = "**Units: reconstruction units; no metric scale.**"
    else:
        scale_text = (f"**Units: reconstruction units.** Approximate scale: "
                      f"1 unit ≈ {report['metres_per_raw_unit']:.4g} m from one annotated segment.")
    server.gui.add_markdown(scale_text + "\n\nColored points moved; magenta points mark suppressed source layers. Fills are inferred meshes and start off.")
    status = server.gui.add_markdown("")
    switches = []
    with server.gui.add_folder("Region corrections"):
        for region, item in zip(regions, report["regions"]):
            switches.append(server.gui.add_checkbox(region["label"] + " · " + region["id"],
                                                     initial_value=region["enabled"],
                                                     disabled=item["status"] == "skipped" or not region["enabled"]))
        server.gui.add_markdown("Unchecked regions restore their original positions and any suppressed points. Overlapping eligible regions were left unchanged.")
    with server.gui.add_folder("Source photographs"):
        frame = server.gui.add_slider("Frame (zero-based)", min=0, max=len(cameras["images"]) - 1, step=1, initial_value=regions[0]["frame_index"])
        region_options = ["Manual frame"] + [r["id"] for r in regions]
        selected_region = server.gui.add_dropdown("Jump to region", region_options, initial_value="Manual frame")
        from_camera = server.gui.add_button("View from selected camera")
        picture = server.gui.add_image(cameras["images"][int(frame.value)], label="Source image with annotated outline")
        photo_note = server.gui.add_markdown("Annotation coordinates refer to original images; outlines here use the saved resize mapping.")
    with server.gui.add_folder("Audit report"):
        server.gui.add_markdown(
            f"Source: `{report['source']['scan']}`\n\n"
            f"Prediction SHA-256: `{report['source']['predictions_sha256']}`\n\n"
            f"{report['total_points']:,} saved original points; {report['moved_points']:,} moved; "
            f"{report['suppressed_points']:,} suppressed.\n\n"
            f"Maximum displacement: {report['max_displacement_raw']:.6g} raw units "
            f"(cap {report['cap_raw']:.6g}).\n\n"
            "Source arrays and cameras are retained. This viewer does not save changes.")
        for r in report["regions"]:
            before, after = r.get("rms_before_raw"), r.get("rms_after_raw")
            residual = f"; RMS {before:.5g} → {after:.5g} raw units" if before is not None else ""
            reason = f"\n\n{r['reason']}" if r.get("reason") else ""
            server.gui.add_markdown(f"**{r['label']} · {r['status']}**\n\n"
                                    f"{r['eligible_points']:,} eligible; {r['moved_points']:,} moved; "
                                    f"{r['suppressed_points']:,} suppressed{residual}. "
                                    f"{r['inferred_fill_faces']:,} inferred triangles.{reason}")
    if object_payload is not None:
        object_handles = []
        with server.gui.add_folder("Observed object boxes"):
            show_objects = server.gui.add_checkbox("Show object boxes", initial_value=True)
            server.gui.add_markdown("Boxes enclose robust evidence from the saved corrected cloud; view switches do not refit them. Hidden extents and complete dimensions remain unknown.")
            for i, obj in enumerate(object_payload["objects"]):
                if obj["status"] != "observed_extent":
                    server.gui.add_markdown(f"**{obj['label']}: skipped** · {obj.get('reason', 'insufficient support')}")
                    continue
                center = np.asarray(obj["center_raw"])
                axes = np.asarray(obj["axes_columns_raw"])
                size = np.asarray(obj["size_raw"])
                if (center.shape != (3,) or axes.shape != (3, 3) or size.shape != (3,)
                        or not np.isfinite(np.r_[center, axes.ravel(), size]).all() or np.any(size < 0)
                        or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5) or np.linalg.det(axes) < .99):
                    raise ValueError("Invalid object box geometry: " + obj["id"])
                signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
                corners = center + (signs * size / 2) @ axes.T
                segments = np.array([[corners[a], corners[b]] for a in range(8) for b in range(a + 1, 8)
                                     if np.count_nonzero(signs[a] != signs[b]) == 1])
                color = tuple(int(c) for c in PALETTE[i % len(PALETTE)])
                lines = server.scene.add_line_segments("/objects/" + obj["id"], points=segments,
                                                       colors=np.broadcast_to(color, segments.shape).astype(np.uint8), line_width=2)
                label = server.scene.add_label("/object-labels/" + obj["id"], obj["label"] + " · observed",
                                                position=center + axes[:, 2] * size[2] / 2)
                switch = server.gui.add_checkbox(obj["label"], initial_value=True)
                dims = " × ".join(f"{n:.3g}" for n in size)
                approx = (" · approx " + " × ".join(f"{n:.3g}" for n in obj["size_approx_m"]) + " m"
                          if obj.get("size_approx_m") is not None else "")
                server.gui.add_markdown(f"{dims} raw units{approx}; {obj['retained_source_points']:,} support points; "
                                        f"annotation confidence {obj['annotation_confidence']}.")
                object_handles.append((switch, lines, label))

        def toggle_objects(_=None):
            for switch, lines, label in object_handles:
                lines.visible = label.visible = show_objects.value and switch.value

        show_objects.on_update(toggle_objects)
        for switch, _, _ in object_handles:
            switch.on_update(toggle_objects)
    mesh_handles = []
    for i, region in enumerate(regions):
        mesh_path = trial / f"fill-{region['id']}.npz"
        if not mesh_path.exists():
            mesh_handles.append(None)
            continue
        with np.load(mesh_path, allow_pickle=False) as mesh:
            handle = server.scene.add_mesh_simple("/inferred/" + region["id"], vertices=mesh["vertices"],
                                                   faces=mesh["faces"], color=tuple(int(c) for c in PALETTE[i % len(PALETTE)]),
                                                   opacity=.65, side="double", visible=False)
        mesh_handles.append(handle)
    lock = threading.RLock()

    def update(_=None):
        with lock:
            enabled = {i for i, switch in enumerate(switches) if switch.value}
            original = view.value == "Original"
            points, colors, suppressed = comparison_points(arrays, indexes, enabled, original, highlight.value)
            size = report["point_size_raw"] * float(point_size.value)
            server.scene.add_point_cloud("/room", points=points, colors=colors, point_size=size, point_shape="circle")
            ghost_ids = suppressed[::max(1, int(np.ceil(len(suppressed) / max(1, ghost_budget))))][:ghost_budget]
            if not highlight.value or original:
                ghost_ids = ghost_ids[:0]
            server.scene.add_point_cloud("/suppressed-source", points=arrays["original_points"][ghost_ids],
                                         colors=np.broadcast_to(np.array([246, 83, 220], np.uint8), (len(ghost_ids), 3)),
                                         point_size=size * 1.25, point_shape="circle")
            for i, mesh in enumerate(mesh_handles):
                if mesh is not None:
                    mesh.visible = view.value == "Corrected + inferred fills" and i in enabled
            status.content = (f"**{len(points):,} displayed points** · {len(ghost_ids):,} highlighted suppressed points\n\n"
                              f"Browser point budget: {max_points:,}. Region switches affect this view only. "
                              "Separate fill meshes appear only in the third mode.")

    def update_photo(_=None):
        source_paths = report.get("source_images", [])
        if source_paths and Path(source_paths[int(frame.value)]).is_file():
            with Image.open(source_paths[int(frame.value)]) as source_image:
                image = np.array(ImageOps.exif_transpose(source_image).convert("RGB"))
            original_pixels = True
        else:
            image = cameras["images"][int(frame.value)].copy()
            original_pixels = False
        matched = []
        for i, region in enumerate(regions):
            if region["frame_index"] != int(frame.value):
                continue
            polygon = (np.asarray(region["polygon"]) if original_pixels else
                       to_prediction(region["polygon"], np.array(annotations["image_size"]), image.shape[:2]))
            cv2.polylines(image, [np.rint(polygon).astype(np.int32)], True, tuple(int(c) for c in PALETTE[i % len(PALETTE)]), 2)
            matched.append(region["label"])
        picture.image = image
        kind = "original image" if original_pixels else "saved reconstruction image"
        photo_note.content = f"Frame {int(frame.value)} · {kind} · " + (", ".join(matched) if matched else "no marked regions")

    samples = arrays["original_points"][indexes]
    lo, hi = np.percentile(samples, [5, 95], axis=0)
    center = (lo + hi) / 2
    radius = max(float(np.linalg.norm(hi - lo)), report["point_size_raw"] * 50)
    up = np.asarray(report["up_raw"])
    first_pose = cameras["poses"][0]

    def set_overview(client):
        client.camera.up_direction = up
        client.camera.position = center + radius * (.35 * up - .65 * first_pose[:3, 2] + .2 * first_pose[:3, 0])
        # Viser position translates look_at; set look_at last to avoid blank view.
        client.camera.look_at = center

    @server.on_client_connect
    def connect(client):
        set_overview(client)

    @overview.on_click
    def reset(event):
        set_overview(event.client)

    @from_camera.on_click
    def camera_view(event):
        i = int(frame.value)
        pose = cameras["poses"][i]
        event.client.camera.position = pose[:3, 3]
        event.client.camera.wxyz = vtf.SO3.from_matrix(pose[:3, :3]).wxyz
        event.client.camera.fov = 2 * np.arctan(cameras["images"].shape[1] / (2 * cameras["intrinsic"][i, 1, 1]))

    @selected_region.on_update
    def jump(_):
        if selected_region.value != "Manual frame":
            frame.value = next(r["frame_index"] for r in regions if r["id"] == selected_region.value)
            update_photo()

    frame.on_update(update_photo)
    for handle in [view, highlight, point_size, *switches]:
        handle.on_update(update)
    update_photo()
    update()
    print(json.dumps({"url": f"http://localhost:{port}", "trial": str(trial), "max_points": max_points}), flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8775)
    parser.add_argument("--max-points", type=int, default=2_000_000)
    parser.add_argument("--objects", type=Path, help="Optional matching boxes.json or versioned object directory")
    args = parser.parse_args()
    serve(args.trial, args.port, args.max_points, args.objects)


if __name__ == "__main__":
    main()
