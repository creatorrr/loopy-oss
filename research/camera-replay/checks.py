"""Independent pinhole and label checks using observed MuJoCo pixels."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from camera import (
    ACTIONS,
    VARIANTS,
    H,
    K,
    Pose,
    W,
    camera_pose,
    digest,
    write_json,
)
from render import MAP_X, MAP_Y, Renderer

from loopy.motion.expression import SLEW


def centres(renderer, camera, markers):
    renderer.frame(camera, (0, 0, -2))
    r = renderer.renderer
    r.enable_segmentation_rendering()
    ids = cv2.remap(
        r.render()[:, :, 0].astype("float32"), MAP_X, MAP_Y, cv2.INTER_NEAREST
    )
    r.disable_segmentation_rendering()
    coords = []
    for name in markers:
        y, x = np.nonzero(ids == renderer.model.geom(name).id)
        if not len(x):
            raise AssertionError(f"Missing marker {name}")
        coords.append([x.mean(), y.mean()])
    return np.array(coords)


def geometry():
    renderer = Renderer(0, desk=True)
    try:
        # A tilted plane exercises the camera model and axial (rather than ray)
        # depth across multiple rays. The synthetic tabletop top is at z=-.001.
        cam = np.eye(4)
        a = np.deg2rad(8.0)
        cam[:3, :3] = [
            [1, 0, 0],
            [0, -np.cos(a), np.sin(a)],
            [0, -np.sin(a), -np.cos(a)],
        ]
        cam[:3, 3] = [0.72, 0, 0.37]
        rgb, depth, _ = renderer.frame(cam, (0, 0, -2))
        pixels = np.array([[240, 80], [400, 80], [215, 265], [450, 260], [320, 180]])
        rays = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(K).T
        predicted = (-0.001 - cam[2, 3]) / (rays @ cam[:3, :3].T)[:, 2]
        plane_error = float(np.max(abs(predicted - depth[pixels[:, 1], pixels[:, 0]])))
        assert plane_error < 0.002, plane_error
        assert np.array_equal(rgb, renderer.frame(cam, (0, 0, -2))[0])
        # A near occluder between the lens and cup must remove projected mug pixels.
        cam = camera_pose(Pose(pitch=7))
        near = cam[:3, 3] + cam[:3, 2] * 0.38
        mug = cam[:3, 3] + cam[:3, 2] * 0.68
        block = renderer.model.geom("block").id
        renderer.model.geom_pos[block] = near
        partly = renderer.frame(cam, mug)[2].sum()
        renderer.model.geom_pos[block] = [0, 2, 0]
        fully = renderer.frame(cam, mug)[2].sum()
        assert fully > 500 and partly < fully * 0.75, (partly, fully)
        # Independent measurement: ID-buffer centroids vs OpenCV projection.
        names = ("block", "far")
        base = camera_pose(Pose())
        markers = np.array(
            [
                base[:3, 3] + base[:3, :3] @ p
                for p in ((-0.045, 0, 0.35), (0.16, 0, 1.8))
            ]
        )
        for name, p, size in zip(names, markers, (0.009, 0.018), strict=True):
            i = renderer.model.geom(name).id
            renderer.model.geom_pos[i] = p
            renderer.model.geom_size[i] = size
        tilt = replace(Pose(), pitch=14, roll=4)
        real = camera_pose(tilt)
        # Same initial optical centre and rotation; remove only the translation
        # induced by rotating the offset mount.
        nodrift = real.copy()
        nodrift[:3, 3] = base[:3, 3]
        diff, expected, maximum = [], [], 0.0
        for c in (real, nodrift):
            pts = centres(renderer, c, names)
            rot = c[:3, :3].T
            pixels = cv2.projectPoints(
                markers, cv2.Rodrigues(rot)[0], -rot @ c[:3, 3], K, None
            )[0][:, 0]
            maximum = max(maximum, float(np.linalg.norm(pts - pixels, axis=1).max()))
            diff.append(pts[0] - pts[1])
            expected.append(pixels[0] - pixels[1])
        signal = diff[0] - diff[1]
        residual = np.linalg.norm(signal - (expected[0] - expected[1]))
        assert maximum < 1.8 and np.linalg.norm(signal) > 2 and residual < 1.6, (
            maximum,
            signal,
            residual,
        )
        return {
            "max_plane_error_mm": plane_error * 1000,
            "max_marker_error_px": maximum,
            "mount_parallax_px": float(np.linalg.norm(signal)),
            "parallax_residual_px": float(residual),
            "mug_visible_without_block": int(fully),
            "mug_visible_with_block": int(partly),
        }
    finally:
        renderer.close()


def check(output, room_root):
    report = {"geometry": geometry()}
    config = json.loads((output / "dataset.json").read_text())
    counted = 0
    axes = ("yaw", "body", "pitch", "roll")
    peak = np.zeros(len(axes))
    for scene in config["scenes"]:
        for seed in config["seeds"]:
            folder = output / f"{scene}-{seed:02d}"
            e = json.loads((folder / "episode.json").read_text())
            frames = e["frames"]
            for i in range(len(frames)):
                for suffix in (".jpg", "-depth.png", "-mask.png"):
                    if not (folder / f"{i:04d}{suffix}").is_file():
                        raise ValueError(f"Missing {scene}/{seed}/{i}{suffix}")
            for variant in VARIANTS:
                for ids in [e["prefix"], *e["edges"][variant].values()]:
                    t = np.array(e["clip_times_ms_by_length"][str(len(ids))]) / 1000.0
                    assert np.allclose(np.diff(t), config["camera"]["frame_dt_s"])
                    q = np.array(
                        [[frames[i]["pose"][axis] for axis in axes] for i in ids]
                    )
                    peak = np.maximum(
                        peak,
                        (np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]).max(axis=0),
                    )
            original = e["prefix"][-1]
            for variant in VARIANTS:
                for action in ACTIONS:
                    ids = e["edges"][variant][f"away/{action}"]
                    assert ids == e["edges"][variant][f"{action}/away"][::-1]
                    for ext in (".jpg", "-depth.png", "-mask.png"):
                        assert digest(folder / f"{ids[0]:04d}{ext}") == digest(
                            folder / f"{original:04d}{ext}"
                        )
                    idx = ids[-1]
                    mask = cv2.imread(
                        str(folder / f"{idx:04d}-mask.png"), cv2.IMREAD_UNCHANGED
                    )
                    mm = cv2.imread(
                        str(folder / f"{idx:04d}-depth.png"), cv2.IMREAD_UNCHANGED
                    )
                    assert mask.shape == mm.shape == (H, W) and mm.dtype == np.uint16
                    assert int(np.sum(mask == 3)) == frames[idx]["visible_pixels"]
                    assert np.all(mm[mask == 3] > 0)
            counted += len(frames)
    # Replay one full layout in each environment on the same machine and
    # compare every RGB, depth and label byte against the archived dataset.
    from dataset import export_layout
    from room import Room

    seed = config["seeds"][0]
    replayed = {}
    for scene in config["scenes"]:
        folder = output / f"{scene}-{seed:02d}"
        room = Room(room_root) if scene == "room" else None
        with TemporaryDirectory() as tmp:
            replay = Path(tmp)
            record = export_layout(replay, seed, room)
            original = json.loads((folder / "episode.json").read_text())
            assert all(record[key] == original[key] for key in record), (
                "Frame graph or labels changed"
            )
            for path in replay.iterdir():
                assert digest(path) == digest(folder / path.name), path.name
            replayed[scene] = len(record["frames"])
    report["byte_identical_rerender_frames"] = replayed
    assert np.all(peak <= [SLEW[axis] + 1e-6 for axis in axes])
    report["peak_rendered_deg_per_s"] = dict(zip(axes, peak.tolist(), strict=True))
    report["verified_rgbd_frames"] = counted
    write_json(output / "checks.json", report)
    print(json.dumps(report, indent=2))
