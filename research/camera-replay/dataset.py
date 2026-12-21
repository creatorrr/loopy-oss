"""Export an immutable episode graph. Each ordered edge is a 12.5 Hz RGB-D clip."""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from camera import (
    ACTIONS,
    MOUNT,
    VARIANTS,
    H,
    K,
    W,
    angular_error,
    camera_pose,
    digest,
    layout,
    trajectory,
    write_json,
)
from render import Renderer
from room import Room


def png(path, img):
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)


def export_layout(folder, seed, room):
    poses, targets = layout(seed)
    render = Renderer(seed, desk=room is None)
    frames, edges, seen, backgrounds = [], {}, {}, {}
    try:

        def make_frame(p, variant):
            key = tuple(round(n, 10) for n in asdict(p).values())
            if (key, variant) in seen:
                return seen[key, variant]
            cam = camera_pose(p)
            rgb, depth, mug = render.frame(cam, targets[variant])
            if room is None:
                coverage = np.ones((H, W), bool)  # includes known empty sky
            else:
                if key not in backgrounds:
                    backgrounds[key] = room.view(room.base @ cam)
                bg, bg_z = backgrounds[key]
                coverage = np.isfinite(bg_z)
                foreground = np.isfinite(depth) & (depth < bg_z)
                rgb = np.where(foreground[:, :, None], rgb, bg)
                depth = np.minimum(depth, bg_z)
                mug &= foreground
            # bit 0: reconstructed room support; bit 1: visible rendered mug.
            # Unsupported pixels under a rendered target cannot establish visibility.
            flags = coverage.astype("uint8") | (mug.astype("uint8") << 1)
            y, x = np.nonzero(mug & coverage)
            idx = len(frames)
            prefix = folder / f"{idx:04d}"
            if not cv2.imwrite(
                str(prefix) + ".jpg",
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 91],
            ):
                raise OSError(prefix)
            mm = np.zeros((H, W), np.uint16)
            valid = np.isfinite(depth) & (depth > 0) & (depth < 65.535)
            mm[valid] = np.maximum(1, np.rint(depth[valid] * 1000)).astype("uint16")
            png(str(prefix) + "-depth.png", mm)
            png(str(prefix) + "-mask.png", flags)
            xy = [float(x.mean()), float(y.mean())] if len(x) else None
            frames.append(
                {
                    "pose": asdict(p),
                    "camera_to_tabletop": cam.tolist(),
                    "bounds": [
                        int(x.min()),
                        int(y.min()),
                        int(x.max() + 1),
                        int(y.max() + 1),
                    ]
                    if xy
                    else None,
                    "visible_pixels": len(x),
                    "unsupported_mug_pixels": int(np.sum(mug & ~coverage)),
                    "coverage": float(coverage.mean()),
                    "centroid": xy,
                    "error_deg": angular_error(xy) if xy else None,
                }
            )
            seen[key, variant] = idx
            return idx

        def clip(a, b, variant):
            return [make_frame(p, variant) for p in trajectory(poses[a], poses[b])]

        prefix = clip("return", "away", "stationary")
        if (
            frames[prefix[0]]["visible_pixels"] < 50
            or frames[prefix[-1]]["visible_pixels"]
        ):
            raise ValueError(f"Target failed initial visibility/exit at seed {seed}")
        for variant in VARIANTS:
            edges[variant] = branch = {}
            for a, b in combinations(("away", *ACTIONS), 2):
                ids = clip(a, b, variant)
                branch[f"{a}/{b}"] = ids
                branch[f"{b}/{a}"] = ids[::-1]
            fork = frames[branch["away/return"][0]]
            if fork["visible_pixels"] or fork["unsupported_mug_pixels"]:
                raise ValueError("Relocation occurred on camera")
            before = folder / f"{prefix[-1]:04d}.jpg"
            after = folder / f"{branch['away/return'][0]:04d}.jpg"
            if digest(before) != digest(after):
                raise ValueError("Fork changed the observed RGB before the next look")
        lengths = {
            len(clip) for branch in edges.values() for clip in branch.values()
        } | {len(prefix)}
        timestamps = {str(n): [tick * 80 for tick in range(n)] for n in sorted(lengths)}
        return {
            "clip_times_ms_by_length": timestamps,
            "seed": seed,
            "split": "development" if seed < 4 else "held_out",
            "scene_sha256": hashlib.sha256(render.xml.encode()).hexdigest(),
            "prefix": prefix,
            "edges": edges,
            "poses": {name: asdict(p) for name, p in poses.items()},
            "targets_tabletop_m": {k: v.tolist() for k, v in targets.items()},
            "frames": frames,
        }
    finally:
        render.close()


def generate(output, root, scenes, seeds):
    output.mkdir(parents=True, exist_ok=True)
    room = Room(root) if "room" in scenes else None
    camera = {
        "K": K.tolist(),
        "head_from_optical": MOUNT.tolist(),
        "size": [W, H],
        "distortion": "rectified",
        "head_pose_hz": 25,
        "frame_dt_s": 0.08,
        "depth_unit": "millimetres (zero missing)",
    }
    sources = {
        f.name: digest(f)
        for f in (
            Path(__file__).parent / name
            for name in ("camera.py", "render.py", "room.py", "dataset.py")
        )
    }
    config = {
        "version": 1,
        "versions": {
            pkg: version(pkg)
            for pkg in ("mujoco", "numpy", "opencv-python", "reachy-mini")
        },
        "camera": camera,
        "camera_sha256": hashlib.sha256(
            json.dumps(camera, sort_keys=True).encode()
        ).hexdigest(),
        "sources": sources,
        "room_files_sha256": room.hashes if room else {},
        "tabletop_to_room_authored": room.base.tolist() if room else None,
        "scenes": scenes,
        "seeds": seeds,
    }
    for scene in scenes:
        for seed in seeds:
            name = f"{scene}-{seed:02d}"
            path = output / name
            signature = hashlib.sha256(
                json.dumps([config, scene, seed], sort_keys=True).encode()
            ).hexdigest()
            if path.exists():
                if (
                    json.loads((path / "episode.json").read_text())["signature"]
                    != signature
                ):
                    raise ValueError(
                        f"Existing layout has a different configuration: {path}"
                    )
                continue
            # Rename only a complete layout. A partial or concurrent run never replaces good data.
            with TemporaryDirectory(prefix=f".{name}-", dir=output) as staging:
                folder = Path(staging) / "frames"
                folder.mkdir()
                record = export_layout(folder, seed, room if scene == "room" else None)
                write_json(folder / "episode.json", {**record, "signature": signature})
                folder.rename(path)
            print(
                f"{name}: {len(record['frames'])} unique RGB-D observations", flush=True
            )
    write_json(output / "dataset.json", config)
