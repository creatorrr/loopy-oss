"""Place recorded KTH gestures in a stationary plane in a calibrated Atlas room."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

FPS = 8
TICKS = 32
ACTORS = {"train": (1, 6, 10), "validation": (14,), "test": (16, 21)}
CUES = ("handwaving", "handclapping", "boxing", "empty")


def prepare_actors(root, cache):
    import mediapipe as mp

    cache.mkdir(parents=True, exist_ok=True)
    with mp.solutions.selfie_segmentation.SelfieSegmentation(
        model_selection=0
    ) as segment:
        for path in sorted(root.glob("*/*.avi")):
            dest = cache / (path.stem + ".npz")
            if dest.exists():
                continue
            cap = cv2.VideoCapture(str(path))
            hz, length = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if hz <= 0 or round(hz * (1 + (TICKS - 1) / FPS)) >= length:
                raise ValueError(f"Short or unreadable performance: {path}")
            rgb, masks = [], []
            for i in range(TICKS):
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(hz * (1 + i / FPS)))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Missing actor frame in {path}")
                frame = cv2.resize(frame, (320, 240))
                pred = segment.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                mask = np.clip((pred.segmentation_mask - 0.25) / 0.5, 0, 1)
                masks.append((mask * 255).astype(np.uint8))
                rgb.append(frame)
            cap.release()
            # One box for the whole take preserves its actual motion.
            support = np.max(masks, axis=0) >= 128
            yy, xx = np.nonzero(support)
            if len(xx) < 400 or min(np.count_nonzero(m >= 128) for m in masks) < 100:
                raise ValueError(f"Unusable foreground mask for {path.name}")
            y, x = slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1)
            np.savez_compressed(
                dest,
                bgr=np.asarray(rgb)[:, y, x],
                alpha=np.asarray(masks)[:, y, x],
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )


def render(bakes, cache, out):
    splits = json.loads((bakes / "room-splits.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    records = []
    cv2.setNumThreads(1)
    for split, rooms in splits.items():
        (out / split).mkdir(exist_ok=True)
        for room in rooms:
            for perch in ("room", "room-offset"):
                bake = bakes / room
                meta = json.loads((bake / (perch + ".json")).read_text())
                wide = cv2.imread(str(bake / (perch + ".png")))
                if wide is None:
                    raise ValueError(f"Unreadable room bake: {bake}")
                cam = meta["camera"]
                K = np.diag([320 / cam["width"], 180 / cam["height"], 1.0]) @ cam["K"]
                neutral = (
                    np.asarray(meta["world_from_neutral_head"])
                    @ cam["head_from_optical_rub"]
                    @ np.diag([1.0, -1.0, -1.0, 1.0])
                )
                for cue in CUES:
                    for variant in range(3):
                        seed = int.from_bytes(
                            hashlib.sha256(
                                f"{room}/{perch}/{variant}".encode()
                            ).digest()[:4],
                            "big",
                        )
                        rng = np.random.default_rng(seed)
                        person = ACTORS[split][
                            (rooms.index(room) + variant) % len(ACTORS[split])
                        ]
                        source = (
                            f"person{person:02d}_{cue}_d1_uncomp"
                            if cue != "empty"
                            else None
                        )
                        name = f"{room}-{perch}-{cue}-{variant}"
                        file = out / split / (name + ".mp4")
                        low, high = ((0.95, 1.4), (1.35, 2.0), (0.85, 1.25))[variant]
                        distance = rng.uniform(low, high)
                        body_fraction = (0.58, 0.73, 0.50)[variant]
                        height = round(K[1, 1] * 1.65 * body_fraction / distance)
                        tabletop = round(K[1, 2] + K[1, 1] * meta["table_y"] / distance)
                        u = rng.uniform(0.21, 0.79)
                        exposure_ev = rng.uniform(-0.35, 0.35)
                        warmth = rng.uniform(-0.07, 0.07)
                        # Use one photographic transform for all four matched cues.
                        gains = 2**exposure_ev * np.array([1 - warmth, 1.0, 1 + warmth])
                        lut = np.clip(np.arange(256)[:, None] * gains, 0, 255).astype(
                            np.uint8
                        )
                        yaw, roll = [(0.0, 0.0), (9.0, 0.0), (-5.0, 3.0)][variant]
                        if source:
                            with np.load(cache / (source + ".npz")) as sprite:
                                # Occlude the lower body at the far side of the
                                # tabletop, as it would appear from a desk perch.
                                bgr, masks = sprite["bgr"], sprite["alpha"]
                                visible = round(body_fraction * bgr.shape[1])
                                width = round(height * bgr.shape[2] / visible)
                                origin = (
                                    int(np.clip(320 * u - width / 2, 0, 320 - width)),
                                    tabletop - height,
                                )
                                fg = [
                                    cv2.resize(im, (width, height))
                                    for im in bgr[:, :visible]
                                ]
                                alpha = [
                                    cv2.resize(m, (width, height))[:, :, None] / 255
                                    for m in masks[:, :visible]
                                ]
                        temp = file.with_name(file.stem + ".part.mp4")
                        video = cv2.VideoWriter(
                            str(temp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (320, 180)
                        )
                        if not video.isOpened():
                            raise RuntimeError("Video encoder unavailable")
                        masks = []
                        camera_poses = []
                        for i in range(TICKS):
                            # The first and last half seconds are background-only controls.
                            phase = np.sin(2 * np.pi * i / TICKS)
                            theta, tilt = np.deg2rad([yaw * phase, roll * phase])
                            yrot = np.array(
                                [
                                    [np.cos(theta), 0, np.sin(theta)],
                                    [0, 1, 0],
                                    [-np.sin(theta), 0, np.cos(theta)],
                                ]
                            )
                            zrot = np.array(
                                [
                                    [np.cos(tilt), -np.sin(tilt), 0],
                                    [np.sin(tilt), np.cos(tilt), 0],
                                    [0, 0, 1],
                                ]
                            )
                            # Both the actor and the room share the same camera rotation.
                            R = (yrot @ zrot).T
                            camera_pose = neutral.copy()
                            camera_pose[:3, :3] = neutral[:3, :3] @ R.T
                            camera_poses.append(camera_pose.tolist())
                            frame = cv2.warpPerspective(
                                wide, K @ R @ np.linalg.inv(meta["wide_K"]), (320, 180)
                            )
                            mask = np.zeros((180, 320), dtype=bool)
                            if source and 4 <= i < 28:
                                x, y = origin
                                shift = np.array(
                                    [[1.0, 0, x], [0, 1.0, y], [0, 0, 1.0]]
                                )
                                warp = K @ R @ np.linalg.inv(K) @ shift
                                # Warp premultiplied color to avoid dark fringes at the silhouette.
                                overlay = cv2.warpPerspective(
                                    (fg[i] * alpha[i]).astype(np.float32),
                                    warp,
                                    (320, 180),
                                )
                                opacity = cv2.warpPerspective(
                                    alpha[i], warp, (320, 180)
                                )[:, :, None]
                                mask = opacity[:, :, 0] >= 0.45
                                frame = np.clip(
                                    frame * (1 - opacity) + overlay, 0, 255
                                ).astype(np.uint8)
                            video.write(cv2.LUT(frame, lut[:, None, :]))
                            masks.append(np.packbits(mask, axis=1))
                        video.release()
                        temp.replace(file)
                        np.savez_compressed(file.with_suffix(".npz"), actor_mask=masks)
                        records.append(
                            dict(
                                file=str(file.relative_to(out)),
                                split=split,
                                room=room,
                                perch=perch,
                                seed=seed,
                                exposure_ev=exposure_ev,
                                bgr_gain=gains.tolist(),
                                actor=person if source else None,
                                source=source,
                                clip_action=cue,
                                actor_interval_s=[0.5, 3.5] if source else None,
                                nominal_height_px=height if source else None,
                                nominal_distance_m=distance if source else None,
                                visible_body_fraction=body_fraction if source else None,
                                neutral_x_fraction=u if source else None,
                                camera_yaw_amplitude_deg=yaw,
                                camera_roll_amplitude_deg=roll,
                                intrinsics=K.tolist(),
                                exposure_time_s=[i / FPS for i in range(TICKS)],
                                world_from_optical_rdf=camera_poses,
                                frames=TICKS,
                                fps=FPS,
                            )
                        )
    (out / "clips.json").write_text(json.dumps(records, indent=2))
    print(len(records), "clips", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="operation", required=True)
    actors = sub.add_parser("actors")
    actors.add_argument("source", type=Path)
    actors.add_argument("cache", type=Path)
    rooms = sub.add_parser("render")
    rooms.add_argument("bakes", type=Path)
    rooms.add_argument("cache", type=Path)
    rooms.add_argument("output", type=Path)
    a = p.parse_args()
    if a.operation == "actors":
        prepare_actors(a.source, a.cache)
    else:
        render(a.bakes, a.cache, a.output)
