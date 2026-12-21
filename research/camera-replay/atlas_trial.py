"""Private, bounded draft/refined comparison for the frozen camera replay."""

import argparse
import base64
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import httpx
import numpy as np
from camera import BASE_Z, VARIANTS, K, digest, write_json
from dataset import png
from dotenv import dotenv_values
from render import Renderer
from room import HOLDOUT, WALK, Room
from run import ARCHIVE, DEFAULT
from scipy.spatial.transform import Rotation
from scoring import PoseOnly, VisualFinder, run_policy, summarize

API = "https://api.atlas.worldlabs.ai/api/v2"
HERE = Path(__file__).resolve().parent
# Z-up tabletop world to Three.js Y-up world. Optical RDF to camera RUB.
WORLD = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])
RUB = np.diag([1, -1, -1, 1])
ARMS = ("draft", "refined")


def job(pose, k, w, h):
    return dict(matrix=(WORLD @ pose @ RUB).tolist(), k=k.tolist(), w=w, h=h)


def selected(room):
    # Seed from the measured tabletop edge. Traverse translated views in order,
    # maximizing view diversity subject to actual depth-map overlap.
    vp = room.room_to_source
    anchor = 40
    picked = [anchor]
    y, x = np.mgrid[8 : room.images.shape[1] : 16, 8 : room.images.shape[2] : 16]
    graph = np.zeros((len(vp), len(vp)), bool)
    for i in range(len(vp)):
        k = room.intrinsics[i]
        z = room.z_maps[i, y, x] * room.scale
        xyz = np.stack(
            [(x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z], -1
        ).reshape(-1, 3)
        world = np.einsum("ij,jk->ik", xyz, vp[i, :, :3]) + room.centers[i]
        for j in range(len(vp)):
            pts = np.einsum("ij,kj->ik", world, vp[j, :, :3]) + vp[j, :, 3]
            depth = pts[:, 2]
            k2 = room.intrinsics[j]
            u = np.rint(k2[0, 0] * pts[:, 0] / np.maximum(depth, 0.001) + k2[0, 2])
            v = np.rint(k2[1, 1] * pts[:, 1] / np.maximum(depth, 0.001) + k2[1, 2])
            ok = (
                (u >= 0)
                & (u < room.images.shape[2])
                & (v >= 0)
                & (v < room.images.shape[1])
                & (depth > 0.05)
            )
            observed = room.z_maps[j, v[ok].astype(int), u[ok].astype(int)] * room.scale
            graph[i, j] = np.sum(
                abs(observed - depth[ok]) < np.maximum(0.1, 0.08 * depth[ok])
            ) > 0.18 * len(depth)
    distance = np.linalg.norm(
        room.centers[:, None] - room.centers[None, :], axis=-1
    ) + 1.2 * (1 - np.einsum("ij,kj->ik", room.forward, room.forward))
    while len(picked) < 16:
        eligible = (graph[picked].any(axis=0)) & ~np.isin(np.arange(len(vp)), picked)
        if not eligible.any():
            raise ValueError("Insufficient overlapping walkthrough views")
        picked.append(
            int(np.argmax(np.where(eligible, distance[picked].min(axis=0), -1)))
        )
    return sorted(picked)


def prepare(out, base, root):
    room = Room(root)
    inputs = out / "inputs"
    inputs.mkdir(exist_ok=True)
    jobs = {}
    frames = []
    for i in selected(room):
        pose = np.eye(4)
        pose[:3, :3] = room.room_to_source[i, :, :3].T
        pose[:3, 3] = room.centers[i]
        h, w = room.images[i].shape[:2]
        k = room.intrinsics[i].astype(float)
        jobs[f"source-{i}"] = job(pose, k, w, h)
        rgb = cv2.resize(room.images[i], (1280, 720), interpolation=cv2.INTER_LINEAR)
        z = room.z_maps[i] * room.scale
        z = np.where(np.isfinite(z) & (z > 0), z, np.nan).astype("float32")
        depth = cv2.resize(z, (1280, 720), interpolation=cv2.INTER_NEAREST_EXACT)
        a, b = inputs / f"{i}.png", inputs / f"{i}.exr"
        png(a, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not cv2.imwrite(str(b), depth):
            raise OSError(b)
        transform = WORLD @ pose @ RUB
        sx, sy = 1280 / w, 720 / h
        camera = {
            "intrinsics": {
                "width": 1280,
                "height": 720,
                "fx": k[0, 0] * sx,
                "fy": k[1, 1] * sy,
                "cx": (k[0, 2] + 0.5) * sx - 0.5,
                "cy": (k[1, 2] + 0.5) * sy - 0.5,
            },
            "extrinsics": {
                "coordinateSystem": "rub",
                "position": transform[:3, 3].tolist(),
                "quaternion": Rotation.from_matrix(transform[:3, :3])
                .as_quat()
                .tolist(),
            },
        }
        frames.append(dict(index=i, camera=camera, image=digest(a), depth=digest(b)))
    write_json(out / "inputs.json", dict(walk=WALK, hashes=room.hashes, frames=frames))
    report = base / "recorded-views/report.json"
    with np.load(root / "results" / HOLDOUT / "predictions.npz") as data:
        ks = data["intrinsic"]
        photos = (
            (data["images"].transpose(0, 2, 3, 1) * 255)
            .round()
            .clip(0, 255)
            .astype("uint8")
        )
    controls = {}
    local = out / "control"
    local.mkdir(exist_ok=True)
    for view in json.loads(report.read_text())["views"]:
        if not view["localized"]:
            continue
        i = view["view"]
        key = f"photo-{i}"
        p = np.array(view["camera_to_room"])
        k = ks[i]
        h, w = photos[i].shape[:2]
        jobs[key] = job(p, k, w, h)
        rgb, z = room.view(p, k, (w, h))
        holes = ~np.isfinite(z)
        _, labels = cv2.distanceTransformWithLabels(
            holes.astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        nearest = rgb[~holes][labels - 1]
        for suffix, img in (("real", photos[i]), ("local", rgb), ("nearest", nearest)):
            png(local / f"{key}-{suffix}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        png(local / f"{key}-holes.png", holes.astype("uint8") * 255)
        controls[key] = dict(
            hole_pixels=int(holes.sum()),
            nearest_mae=float(cv2.absdiff(photos[i], nearest)[holes].mean()),
        )
    mapping = {}
    paths = {}
    episodes = {}
    for seed in range(4, 12):
        name = f"room-{seed:02d}"
        ep = json.loads((base / name / "episode.json").read_text())
        episodes[name] = digest(base / name / "episode.json")
        need = {ep["prefix"][0], ep["prefix"][-1]}
        for branch in ep["edges"].values():
            need.update(ids[-1] for ids in branch.values())
        if seed == 4:
            paths[name] = ep["prefix"] + ep["edges"]["stationary"]["away/return"][1:]
            need.update(paths[name])
        mapping[name] = {}
        for i in sorted(need):
            cam = np.array(ep["frames"][i]["camera_to_tabletop"])
            key = "pose-" + hashlib.sha256(cam.round(9).tobytes()).hexdigest()[:16]
            jobs[key] = job(room.base @ cam, K, 640, 360)
            mapping[name][str(i)] = key
    write_json(out / "jobs.json", jobs)
    write_json(
        out / "freeze.json",
        dict(
            report_sha256=digest(report),
            dataset_sha256=digest(base / "dataset.json"),
            episodes=episodes,
            mapping=mapping,
            paths=paths,
            controls=controls,
        ),
    )
    print(
        f"Prepared 16 RGB-D views, {len(controls)} real controls, {len(jobs)} render poses"
    )


def export_room(out, base):
    dataset = base / "dataset.json"
    if (
        digest(dataset)
        != json.loads((out / "freeze.json").read_text())["dataset_sha256"]
    ):
        raise ValueError("Room placement differs from the frozen replay")
    tabletop = np.asarray(json.loads(dataset.read_text())["tabletop_to_room_authored"])
    neutral = np.eye(4)
    neutral[2, 3] = BASE_Z
    write_json(
        out / "room.json",
        {
            "splat": "refined.spz",
            "world_from_neutral_head": (WORLD @ tabletop @ neutral).tolist(),
        },
    )


def submit(out):
    manifest = out / "inputs.json"
    data = json.loads(manifest.read_text())
    key = os.getenv("WLT_API_KEY") or dotenv_values(HERE.parents[1] / ".env").get(
        "WLT_API_KEY"
    )
    if not key:
        raise SystemExit(
            "Atlas requires WLT_API_KEY in the process environment or ignored repository .env"
        )
    if len(data["frames"]) != 16 or data["walk"] != WALK:
        raise ValueError("Unexpected capture")
    files = []
    for f in data["frames"]:
        for field, ext in (("image", "png"), ("depth", "exr")):
            path = out / "inputs" / f"{f['index']}.{ext}"
            if digest(path) != f[field] or path.stat().st_size >= 10 * 1024**2:
                raise ValueError(f"Invalid frozen input {path.name}")
            files.append((f[field], path))
    receipt = out / "input-assets.json"
    assets = json.loads(receipt.read_text()) if receipt.exists() else {}
    with httpx.Client(
        base_url=API + "/", headers={"WLT-Api-Key": key}, timeout=120
    ) as api:
        # The combined inline task request exceeds the gateway's body limit.
        for sha, path in files:
            if sha not in assets:
                response = api.post(
                    "assets",
                    json={
                        "asset": {
                            "displayName": path.name,
                            "base64": base64.b64encode(path.read_bytes()).decode(),
                        }
                    },
                )
                response.raise_for_status()
                assets[sha] = response.json()["id"]
                write_json(receipt, assets)
        frames = [
            {
                "camera": f["camera"],
                "imageAsset": {"assetId": assets[f["image"]]},
                "depth": {"depthAsset": {"assetId": assets[f["depth"]]}},
            }
            for f in data["frames"]
        ]
        for arm in ARMS:
            state = out / f"{arm}-operation.json"
            token = "loopy-v1-" + digest(manifest)[:32] + "-" + arm
            if state.exists():
                record = json.loads(state.read_text())
                if record["token"] != token:
                    raise ValueError("Inputs changed after submission")
            else:
                record = {"token": token}
                write_json(state, record)
            if not record.get("id"):
                # Atlas replays a lost submission against the same body and key.
                resp = api.post(
                    "./tasks:posedImages2Splats",
                    headers={"Idempotency-Key": token},
                    json={"posedFrames": frames, "refine": arm == "refined"},
                )
                resp.raise_for_status()
                record = dict(token=token, id=resp.json()["id"])
                write_json(state, record)
            target = out / f"{arm}.spz"
            if target.exists() and record.get("sha256") == digest(target):
                continue
            while True:
                response = api.get("operations/" + record["id"])
                response.raise_for_status()
                op = response.json()
                if op.get("done"):
                    break
                time.sleep(10)
            if op.get("error"):
                raise RuntimeError(f"{arm} operation failed: {record['id']}")
            result = op["response"]
            asset = (
                result["draftSplat"]
                if arm == "draft"
                else max(result["refinedSplats"].items(), key=lambda kv: int(kv[0]))[1]
            )
            # Signed asset URLs are fetched without forwarding the project key.
            r = httpx.get(asset["url"], follow_redirects=True, timeout=180)
            r.raise_for_status()
            tmp = target.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(target)
            write_json(
                state,
                {**record, "asset_id": asset.get("assetId"), "sha256": digest(target)},
            )


def read(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Missing image {path}")
    return image


def rgba(out, arm, key):
    raw = read(out / arm / (key + ".png"), cv2.IMREAD_UNCHANGED)
    if raw.ndim != 3 or raw.shape[2] != 4:
        raise ValueError("Spark output must have alpha")
    valid = raw[:, :, 3] >= 128
    return np.where(valid[:, :, None], raw[:, :, :3], 0), valid


def alignment(out):
    """Source-view feature matches must agree in raw pixels before scoring."""
    sift = cv2.SIFT_create(nfeatures=1500)
    results = {}
    for arm in ARMS:
        views = []
        for frame in json.loads((out / "inputs.json").read_text())["frames"]:
            i = frame["index"]
            img, valid = rgba(out, arm, f"source-{i}")
            ref = cv2.resize(
                read(out / "inputs" / f"{i}.png"),
                img.shape[1::-1],
                interpolation=cv2.INTER_AREA,
            )
            a, da = sift.detectAndCompute(ref, None)
            b, db = sift.detectAndCompute(img, valid.astype("uint8") * 255)
            errors = []
            if da is not None and db is not None and len(db) > 1:
                for m, n in cv2.BFMatcher().knnMatch(da, db, k=2):
                    if m.distance < 0.7 * n.distance:
                        errors.append(
                            float(
                                np.linalg.norm(
                                    np.subtract(a[m.queryIdx].pt, b[m.trainIdx].pt)
                                )
                            )
                        )
            views.append(
                dict(
                    source=i,
                    matches=len(errors),
                    within_5px=sum(x <= 5 for x in errors),
                    median_px=float(np.median(errors)) if errors else None,
                )
            )
        results[arm] = views
    write_json(out / "alignment.json", results)
    for arm, views in results.items():
        if sum(v["within_5px"] >= 10 and v["median_px"] <= 5 for v in views) < 8:
            raise ValueError(f"{arm} failed source-view alignment; see alignment.json")


def edge_error(real, pred, support):
    a = cv2.Canny(real, 70, 150) > 0
    b = cv2.Canny(pred, 70, 150) > 0
    interior = cv2.erode(support.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
    x, y = a & interior, b & interior
    if not (x.any() and y.any()):
        return None
    ab = cv2.distanceTransform((~y).astype("uint8"), cv2.DIST_L2, 5)[x]
    ba = cv2.distanceTransform((~x).astype("uint8"), cv2.DIST_L2, 5)[y]
    return float((ab.mean() + ba.mean()) / 2)


def tabletop_flow(folder, episode, path, clip):
    """Track tabletop texture between adjacent frames and check its motion against fixed RGB-D."""
    residuals = []
    pairs = 0
    for j, (src, dst) in enumerate(zip(path[:-1], path[1:], strict=True)):
        a, b = (
            np.asarray(episode["frames"][i]["camera_to_tabletop"]) for i in (src, dst)
        )
        if np.allclose(a, b):
            continue
        depth = read(folder / f"{src:04d}-depth.png", cv2.IMREAD_UNCHANGED) * 0.001
        flags = read(folder / f"{src:04d}-mask.png", cv2.IMREAD_UNCHANGED)
        y, x = np.indices(depth.shape)
        # Only measured background samples near the authored tabletop plane.
        ray_z = (
            a[2, 0] * (x - K[0, 2]) / K[0, 0]
            + a[2, 1] * (y - K[1, 2]) / K[1, 1]
            + a[2, 2]
        )
        mask = (
            (flags == 1)
            & (depth > 0)
            & (depth < 1.5)
            & (np.abs(a[2, 3] + depth * ray_z) < 0.025)
        ).astype("uint8")
        first, second = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in clip[j : j + 2])
        pts = cv2.goodFeaturesToTrack(first, 200, 0.015, 5, mask=mask)
        if pts is None:
            continue
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(first, second, pts, None)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(second, first, nxt, None)
        xy = pts[:, 0]
        u, v = xy.astype(int).T
        xyz = (
            np.column_stack((xy, np.ones(len(xy))))
            @ np.linalg.inv(K).T
            * depth[v, u, None]
        )
        target = ((xyz @ a[:3, :3].T + a[:3, 3]) - b[:3, 3]) @ b[:3, :3]
        uv = target @ K.T
        pred = uv[:, :2] / np.maximum(uv[:, 2:], 1e-6)
        keep = (
            (ok.ravel() > 0)
            & (ok_back.ravel() > 0)
            & (np.linalg.norm(back[:, 0] - xy, axis=1) < 1)
            & (target[:, 2] > 0)
            & ((pred >= 0) & (pred < depth.shape[::-1])).all(axis=1)
        )
        if keep.any():
            pairs += 1
            residuals.extend(np.linalg.norm(nxt[keep, 0] - pred[keep], axis=1))
    return dict(
        pairs=pairs,
        tracks=len(residuals),
        median_px=float(np.median(residuals)) if residuals else None,
        p95_px=float(np.percentile(residuals, 95)) if residuals else None,
    )


def evaluate(out, base, root):
    frozen = json.loads((out / "freeze.json").read_text())
    if (
        digest(base / "dataset.json") != frozen["dataset_sha256"]
        or digest(base / "recorded-views/report.json") != frozen["report_sha256"]
    ):
        raise ValueError("Baseline changed since export")
    if any(
        digest(base / name / "episode.json") != sha
        for name, sha in frozen["episodes"].items()
    ):
        raise ValueError("Replay poses or labels changed since export")
    room = Room(root)
    if room.hashes != json.loads((out / "inputs.json").read_text())["hashes"]:
        raise ValueError("Walkthrough changed since export")
    for arm in ARMS:
        receipt = json.loads((out / arm / "render.json").read_text())
        op = json.loads((out / f"{arm}-operation.json").read_text())
        if receipt != {"jobs": digest(out / "jobs.json"), "spz": op["sha256"]}:
            raise ValueError(f"Stale {arm} render")
    alignment(out)
    rows = []
    pairs = out / "comparisons"
    pairs.mkdir(exist_ok=True)
    for key in frozen["controls"]:
        local = out / "control" / key

        def control(suffix, prefix=local):
            return read(prefix.with_name(f"{prefix.name}-{suffix}.png"))

        real = control("real")
        holes = control("holes")[:, :, 0] > 0
        images = {"local": control("local"), "nearest": control("nearest")}
        valid = {}
        for arm in ARMS:
            images[arm], valid[arm] = rgba(out, arm, key)
        common = valid["draft"] & valid["refined"]
        row = {
            "view": key,
            "common_hole_pixels": int((holes & common).sum()),
            "arms": {},
        }
        for arm, img in images.items():
            diff = cv2.absdiff(real, img)
            hole = holes & common
            known = (~holes) & common
            # Compare on every original hole, with the same fallback for abstentions.
            filled = (
                np.where(valid[arm][:, :, None], img, images["nearest"])
                if arm in valid
                else img
            )
            row["arms"][arm] = {
                "all_holes_mae": float(cv2.absdiff(real, filled)[holes].mean())
                if holes.any()
                else None,
                "hole_mae": float(diff[hole].mean()) if hole.any() else None,
                "known_mae": float(diff[known].mean()) if known.any() else None,
                "known_fraction": float(valid[arm][~holes].mean())
                if arm in valid
                else 1.0,
                "edge_error_px": edge_error(real, img, known),
                "hole_fraction": float(valid[arm][holes].mean())
                if arm in valid
                else (1 if arm == "nearest" else 0),
            }
        rows.append(row)
        marked = real.copy()
        marked[holes] = marked[holes] // 2 + [80, 0, 80]
        png(
            pairs / f"{key}.png",
            np.hstack(
                [marked, images["local"], images["draft"], images["refined"], real]
            ),
        )
    planner = []
    motion = {}
    for name, ids in frozen["mapping"].items():
        ep = json.loads((base / name / "episode.json").read_text())
        target_for = {idx: "stationary" for idx in ep["prefix"]}
        for variant, branch in ep["edges"].items():
            for clip in branch.values():
                for idx in clip:
                    target_for[idx] = variant
        render = Renderer(ep["seed"], desk=False)
        try:
            folders = {arm: out / arm / name for arm in ARMS}
            for folder in folders.values():
                folder.mkdir(exist_ok=True)
            for idx, key in ids.items():
                p = np.array(ep["frames"][int(idx)]["camera_to_tabletop"])
                rgb, z, _ = render.frame(
                    p, ep["targets_tabletop_m"][target_for[int(idx)]]
                )
                _, bgz = room.view(room.base @ p)
                front = np.isfinite(z) & (z < bgz)
                for arm in ARMS:
                    bg, valid = rgba(out, arm, key)
                    # Preserve all three original foreground objects and the original depth test.
                    img = np.where(front[:, :, None], rgb[:, :, ::-1], bg)
                    folder = folders[arm]
                    stem = f"{int(idx):04d}"
                    if not cv2.imwrite(
                        str(folder / (stem + ".jpg")),
                        img,
                        [cv2.IMWRITE_JPEG_QUALITY, 91],
                    ):
                        raise OSError(folder)
                    png(
                        folder / (stem + "-fill.png"),
                        ((~np.isfinite(bgz)) & ~front & valid).astype("uint8") * 255,
                    )
            for arm, folder in {"local": base / name, **folders}.items():
                for variant in VARIANTS:
                    for policy, factory in (
                        ("visual", VisualFinder),
                        ("blank_rgb", VisualFinder),
                        ("pose_only", PoseOnly),
                    ):
                        planner.append(
                            {
                                **run_policy(
                                    folder,
                                    ep,
                                    variant,
                                    factory,
                                    blank=policy == "blank_rgb",
                                ),
                                "policy": policy,
                                "arm": arm,
                            }
                        )
                if name in frozen["paths"]:
                    path = frozen["paths"][name]
                    clip = []
                    for idx in path:
                        clip.append(read(folder / f"{idx:04d}.jpg"))
                    adjacent = [
                        float(cv2.absdiff(a, b).mean())
                        for a, b in zip(clip[:-1], clip[1:], strict=True)
                    ]
                    motion[arm] = {
                        "tabletop_flow": tabletop_flow(base / name, ep, path, clip),
                        "return_mae": float(cv2.absdiff(clip[0], clip[-1]).mean()),
                        "adjacent_p95_mae": float(np.percentile(adjacent, 95)),
                    }
        finally:
            render.close()
    scorecard = {
        arm: summarize([r for r in planner if r["arm"] == arm])
        for arm in ("local", *ARMS)
    }
    photo_summary = {}
    for arm in ("local", "nearest", *ARMS):
        photo_summary[arm] = {}
        for metric in rows[0]["arms"][arm]:
            values = [
                r["arms"][arm][metric]
                for r in rows
                if r["arms"][arm][metric] is not None
            ]
            photo_summary[arm][metric] = float(np.median(values)) if values else None
    write_json(
        out / "results.json",
        dict(
            photos=rows,
            median_per_view=photo_summary,
            planner=planner,
            scorecard=scorecard,
            motion=motion,
        ),
    )
    # Self-contained, synchronized three-way clip with original support and separate generated-fill masks on disk.
    name = "room-04"
    path = frozen["paths"][name]
    video = cv2.VideoWriter(
        str(out / "three-way.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 12.5, (1920, 400)
    )
    if not video.isOpened():
        raise OSError("H.264 encoder unavailable")
    try:
        for idx in path:
            panels = []
            for arm, folder in (
                ("Local", base / name),
                ("Draft", out / "draft" / name),
                ("Refined", out / "refined" / name),
            ):
                frame = cv2.copyMakeBorder(
                    read(folder / f"{idx:04d}.jpg"), 0, 40, 0, 0, cv2.BORDER_CONSTANT
                )
                cv2.putText(
                    frame,
                    arm,
                    (12, 386),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                panels.append(frame)
            video.write(np.hstack(panels))
    finally:
        video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=["prepare", "submit", "evaluate", "export-room"]
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT.parent / "camera-replay-atlas-v1"
    )
    parser.add_argument("--base", type=Path, default=DEFAULT)
    parser.add_argument("--room-root", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(HERE.parents[1]):
        parser.error("Use a private directory outside the checkout")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.step == "prepare":
            if any((out / f"{a}-operation.json").exists() for a in ARMS):
                raise ValueError("Inputs locked after submission")
            prepare(out, args.base, args.room_root)
            export_room(out, args.base)
        elif args.step == "export-room":
            export_room(out, args.base)
        elif args.step == "submit":
            submit(out)
        else:
            evaluate(out, args.base, args.room_root)


if __name__ == "__main__":
    main()
