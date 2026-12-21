"""Localize independent fixed-base photos in the walkthrough. Score unused correspondences."""

import json

import cv2
import numpy as np
from camera import digest, write_json
from room import HOLDOUT, WALK, Room


def feature_set(sift, img):
    keys, desc = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), None)
    return np.array([k.pt for k in keys], np.float32), desc


def rgb_frames(data):
    return (
        np.rint(data["images"].transpose(0, 2, 3, 1) * 255)
        .clip(0, 255)
        .astype(np.uint8)
    )


def references(room, sift):
    with np.load(room.root / "results" / WALK / "predictions.npz") as data:
        images, depth, confidence = (
            rgb_frames(data),
            data["depth"][..., 0],
            data["depth_conf"],
        )
        cameras, intrinsics = data["extrinsic"], data["intrinsic"]
    cutoff = np.median(confidence)
    refs = []
    # Use every third source image for landmark retrieval. All observed views
    # remain in the room geometry, none come from the fixed-base capture.
    for i in range(0, len(images), 3):
        xy, des = feature_set(sift, images[i])
        if des is None:
            continue
        u, v = np.rint(xy).astype(int).T
        z = depth[i, v, u]
        valid = (confidence[i, v, u] > cutoff) & np.isfinite(z) & (z > 0)
        rays = np.einsum(
            "ij,kj->ik",
            np.column_stack([xy[valid], np.ones(valid.sum())]),
            np.linalg.inv(intrinsics[i]),
        )
        raw = np.einsum(
            "ij,jk->ik", rays * z[valid, None] - cameras[i, :, 3], cameras[i, :, :3]
        )
        xyz = np.einsum("ij,kj->ik", raw, room.metric[:3, :3]) + room.metric[:3, 3]
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite walkthrough landmarks")
        if valid.sum() >= 15:
            refs.append((i, des[valid], xyz))
    return refs


def matched(ref, des, xy):
    _, ref_desc, xyz = ref
    matches = cv2.BFMatcher().knnMatch(des, ref_desc, k=2)
    good = sorted(
        (a for a, b in matches if a.distance < 0.74 * b.distance),
        key=lambda a: a.distance,
    )
    # One query location and one source landmark per pair of points.
    query, source, idx = set(), set(), []
    for m in good:
        cell = tuple(np.floor(xy[m.queryIdx] / 5).astype(int))
        if cell not in query and m.trainIdx not in source:
            idx.append((m.queryIdx, m.trainIdx))
            query.add(cell)
            source.add(m.trainIdx)
    if not idx:
        return np.empty((0, 2)), np.empty((0, 3))
    a, b = np.asarray(idx).T
    return xy[a], xyz[b]


def localize(refs, des, xy, k):
    best = None
    for ref in refs:
        uv, xyz = matched(ref, des, xy)
        if len(uv) < 16:
            continue
        # Hold out image tiles BEFORE fitting and selecting a reference.
        tiles = np.floor(uv / 32).astype(int)
        train = ((tiles[:, 0] + 2 * tiles[:, 1]) % 3) != 0
        if train.sum() < 10:
            continue
        ok, r, t, inliers = cv2.solvePnPRansac(
            xyz[train],
            uv[train],
            k,
            None,
            iterationsCount=240,
            reprojectionError=4.0,
            confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 8:
            continue
        if best is None or len(inliers) > best[0]:
            ids = inliers.ravel()
            r, t = cv2.solvePnPRefineLM(xyz[train][ids], uv[train][ids], k, None, r, t)
            best = len(inliers), ref[0], r, t, uv[~train], xyz[~train]
    return best


def assess(output, root):
    room = Room(root)
    manifest = output / "dataset.json"
    if manifest.exists():
        expected = json.loads(manifest.read_text()).get("room_files_sha256")
        if expected and room.hashes != expected:
            raise ValueError(
                "Recorded-view evaluation uses a different walkthrough from the dataset"
            )
    sift = cv2.SIFT_create(nfeatures=950)
    refs = references(room, sift)
    source = root / "results" / HOLDOUT / "predictions.npz"
    with np.load(source) as photos:
        images, ks = rgb_frames(photos), photos["intrinsic"].astype(float)
    dest = output / "recorded-views"
    dest.mkdir(parents=True, exist_ok=True)
    rows, errors, coverage = [], [], []
    cv2.setRNGSeed(32)
    for i, (photo, k) in enumerate(zip(images, ks, strict=True)):
        xy, des = feature_set(sift, photo)
        fit = localize(refs, des, xy, k) if des is not None else None
        row = {"view": i, "localized": fit is not None}
        rows.append(row)
        if fit is None:
            continue
        count, ref, r, t, uv, xyz = fit
        rot = cv2.Rodrigues(r)[0]
        camera = np.eye(4)
        camera[:3, :3], camera[:3, 3] = rot.T, -rot.T @ t[:, 0]
        untextured, depth = room.view(
            camera, k, (photo.shape[1], photo.shape[0]), photo_color=False
        )
        rgb = room.texture(untextured.copy(), depth, camera, k)
        support = np.isfinite(depth)
        if support.any():
            real = photo[support].astype("float32")
            row["observed_rgb_mae"] = float(np.abs(rgb[support] - real).mean())
            row["surfel_rgb_mae"] = float(np.abs(untextured[support] - real).mean())
        area = float(np.isfinite(depth).mean())
        coverage.append(area)
        # Count behind-camera matches, and report unfiltered positive-depth
        # residuals, including descriptor outliers on held-out tiles.
        z = np.einsum("ij,j->i", xyz, rot[2]) + t.ravel()[2]
        front = z > 0
        residual = []
        if front.any():
            pred = cv2.projectPoints(xyz[front], r, t, k, None)[0][:, 0]
            residual = np.linalg.norm(pred - uv[front], axis=1).tolist()
            errors.extend(residual)
        row.update(
            ref=ref,
            fit_inliers=count,
            unseen_matches=len(xyz),
            behind_camera=int((~front).sum()),
            coverage=area,
            camera_to_room=camera.tolist(),
            residuals_px=residual,
        )
        # Keep every localized pair; callers can inspect failures, not only best views.
        pair = cv2.cvtColor(np.hstack([photo, rgb]), cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(dest / f"view-{i:03d}.jpg"), pair):
            raise OSError(dest)
    summary = {
        "source": HOLDOUT,
        "walkthrough": WALK,
        "holdout_sha256": digest(source),
        "views": len(rows),
        "localized": len(coverage),
        "tested_landmarks": len(errors),
        "resolution": [images.shape[2], images.shape[1]],
        "median_coverage": float(np.median(coverage)) if coverage else None,
        "median_observed_rgb_mae": float(
            np.median([r["observed_rgb_mae"] for r in rows if "observed_rgb_mae" in r])
        )
        if any("observed_rgb_mae" in r for r in rows)
        else None,
        "median_surfel_rgb_mae": float(
            np.median([r["surfel_rgb_mae"] for r in rows if "surfel_rgb_mae" in r])
        )
        if any("surfel_rgb_mae" in r for r in rows)
        else None,
        "median_p95_px": np.percentile(errors, [50, 95]).tolist() if errors else None,
    }
    write_json(dest / "report.json", {"summary": summary, "views": rows})
    print(json.dumps(summary), flush=True)
