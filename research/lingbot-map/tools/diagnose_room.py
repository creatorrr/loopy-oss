"""Image-derived correspondence audit, independent of predicted camera poses.

Private captures and reports stay in the reconstruction directory. Reprojection
is a consistency diagnostic, not metric ground truth or a calibrated score.
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

os.umask(0o077)
ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results" / "camera-20261101T060317Z-25a8e7"
OUT = BASE / "diagnostics"


def percentile(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return np.percentile(x, [10, 50, 90]).round(3).tolist() if len(x) else []


def build_matches():
    with np.load(BASE / "predictions.npz") as z:
        images = (z["images"] * 255).clip(0, 255).astype(np.uint8).transpose(0, 2, 3, 1)
    sift = cv2.SIFT_create(nfeatures=1000)
    feats, sharpness = [], []
    for im in images:
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        feats.append((np.float32([p.pt for p in kp]), des))
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
    h, w = images.shape[1:3]
    matcher = cv2.BFMatcher()
    pairs = [(i, i + 1, 0) for i in range(len(images) - 1)]
    selected = list(range(0, len(images), 16))
    pairs += [(a, b, 1) for a in selected for b in selected if b >= a + 32]
    # Visually overlapping views selected from the contact sheet; still require
    # image-only geometric inliers. They are tentative revisit matches.
    if BASE.name == "camera-20261101T060317Z-25a8e7":
        pairs += [(a, b, 1) for a, b in [(0, 25), (33, 50), (33, 195), (50, 67),
                                       (67, 195), (93, 110), (110, 144), (93, 161),
                                       (17, 186), (8, 152)]]
    rows, xy_a, xy_b, identifiers = [], [], [], []
    for a, b, long_range in pairs:
        points_a, des_a = feats[a]
        points_b, des_b = feats[b]
        if des_a is None or des_b is None or len(des_b) < 2:
            continue
        matches = [m for pair in matcher.knnMatch(des_a, des_b, k=2)
                   if len(pair) == 2 for m, n in [pair] if m.distance < 0.7 * n.distance]
        if len(matches) < 12:
            continue
        pa = np.float32([points_a[m.queryIdx] for m in matches])
        pb = np.float32([points_b[m.trainIdx] for m in matches])
        _, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.5, .999)
        if mask is None:
            continue
        good = mask.ravel().astype(bool)
        pa, pb = pa[good], pb[good]
        coverage = min(cv2.contourArea(cv2.convexHull(p)) / (h*w) for p in (pa, pb)) if len(pa) >= 3 else 0
        if long_range and (len(pa) < 25 or coverage < .03):
            continue
        pair_id = len(rows)
        rows.append({"a": a, "b": b, "long_range": bool(long_range), "matches": len(pa),
                     "coverage_fraction": round(coverage, 3),
                     "displacement_px_median": float(np.median(np.linalg.norm(pa-pb, axis=1)))})
        xy_a.extend(pa)
        xy_b.extend(pb)
        identifiers.extend([pair_id] * len(pa))
    np.savez_compressed(OUT / "image-matches.npz", xy_a=np.array(xy_a), xy_b=np.array(xy_b), pair_id=np.array(identifiers))
    audit = {"pixel_resolution": [w, h], "laplacian_variance_p10_p50_p90": percentile(sharpness),
             "pairs": rows}
    (OUT / "image-matches.json").write_text(json.dumps(audit, indent=2) + "\n")
    adjacent = [r for r in rows if not r["long_range"]]
    print(json.dumps({"adjacent_pairs_matched": len(adjacent), "total_adjacent_pairs": len(images)-1,
                      "adjacent_inlier_counts_p10_p50_p90": percentile([r["matches"] for r in adjacent]),
                      "adjacent_displacement_px_p10_p50_p90": percentile([r["displacement_px_median"] for r in adjacent]),
                      "long_range_pairs": len(rows)-len(adjacent)}, indent=2), flush=True)


def evaluate(name):
    matches = json.loads((OUT / "image-matches.json").read_text())
    records = matches["pairs"]
    with np.load(OUT / "image-matches.npz") as m:
        pa, pb, pair_id = m["xy_a"], m["xy_b"], m["pair_id"]
    with np.load(ROOT / "results" / name / "predictions.npz") as z:
        extrinsic, intrinsic, depth = z["extrinsic"], z["intrinsic"], z["depth"][..., 0]
    results = []
    h, w = depth.shape[1:]
    # Saved extrinsics follow geometry.depth_to_world_coords_points: W2C.
    # Invert to camera poses before unprojecting. Do not trust demo.py's stale comment.
    rotation = extrinsic[:, :3, :3].transpose(0, 2, 1).copy()
    translation = -np.einsum("nij,nj->ni", rotation, extrinsic[:, :3, 3])
    extrinsic = np.concatenate([rotation, translation[..., None]], axis=2)
    scale = np.array([w, h]) / np.array(matches["pixel_resolution"])
    pa, pb = pa * scale, pb * scale
    for index, row in enumerate(records):
        a, b = row["a"], row["b"]
        x, y = pa[pair_id == index], pb[pair_id == index]
        px = np.clip(np.rint(x).astype(int), [0, 0], [w-1, h-1])
        rays = np.column_stack([x, np.ones(len(x))]) @ np.linalg.inv(intrinsic[a]).T
        points_a = rays * depth[a, px[:, 1], px[:, 0], None]
        world = points_a @ extrinsic[a, :3, :3].T + extrinsic[a, :3, 3]
        points_b = (world - extrinsic[b, :3, 3]) @ extrinsic[b, :3, :3]
        projected = points_b @ intrinsic[b].T
        front = points_b[:, 2] > 0
        predicted = projected[:, :2] / np.maximum(projected[:, 2:], 1e-8)
        # Report in the common original 518x294 pixel units for variant comparison.
        errors = np.linalg.norm((predicted-y) / scale, axis=1)
        results.append({**row, "reprojection_px_median": float(np.median(errors[front])) if front.any() else None,
                        "front_fraction": float(front.mean()),
                        "fraction_within_5px": float(((errors < 5) & front).mean())})
    summary = {"name": name, "scope": "SIFT + image-only RANSAC matches; reprojection consistency, not geometry ground truth"}
    for label, subset in (("adjacent", [r for r in results if not r["long_range"]]),
                          ("revisits", [r for r in results if r["long_range"]]),
                          ("window_boundaries", [r for r in results if not r["long_range"] and r["b"] % 4 == 0]),
                          ("inside_windows", [r for r in results if not r["long_range"] and r["b"] % 4 != 0])):
        summary[label] = {"pairs": len(subset),
                          "pair_median_reprojection_px_p10_p50_p90": percentile([r["reprojection_px_median"] for r in subset if r["reprojection_px_median"] is not None]),
                          "mean_fraction_within_5px": float(np.mean([r["fraction_within_5px"] for r in subset])) if subset else None}
    (OUT / f"{name}-consistency.json").write_text(json.dumps({"summary": summary, "pairs": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-matches", action="store_true")
    parser.add_argument("--base", default=BASE.name,
                        help="Source capture whose images provide correspondences")
    parser.add_argument("--name", help="Prediction variant to evaluate; defaults to source capture")
    args = parser.parse_args()
    BASE = ROOT / "results" / args.base
    OUT = BASE / "diagnostics"
    OUT.mkdir(parents=True, exist_ok=True)
    if args.build_matches:
        build_matches()
    evaluate(args.name or args.base)
