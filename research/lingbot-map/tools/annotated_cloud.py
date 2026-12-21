"""Auditable, annotation-bounded postprocessing of saved LingBot predictions.

No inference, robot access, registration or source writes. Coordinates remain in
the reconstruction frame; a scale reference is approximate metadata only.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import uuid

import cv2
import numpy as np
from PIL import Image

from calibration_geometry import atomic_json, camera_to_world
from surface_cloud_geometry import correction_weights


def multiply3(values, matrix):
    """Contract 3D rows without BLAS and reject nonfinite results.

    Apple's Accelerate DGEMM can set invalid/divzero/overflow flags for bounded
    finite operands even when its result is exact (ones times identity). NumPy
    2.2.6 reports those backend flags as matmul warnings. Unoptimized einsum
    performs the same three-term sums without that backend or warning filters.
    """
    result = np.einsum("...j,jk->...k", values, matrix, optimize=False)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite 3D matrix product.")
    return result


def dot3(values, vector):
    """Three-term dot product with the same non-BLAS arithmetic as multiply3."""
    result = np.einsum("...j,j->...", values, vector, optimize=False)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite 3D dot product.")
    return result


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def inside_polygon(points, polygon):
    """Even-odd rule, including edges, for simple concave polygons."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    polygon = np.asarray(polygon, dtype=np.float64)
    x, y = points.T
    inside = np.zeros(len(points), dtype=bool)
    boundary = inside.copy()
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        dx, dy = b - a
        cross = (x - a[0]) * dy - (y - a[1]) * dx
        boundary |= ((np.abs(cross) < 1e-7 * max(1, np.linalg.norm(b - a)))
                     & (x >= min(a[0], b[0]) - 1e-7) & (x <= max(a[0], b[0]) + 1e-7)
                     & (y >= min(a[1], b[1]) - 1e-7) & (y <= max(a[1], b[1]) + 1e-7))
        if abs(dy) > 1e-12:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < dx * (y - a[1]) / dy + a[0])
    return inside | boundary


def validate_annotations(value, scan, sha, frame_count):
    """Reject ambiguous, stale, malformed or out-of-frame selections early."""
    if not isinstance(value, dict) or value.get("version") != 1:
        raise ValueError("Annotations must use version 1.")
    source = value.get("source", {})
    if source.get("scan") != scan or source.get("predictions_sha256") != sha:
        raise ValueError("Annotation scan/hash does not match the immutable predictions.")
    size = value.get("image_size")
    if (not isinstance(size, list) or len(size) != 2
            or any(type(n) is not int or n < 2 for n in size)):
        raise ValueError("image_size must be [width, height] in original image pixels.")

    def pixels(p, minimum):
        a = np.asarray(p, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 2 or len(a) < minimum or not np.isfinite(a).all():
            raise ValueError("Pixel selections must be finite [u,v] pairs.")
        if np.any(a < 0) or np.any(a >= np.asarray(size)):
            raise ValueError("Pixel selection is outside the original image.")
        return a

    def frame(region):
        i = region.get("frame_index")
        if type(i) is not int or not 0 <= i < frame_count:
            raise ValueError("frame_index is zero-based and must exist in the source.")

    ids = set()
    regions = value.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError("At least one annotated region is required.")
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("Each region must be an object.")
        identifier = region.get("id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identifier) or identifier in ids:
            raise ValueError("Region IDs must be unique safe identifiers.")
        ids.add(identifier)
        if not isinstance(region.get("label"), str) or not region["label"].strip():
            raise ValueError("Each region requires a label.")
        if region.get("kind") not in ("plane", "reference_surface"):
            raise ValueError("kind must be plane or reference_surface.")
        if region.get("constraint") not in ("free", "horizontal", "vertical"):
            raise ValueError("constraint must be free, horizontal or vertical.")
        if any(type(region.get(key)) is not bool for key in ("enabled", "fill")):
            raise ValueError("enabled and fill must be boolean.")
        if not isinstance(region.get("notes", ""), str):
            raise ValueError("Region notes must be text.")
        if region["kind"] == "reference_surface" and (region["fill"] or region["constraint"] != "free"):
            raise ValueError("Curved reference surfaces cannot be flattened, constrained or filled.")
        frame(region)
        polygon = pixels(region.get("polygon"), 3)
        area = .5 * abs(np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1)
                                - polygon[:, 1] * np.roll(polygon[:, 0], -1)))
        if area < 1 or len(np.unique(polygon, axis=0)) != len(polygon):
            raise ValueError("Polygon must have distinct corners and nonzero area.")
        # Crossings make the intended mask ambiguous; reject rather than repair.
        def orient(a, b, c):
            x, y = b - a, c - a
            return float(x[0] * y[1] - x[1] * y[0])
        edges = list(zip(polygon, np.roll(polygon, -1, axis=0)))
        for i, (a, b) in enumerate(edges):
            for j, (c, d) in enumerate(edges):
                if j <= i + 1 or (i == 0 and j == len(edges) - 1):
                    continue
                o = [orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)]
                box_overlap = (np.maximum(np.minimum(a, b), np.minimum(c, d))
                               <= np.minimum(np.maximum(a, b), np.maximum(c, d)) + 1e-9).all()
                if box_overlap and o[0] * o[1] <= 0 and o[2] * o[3] <= 0:
                    raise ValueError("Self-intersecting polygons are not supported.")
        if "fit_points" in region and not isinstance(region["fit_points"], list):
            raise ValueError("fit_points must be a list of pixel pairs, optionally empty.")
        if region.get("fit_points"):
            picks = pixels(region["fit_points"], 3)
            if not inside_polygon(picks, polygon).all():
                raise ValueError(f"{identifier}: plane fit points must be inside their region.")
            if np.linalg.svd(picks - picks.mean(0), compute_uv=False)[1] < .01:
                raise ValueError("Plane fit points are collinear.")
    if value.get("scale_reference") is not None:
        ref = value["scale_reference"]
        frame(ref)
        points = pixels([ref.get("a"), ref.get("b")], 2)
        if np.linalg.norm(points[0] - points[1]) < 1:
            raise ValueError("Scale endpoints must be distinct.")
        length = ref.get("length_m")
        if isinstance(length, bool) or not isinstance(length, (int, float)) or not np.isfinite(length) or length <= 0:
            raise ValueError("Scale length_m must be finite and positive.")
    if not isinstance(value.get("notes", []), list) or any(not isinstance(n, str) for n in value.get("notes", [])):
        raise ValueError("Top-level notes must be an array of text.")
    return copy.deepcopy(value)


def validate_predictions(depth, confidence, intrinsic, extrinsic, images):
    if depth.ndim != 3 or min(depth.shape) < 1 or confidence.shape != depth.shape:
        raise ValueError("Expected matching [frame,height,width] depth/confidence.")
    n, h, w = depth.shape
    if intrinsic.shape != (n, 3, 3) or extrinsic.shape not in ((n, 3, 4), (n, 4, 4)):
        raise ValueError("Invalid camera calibration shape.")
    if images.shape != (n, h, w, 3):
        raise ValueError("Image and depth dimensions disagree.")
    if not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all():
        raise ValueError("Camera calibration contains nonfinite values.")
    if np.any(intrinsic[:, 0, 0] <= 0) or np.any(intrinsic[:, 1, 1] <= 0):
        raise ValueError("Camera focal lengths must be positive.")
    if not np.allclose(intrinsic[:, 2, :], [0, 0, 1], atol=1e-5):
        raise ValueError("Camera intrinsic bottom row must be [0,0,1].")
    if not np.allclose(intrinsic[:, 1, 0], 0, atol=1e-5) or np.any(np.linalg.det(intrinsic) <= 1e-8):
        raise ValueError("Camera intrinsics must be invertible upper-triangular matrices.")
    rotation = extrinsic[:, :3, :3]
    if (not np.allclose(np.einsum("nij,nkj->nik", rotation, rotation, optimize=False), np.eye(3), atol=2e-3)
            or not np.allclose(np.linalg.det(rotation), 1, atol=2e-3)):
        raise ValueError("Extrinsics must contain orthonormal, proper rotations.")
    if extrinsic.shape[1] == 4 and not np.allclose(extrinsic[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous extrinsic bottom row.")
    if not np.isfinite(confidence).all():
        raise ValueError("Confidence contains nonfinite values.")


def to_prediction(uv, image_size, shape):
    """PIL pixel-center resize used by this landscape reconstruction."""
    return (np.asarray(uv, dtype=np.float64) + .5) * np.array(shape[::-1]) / image_size - .5


def to_original(uv, image_size, shape):
    return (np.asarray(uv, dtype=np.float64) + .5) * image_size / np.array(shape[::-1]) - .5


def sample_world(uv_original, frame, data):
    uv = to_prediction(uv_original, data["image_size"], data["depth"].shape[1:])
    h, w = data["depth"].shape[1:]
    ij = np.rint(uv).astype(int)
    # The outer half-pixel footprint belongs to the edge pixel after resize.
    ij = np.clip(ij, [0, 0], [w - 1, h - 1])
    d = data["depth"][frame, ij[:, 1], ij[:, 0]]
    if not np.isfinite(d).all() or np.any(d <= 0):
        raise ValueError("Selection has invalid reference depth.")
    if np.any(data["confidence"][frame, ij[:, 1], ij[:, 0]] < data["threshold"]):
        raise ValueError("Selection has below-median reference depth confidence.")
    # Use the sampled pixel's ray with the sampled depth, avoiding subpixel bias.
    rays = multiply3(np.column_stack([ij, np.ones(len(ij))]), np.linalg.inv(data["intrinsic"][frame]).T)
    pose = data["poses"][frame]
    return multiply3(rays * d[:, None], pose[:3, :3].T) + pose[:3, 3]


def normal_map(depth, intrinsic, pose, median_depth):
    h, w = depth.shape
    vv, uu = np.indices((h, w))
    rays = multiply3(np.stack([uu, vv, np.ones_like(uu)], -1), np.linalg.inv(intrinsic).T)
    valid = np.isfinite(depth) & (depth > 0)
    safe = np.where(valid, depth, 0).astype(np.float32)
    smooth = cv2.GaussianBlur(safe, (5, 5), 1)
    local = rays * smooth[..., None]
    du, dv = np.zeros_like(local), np.zeros_like(local)
    du[:, 2:-2] = local[:, 4:] - local[:, :-4]
    dv[2:-2] = local[4:] - local[:-4]
    normals = np.cross(du, dv)
    lengths = np.linalg.norm(normals, axis=-1)
    kernel = np.ones((5, 5), np.uint8)
    variation = cv2.dilate(safe, kernel) - cv2.erode(safe, kernel)
    good = ((lengths > 1e-10) & (variation < np.maximum(.015 * median_depth, .04 * safe))
            & (cv2.erode(valid.astype(np.uint8), kernel) != 0))
    normals /= np.maximum(lengths[..., None], 1e-12)
    normals[~good] = 0
    return multiply3(normals, pose[:3, :3].T).astype(np.float32), good


def prepare_arrays(data, stride=3):
    if stride < 1:
        raise ValueError("Point stride must be positive.")
    n, h, w = data["depth"].shape
    vv, uu = np.indices((h, w))
    pixels = np.stack([uu, vv, np.ones_like(uu)], -1)
    arrays = {k: [] for k in ("original_points", "colors", "normals", "source_frame", "pixel_uv", "confidence")}
    normals = []
    for i in range(n):
        depth = data["depth"][i]
        normal, _ = normal_map(depth, data["intrinsic"][i], data["poses"][i], data["median_depth"])
        normals.append(normal)
        ids = np.flatnonzero((np.isfinite(depth) & (depth > 0)
                              & (data["confidence"][i] > data["threshold"])).ravel())[::stride]
        rays = multiply3(pixels.reshape(-1, 3)[ids], np.linalg.inv(data["intrinsic"][i]).T)
        pose = data["poses"][i]
        points = multiply3(rays * depth.ravel()[ids, None], pose[:3, :3].T) + pose[:3, 3]
        arrays["original_points"].append(points.astype(np.float32))
        arrays["colors"].append(data["images"][i].reshape(-1, 3)[ids])
        arrays["normals"].append(normal.reshape(-1, 3)[ids])
        arrays["source_frame"].append(np.full(len(ids), i, np.uint16))
        arrays["pixel_uv"].append(pixels.reshape(-1, 3)[ids, :2].astype(np.uint16))
        arrays["confidence"].append(data["confidence"][i].ravel()[ids])
    result = {key: np.concatenate(parts) for key, parts in arrays.items()}
    if not len(result["original_points"]):
        raise ValueError("No points survive the selected confidence/stride filters.")
    if not np.isfinite(result["original_points"]).all() or not np.isfinite(result["normals"]).all():
        raise ValueError("Nonfinite reconstructed positions or normals.")
    data["normal_maps"] = normals
    return result


def region_mask(region, data):
    h, w = data["depth"].shape[1:]
    v, u = np.indices((h, w))
    original = to_original(np.column_stack([u.ravel(), v.ravel()]), data["image_size"], (h, w))
    return inside_polygon(original, region["polygon"]).reshape(h, w)


def fit_plane(region, data, cap):
    frame = region["frame_index"]
    if region.get("fit_points"):
        picks = np.asarray(region["fit_points"])
        uv = to_prediction(picks, data["image_size"], data["depth"].shape[1:])
        xy = np.clip(np.rint(uv).astype(int), [0, 0], np.array(data["depth"].shape[1:][::-1]) - 1)
        depths = data["depth"][frame, xy[:, 1], xy[:, 0]]
        confidence = data["confidence"][frame, xy[:, 1], xy[:, 0]]
        good = np.isfinite(depths) & (depths > 0) & (confidence >= data["threshold"])
        if good.sum() < 3:
            raise ValueError(f"Only {int(good.sum())} of {len(good)} explicit anchors have valid, above-threshold depth; need three.")
        points = sample_world(picks[good], frame, data)
        explicit = True
    else:
        d = data["depth"][frame]
        mask = (region_mask(region, data) & np.isfinite(d) & (d > 0)
                & (data["confidence"][frame] > data["threshold"])
                & (np.linalg.norm(data["normal_maps"][frame], axis=-1) > .9))
        v, u = np.nonzero(mask)
        if len(u) < 12:
            raise ValueError("Insufficient confident interior support for plane fitting.")
        step = max(1, len(u) // 1800)
        pixels = to_original(np.column_stack([u[::step], v[::step]]), data["image_size"], d.shape)
        points = sample_world(pixels, frame, data)
        explicit = False
    original_count = len(points)
    for _ in range(3):
        center = points.mean(0)
        _, singular, axes = np.linalg.svd(points - center, full_matrices=False)
        if len(singular) < 3 or singular[1] < max(1e-8, singular[0] * .01):
            raise ValueError("Reference support is collinear in 3D.")
        normal = axes[-1]
        residual = dot3(points - center, normal)
        if explicit:
            break
        tolerance = max(cap * .3, np.median(abs(residual)) * 3)
        keep = np.abs(residual) <= tolerance
        if keep.all() or keep.sum() < 12:
            break
        points = points[keep]
    rms = float(np.sqrt(np.mean(residual ** 2)))
    if rms > cap or len(points) < .6 * original_count:
        raise ValueError("Reference support is inconsistent with one bounded plane.")
    return {"center": center, "normal": normal, "fit_rms_raw": rms,
            "fit_support": len(points), "explicit_fit_points": explicit, "fit_points_raw": points}


def reference_matches(points, region, data, band):
    frame = region["frame_index"]
    pose = data["poses"][frame]
    camera = multiply3(points - pose[:3, 3], pose[:3, :3])
    projected = multiply3(camera, data["intrinsic"][frame].T)
    uv = projected[:, :2] / np.maximum(projected[:, 2, None], 1e-12)
    original = to_original(uv, data["image_size"], data["depth"].shape[1:])
    ids = np.flatnonzero((camera[:, 2] > 0) & inside_polygon(original, region["polygon"]))
    h, w = data["depth"].shape[1:]
    xy = np.rint(uv[ids]).astype(int)
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    ids, xy = ids[valid], xy[valid]
    ref_depth = data["depth"][frame, xy[:, 1], xy[:, 0]]
    confidence = data["confidence"][frame, xy[:, 1], xy[:, 0]]
    delta = camera[ids, 2] - ref_depth
    good = np.isfinite(ref_depth) & (ref_depth > 0) & (confidence >= data["threshold"]) & (abs(delta) <= band)
    ids, xy, delta = ids[good], xy[good], delta[good]
    return ids, xy, delta


def correct_regions(arrays, annotations, data, *, strength=.9, cap=None,
                    distance_factor=2., depth_factor=2., max_angle=30., ghost_cleanup=True):
    """Every operation refers to original points; overlapping candidates abstain."""
    if (not 0 <= strength <= 1 or not 0 < distance_factor <= 10
            or not 0 < depth_factor <= 10 or not 0 < max_angle < 90):
        raise ValueError("Invalid correction parameters.")
    cap = float(cap if cap is not None else .05 * data["median_depth"])
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("Displacement cap must be finite and positive.")
    points, normals = arrays["original_points"], arrays["normals"]
    radius, band = cap * distance_factor, cap * depth_factor
    models, reports, candidates = [], [], []
    for region in annotations["regions"]:
        model = None
        report = {"id": region["id"], "label": region["label"], "kind": region["kind"],
                  "frame_index": region["frame_index"], "enabled": region["enabled"],
                  "eligible_points": 0, "moved_points": 0, "suppressed_points": 0,
                  "overlap_abstentions": 0, "status": "disabled"}
        if region["enabled"]:
            try:
                if region["kind"] == "plane":
                    if region.get("fit_points"):
                        uv = to_prediction(region["fit_points"], data["image_size"], data["depth"].shape[1:])
                        xy = np.clip(np.rint(uv).astype(int), [0, 0], np.array(data["depth"].shape[1:][::-1]) - 1)
                        depths = data["depth"][region["frame_index"], xy[:, 1], xy[:, 0]]
                        confidence = data["confidence"][region["frame_index"], xy[:, 1], xy[:, 0]]
                        reliable = np.isfinite(depths) & (depths > 0) & (confidence >= data["threshold"])
                        report["fit_anchor_confidences"] = confidence.tolist()
                        report["fit_anchors_dropped"] = int(np.count_nonzero(~reliable))
                    model = fit_plane(region, data, cap)
                report["status"] = "ready"
            except ValueError as error:
                report["status"] = "skipped"
                report["reason"] = str(error)
        models.append(model)
        reports.append(report)
    up = -np.median(data["poses"][:, :3, 1], axis=0)
    up /= max(np.linalg.norm(up), 1e-12)
    gravity_source = "camera-image-up approximation"
    for region, model in zip(annotations["regions"], models):
        if model is not None and "floor" in region["label"].lower():
            up = model["normal"].copy()
            if dot3(up, -np.median(data["poses"][:, :3, 1], axis=0)) < 0:
                up = -up
            gravity_source = "annotated floor: " + region["id"]
            break
    for region, model, report in zip(annotations["regions"], models, reports):
        ids = np.empty(0, dtype=int)
        if report["status"] == "ready":
            ids, xy, delta = reference_matches(points, region, data, band)
            frame = region["frame_index"]
            ref_normals = data["normal_maps"][frame][xy[:, 1], xy[:, 0]]
            reliable_normals = ((np.linalg.norm(normals[ids], axis=1) > .9)
                                & (np.linalg.norm(ref_normals, axis=1) > .9))
            if model is not None:
                normal = model["normal"].copy()
                if region["constraint"] == "horizontal":
                    normal = up.copy()
                elif region["constraint"] == "vertical":
                    normal -= up * dot3(normal, up)
                    if np.linalg.norm(normal) < .1:
                        report.update(status="skipped", reason="Vertical constraint is incompatible with fitted normal.")
                        candidates.append(np.empty(0, dtype=int))
                        continue
                    normal /= np.linalg.norm(normal)
                if abs(dot3(normal, model["normal"])) < np.cos(np.radians(40)):
                    report.update(status="skipped", reason="Constraint rotates fitted plane by more than 40 degrees.")
                    candidates.append(np.empty(0, dtype=int))
                    continue
                model["normal"] = normal
                report.update(normal_raw=normal.tolist(), center_raw=model["center"].tolist(),
                              fit_rms_raw=model["fit_rms_raw"], fit_support=model["fit_support"],
                              explicit_fit_points=model["explicit_fit_points"])
                distance = dot3(points[ids] - model["center"], normal)
                angle = np.cos(np.radians(max_angle))
                good = reliable_normals & (abs(dot3(normals[ids], normal)) >= angle) & (abs(dot3(ref_normals, normal)) >= angle) & (abs(distance) < radius)
            else:
                # Only suppress a close, similar-looking back layer. Front surfaces,
                # reference-frame curvature, edges and dissimilar objects survive.
                color_delta = np.linalg.norm(arrays["colors"][ids].astype(float)
                                             - data["images"][frame, xy[:, 1], xy[:, 0]].astype(float), axis=1)
                ref_rays = multiply3(np.column_stack([xy, np.ones(len(xy))]), np.linalg.inv(data["intrinsic"][frame]).T)
                surface_distance = abs(delta) * np.linalg.norm(ref_rays, axis=1)
                good = (reliable_normals & (arrays["source_frame"][ids] != frame)
                        & (delta > max(.006 * data["median_depth"], .12 * cap))
                        & (surface_distance < 1.5 * cap) & (color_delta < 28)
                        # Directed agreement retains legitimately observed backs
                        # whose camera-facing orientation reverses the normal.
                        & (np.sum(normals[ids] * ref_normals, axis=1) >= np.cos(np.radians(20))))
                if not ghost_cleanup:
                    good[:] = False
            ids = ids[good]
            if not len(ids):
                report.update(status="skipped", reason="No points meet conservative reference-depth and normal gates.")
        candidates.append(ids)
    hits = np.zeros(len(points), dtype=np.uint16)
    for ids in candidates:
        hits[ids] += 1
    corrected = points.copy()
    keep = np.ones(len(points), dtype=bool)
    labels = np.full(len(points), -1, dtype=np.int32)
    for i, (region, model, report, ids) in enumerate(zip(annotations["regions"], models, reports, candidates)):
        report["overlap_abstentions"] = int(np.count_nonzero(hits[ids] > 1))
        ids = ids[hits[ids] == 1]
        labels[ids] = i
        report["eligible_points"] = len(ids)
        if model is not None and len(ids):
            distances = dot3(points[ids] - model["center"], model["normal"])
            displacement = np.clip(strength * correction_weights(distances, radius) * distances, -cap, cap)
            if strength:
                corrected[ids] -= displacement[:, None] * model["normal"]
            after = dot3(corrected[ids] - model["center"], model["normal"])
            moved = np.linalg.norm(corrected[ids] - points[ids], axis=1)
            report.update(rms_before_raw=float(np.sqrt(np.mean(distances ** 2))),
                          rms_after_raw=float(np.sqrt(np.mean(after ** 2))),
                          max_displacement_raw=float(moved.max()), moved_points=int(np.count_nonzero(moved > 1e-7)))
        elif model is None and len(ids) and strength:
            keep[ids] = False
            report["suppressed_points"] = len(ids)
        if not report["eligible_points"] and report["status"] == "ready":
            report.update(status="skipped", reason="All candidate points overlap other regions; abstained.")
    if not np.isfinite(corrected).all():
        raise ValueError("Nonfinite corrected positions.")
    return {"corrected_points": corrected, "keep_mask": keep, "region_id": labels,
            "overlap_mask": hits > 1}, models, reports, up, gravity_source


def make_fill(region, model, data, cap, stride=3):
    """Image-grid cells, never a convex hull: every covered pixel needs evidence."""
    empty = {"vertices": np.empty((0, 3), np.float32), "faces": np.empty((0, 3), np.uint32),
             "colors": np.empty((0, 3), np.uint8)}
    if model is None or not region["fill"] or not region["enabled"]:
        return empty
    frame = region["frame_index"]
    depth = data["depth"][frame]
    h, w = depth.shape
    v, u = np.indices((h, w))
    rays = multiply3(np.stack([u, v, np.ones_like(u)], -1), np.linalg.inv(data["intrinsic"][frame]).T)
    pose = data["poses"][frame]
    rays = multiply3(rays, pose[:3, :3].T)
    denom = dot3(rays, model["normal"])
    distance = float(dot3(model["center"] - pose[:3, 3], model["normal"]))
    predicted = np.divide(distance, denom, out=np.zeros_like(denom), where=abs(denom) > 1e-8)
    reliable = (region_mask(region, data) & np.isfinite(depth) & (depth > 0) & (predicted > 0)
                & (abs(depth - predicted) < cap) & (data["confidence"][frame] >= data["threshold"])
                & (abs(dot3(data["normal_maps"][frame], model["normal"])) >= np.cos(np.radians(30))))
    # Top-left pixel is true iff the entire cell footprint is valid. This also
    # rejects concave notches, unknown pixels, foreground occluders and edges.
    full = cv2.erode(reliable.astype(np.uint8), np.ones((stride + 1, stride + 1), np.uint8),
                     anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    ys, xs = np.arange(0, h - stride, stride), np.arange(0, w - stride, stride)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    chosen = full[yy, xx]
    xx, yy = xx[chosen], yy[chosen]
    if not len(xx):
        return empty
    indices = np.stack([yy * w + xx, yy * w + xx + stride,
                        (yy + stride) * w + xx + stride, (yy + stride) * w + xx], axis=1)
    faces = np.concatenate([indices[:, [0, 1, 2]], indices[:, [0, 2, 3]]])
    used, inverse = np.unique(faces, return_inverse=True)
    vertices = pose[:3, 3] + rays.reshape(-1, 3)[used] * predicted.ravel()[used, None]
    return {"vertices": vertices.astype(np.float32), "faces": inverse.reshape(-1, 3).astype(np.uint32),
            "colors": data["images"][frame].reshape(-1, 3)[used]}


def write_ply(path, points, colors, faces=None):
    """Little-endian binary PLY, with separate exports for inferred geometry."""
    vertices = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, name in enumerate(("x", "y", "z")):
        vertices[name] = points[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        vertices[name] = colors[:, i]
    header = ("ply\nformat binary_little_endian 1.0\ncomment coordinates: unchanged reconstruction units\n"
              f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n")
    if faces is not None:
        header += f"element face {len(faces)}\nproperty list uchar uint vertex_indices\n"
    with Path(path).open("wb") as stream:
        stream.write((header + "end_header\n").encode())
        vertices.tofile(stream)
        if faces is not None:
            packed = np.empty(len(faces), dtype=[("n", "u1"), ("vertices", "<u4", (3,))])
            packed["n"] = 3
            packed["vertices"] = faces
            packed.tofile(stream)


def run(root, name, annotations_path, out=None, *, strength=.9, stride=3, max_displacement=None,
        max_displacement_m=.12, distance_factor=2., depth_factor=2., max_angle=30., ghost_cleanup=True):
    root = Path(root).resolve()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
        raise ValueError("Invalid scan name.")
    result = root / "results" / name
    if not np.isfinite(max_displacement_m) or max_displacement_m <= 0:
        raise ValueError("Metric displacement cap must be finite and positive.")
    prediction = result / "predictions.npz"
    source_sha = digest(prediction)
    with np.load(prediction, allow_pickle=False) as saved:
        depth = saved["depth"].copy()
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        confidence = saved["depth_conf"].copy()
        if confidence.ndim == 4 and confidence.shape[-1] == 1:
            confidence = confidence[..., 0]
        intrinsic, extrinsic = saved["intrinsic"].copy(), saved["extrinsic"].copy()
        images = np.clip(saved["images"].transpose(0, 2, 3, 1) * 255, 0, 255).astype(np.uint8)
    validate_predictions(depth, confidence, intrinsic, extrinsic, images)
    annotations = validate_annotations(json.loads(Path(annotations_path).read_text()), name, source_sha, len(depth))
    size = np.array(annotations["image_size"])
    source_images = []
    metrics_path = result / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        paths = metrics.get("source_frames", [])
        if paths and len(paths) != len(depth):
            raise ValueError("Source image manifest and prediction frame count disagree.")
        for path in paths:
            source_image = (root / path).resolve()
            if not source_image.is_relative_to(root):
                raise ValueError("Source image manifest points outside the trial root.")
            with Image.open(source_image) as image:
                actual_size = image.size[::-1] if image.getexif().get(274) in (5, 6, 7, 8) else image.size
            if list(actual_size) != list(size):
                raise ValueError("Annotation image_size does not match original source images.")
            source_images.append(str(source_image))
    # This tool supports the verified resize-only landscape preprocessing, not
    # unknown crops. Fail instead of silently shifting original-image masks.
    expected_h = round(size[1] * depth.shape[2] / size[0] / 14) * 14
    if expected_h != depth.shape[1] or expected_h > depth.shape[2]:
        raise ValueError("Original/prediction dimensions do not match resize-only landscape preprocessing.")
    data = dict(depth=depth, confidence=confidence, intrinsic=intrinsic, poses=camera_to_world(extrinsic),
                images=images, image_size=size, threshold=float(np.median(confidence)),
                median_depth=float(np.median(depth[np.isfinite(depth) & (depth > 0)])))
    if not np.isfinite(data["median_depth"]) or data["median_depth"] <= 0:
        raise ValueError("No finite positive source depth.")
    scale = None
    scale_ref = annotations.get("scale_reference")
    if scale_ref:
        endpoints = sample_world([scale_ref["a"], scale_ref["b"]], scale_ref["frame_index"], data)
        length = float(np.linalg.norm(endpoints[1] - endpoints[0]))
        if length < 1e-8:
            raise ValueError("Scale reference is degenerate in reconstructed 3D.")
        scale = float(scale_ref["length_m"] / length)
    cap = max_displacement if max_displacement is not None else (max_displacement_m / scale if scale else .05 * data["median_depth"])
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("Displacement cap must be finite and positive.")
    arrays = prepare_arrays(data, stride)
    changed, models, reports, up, gravity_source = correct_regions(
        arrays, annotations, data, strength=strength, cap=cap, distance_factor=distance_factor,
        depth_factor=depth_factor, max_angle=max_angle, ghost_cleanup=ghost_cleanup)
    arrays.update(changed)
    # Resolve output only after all source/annotation validation has succeeded.
    parent = Path(out).resolve() if out else result / "annotation-corrections"
    if parent == result or parent == root or prediction.is_relative_to(parent) and parent.name != "annotation-corrections":
        raise ValueError("Output must be a separate directory, not a source ancestor.")
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    stamp = datetime.now(timezone.utc).strftime("annotated-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    folder = parent / stamp
    folder.mkdir(mode=0o700)
    try:
        np.savez_compressed(folder / "comparison.npz", **arrays)
        np.savez_compressed(folder / "cameras.npz", poses=data["poses"], intrinsic=intrinsic, images=images)
        atomic_json(folder / "annotations.json", annotations)
        write_ply(folder / "original.ply", arrays["original_points"], arrays["colors"])
        keep = arrays["keep_mask"]
        write_ply(folder / "corrected.ply", arrays["corrected_points"][keep], arrays["colors"][keep])
        for region, model, report in zip(annotations["regions"], models, reports):
            mesh = make_fill(region, model if report["status"] == "ready" else None, data, cap)
            report["inferred_fill_vertices"] = len(mesh["vertices"])
            report["inferred_fill_faces"] = len(mesh["faces"])
            if len(mesh["vertices"]):
                np.savez_compressed(folder / f"fill-{region['id']}.npz", **mesh)
                write_ply(folder / f"inferred-fill-{region['id']}.ply", mesh["vertices"], mesh["colors"], mesh["faces"])
        # Rehash after computation; concurrent source replacement invalidates trial.
        if digest(prediction) != source_sha:
            raise ValueError("Source predictions changed while preparing this trial.")
        movement = np.linalg.norm(arrays["corrected_points"] - arrays["original_points"], axis=1)
        report = {"version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                  "source": {"scan": name, "predictions_path": str(prediction), "predictions_sha256": source_sha,
                             "annotations_sha256": digest(folder / "annotations.json")},
                  "coordinates": "unchanged original reconstruction frame", "units": "reconstruction units",
                  "metres_per_raw_unit": scale, "scale_source": "approximate annotated segment" if scale else "unscaled reconstruction",
                  "image_size": size.tolist(), "prediction_size": [depth.shape[2], depth.shape[1]],
                  "source_images": source_images,
                  "pixel_mapping": "pixel-center resize; original to prediction: (uv + 0.5) * scale - 0.5",
                  "frame_count": len(depth), "confidence_threshold": data["threshold"], "point_stride": stride,
                  "point_size_raw": .75 * data["median_depth"] / float(np.median(intrinsic[:, 0, 0])),
                  "strength": strength, "cap_raw": cap, "cap_approx_m": cap * scale if scale else None,
                  "distance_radius_raw": cap * distance_factor, "reference_depth_band_raw": cap * depth_factor,
                  "max_normal_angle_degrees": max_angle, "ghost_cleanup": ghost_cleanup,
                  "gravity_source": gravity_source, "up_raw": up.tolist(), "total_points": len(keep),
                  "eligible_points": int(np.count_nonzero(arrays["region_id"] >= 0)),
                  "moved_points": int(np.count_nonzero(movement > 1e-7)), "suppressed_points": int(np.count_nonzero(~keep)),
                  "overlap_abstentions": int(arrays["overlap_mask"].sum()),
                  "max_displacement_raw": float(movement.max()), "regions": reports,
                  "limitations": ["No metric accuracy claim; scale, if present, comes from one approximate segment.",
                                  "Overlapping eligible regions abstain; reference surfaces retain original curvature.",
                                  "Separate inferred fills require visible reference evidence and do not reconstruct hidden backs.",
                                  "Only saved predictions are postprocessed; source arrays, cameras and captures remain unchanged."]}
        atomic_json(folder / "report.json", report)
        atomic_json(folder / "artifacts.json", {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()})
    except BaseException:
        shutil.rmtree(folder)
        raise
    return folder, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Parent for a new timestamped directory; never overwritten")
    parser.add_argument("--strength", type=float, default=.9)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--max-displacement", type=float, help="Cap in raw reconstruction units")
    parser.add_argument("--max-displacement-m", type=float, default=.12, help="Approximate cap if an annotated scale exists")
    parser.add_argument("--distance-factor", type=float, default=2.)
    parser.add_argument("--depth-factor", type=float, default=2.)
    parser.add_argument("--max-angle", type=float, default=30.)
    parser.add_argument("--no-ghost-cleanup", action="store_true")
    args = parser.parse_args()
    folder, report = run(args.root, args.name, args.annotations, args.out, strength=args.strength,
                         stride=args.stride, max_displacement=args.max_displacement,
                         max_displacement_m=args.max_displacement_m, distance_factor=args.distance_factor,
                         depth_factor=args.depth_factor, max_angle=args.max_angle, ghost_cleanup=not args.no_ghost_cleanup)
    print(json.dumps({"trial": str(folder), "points": report["total_points"], "moved": report["moved_points"],
                      "suppressed": report["suppressed_points"], "max_displacement_raw": report["max_displacement_raw"],
                      "units": report["units"], "metres_per_raw_unit": report["metres_per_raw_unit"]}, indent=2))


if __name__ == "__main__":
    main()
