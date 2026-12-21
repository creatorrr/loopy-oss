"""Approximate boxes around observed object evidence in an annotated trial.

Silhouettes select only points originally observed in the stated source frames.
Boxes summarize robust visible support, never an object's unknown complete shape.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import uuid

import numpy as np

from annotated_cloud import digest, inside_polygon, to_original, validate_annotations
from annotated_viewer import load_trial
from calibration_geometry import atomic_json


def validate_objects(value, report):
    if not isinstance(value, dict) or value.get("version") != 1:
        raise ValueError("Object annotations must use version 1.")
    if value.get("source") != {"scan": report["source"]["scan"],
                                "predictions_sha256": report["source"]["predictions_sha256"]}:
        raise ValueError("Object annotations belong to different source predictions.")
    if value.get("image_size") != report["image_size"]:
        raise ValueError("Object annotation image_size must match the source originals.")
    objects = value.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("At least one object annotation is required.")
    ids = set()
    proxies = []
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError("Each object must be an object record.")
        identifier = obj.get("id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identifier) or identifier in ids:
            raise ValueError("Object IDs must be unique safe identifiers.")
        ids.add(identifier)
        if any(not isinstance(obj.get(key), str) or not obj[key].strip() for key in ("label", "category")):
            raise ValueError("Each object requires a label and category.")
        if obj.get("confidence") not in ("low", "medium", "high"):
            raise ValueError("Object confidence must be low, medium or high.")
        if not isinstance(obj.get("notes", ""), str):
            raise ValueError("Object notes must be text.")
        observations = obj.get("observations")
        if not isinstance(observations, list) or not observations:
            raise ValueError("Each object requires at least one source-frame silhouette.")
        for index, observation in enumerate(observations):
            if not isinstance(observation, dict):
                raise ValueError("Each observation requires frame_index and polygon.")
            proxies.append({"id": f"o{len(proxies)}", "label": obj["label"], "kind": "reference_surface",
                            "frame_index": observation.get("frame_index"), "polygon": observation.get("polygon"),
                            "constraint": "free", "enabled": True, "fill": False, "notes": ""})
    validate_annotations({"version": 1, "source": value["source"], "image_size": value["image_size"],
                          "regions": proxies}, report["source"]["scan"],
                         report["source"]["predictions_sha256"], report["frame_count"])
    return copy.deepcopy(value)


def select_support(arrays, annotations, prediction_size):
    """Exact original source pixels, with all cross-object overlaps abstaining."""
    count = len(arrays["original_points"])
    if arrays["pixel_uv"].shape != (count, 2) or arrays["source_frame"].shape != (count,):
        raise ValueError("Trial lacks valid point/frame/pixel provenance.")
    if not np.isfinite(arrays["pixel_uv"]).all():
        raise ValueError("Nonfinite pixel provenance.")
    width, height = prediction_size
    if np.any(arrays["pixel_uv"] < 0) or np.any(arrays["pixel_uv"] >= [width, height]):
        raise ValueError("Point provenance is outside the prediction image.")
    original_uv = to_original(arrays["pixel_uv"], np.asarray(annotations["image_size"]), (height, width))
    candidates = []
    per_observation = []
    counts = np.zeros(count, np.uint32)
    for obj in annotations["objects"]:
        parts, observation_counts = [], []
        for observation in obj["observations"]:
            ids = np.flatnonzero((arrays["source_frame"] == observation["frame_index"]) & arrays["keep_mask"])
            ids = ids[inside_polygon(original_uv[ids], observation["polygon"])]
            parts.append(ids)
            observation_counts.append({"frame_index": observation["frame_index"], "silhouette_points": len(ids)})
        ids = np.unique(np.concatenate(parts))
        candidates.append(ids)
        counts[ids] += 1
        per_observation.append(observation_counts)
    selected = [ids[counts[ids] == 1] for ids in candidates]
    overlapping = [int(np.count_nonzero(counts[ids] > 1)) for ids in candidates]
    return selected, per_observation, overlapping


def observed_box(points, up, reference_right=None, percentile=1., min_points=24):
    """Robust visible extent; zero thickness remains zero, never fabricated."""
    points = np.asarray(points, np.float64)
    up = np.asarray(up, np.float64).copy()
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Object support must be finite Nx3 positions.")
    if len(points) < min_points:
        raise ValueError(f"Only {len(points)} retained source points; need {min_points}.")
    if not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        raise ValueError("Invalid up direction.")
    if not 0 <= percentile < 10:
        raise ValueError("Trim percentile must be in [0,10).")
    up /= np.linalg.norm(up)
    right = np.asarray(reference_right if reference_right is not None else [1., 0., 0.], float).copy()
    right -= up * (right @ up)
    if np.linalg.norm(right) < 1e-6:
        right = np.eye(3)[int(np.argmin(abs(up)))]
        right -= up * (right @ up)
    right /= np.linalg.norm(right)
    front = np.cross(up, right)
    base = np.column_stack([right, front, up])
    local = np.einsum("nj,jk->nk", points, base)
    median = np.median(local, axis=0)
    deviations = np.abs(local - median)
    mad = np.median(deviations, axis=0)
    # A nearly planar axis has legitimate zero MAD. Use the observed central
    # 98% span as a fallback, not a made-up physical thickness.
    span = np.percentile(local, 99, axis=0) - np.percentile(local, 1, axis=0)
    tolerance = np.maximum(8 * 1.4826 * mad, span * .55)
    tolerance = np.maximum(tolerance, np.finfo(float).eps * np.maximum(abs(median), 1) * 64)
    robust = (deviations <= tolerance).all(axis=1)
    if robust.sum() < min_points:
        raise ValueError("Insufficient consistent support after outlier rejection.")
    horizontal = local[robust, :2]
    center2 = np.median(horizontal, axis=0)
    centered = horizontal - center2
    covariance = np.einsum("ni,nj->ij", centered, centered) / len(horizontal)
    values, vectors = np.linalg.eigh(covariance)
    stable_axis = values[-1] > max(1e-15, values[0] * 1.08)
    axis2 = vectors[:, -1] if stable_axis else np.array([1., 0.])
    if axis2[0] < 0 or (abs(axis2[0]) < 1e-12 and axis2[1] < 0):
        axis2 = -axis2
    x_axis = right * axis2[0] + front * axis2[1]
    y_axis = np.cross(up, x_axis)
    axes = np.column_stack([x_axis, y_axis, up])
    aligned = np.einsum("nj,jk->nk", points, axes)
    lower, upper = np.percentile(aligned[robust], [percentile, 100 - percentile], axis=0)
    # Retain only actual support inside the robust bounds. Return the exact
    # extrema of that support so every displayed box face comes from evidence.
    retained = robust & (aligned >= lower).all(axis=1) & (aligned <= upper).all(axis=1)
    if retained.sum() < min_points:
        raise ValueError("Too few points within robust observed bounds.")
    lower, upper = aligned[retained].min(0), aligned[retained].max(0)
    center = axes @ ((lower + upper) / 2)
    size = np.maximum(0, upper - lower)
    return {"center_raw": center.tolist(), "axes_columns_raw": axes.tolist(), "size_raw": size.tolist(),
            "robust_center_raw": np.median(points[retained], axis=0).tolist(),
            "retained_mask": retained, "pca_horizontal_axis_stable": bool(stable_axis),
            "degenerate_axes": [i for i, length in enumerate(size) if length <= max(1e-8, float(size.max()) * 1e-6)],
            "trim_percentile_per_axis": percentile, "outlier_points": int(np.count_nonzero(~retained))}


def make_objects(arrays, cameras, annotations, report, percentile=1., min_points=24):
    selected, observations, overlaps = select_support(arrays, annotations, report["prediction_size"])
    records, support_arrays = [], {}
    scale = report["metres_per_raw_unit"]
    for obj, ids, obs, overlap in zip(annotations["objects"], selected, observations, overlaps):
        record = {"id": obj["id"], "label": obj["label"], "category": obj["category"],
                  "annotation_confidence": obj["confidence"], "notes": obj.get("notes", ""),
                  "status": "skipped", "selected_source_points": len(ids), "overlap_abstentions": overlap,
                  "observation_support": obs,
                  "interpretation": "Approximate box enclosing robust observed object evidence; not measured full shape."}
        support_arrays["selected_" + obj["id"]] = ids
        try:
            frame = obj["observations"][0]["frame_index"]
            box = observed_box(arrays["corrected_points"][ids], report["up_raw"],
                               cameras["poses"][frame, :3, 0], percentile, min_points)
            retained_ids = ids[box.pop("retained_mask")]
            support_arrays["retained_" + obj["id"]] = retained_ids
            record.update(box)
            record["status"] = "observed_extent"
            record["retained_source_points"] = len(retained_ids)
            record["source_point_count"] = len(retained_ids)
            frames, counts = np.unique(arrays["source_frame"][retained_ids], return_counts=True)
            record["observed_frame_support"] = [{"frame_index": int(f), "points": int(c)} for f, c in zip(frames, counts)]
            record["size_approx_m"] = (np.asarray(box["size_raw"]) * scale).tolist() if scale else None
            record["center_approx_m_in_raw_axes"] = (np.asarray(box["center_raw"]) * scale).tolist() if scale else None
            warnings = ["Silhouettes may contain holes, occluders or background; no semantic segmentation is inferred."]
            if len(frames) == 1:
                warnings.append("Single-view support: hidden extent is unknown.")
            if box["degenerate_axes"]:
                warnings.append("One or more observed dimensions are degenerate; no thickness was added.")
            if not box["pca_horizontal_axis_stable"]:
                warnings.append("Horizontal PCA direction is ambiguous; source-camera right provides the orientation.")
            if overlap:
                warnings.append("Pixels assigned to multiple object silhouettes were excluded.")
            record["warnings"] = warnings
        except ValueError as error:
            record["reason"] = str(error)
            record["retained_source_points"] = 0
            record["source_point_count"] = 0
            record["observed_frame_support"] = []
            support_arrays["retained_" + obj["id"]] = np.empty(0, np.int64)
        records.append(record)
    return records, support_arrays


def run(trial, annotations_path, out=None, *, percentile=1., min_points=24):
    trial = Path(trial).resolve()
    annotations_path = Path(annotations_path).resolve()
    before = {name: digest(trial / name) for name in ("comparison.npz", "cameras.npz", "report.json", "annotations.json")}
    arrays, cameras, _, report = load_trial(trial)
    annotations = validate_objects(json.loads(annotations_path.read_text()), report)
    if min_points < 3:
        raise ValueError("min_points must be at least three.")
    objects, support = make_objects(arrays, cameras, annotations, report, percentile, min_points)
    parent = Path(out).resolve() if out else trial.parent / "object-boxes"
    if parent == trial or parent in trial.parents:
        raise ValueError("Objects require a separate output directory, not a source ancestor.")
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory = parent / (datetime.now(timezone.utc).strftime("objects-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
    directory.mkdir(mode=0o700)
    try:
        payload = {"version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                   "source": report["source"], "correction_trial": str(trial), "correction_sha256": before,
                   "object_annotations_sha256": digest(annotations_path),
                   "coordinates": "unchanged original reconstruction frame", "units": report["units"],
                   "metres_per_raw_unit": report["metres_per_raw_unit"], "scale_source": report["scale_source"],
                   "up_raw": report["up_raw"], "objects": objects,
                   "scope": "Approximate observed extents only. No hidden backs, complete dimensions, object pose truth, or camera registration is inferred."}
        atomic_json(directory / "boxes.json", payload)
        atomic_json(directory / "annotations.json", annotations)
        np.savez_compressed(directory / "support.npz", **support)
        after = {name: digest(trial / name) for name in before}
        if before != after:
            raise ValueError("Source correction trial changed while deriving object boxes.")
        atomic_json(directory / "artifacts.json", {p.name: digest(p) for p in sorted(directory.iterdir()) if p.is_file()})
    except BaseException:
        shutil.rmtree(directory)
        raise
    return directory, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Parent for a new versioned object output directory")
    parser.add_argument("--trim-percentile", type=float, default=1.)
    parser.add_argument("--min-points", type=int, default=24)
    args = parser.parse_args()
    directory, payload = run(args.trial, args.annotations, args.out, percentile=args.trim_percentile, min_points=args.min_points)
    print(json.dumps({"objects_directory": str(directory), "boxes_json": str(directory / "boxes.json"),
                      "observed_boxes": sum(o["status"] == "observed_extent" for o in payload["objects"]),
                      "skipped": sum(o["status"] == "skipped" for o in payload["objects"]),
                      "units": payload["units"]}, indent=2))


if __name__ == "__main__":
    main()
