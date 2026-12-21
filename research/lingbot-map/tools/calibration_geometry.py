"""Room-frame calibration independent of the renderer and model runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def apply_transform(points, matrix):
    p = np.asarray(points, dtype=np.float64)
    return np.einsum("...j,ij->...i", p, matrix[:3, :3]) + matrix[:3, 3]


def camera_to_world(extrinsics):
    """LingBot stores OpenCV world-to-camera extrinsics."""
    e = np.asarray(extrinsics, dtype=np.float64)
    poses = np.broadcast_to(np.eye(4), (len(e), 4, 4)).copy()
    poses[:, :3, :3] = e[:, :3, :3].transpose(0, 2, 1)
    poses[:, :3, 3] = -np.einsum("nij,nj->ni", poses[:, :3, :3], e[:, :3, 3])
    return poses


def transform_cameras(poses, scale, rotation, translation):
    """Scale camera centres, never the orthonormal orientation matrices."""
    result = np.asarray(poses, dtype=np.float64).copy()
    result[:, :3, :3] = rotation @ result[:, :3, :3]
    result[:, :3, 3] = scale * (result[:, :3, 3] @ rotation.T) + translation
    return result


def metres_per_unit(a, b, distance_cm):
    d = float(distance_cm)
    if not np.isfinite(d) or d <= 0:
        raise ValueError("Enter the measured length in centimetres (greater than zero).")
    length = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Pick two different endpoints for the scale reference.")
    return (d / 100) / length


def fit_room(scale_points, distance_cm, floor_points, up_hint, flip_up=False):
    scale = metres_per_unit(*scale_points, distance_cm)
    floor = np.asarray(floor_points, dtype=np.float64)
    if floor.ndim != 2 or floor.shape[1] != 3 or len(floor) < 3:
        raise ValueError("Pick at least three spread-out points on the same floor.")
    if not np.isfinite(floor).all():
        raise ValueError("Floor points must be finite.")
    centroid = floor.mean(axis=0)
    _, singular, axes = np.linalg.svd(floor - centroid, full_matrices=False)
    if singular[0] < 1e-8 or singular[1] < singular[0] * 0.04:
        raise ValueError("Floor points are almost in a line. Spread them across the floor.")
    normal = axes[-1]
    if normal @ up_hint < 0:
        normal = -normal
    if flip_up:
        normal = -normal
    origin = floor[0] - normal * ((floor[0] - centroid) @ normal)
    x_axis = floor[1] - origin
    x_axis -= normal * (x_axis @ normal)
    if np.linalg.norm(x_axis) < 1e-8:
        raise ValueError("The second floor point must be away from the origin.")
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    rotation = np.stack([x_axis, y_axis, normal])
    translation = -scale * (rotation @ origin)
    matrix = np.eye(4)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation
    residuals_m = scale * ((floor - centroid) @ normal)
    return {
        "scale_metres_per_raw_unit": scale,
        "rotation_room_from_raw": rotation.tolist(),
        "translation_room_from_raw_m": translation.tolist(),
        "raw_to_room_similarity": matrix.tolist(),
        "room_to_raw_similarity": np.linalg.inv(matrix).tolist(),
        "origin_raw": origin.tolist(),
        "floor_normal_raw": normal.tolist(),
        "floor_point_count": len(floor),
        "floor_fit_rms_m": float(np.sqrt(np.mean(residuals_m ** 2))),
        "floor_fit_max_residual_m": float(np.max(np.abs(residuals_m))),
        "floor_fit_note": "Three points define a plane exactly; zero residual is not an accuracy check."
        if len(floor) == 3 else "Residuals measure consistency of selected floor points, not absolute accuracy.",
        "frame_convention": "Right handed; +Z up; origin is floor point 1 projected onto the fitted floor; +X points toward floor point 2; +Y completes the frame.",
    }


def independent_check(points, measured_cm, scale):
    if len(points) != 2 or any(p is None for p in points):
        return {"status": "not_selected"}
    predicted = float(np.linalg.norm(np.asarray(points[1]) - points[0]) * scale)
    if not np.isfinite(measured_cm) or measured_cm <= 0:
        return {"status": "awaiting_measurement", "map_distance_m": predicted}
    measured = measured_cm / 100
    return {
        "status": "measured_comparison", "map_distance_m": predicted,
        "measured_distance_m": measured, "signed_error_m": predicted - measured,
        "absolute_error_m": abs(predicted - measured),
        "relative_error_percent": abs(predicted - measured) / measured * 100,
        "used_for_scale_fit": False,
    }


def pick_point(points, ray_origin, ray_direction, angular_radius):
    """Pick the frontmost rendered point disk, never a point behind the ray."""
    ray = np.asarray(ray_direction, dtype=np.float64)
    ray /= np.linalg.norm(ray)
    delta = np.asarray(points, dtype=np.float64) - np.asarray(ray_origin)
    along = np.einsum("ij,j->i", delta, ray)
    perpendicular2 = np.maximum(0, np.einsum("ij,ij->i", delta, delta) - along**2)
    candidates = np.flatnonzero((along > 0) & (perpendicular2 <= (angular_radius * along)**2))
    if not len(candidates):
        raise ValueError("No reconstructed surface under that click. Zoom in or choose a denser area.")
    # Frontmost candidates within a small depth band; prefer the ray centre there.
    front = float(along[candidates].min())
    candidates = candidates[along[candidates] <= front * 1.015 + 1e-8]
    angular2 = perpendicular2[candidates] / along[candidates]**2
    return int(candidates[np.argmin(angular2)])


def atomic_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        os.chmod(temporary, 0o600)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)
