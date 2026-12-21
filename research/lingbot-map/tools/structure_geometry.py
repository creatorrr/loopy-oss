"""Bounded plane proxies in the reconstruction frame; never warp source points."""
import numpy as np


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-10:
        raise ValueError("The selected points do not define a direction.")
    return vector / length


def convex_hull(points):
    """Indices of a 2D convex hull, without inventing rectangular extents."""
    ordered = sorted(range(len(points)), key=lambda i: tuple(points[i]))
    def cross(a, b, c):
        ab, ac = points[b]-points[a], points[c]-points[a]
        return ab[0]*ac[1]-ab[1]*ac[0]
    def half(indices):
        result = []
        for i in indices:
            while len(result) > 1 and cross(result[-2], result[-1], i) <= 1e-12:
                result.pop()
            result.append(i)
        return result
    hull = half(ordered)[:-1] + half(ordered[::-1])[:-1]
    if len(hull) < 3:
        raise ValueError("Spread the points over the surface, rather than along one edge.")
    return hull


def fit_patch(points, up_hint, *, vertical=False, perpendicular_to=None):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3:
        raise ValueError("Mark at least three points spread over this surface; four or more are better.")
    if not np.isfinite(p).all():
        raise ValueError("Surface points must be finite.")
    center = p.mean(axis=0)
    q = p-center
    _, singular, axes = np.linalg.svd(q, full_matrices=False)
    if singular[0] < 1e-8 or singular[1] < singular[0]*.04:
        raise ValueError("These points are nearly in a line. Spread them over the surface.")
    up = unit(up_hint)
    normal = axes[-1]
    constraint = "best_fit_plane"
    if perpendicular_to is not None:
        normal = unit(np.cross(up, perpendicular_to))
        constraint = "upright_and_perpendicular_to_wall_1"
    elif vertical:
        seed = np.eye(3)[np.argmin(np.abs(up))]
        a = unit(np.cross(up, seed))
        basis = np.stack([a, np.cross(up, a)], axis=1)
        _, vectors = np.linalg.eigh((q @ basis).T @ (q @ basis))
        normal = unit(basis @ vectors[:, 0])
        constraint = "upright_to_floor"
    if normal @ up < 0 and not vertical:
        normal = -normal
    # Orient in-plane basis using the marked points, retaining their bounded hull.
    projected = q - (q @ normal)[:, None]*normal
    first = projected[np.argmax(np.linalg.norm(projected, axis=1))]
    axis_x = unit(first)
    axis_y = unit(np.cross(normal, axis_x))
    uv = np.column_stack([projected @ axis_x, projected @ axis_y])
    hull = convex_hull(uv)
    vertices = center + projected[hull]
    residuals = q @ normal
    polygon = uv[hull]
    following = np.roll(polygon, -1, axis=0)
    area = abs(np.sum(polygon[:, 0]*following[:, 1]-polygon[:, 1]*following[:, 0]))/2
    return {"normal_raw": normal.tolist(), "center_raw": center.tolist(),
            "offset_raw": float(-normal @ center), "vertices_raw": vertices.tolist(),
            "faces": [[0, i, i+1] for i in range(1, len(vertices)-1)],
            "rms_raw": float(np.sqrt(np.mean(residuals**2))),
            "max_residual_raw": float(np.max(np.abs(residuals))),
            "area_raw_squared": float(area), "point_count": len(p),
            "constraint": constraint, "provenance": "inferred_from_manual_surface_points",
            "note": "The filled patch is inferred; it does not establish empty space or hidden object state."}
