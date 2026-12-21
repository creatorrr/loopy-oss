"""Bounded, reversible plane correction; inferred fills remain separate meshes."""
import numpy as np
from scipy.spatial import cKDTree


def plane_basis(surface):
    n = np.asarray(surface['normal'], dtype=np.float64)
    n /= np.linalg.norm(n)
    c = np.asarray(surface['center'], dtype=np.float64)
    vertices = np.asarray(surface['vertices'], dtype=np.float64)
    u = vertices[1] - vertices[0]
    u -= n * (u @ n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    basis = np.stack([u, v], axis=1)
    polygon = np.einsum('ni,ij->nj', vertices-c, basis)
    return c, n, basis, polygon


def inside_polygon(points, polygon):
    """Convex polygon membership, independent of vertex winding."""
    edges = np.roll(polygon, -1, axis=0)-polygon
    signed_area = np.sum(polygon[:, 0]*np.roll(polygon[:, 1], -1)
                         - polygon[:, 1]*np.roll(polygon[:, 0], -1))
    sign = 1 if signed_area > 0 else -1
    keep = np.ones(len(points), dtype=bool)
    for a, e in zip(polygon, edges):
        delta = points-a
        keep &= sign*(e[0]*delta[:, 1]-e[1]*delta[:, 0]) >= -1e-7
    return keep


def classify(points, normals, surfaces, max_distance=.25, max_angle=30):
    """Select at most one bounded plane, rejecting nonparallel/invalid normals."""
    count = len(points)
    labels = np.full(count, -1, dtype=np.int8)
    distance = np.zeros(count, dtype=np.float32)
    best = np.full(count, np.inf, dtype=np.float32)
    valid = np.isfinite(normals).all(axis=1) & (np.linalg.norm(normals, axis=1) > .9)
    for i, surface in enumerate(surfaces):
        center, normal, basis, polygon = plane_basis(surface)
        d = np.einsum('ni,i->n', points-center, normal)
        align = np.abs(np.einsum('ni,i->n', normals, normal))
        candidates = np.flatnonzero(valid & (align >= np.cos(np.radians(max_angle)))
                                    & (np.abs(d) <= max_distance))
        uv = np.einsum('ni,ij->nj', points[candidates]-center, basis)
        candidates = candidates[inside_polygon(uv, polygon)]
        candidates = candidates[np.abs(d[candidates]) < best[candidates]]
        labels[candidates] = i
        distance[candidates] = d[candidates]
        best[candidates] = np.abs(d[candidates])
    return labels, distance


def correction_weights(distances, max_distance):
    # Full pull in the central band, smooth decay to zero at the capture limit.
    t = np.clip((np.abs(distances)/max_distance-.65)/.35, 0, 1)
    return 1 - t*t*(3-2*t)


def correct(points, labels, distances, surfaces, strength=.9,
            max_distance=.25, enabled=None):
    if not 0 <= strength <= 1 or max_distance <= 0:
        raise ValueError('Invalid correction strength or distance.')
    enabled = set(range(len(surfaces))) if enabled is None else set(enabled)
    result = points.copy()
    weights = strength*correction_weights(distances, max_distance)
    for i in enabled:
        ids = np.flatnonzero(labels == i)
        n = np.asarray(surfaces[i]['normal'])
        result[ids] -= (weights[ids]*distances[ids])[:, None]*n
    return result


def fill_mesh(surface, support_points, support_colors, spacing=.035):
    """Triangulate inside the marked hull; colors near evidence, neutral elsewhere."""
    center, normal, basis, polygon = plane_basis(surface)
    lo, hi = polygon.min(0), polygon.max(0)
    x = np.arange(lo[0], hi[0]+spacing, spacing)
    y = np.arange(lo[1], hi[1]+spacing, spacing)
    xx, yy = np.meshgrid(x, y)
    uv = np.column_stack([xx.ravel(), yy.ravel()])
    inside = inside_polygon(uv, polygon)
    ids = np.arange(len(uv)).reshape(len(y), len(x))
    a, b, c, d = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel(), ids[1:, :-1].ravel()
    full = inside[a] & inside[b] & inside[c] & inside[d]
    a, b, c, d = [v[full] for v in [a, b, c, d]]
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    used, inverse = np.unique(faces, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.uint32)
    uv = uv[used]
    vertices = center + np.einsum('ni,ji->nj', uv, basis)
    default = np.array([184, 182, 175], dtype=float)
    nearest = np.full(len(uv), np.inf)
    color = np.broadcast_to(default, (len(uv), 3)).copy()
    if len(support_points):
        support_uv = np.einsum('ni,ij->nj', support_points-center, basis)
        # Average repeated observations in 3.5cm cells before interpolating.
        cells = np.floor(support_uv/spacing).astype(np.int32)
        unique, inv = np.unique(cells, axis=0, return_inverse=True)
        counts = np.bincount(inv)
        positions = np.column_stack([np.bincount(inv, weights=support_uv[:, i])/counts for i in range(2)])
        colors = np.column_stack([np.bincount(inv, weights=support_colors[:, i])/counts for i in range(3)])
        default = np.median(colors, axis=0)
        tree = cKDTree(positions)
        distances, indexes = tree.query(uv, k=min(4, len(positions)))
        if distances.ndim == 1:
            distances, indexes = distances[:, None], indexes[:, None]
        nearest = distances[:, 0]
        weights = 1/np.maximum(distances, .015)**2
        sampled = np.sum(colors[indexes]*weights[..., None], axis=1)/weights.sum(1)[:, None]
        blend = np.clip((.20-nearest)/.15, 0, 1)[:, None]
        color = sampled*blend + default*(1-blend)
    return {'vertices': vertices.astype(np.float32), 'faces': faces,
            'colors': np.clip(color, 0, 255).astype(np.uint8),
            'neutral': np.clip(default, 0, 255).astype(np.uint8),
            'nearest_support_m': nearest.astype(np.float32)}
