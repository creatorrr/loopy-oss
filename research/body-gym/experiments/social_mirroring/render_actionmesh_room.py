"""Render a reconstructed person at two fixed headings in a baked Reachy room."""

import argparse
import itertools
import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from kimodo_render import raster
from scipy.ndimage import distance_transform_edt


def anchor_projection(vertices, triangles, alpha):
    # ActionMesh exports a normalized object without the source-camera extrinsics.
    # Select orthographic axes using the *anchor only*. Keep this camera for the sequence.
    mask = alpha > 128
    y, x = np.nonzero(mask)
    best = None
    colors = np.ones((len(triangles), 3), np.uint8)
    for a, b in itertools.permutations(range(3), 2):
        for sx, sy in itertools.product((-1, 1), repeat=2):
            vx, vy = vertices[:, a] * sx, vertices[:, b] * sy
            scale = min(np.ptp(x) / np.ptp(vx), np.ptp(y) / np.ptp(vy))
            offset = np.array(
                [
                    (x.min() + x.max() - (vx.min() + vx.max()) * scale) / 2,
                    y.min() - vy.min() * scale,
                ]
            )
            uv = np.column_stack((vx, vy)) * scale + offset
            small = (
                cv2.resize(
                    mask.astype(np.uint8), (160, 90), interpolation=cv2.INTER_NEAREST
                )
                > 0
            )
            surface = (
                raster(
                    np.zeros((90, 160, 3), np.uint8),
                    uv / 4,
                    np.ones(len(vx)),
                    triangles,
                    colors,
                    np.zeros(len(triangles), bool),
                )
                > 0
            )
            iou = (surface & small).sum() / (surface | small).sum()
            if best is None or iou > best[0]:
                best = (iou, a, b, sx, sy, scale, offset)
    return best


def room_layers(room):
    meta = json.loads((room / "room.json").read_text())
    background = cv2.warpPerspective(
        cv2.imread(str(room / "room.png")),
        meta["camera"]["K"] @ np.linalg.inv(meta["wide_K"]),
        (640, 360),
    )
    edge = np.interp(
        np.arange(640), [0, 120, 260, 410, 480, 638], [324, 246, 242, 240, 244, 244]
    )
    return background, np.arange(360)[:, None] >= edge


@contextmanager
def video_output(path):
    # Only publish complete clips. Independent runs write to separate temporary files.
    with NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as f:
        temp = Path(f.name)
    try:
        writer = cv2.VideoWriter(
            str(temp), cv2.VideoWriter_fourcc(*"mp4v"), 8, (640, 360)
        )
        try:
            if not writer.isOpened():
                raise OSError(temp)
            yield writer
        finally:
            writer.release()
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def render_cutout(root, room, actor, clip):
    inputs = sorted((root / "mesh-input" / f"{actor}-{clip}").glob("*.png"))
    ticks = [int(p.stem) for p in inputs]
    if not ticks or ticks != list(range(ticks[0], ticks[-1] + 1)):
        raise ValueError(f"Expected consecutive foreground frames for {actor}-{clip}")
    bg, table = room_layers(room)
    dest = root / "renders-cutout" / actor
    dest.mkdir(parents=True, exist_ok=True)
    name = f"{clip}-cutout0"
    path = dest / (name + ".mp4")
    placement = np.array([[0.70, 0.0, 96.0], [0.0, 0.70, 7.0]])
    with video_output(path) as writer:
        for frame in inputs:
            rgba = cv2.imread(str(frame), cv2.IMREAD_UNCHANGED)
            alpha = rgba[:, :, 3:4].astype(np.float32) / 255
            # Premultiply before resizing so background pixels cannot bleed into the silhouette.
            packed = np.concatenate([rgba[:, :, :3] * alpha, alpha], axis=2)
            warped = cv2.warpAffine(packed, placement, (640, 360))
            image = (
                np.rint(warped[:, :, :3] + bg * (1 - warped[:, :, 3:4]))
                .clip(0, 255)
                .astype(np.uint8)
            )
            image[table] = bg[table]
            writer.write(image)
    (dest / (clip + "-projection.json")).write_text(
        json.dumps(
            {
                name: dict(
                    room=room.name,
                    angle_deg=0,
                    first_source_tick=ticks[0],
                    last_source_tick=ticks[-1],
                    fps=8,
                )
            },
            indent=2,
        )
    )


def surface_pixels(size, projected, depth, faces, face_colors):
    """Find the frontmost triangle and its orthographic barycentric weights at each covered pixel."""
    ids = np.zeros((*size, 3), np.uint8)
    raster(ids, projected, depth, faces, face_colors, np.zeros(len(faces), bool))
    ids = ids.astype(np.int32)
    index = ids[:, :, 0] + 256 * ids[:, :, 1] + 65536 * ids[:, :, 2]
    y, x = np.nonzero(index)
    triangles = faces[index[y, x] - 1]
    a, b, c = projected[triangles].transpose(1, 0, 2)
    u, v = b - a, c - a
    delta = np.stack((x, y), axis=1) - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    w1 = (delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0]) / det
    w2 = (u[:, 0] * delta[:, 1] - u[:, 1] * delta[:, 0]) / det
    return y, x, triangles, np.column_stack((1 - w1 - w2, w1, w2))


def project_texture(
    image, rgba, uv, source_depth, pixels, target_depth, faces, face_colors
):
    """Sample the source frame on visible surfaces and extend edge colors into newly exposed areas."""
    size = image.shape[:2]
    sy, sx, src_tri, src_w = surface_pixels(size, uv, source_depth, faces, face_colors)
    zmap = np.full(size, np.inf)
    zmap[sy, sx] = (source_depth[src_tri] * src_w).sum(axis=1)
    y, x, tris, w = surface_pixels(size, pixels, target_depth, faces, face_colors)
    coords = np.einsum("ij,ijk->ik", w, uv[tris])
    depth = (source_depth[tris] * w).sum(axis=1)
    ix, iy = np.rint(coords).astype(int).T
    h, width = size
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < h)
    ix = ix.clip(0, width - 1)
    iy = iy.clip(0, h - 1)
    direct = inside & (rgba[iy, ix, 3] >= 128) & (np.abs(zmap[iy, ix] - depth) < 0.025)
    if not direct.any():
        raise ValueError("No source-visible surface to texture")
    maps = np.zeros((*size, 2), np.float32)
    maps[y[direct], x[direct]] = coords[direct]
    available = np.zeros(size, bool)
    available[y[direct], x[direct]] = True
    # Newly exposed geometry has no observed color. Limit this fallback to
    # the mesh interior; the Atlas room retains its original appearance.
    ny, nx = distance_transform_edt(
        ~available, return_distances=False, return_indices=True
    )
    maps[y[~direct], x[~direct]] = maps[
        ny[y[~direct], x[~direct]], nx[y[~direct], x[~direct]]
    ]
    texture = cv2.remap(
        rgba[:, :, :3], maps, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    image[y, x] = texture[y, x]
    return float(direct.mean())


def depth_cutout(bg, rgba, uv, z, faces, face_colors, scale, center_x, cosine, sine):
    """Warp the observed silhouette with mesh parallax for a small yaw change."""
    h, w = rgba.shape[:2]
    y, x, triangles, weights = surface_pixels((h, w), uv, z + 4, faces, face_colors)
    if not len(x):
        raise ValueError("No reconstructed surface in the source image")
    depth = np.full((h, w), np.nan, np.float32)
    depth[y, x] = (z[triangles] * weights).sum(axis=1)
    near = distance_transform_edt(
        np.isnan(depth), return_distances=False, return_indices=True
    )
    # The observed fingers and hair can extend beyond the reconstructed surface.
    # Extend its depth there, and smooth the field before inverting the lateral warp.
    depth = cv2.GaussianBlur(depth[tuple(near)], (0, 0), sigmaX=12)
    cols = np.arange(w, dtype=np.float32)
    forward_x = cosine * (cols - center_x) + center_x - sine * scale * depth
    # Limit local stretching across occlusion boundaries (e.g. hand over torso).
    # Anchor at the object center so the overall change in heading is retained.
    anchor_col = int(np.clip(round(center_x), 0, w - 1))
    steps = np.diff(forward_x, axis=1).clip(0.7, 1.3)
    bounded_x = np.pad(steps.cumsum(axis=1), ((0, 0), (1, 0)))
    forward_x = bounded_x + (forward_x - bounded_x)[:, anchor_col : anchor_col + 1]
    rows = (np.arange(bg.shape[0], dtype=np.float32) - 7) / 0.70
    sample_x = (np.arange(bg.shape[1], dtype=np.float32) - 96) / 0.70
    map_x = np.full(bg.shape[:2], -1, np.float32)
    for j in np.flatnonzero((rows >= 0) & (rows <= h - 1)):
        row = int(rows[j])
        fraction = rows[j] - row
        projected = (
            forward_x[row] * (1 - fraction) + forward_x[min(row + 1, h - 1)] * fraction
        )
        map_x[j] = np.interp(sample_x, projected, cols, left=-1, right=w)
    map_y = np.broadcast_to(rows[:, None], map_x.shape).copy()
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255
    packed = np.concatenate([rgba[:, :, :3] * alpha, alpha], axis=2)
    warped = cv2.remap(packed, map_x, map_y, cv2.INTER_LINEAR)
    return (
        np.rint(warped[:, :, :3] + bg * (1 - warped[:, :, 3:4]))
        .clip(0, 255)
        .astype(np.uint8)
    )


def render(root, room, actor, clip, appearance="flat"):
    if appearance == "cutout":
        return render_cutout(root, room, actor, clip)
    if appearance not in ("flat", "textured", "depth-cutout"):
        raise ValueError(appearance)
    key = actor + "-" + clip
    folder = root / "mesh" / key
    vertices = np.load(folder / "deformations_vertices.npy")
    faces = np.load(folder / "deformations_faces.npy")
    inputs = sorted((root / "mesh-input" / key).glob("*.png"))
    batches = re.findall(
        r"\[MESHBANK\] Added timesteps (\[[^\]]+\])",
        (folder / "inference.log").read_text(),
    )
    steps = sorted({int(t) for batch in batches for t in json.loads(batch)})
    if not steps or steps != list(range(steps[0], steps[-1] + 1)):
        raise ValueError(f"Missing or discontinuous mesh exposure clock for {key}")
    sources = [inputs[i] for i in steps]
    anchor_i = steps.index(12)
    if len(vertices) != len(sources):
        raise ValueError(key)
    anchor = cv2.imread(str(sources[anchor_i]), cv2.IMREAD_UNCHANGED)
    iou, ax, ay, sx, sy, scale, offset = anchor_projection(
        vertices[anchor_i], faces, anchor[:, :, 3]
    )
    # x-right cross y-down points away from the camera.
    right = np.eye(3)[ax] * sx
    down = np.eye(3)[ay] * sy
    forward = np.cross(right, down)
    bg, foreground = room_layers(room)
    dest = (
        root / ("renders" if appearance == "flat" else f"renders-{appearance}") / actor
    )
    if len(faces) >= 2**24:
        raise ValueError("Too many faces for the 24-bit raster index")
    numbers = np.arange(1, len(faces) + 1, dtype=np.int32)
    face_colors = ((numbers[:, None] >> np.array([0, 8, 16])) & 255).astype(np.uint8)
    dest.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for angle in (18,) if appearance == "depth-cutout" else (0, 18):
        name = f"{clip}-{'mesh' if appearance == 'flat' else appearance}{angle}"
        ious, direct_fractions = [], []
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        with video_output(dest / (name + ".mp4")) as writer:
            for v, path in zip(vertices, sources, strict=True):
                rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                mask = rgba[:, :, 3] > 128
                xyz = v @ np.column_stack((right, down, forward))
                uv = xyz[:, :2] * scale + offset
                projected = (
                    np.column_stack((xyz[:, 0] * c - xyz[:, 2] * s, xyz[:, 1])) * scale
                    + offset
                )
                # Put the seated person behind the apartment dining table.
                pixels = projected * 0.70 + [96, 7]
                image = bg.copy()
                depth = xyz[:, 0] * s + xyz[:, 2] * c + 4
                if appearance == "flat":
                    near = distance_transform_edt(
                        ~mask, return_distances=False, return_indices=True
                    )
                    centers = np.rint(uv[faces].mean(axis=1)).astype(int)
                    cy, cx = near[
                        :, centers[:, 1].clip(0, 359), centers[:, 0].clip(0, 639)
                    ]
                    colors = rgba[cy, cx, :3].copy()
                    raster(
                        image, pixels, depth, faces, colors, np.zeros(len(faces), bool)
                    )
                elif appearance == "textured":
                    direct_fractions.append(
                        project_texture(
                            image,
                            rgba,
                            uv,
                            xyz[:, 2] + 4,
                            pixels,
                            depth,
                            faces,
                            face_colors,
                        )
                    )
                else:
                    image = depth_cutout(
                        bg,
                        rgba,
                        uv,
                        xyz[:, 2],
                        faces,
                        face_colors,
                        scale,
                        offset[0],
                        c,
                        s,
                    )
                if angle == 0:
                    fitted = (
                        raster(
                            np.zeros_like(bg),
                            uv,
                            depth,
                            faces,
                            face_colors,
                            np.zeros(len(faces), bool),
                        )
                        > 0
                    )
                    ious.append((fitted & mask).sum() / (fitted | mask).sum())
                image[foreground] = bg[foreground]
                writer.write(image)
        metrics[name] = dict(
            room=room.name,
            angle_deg=angle,
            first_source_tick=int(sources[0].stem),
            source_anchor_tick=16,
            anchor_iou=float(iou),
            mean_front_iou=float(np.mean(ious)) if ious else None,
        )
        if direct_fractions:
            metrics[name]["mean_source_visible_fraction"] = float(
                np.mean(direct_fractions)
            )
    (dest / (clip + "-projection.json")).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("room", type=Path)
    p.add_argument("actor")
    p.add_argument("clips", nargs="+")
    p.add_argument(
        "--appearance",
        choices=("flat", "textured", "cutout", "depth-cutout"),
        default="flat",
    )
    args = p.parse_args()
    if args.room.name != "apartment-dining":
        p.error("Foreground tabletop calibration requires apartment-dining")
    for clip in args.clips:
        render(args.root, args.room, args.actor, clip, args.appearance)
