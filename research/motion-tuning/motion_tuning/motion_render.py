"""Deterministic schematic views of actual replay samples, not recipe illustrations."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

VERSION = "replay-schematic-v1"


def frame(values, fields, t, size=(280, 190)):
    pose = dict(zip(fields, values, strict=True))
    out = Image.new("RGB", size, "#f5f7fa")
    draw = ImageDraw.Draw(out)
    draw.text((8, 5), f"t={t:.2f}s    FRONT             SIDE", fill="#172b42")
    rot = Rotation.from_euler("xyz", [pose[k] for k in ("roll", "pitch", "yaw")], degrees=True).as_matrix()
    center = np.array([pose["x"] * 1000, pose["y"] * 1000, 105 + pose["z"] * 1000])
    corners = np.array([[x, y, z] for x in (-28, 28) for y in (-40, 40) for z in (-20, 20)])
    points = corners @ rot.T + center
    for view, ox in (("front", 68), ("side", 208)):
        def project(p, view=view, ox=ox):
            return (ox - p[1] if view == "front" else ox + p[0], 164 - p[2])
        draw.line([(ox - 60, 165), (ox + 60, 165)], fill="#aeb8c5")
        # Body orientation is a rotated rectangle, held separate from head yaw.
        body = np.array([[x, y, z] for x in (-35, 35) for y in (-35, 35) for z in (0, 60)])
        body = body @ Rotation.from_euler("z", pose["body"], degrees=True).as_matrix().T
        for cloud, color in ((body, "#9aa9b7"), (points, "#2964aa")):
            for i in range(8):
                for j in range(i + 1, 8):
                    if (i ^ j) in (1, 2, 4):
                        draw.line([project(cloud[i]), project(cloud[j])], fill=color, width=2)
        for y in (-21, 21):
            eye = project(rot @ np.array([29, y, 4]) + center)
            draw.ellipse((eye[0] - 4, eye[1] - 4, eye[0] + 4, eye[1] + 4), fill="#172b42")
        for y, key in ((-30, "right"), (30, "left")):
            base = np.array([0, y, 21])
            a = np.radians(pose[key])
            tip = base + np.array([0, -30 * np.sin(a), 30 * np.cos(a)])
            draw.line([project(rot @ base + center), project(rot @ tip + center)], fill="#bd6530", width=3)
    draw.text((8, 174), f"r={pose['roll']:.1f} p={pose['pitch']:.1f} y={pose['yaw']:.1f} b={pose['body']:.1f}", fill="#172b42")
    return out


def render(trace):
    values = np.asarray(trace["played"], dtype=float)
    if values.ndim != 2 or values.shape[1] != len(trace["fields"]) or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Invalid render trajectory")
    # The full chronological clip plus release tail, with equal time spacing.
    indices = np.rint(np.linspace(0, len(values) - 1, 20)).astype(int)
    sheet = Image.new("RGB", (1400, 800), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), "SCHEMATIC REPLAY / front and side / left-to-right then next row / degrees / not hardware footage", fill="black")
    for i, index in enumerate(indices):
        sheet.paste(frame(values[index], trace["fields"], index * trace["dt"]), ((i % 5) * 280, 32 + (i // 5) * 190))
    output = io.BytesIO()
    sheet.save(output, format="PNG")
    return output.getvalue()


def features(trace):
    path = np.asarray(trace["played"], dtype=float)[:trace["clip_ticks"]]
    head = path[:, [trace["fields"].index(f) for f in ("roll", "pitch", "yaw")]]
    velocity = np.diff(head, axis=0) / trace["dt"]
    return dict(duration_s=(len(path) - 1) * trace["dt"],
                peak_head_speed_deg_s=float(np.abs(velocity).max()),
                peak_head_acceleration_deg_s2=float(np.abs(np.diff(velocity, axis=0)).max() / trace["dt"])
                if len(velocity) > 1 else 0.,
                head_path_length_deg=float(np.linalg.norm(np.diff(head, axis=0), axis=1).sum()))
