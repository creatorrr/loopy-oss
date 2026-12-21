"""Robotics ER's measured body model and compact pose readouts."""
from __future__ import annotations

import json

import cv2

from loopy.motion.expression import CLAMP
from loopy.perception.dashboard import CYAN, FONT, MUTED, PANEL, WHITE, line, text
from loopy.perception.hud import POSE_FIELDS
from loopy.perception.loopy_model import draw_loopy


def _gauge(image, x, y, axis, name, pose):
    """One signed value and its displacement from the central zero tick."""
    limit = CLAMP[axis] * (1000 if axis in ('x', 'y', 'z') else 1)
    value = pose[axis]
    end = x + 146
    label = f'{round(value, 1) or 0.:+.1f}'
    width = cv2.getTextSize(label, FONT, .52, 1)[0][0]
    text(image, name, (x, y), WHITE, .52)
    text(image, label, (end - width, y), CYAN, .52)
    y += 11
    center = (x + end) // 2
    px = center + round(max(-1., min(1., value / limit)) * (end - center))
    line(image, (x, y), (end, y), MUTED, 1)
    line(image, (center, y - 3), (center, y + 3), MUTED, 1)
    line(image, (center, y), (px, y), CYAN, 2)
    cv2.circle(image, (px, y), 3, CYAN, -1, cv2.LINE_AA)


def render_er_panel(camera, snapshot, rect):
    """The avatar, nine indicators and text context share a single telemetry sample."""
    image = camera.copy()
    panel = image[432:]
    panel[:] = PANEL
    measured = None
    if snapshot.body is None:
        text(panel, 'Pose unavailable', (310, 172), MUTED, .57)
    else:
        values = snapshot.body.values
        measured = {k: round(float(v) * (1000 if k in ('x', 'y', 'z') else 1), 2)
                    for k, v in zip(POSE_FIELDS, values, strict=True)}
        draw_loopy(panel[:, 185:583], values)
        text(panel, 'Rotation (deg)', (22, 36), MUTED, .50)
        for i, (axis, label) in enumerate((('yaw', 'Yaw'), ('pitch', 'Pitch'), ('roll', 'Roll'), ('body', 'Body yaw'))):
            _gauge(panel, 22, 79 + 62 * i, axis, label, measured)
        text(panel, 'Position (mm)', (600, 36), MUTED, .50)
        for i, axis in enumerate(('x', 'y', 'z')):
            _gauge(panel, 600, 71 + 42 * i, axis, axis.upper(), measured)
        text(panel, 'Antennas (deg)', (600, 210), MUTED, .50)
        _gauge(panel, 600, 245, 'right', 'Right', measured)
        _gauge(panel, 600, 292, 'left', 'Left', measured)
    context = json.dumps({"layout": "er-motion", "frame": snapshot.frame_id, "camera_rect": rect,
                          "angles": "degrees", "xyz": "millimetres", "measured": measured}, separators=(",", ":"))
    return image, context
