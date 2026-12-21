"""Normalize nine-axis motions by physical salience, preserving cross-axis phase."""

import numpy as np

SCALE = np.array([10, 10, 16, 18, 38, 38, 0.015, 0.015, 0.012])
GRID = np.linspace(0, 1, 51)
ANCHORS = np.array([0, 12, 25, 38, 50])
MIRROR = np.array([0, 1, 2, 3, 5, 4, 6, 7, 8])
SIGNS = np.array([-1, 1, -1, -1, -1, -1, 1, -1, 1])
STYLES = ("nod", "shake", "joy", "listen", "surprise", "turn", "rest", "other")


def mirror(path):
    return path[..., MIRROR] * SIGNS


def resample(y, n=51):
    grid = np.linspace(0, 1, n)
    src = np.linspace(0, 1, len(y))
    return np.column_stack([np.interp(grid, src, col) for col in y.T])


def cosine(x):
    steps = [x[0]]
    for i, j in zip(ANCHORS[:-1], ANCHORS[1:], strict=True):
        t = (1 - np.cos(np.pi * np.arange(1, j - i + 1) / (j - i))) / 2
        steps.extend(x[i] + t[:, None] * (x[j] - x[i]))
    return np.stack(steps)


def inputs(path, velocity, seconds, style):
    """Four relative coarse targets, current pose/velocity, duration, intensity and role."""
    rel = (path - path[0]) / SCALE
    size = max(0.08, float(np.max(abs(rel[ANCHORS]))))
    normalized = rel / size
    cond = np.r_[
        normalized[ANCHORS[1:]].flatten(),
        path[0] / SCALE,
        np.clip(velocity / SCALE / 5, -2, 2),
        seconds / 2,
        size,
        np.eye(len(STYLES))[STYLES.index(style)],
    ]
    return cond.astype(np.float32), cosine(normalized), size
