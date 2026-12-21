"""Retarget recorded phrases to sparse goals for the existing conversation arbiter.

Each source keeps its native cross-axis relationships inside a phrase. The
mapping of intent to movement, range, accents and release is art direction.
It is deliberately separate from the learned choices of when and why to move.
"""

from dataclasses import astuple
from functools import lru_cache
from pathlib import Path

import numpy as np

from body_gym.conversation_contract import FACTOR, FIELD
from body_gym.waypoint_timing import fit_packet_time
from loopy.motion.body_policy import empty_plan

from ..runtime import LIMIT, rehearse

# Roll, pitch and both antennas. The shake additionally uses head yaw.
ATTEND = (0, 1, 4, 5)
NO = (0, 1, 2, 4, 5)


@lru_cache(maxsize=4)
def archive(path):
    with np.load(Path(path) / "library.npz") as data:
        return {k: data[k] for k in data.files}


def movement(bank, act, energy, *, responsive=False, inflection=False):
    """Return deltas in Pose order, travel times, holds and owned axes."""

    def clip(name, points):
        return bank[name][list(points)].copy()

    def ear(curve):
        y = np.zeros_like(curve)
        y[:, 4:6] = curve[:, 4:6]
        return y

    # All points are sampled at 50 Hz from source_phrase's selected excerpt.
    # Travel is retimed below to account for current posture and slew.
    if act == "delivery-curiosity":
        v = clip("discovering", (10, 30, 62, 73))
        v *= np.array([0.67, 0.95, 0, 0, 0.53, 0.72, 0, 0, 0])
        v[0, 0] *= 0.35
        v[2, 4:6] *= 0.65
        v[3] *= 0.63
        return v, [0.24, 0.40, 0.32, 0.32], [0, 0.24, 0.12, 0.08], ATTEND
    if act == "curiosity-follow":
        v = clip("discovering", (76, 91, 104)) * 0.32
        v[:, :2] *= 0.84
        return v, [0.32, 0.48, 0.32], [0, 0, 0.16], ATTEND
    if act == "delivery-delight":
        a = clip("surprise", (45, 61, 46, 53))
        b = clip("inquiring1", (40, 46, 58, 78))
        v = a * 0.27 + b * 0.52
        v[2:, 0] *= -1
        v[1, 4:6] *= 1.35
        v[-1] *= 0.75
        return v * energy, [0.28, 0.36, 0.44, 0.32], [0, 0.08, 0, 0.08], ATTEND
    if act == "emphasis":
        v = clip("surprise", (39, 59, 43)) * 0.24
        v[:, 4:6] += ear(clip("inquiring1", (34, 47, 59)))[:, 4:6] * 0.32
        v[:, 0] *= -1
        return v * energy, [0.28, 0.28, 0.40], [0, 0.04, 0], ATTEND
    if act == "warm":
        v = clip("attentive2", (13, 24, 49, 70)) * 0.32
        v += clip("inquiring1", (41, 47, 68, 61)) * 0.43
        v[2:, 4:6] *= 0.8
        return v * energy, [0.28, 0.36, 0.44, 0.40], [0, 0.08, 0.04, 0], ATTEND
    if act == "laugh":
        v = clip("laughing2", (9, 37, 69, 88)) * 0.65
        v += clip("inquiring1", (40, 71, 42, 61)) * 0.52
        v[:, 0] *= 1.5
        v[2:, 0] *= -1
        return v * energy, [0.24, 0.32, 0.40, 0.36], [0, 0, 0, 0.04], ATTEND
    if act in ("delivery-disappointment", "downcast"):
        if inflection:
            # A bow led by pitch, followed by one trailing antenna. The second
            # stays above the head, unlike the two-sided opening of delight.
            v = clip("downcast1", (18, 53, 94))
            v[:, 0] = clip("discovering", (12, 30, 54))[:, 0] * [0.14, 0.30, 0.40]
            v[:, 1] = clip("looking-down", (25, 58, 72))[:, 1] * 0.41
            v[:, 4:6] *= [0.58, 0.16]
            if act == "downcast":
                v[:, :2] *= 0.82
                v[:, 4:6] *= 0.85
            return v, [0.44, 0.72, 0.76], [0, 0, 0.08], ATTEND
        v = clip("downcast1", (17, 38, 66, 27))
        v *= np.array([1.0, 0.47, 0, 0, 0.54, 0.52, 0, 0, 0])
        v[:, 0] += clip("attentive2", (28, 43, 64, 40))[:, 0] * 0.22
        v[-1] *= 0.42
        if responsive:
            # Let one antenna droop after the head, and linger before recovering.
            v[:, 4:6] = clip("downcast1", (8, 41, 94, 44))[:, 4:6] * [0.78, 0.47]
            v[:, 0] *= 1.5
            v[:, 1] *= 1.24
            return v, [0.24, 0.44, 0.44, 0.44], [0, 0.04, 0.24, 0.04], ATTEND
        return (
            v * (0.87 if act == "downcast" else 1.0),
            [0.24, 0.40, 0.40, 0.52],
            [0, 0, 0.20, 0],
            ATTEND,
        )
    if act == "nod":
        v = clip("double-nod", (36, 48, 59, 73)) * 0.57
        v += ear(clip("nodding", (35, 46, 72, 104))) * 0.76
        return v, [0.36, 0.36, 0.32, 0.32], [0, 0, 0.04, 0], ATTEND
    if act == "shake":
        v = clip("no1", (44, 61, 89, 108))
        v[:, 4:6] *= 0.22
        v[:, 1] *= 0.52
        v[:, 2] *= 1.04
        v[:, 0] *= 1.52
        v += ear(clip("discovering", (15, 55, 90, 84))) * 0.33
        v[-1] *= 0.3
        if responsive:
            v[:, 2] *= 1.5
            v[:, 0] *= 1.35
            v[-1] = 0
            return v, [0.36, 0.52, 0.48, 0.32], [0, 0, 0, 0], NO
        return v, [0.36, 0.44, 0.40, 0.36], [0, 0, 0, 0], NO
    if act == "uncertain":
        v = clip("uncertain1", (28, 50, 78, 106))
        v[:, 0] *= 1.32
        v[:, 4:6] *= 0.54
        v += ear(clip("discovering", (7, 10, 6, 0))) * 0.32
        v[-1] *= 0.38
        return v, [0.28, 0.36, 0.44, 0.44], [0, 0, 0.16, 0], ATTEND
    if act == "orient":
        v = clip("discovering", (9, 18)) * 0.29
        v[0, 0] *= 0.2
        return v, [0.16, 0.28], [0, 0.04], ATTEND
    if act == "return":
        return np.zeros((1, 9)), [0.68], [0], ATTEND
    raise KeyError(act)


def packet(points, times, holds, axes, pose):
    if not 1 <= len(points) <= 4 or len(axes) == 0:
        raise ValueError("Invalid waypoint count")
    goals = empty_plan(9)
    n = len(points)
    goals["count"] = n
    axes = np.isin(FIELD, axes)
    target = points[:, FIELD] * FACTOR / LIMIT
    if not np.isfinite(target).all() or np.max(abs(target[:, axes])) > 1:
        return None
    for i, (t, h) in enumerate(zip(times, holds, strict=True)):
        goals["axes"][i] = axes.astype(int).tolist()
        goals["target"][i] = (target[i] * axes).tolist()
        goals["seconds"][i] = [t, h]
    raw = {k: np.array(v) if k != "count" else v for k, v in goals.items()}
    result = fit_packet_time(raw, pose)
    if result is None:
        return None
    return {
        k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in result.items()
    }


def plan(
    bank,
    act,
    origin,
    measured,
    pose,
    reach,
    energy=1.0,
    *,
    owned=None,
    responsive=False,
    stop=False,
    template=None,
    preflight=True,
    crossing=False,
    inflection=False,
    recovery=False,
    subtle=False,
    early_lift=False,
    accent=None,
    vivid=False,
    style=None,
):
    """Return a proposal only. The arbiter always checks the real handover pose."""
    delta, t, h, axes = movement(
        bank, act, energy, responsive=responsive, inflection=inflection
    )
    if owned is not None:
        axes = tuple(a for a in axes if a in owned) if act != "return" else tuple(owned)
    if not axes:
        return None, "unowned"
    base = np.asarray(origin)
    if stop:
        # Allocate enough time for the identifying movement while respecting the
        # two second horizon. Reuse the installed crossing-antenna gesture.
        from .brake import SPEED, constrained

        if act == "uncertain" and template and template.get("count") == 4:
            targets = np.array(template["target"]) * LIMIT / FACTOR
            use = np.asarray(template["axes"], bool)
            if np.all(use == use[:1]) and np.any(use):
                axes = tuple(np.asarray(FIELD)[use[0]])
                delta = np.zeros((4, 9))
                delta[:, FIELD] = targets - base[FIELD]
                t, h = [0.48, 0.48, 0.48, 0.36], [0, 0.08, 0, 0.04]
                if crossing:
                    # Reserve the strongest pose and opposite tilt. Let the
                    # existing independent release replace the last waypoint.
                    delta = delta[:3]
                    t, h = [0.36, 0.92, 0.52], [0, 0.12, 0.04]
        if act == "delivery-curiosity":
            t, h = [0.48, 0.44, 0.32, 0.32], [0, 0.20, 0.08, 0.04]
        if act == "delivery-delight":
            t, h = [0.44, 0.44, 0.44, 0.32], [0, 0.08, 0, 0.04]
        if act in ("delivery-disappointment", "downcast") and not inflection:
            t, h = [0.32, 0.52, 0.60, 0.36], [0, 0, 0.12, 0.04]
        if inflection and act == "nod":
            t, h = [0.44, 0.44, 0.40, 0.40], [0, 0.04, 0.08, 0]
        if inflection and act == "shake":
            t, h = [0.44, 0.56, 0.56, 0.40], [0, 0, 0, 0]
        if act == "warm":
            t, h = [0.48, 0.36, 0.44, 0.36], [0, 0.04, 0, 0.04]
        if act == "orient":
            t, h = [0.28, 0.24], [0, 0.04]
        if recovery:
            from .recovery import score

            delta, t, h = score(act, delta, t, h)
        if act == "orient" and subtle:
            delta[:, :2] *= 0.22
            delta[:, 4] *= 0.18
            delta[:, 5] *= 1.38
        if act == "delivery-delight" and early_lift:
            delta[0, :2] = 0.78 * delta[1, :2]
        if act == "return":
            distance = max(
                [abs(base[i] - astuple(pose)[i]) for i in (4, 5) if i in axes] or [0.0]
            )
            t = [min(2.0, max(0.68, np.ceil((distance / SPEED + 4) / 2) / 25))]
    if accent is not None:
        if act != "delivery-delight" or axes != ATTEND or not stop:
            raise ValueError("Accent is only valid for a bounded positive gesture")
        variant, t, h = accent
        delta = variant * energy
    if vivid:
        if not (stop and recovery and inflection and responsive):
            raise ValueError("Vivid needs the retimed, stoppable repertoire")
        from .vivid import project

        delta = project(act, delta, style if accent is not None else None)
    reason = "time"
    for scale in (1.0,) if act == "return" else (1.0, 0.78, 0.56, 0.40):
        points = base + scale * delta
        if stop:
            points = constrained(points, t, pose, axes)
        action = packet(points, t, h, axes, pose)
        if action is None:
            continue
        if not preflight:
            return action, scale
        try:
            rehearse(action, measured, pose, reach)
        except ValueError as exc:
            reason = str(exc)
            continue
        return action, scale
    if accent is not None:
        # A stylistic preference cannot veto the underlying proposal.
        return None, "no-compatible-accent"
    return None, reason
