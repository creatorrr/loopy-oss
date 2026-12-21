"""Opt-in file-fed policy for the conversation simulator. No SDK motor calls."""

from dataclasses import astuple
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BPoly, CubicHermiteSpline, PchipInterpolator

from body_gym.conversation_contract import FACTOR, FIELD
from loopy.motion.body import Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.expression import SLEW
from loopy.motion.generated import rehearsal_check, validate_path
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck

from .acoustic import HISTORY, STEP, features
from .attention import AttentionForecast
from .decoder import Decoder
from .shape import SCALE, inputs, resample
from .timing import Timing

RATE = np.array([SLEW[k] for k in Pose.__dataclass_fields__])
LIMIT = np.array(list(ConversationalGoals.limits.values()))
PACKET = ("count", "target", "axes", "seconds")


def jerk(x):
    d = np.diff(np.pad(x, ((3, 3), (0, 0)), mode="edge"), n=3, axis=0) * 50**3 / RATE
    return float(np.sqrt(np.mean(d**2)))


def rehearse(a, measured, commanded, check):
    """Fresh copy for each candidate so rejected paths cannot advance history."""
    if not a.get("count"):
        raise ValueError("No new motion to rehearse")
    samples, feedback = decode_plan(
        {k: a[k] for k in PACKET},
        measured,
        commanded,
        ConversationalGoals,
        writer_origin=True,
    )
    validate_path(samples, commanded, rehearsal_check(check), {})
    return np.array([astuple(s) for s in samples]), feedback


def knots(a):
    d = np.rint(np.asarray(a["seconds"])[: a["count"]] * 50).astype(int)
    return np.r_[0, np.cumsum(d.ravel())]


def interpolate(x, packet, *, smooth=False):
    """Carry velocity only through monotone runs. Duplicate values enforce holds."""
    k = np.unique(knots(packet))
    if len(k) < 3:
        return x
    deriv = PchipInterpolator(k, x[k])(k, nu=1)
    deriv[[0, -1]] = 0
    if smooth:
        values = [[x[i], d, np.zeros_like(d)] for i, d in zip(k, deriv, strict=True)]
        return BPoly.from_derivatives(k, values)(np.arange(len(x)))
    return CubicHermiteSpline(k, x[k], deriv)(np.arange(len(x)))


def style_of(a):
    k = a.get("playback_gesture", a.get("listener_tone"))
    return {
        "warm": "joy",
        "delivery-delight": "joy",
        "delivery-pleased": "joy",
        "shake": "shake",
        "nod": "nod",
        "delivery-curiosity": "listen",
        "downcast": "listen",
        "uncertain": "listen",
    }.get(k, "other")


class Trial:
    """A and B are optional and independently ablatable. Never start an unproposed act."""

    def __init__(self, folder, arm="AB"):
        if arm not in ("v62", "A", "B", "AB", "curve", "quintic", "AB5"):
            raise ValueError(arm)
        self.arm = arm
        path = Path(folder)
        if "A" in arm:
            self.timing = Timing.load(path / "timing.pt")
            self.focus = AttentionForecast()
            self.focus.load_state_dict(
                torch.load(path / "attention.pt", map_location="cpu", weights_only=True)
            )
            self.focus.eval()
        if "B" in arm:
            self.decoder = Decoder.load(path / "decoder.pt")
        self.reset()

    def reset(self):
        self.history = np.zeros((0, 30), np.float32)
        self.track = np.zeros((0, 12), np.float32)
        self.tail = np.zeros((0, 2), np.float32)

    def observe(self, pcm, sensors=None):
        """Supply only new, actually played samples. Reset at each independent scene."""
        if "A" not in self.arm:
            return
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 2 or pcm.shape[1] != 2 or not np.isfinite(pcm).all():
            raise ValueError("Expected finite room and playback channels")
        if sensors is not None:
            sensors = np.asarray(sensors, dtype=np.float32)
            if sensors.shape != (12,) or not np.isfinite(sensors).all():
                raise ValueError("Expected one finite attention observation")
        audio = np.concatenate((self.tail, pcm))
        i = len(audio) // STEP * STEP
        if i:
            self.history = np.vstack((self.history, features(audio[:i])))[-HISTORY:]
        self.tail = audio[i:].copy()
        if sensors is not None:
            self.track = np.vstack((self.track, sensors))[-32:]

    @torch.inference_mode()
    def forecast(self):
        if "A" not in self.arm or len(self.history) < 2:
            return None
        x = torch.from_numpy(
            np.pad(self.history, ((HISTORY - len(self.history), 0), (0, 0)))
        )
        # Missing history represents silence in feature space.
        if len(self.history) < HISTORY:
            x[: -len(self.history)] = torch.from_numpy(
                features(np.zeros((STEP, 2), np.float32))
            )[0]
        probs = self.timing(x[None])[0, -1].sigmoid().numpy()
        risk = 0.0
        if len(self.track):
            z = torch.from_numpy(
                np.pad(self.track, ((32 - len(self.track), 0), (0, 0)))
            )
            risk = float(self.focus(z[None])[0, -1, 1].sigmoid())
        return probs, risk

    def gate(self, action, *, held=False, revoked=False):
        if held or revoked:
            return "cancel"
        if not action["count"]:
            return "continue"
        if not (action.get("listener_tone") or action.get("playback_gesture")):
            return "pass"
        fc = self.forecast()
        if fc is None:
            return "pass"
        p, risk = fc
        if risk > 0.75:
            return "defer"
        if action.get("playback_gesture") and (p[0, 0] > 0.62 or p[0, 2] > 0.55):
            return "defer"
        if action.get("listener_tone") and p[0, 1] > 0.6:
            return "defer"
        return "pass"

    @torch.inference_mode()
    def retarget(self, a, path, velocity, style):
        """Project the dense correction into the original packet with identical holds and owners."""
        coarse = resample(path)
        c, _, size = inputs(coarse, velocity, (len(path) - 1) / 50, style)
        residual = self.decoder.sample(torch.from_numpy(c)[None])[0].numpy()
        dense = resample(residual, len(path)) * SCALE * size
        # Least squares projection using the actual half-cosine basis. Preserve the final target.
        k = knots(a)
        n = int(a["count"])
        design = np.zeros((len(path), n + 1))
        for j in range(n):
            start, stop, end = k[j * 2 : j * 2 + 3]
            if stop == start:
                return a
            q = (1 - np.cos(np.linspace(0, np.pi, stop - start + 1))) / 2
            design[start : stop + 1, j] = 1 - q
            design[start : stop + 1, j + 1] = q
            design[stop : end + 1, j + 1] = 1
        delta = np.linalg.lstsq(design[:, 1:-1], dense, rcond=None)[0]
        cap = np.ptp(path, axis=0) * 0.15
        change = np.clip(delta, -cap, cap)[:, FIELD] * FACTOR / LIMIT
        target = np.array(a["target"], dtype=float)
        # The last owned target of an axis may precede the final waypoint.
        owned = np.asarray(a["axes"], bool)[:n]
        later = np.logical_or.accumulate(owned[::-1], axis=0)[::-1]
        target[: n - 1] += change * (owned[:-1] & later[1:])
        return dict(a, target=target.tolist())

    def proposal(self, action, measured, commanded, *, velocity=None, check=None):
        if check is None:
            check = WriterCheck("refined")
        base, a = rehearse(action, measured, commanded, check)
        info = dict(source="v62", jerk=jerk(base), attempts=[])
        if self.arm not in ("curve", "B", "AB", "quintic", "AB5") or not (
            action.get("listener_tone") or action.get("playback_gesture")
        ):
            return base, a, info
        candidates = []
        if "B" in self.arm and a["count"] > 1:
            altered = self.retarget(
                a, base, np.zeros(9) if velocity is None else velocity, style_of(action)
            )
            try:
                x, b = rehearse(altered, measured, commanded, check)
                if (
                    len(x) == len(base)
                    and np.array_equal(knots(a), knots(b))
                    and np.array_equal(a["axes"], b["axes"])
                    and np.allclose(x[-1], base[-1], atol=1e-7)
                ):
                    candidates.append(("decoder", x, b))
            except ValueError as e:
                info["attempts"].append(str(e))
        candidates.append(("curve", base, a))
        for name, x, b in candidates:
            y = interpolate(x, b, smooth=self.arm in ("quintic", "AB5"))
            if not np.allclose(y[knots(b)], x[knots(b)], atol=1e-7):
                raise AssertionError("lost target")
            ratio = np.linalg.norm((y - y[0]) / SCALE) / max(
                1e-8, np.linalg.norm((base - base[0]) / SCALE)
            )
            if not 0.90 <= ratio <= 1.1 or jerk(y) >= info["jerk"]:
                info["attempts"].append(name + ":quality")
                continue
            try:
                validate_path(
                    tuple(Pose(*s) for s in y), commanded, rehearsal_check(check), {}
                )
            except ValueError as e:
                info["attempts"].append(str(e))
                continue
            info["source"] = name
            return y, b, info
        return base, a, info
