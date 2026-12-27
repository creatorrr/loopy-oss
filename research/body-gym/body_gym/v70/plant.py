"""How the real body and camera answer a command: late, a little short, and seen later still.

``SERVO`` was fitted to six Play sessions of 21-22 December 2026 (47 awake minutes, telemetry at
4 Hz). ``python -m body_gym.v70.plant DIR`` refits it from numeric extracts (``extract.py`` and
``to_npz.py`` in DIR made them) and prints the error on each session with that session left out.
The pictures' own motion in two of those sessions puts receipt 0.36 s behind the measured pose.
``GEARS``, how an ear sticks, slips and shivers, was fitted to four minutes of the new body on the robot, 25 December, read at 50 Hz.
On two minutes that took no part in the fit it is .62 degrees off on average, where the command itself, a little later, is .69 off.
Where the left ear is worn is from the six sessions as well, in which it stood off by up to 8 degrees at those places.
"""

from __future__ import annotations

import math
import sys
from bisect import bisect_right
from collections import deque
from dataclasses import astuple, dataclass, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .contract import CAMERA_LAG_S, FIELDS, HZ, TRACK_FPS

DT = 1 / HZ
ROLL, PITCH, YAW, BODY, X, Y, Z = (FIELDS.index(k) for k in ("roll", "pitch", "yaw", "body", "x", "y", "z"))
EARS = (FIELDS.index("right"), FIELDS.index("left"))


@dataclass(frozen=True)
class Servo:
    """One row per axis, in ``joints`` units: degrees and millimetres, the head relative to the torso.

    A motor holds still until its error leaves ``band``, then closes the rest at ``1 / lag``. That
    is what friction does to a proportional position loop, and it gives yaw its play. Movement of
    the other head axes shakes the friction loose: the band shrinks by ``1 + loosen * speed``.
    ``gain`` and ``offset`` are where the head settles under its own weight. Four readings a second
    show no more of the ears than this. ``Plant`` moves them as ``Gears`` says.
    """

    lag: np.ndarray
    band: np.ndarray
    gain: np.ndarray
    offset: np.ndarray
    loosen: np.ndarray
    delay: float = 0.07  # command sent to motor start plus telemetry, shared by every axis

    def target(self, joints):
        return self.gain * joints + self.offset

    def follow(self, state, target, speed):
        error = target - state
        band = self.band / (1 + self.loosen * speed)
        return state + (1 - np.exp(-DT / self.lag)) * np.sign(error) * np.maximum(np.abs(error) - band, 0)


#                 roll  pitch  yaw   body  right  left   x     y     z
SERVO = Servo(
    lag=np.array([0.13, 0.13, 0.13, 0.12, 0.02, 0.02, 0.13, 0.13, 0.13]),
    band=np.array([1.38, 3.71, 4.67, 1.32, 0.10, 0.36, 1.69, 0.0, 1.12]),
    gain=np.array([1.222, 1.225, 1.045, 0.956, 1.012, 1.014, 1.041, 1.0, 1.040]),
    offset=np.array([0.14, 0.59, 0.35, -0.26, -0.04, -0.06, -1.19, 0.0, -1.76]),
    loosen=np.array([0.053, 0.109, 0.178, 0.0, 0.0, 0.0, 0.287, 0.0, 0.184]),
)  # y is a plain lag: no fit of it beat one on a left-out session
# How far the same fit moves from session to session.
GAIN_SD = np.array([0.025, 0.044, 0.021, 0.009, 0.002, 0.005, 0.06, 0.06, 0.057])
OFFSET_SD = np.array([0.20, 0.47, 0.49, 0.12, 0.07, 0.10, 0.27, 0.28, 0.13])


@dataclass(frozen=True)
class Gears:
    """How an ear answers. It stands still until it is further off than its gears hold, dashes after the command and is
    caught again as soon as it slows down. So an ear that is asked to creep goes in steps of a degree or two.

    The rod's ``weight`` helps it outwards and hinders it on the way up, so far out it always rests on the same side.
    A worn place, in ``snags``, holds many times as well as others: the left ear stood on one for 18 s while the command
    swayed under it, and then fell 5.6 degrees. After a dash the rod swings for a moment on the ``play`` of the gears.
    So near to ``upright`` that it leans on neither side of them, it goes on swinging for as long as it stands there.
    """

    hold: float = 0.3  # degrees of error
    weight: float = 1.2  # as much again when the rod lies flat
    slow: float = 60.0  # degrees a second
    pull: float = 70.0  # a second, how quick a dash is, and which share of its swing is lost
    damp: float = 0.5
    snag: tuple = (0.0, 5.5)  # degrees of error more, right and left
    snags: tuple = (13.3, 39.3, 53.0, 78.0)  # degrees from upright, to either side
    wide: float = 2.45
    play: float = 0.3  # degrees to either side
    ring: float = 12.5  # swings a second
    fade: float = 0.3  # seconds
    upright: float = 5.0  # degrees
    shiver: float = 0.45  # degrees to either side, there
    waken: float = 0.25  # degrees of swing that set it off
    kick: float = 0.003  # degrees of swing for each degree a second that a dash gains or loses at once
    step: float = 360 / 4096  # all that the encoder can tell

    def holds(self, ear, at):
        near = min(abs(abs(at) - place) for place in self.snags) / self.wide
        return self.hold + self.snag[ear] * max(0.0, 1 - near * near)

    def follow(self, ear, at, speed, before, goal, parts=4):
        """Where an ear is a tick later and how fast it goes, 0 while it is caught."""
        dt = DT / parts
        for k in range(1, parts + 1):
            error = before + (goal - before) * k / parts - at + self.weight * math.sin(math.radians(at))
            caught = abs(error) <= self.holds(ear, at)
            if not speed and caught:
                continue
            faster = speed + self.pull * (self.pull * error - 2 * self.damp * speed) * dt
            speed = 0.0 if caught and abs(faster) < min(self.slow, abs(speed)) else faster
            at += speed * dt
        return at, speed


GEARS = Gears()


def joints(pose):
    """Head relative to the torso, in the torso's frame, in degrees and millimetres."""
    q = np.array(pose, dtype=float)
    turn = np.radians(q[..., BODY])
    x, y = 1000 * q[..., X], 1000 * q[..., Y]
    q[..., YAW] -= q[..., BODY]
    q[..., X], q[..., Y] = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn)
    q[..., Z] *= 1000
    return q


def world(q):
    """The inverse of ``joints``."""
    pose = np.array(q, dtype=float)
    turn = np.radians(q[..., BODY])
    x, y = q[..., X] / 1000, q[..., Y] / 1000
    pose[..., YAW] += q[..., BODY]
    pose[..., X], pose[..., Y] = x * np.cos(turn) - y * np.sin(turn), y * np.cos(turn) + x * np.sin(turn)
    pose[..., Z] /= 1000
    return pose


def shake(before, after):
    """How fast roll, pitch and height move, which is what frees a stuck yaw."""
    return sum(np.abs(after[..., i] - before[..., i]) for i in (ROLL, PITCH, Z)) / DT


class Plant:
    """A body that answers one command per 20 ms tick with the pose its encoders would report.

    A seed draws one plausible robot: every parameter near the fit, and the head resting
    anywhere friction lets it. Without a seed it is the fitted servo, at rest on target.
    """

    def __init__(self, seed=None, pose=None):
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.servo = SERVO if seed is None else vary(SERVO, self.rng)
        self.gears = GEARS if seed is None else wear(GEARS, np.random.default_rng((seed, 1)))
        self.reset(np.zeros(9) if pose is None else pose)

    def reset(self, pose):
        """Settle at a commanded pose."""
        q = joints(np.asarray(pose, dtype=float))
        self.sent = deque([q] * (int(self.servo.delay / DT) + 3), maxlen=int(self.servo.delay / DT) + 3)
        self.state = self.servo.target(q)
        if self.rng is not None:
            self.state = self.state + self.rng.uniform(-1, 1, 9) * self.servo.band
        self.speed, self.swing = [0.0, 0.0], [0j, 0j]  # of the ears, and how far their rods swing on the play
        self.measured = self._read()

    def step(self, command):
        self.sent.append(joints(np.asarray(command, dtype=float)))
        ticks, part = divmod(self.servo.delay / DT, 1)
        i = -1 - int(ticks)
        now, before = ((1 - part) * self.sent[j] + part * self.sent[j - 1] for j in (i, i - 1))
        ears = self.state[list(EARS)].tolist()
        self.state = self.servo.follow(self.state, self.servo.target(now), shake(before, now))
        turn = np.exp(complex(-1 / self.gears.fade, 2 * np.pi * self.gears.ring) * DT)
        for ear, (axis, at) in enumerate(zip(EARS, ears, strict=True)):
            was = self.speed[ear]
            self.state[axis], self.speed[ear] = self.gears.follow(ear, at, was, float(before[axis]), float(now[axis]))
            swing = self.swing[ear] * turn + self.gears.kick * (self.speed[ear] - was)
            if self._leans_on_nothing(axis) and abs(swing) > self.gears.waken:
                swing *= self.gears.shiver / abs(swing)
            self.swing[ear] = swing
        self.measured = self._read()
        return self.measured

    def _leans_on_nothing(self, axis):
        return abs(self.state[axis]) < self.gears.upright

    def _read(self):
        """The pose as the encoders tell it."""
        pose = world(self.state)
        for axis, swing in zip(EARS, self.swing, strict=True):
            play = self.gears.shiver if self._leans_on_nothing(axis) else self.gears.play
            loose = self.state[axis] + max(-play, min(play, swing.imag))
            pose[axis] = round(loose / self.gears.step) * self.gears.step
        return pose.astype(np.float32)


def vary(servo, rng):
    """Another day, another robot: spreads cover the differences between the fitted sessions."""
    return replace(
        servo, delay=servo.delay + rng.uniform(-0.02, 0.03), lag=servo.lag * rng.uniform(0.75, 1.35),
        band=servo.band * rng.uniform(0.6, 1.4, 9), gain=servo.gain + rng.normal(0, GAIN_SD),
        offset=servo.offset + rng.normal(0, OFFSET_SD),
    )


def wear(gears, rng):
    """The ears of another robot: some hold better, and either may be worn, anywhere."""
    return replace(
        gears, hold=gears.hold * rng.uniform(0.6, 1.6), weight=gears.weight * rng.uniform(0.7, 1.3), slow=gears.slow * rng.uniform(0.7, 1.3),
        snag=tuple(max(gears.snag) * rng.uniform(-1, 1, 2).clip(0)), snags=tuple(np.add(gears.snags, rng.uniform(-6, 6))), play=gears.play * rng.uniform(0.3, 1.2),
    )


class CameraDelay:
    """Which picture has arrived by now, and where the head was when it was taken.

    Exposures are regular. Receipt is ``CAMERA_LAG_S`` later on average, uneven, always in order,
    and now and then stalls, as recorded. Without a seed every picture is late by exactly ``lag``.
    """

    def __init__(self, seed=None, *, lag=CAMERA_LAG_S, fps=TRACK_FPS):
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.lag = lag if self.rng is None else lag + self.rng.uniform(-0.06, 0.06)
        self.first = 0.0 if self.rng is None else self.rng.uniform(0, 1 / fps)
        self.fps = fps
        self.arrivals = []
        self.poses = deque(maxlen=3 * HZ)

    def record(self, t, pose):
        """Call once per tick with the measured pose, time from zero."""
        self.poses.append((t, np.asarray(pose, dtype=float)))

    def available(self, t):
        """(exposure time, pose at exposure) of the newest picture received by ``t``, or None."""
        while self.first + len(self.arrivals) / self.fps <= t:
            late = self.lag
            if self.rng is not None:
                late += self.rng.exponential(0.018) - 0.018
                if self.rng.random() < 0.003:  # about three stalls a minute
                    late += self.rng.uniform(0.15, 0.5)
            arrival = self.first + len(self.arrivals) / self.fps + late
            self.arrivals.append(max(arrival, self.arrivals[-1]) if self.arrivals else arrival)
        newest = bisect_right(self.arrivals, t) - 1
        if newest < 0:
            return None
        exposure = self.first + newest / self.fps
        return exposure, self.pose_at(exposure)

    def pose_at(self, t):
        times = [at for at, _ in self.poses]
        i = min(max(bisect_right(times, t), 1), len(times) - 1) if len(times) > 1 else 0
        (t0, a), (t1, b) = self.poses[max(i - 1, 0)], self.poses[i]
        share = min(1.0, max(0.0, (t - t0) / (t1 - t0))) if t1 > t0 else 1.0
        return (a + (b - a) * share).astype(np.float32)


def attach(writer, plant):
    """Give a ``body_gym.controller.Writer`` this body in place of its ideal linkage.

    ``step`` then returns, and ``measured`` and ``matrix`` hold, the pose the plant reached. New
    plans and cancels still start from the commanded pose, as Play does on hardware.
    """
    from body_gym.controller import body_matrix
    from loopy.motion.body import Pose

    ideal_step = writer.step

    def sense(row):
        writer.measured = Pose(*map(float, row))
        writer.matrix = body_matrix(writer.measured)
        return row

    def from_command(call):
        def run(*args):
            seen, writer.measured = writer.measured, writer.motion.pose
            try:
                return call(*args)
            finally:
                writer.measured = seen
        return run

    writer.submit, writer.cancel = from_command(writer.submit), from_command(writer.cancel)
    writer.step = lambda now: sense(plant.step(ideal_step(now)))
    plant.reset(astuple(writer.motion.pose))
    sense(plant.measured)
    return writer


# Fitting. Commands are cut into 20 s windows, each after 3 s of warm-up, and run together.
WARM, SPAN = 3 * HZ, 23 * HZ


def windows(path):
    """(commands, sample ticks, measured joints) windows of one session, awake and off the seat."""
    data = np.load(path)
    sent, command, read, measured = data["sent"], joints(data["command"]), data["read"], joints(data["measured"])
    cuts = np.flatnonzero(np.diff(sent) > 0.5) + 1
    out = []
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(sent)], strict=True):
        clock = np.arange(sent[a], sent[b - 1], DT)
        u = np.column_stack([np.interp(clock, sent[a:b], command[a:b, i]) for i in range(9)])
        for first in range(0, len(u) - WARM - HZ, SPAN - WARM):
            w = u[first:first + SPAN]
            tick = (read - clock[first]) / DT
            raised = np.array([w[max(0, int(k) - HZ):int(k) + 1, Z].min(initial=0) > -12.5 for k in tick])
            keep = (tick >= WARM) & (tick < len(w) - 1) & (measured[:, Z] > -20) & raised
            if keep.sum() >= 5:
                out.append((np.pad(w, ((0, SPAN - len(w)), (0, 0)), mode="edge"), tick[keep], measured[keep]))
    return out


class Recorded:
    """Windows of several sessions, ready to run many candidate servos against."""

    def __init__(self, sessions):
        rows = [(name, *w) for name, ws in sessions.items() for w in ws]
        self.u = np.array([w for _, w, _, _ in rows])
        self.row = np.concatenate([np.full(len(k), i) for i, (_, _, k, _) in enumerate(rows)])
        self.tick = np.concatenate([k for _, _, k, _ in rows])
        self.measured = np.concatenate([m for *_, m in rows])
        self.session = np.array([rows[i][0] for i in self.row])
        late = np.maximum(self.tick - SERVO.delay / DT, 0)
        self.shake = shake(np.pad(self.u, ((0, 0), (1, 0), (0, 0)), mode="edge")[:, :-1], self.u)
        recent = np.stack([self.at(self.u, np.maximum(late - k, 0)) for k in range(0, 30, 3)])
        travel = np.ptp(recent, axis=0)
        self.quick = travel > np.percentile(travel, 80, axis=0)

    def at(self, series, tick):
        i = np.floor(tick).astype(int)
        part = (tick - i).reshape(-1, *[1] * (series.ndim - 2))
        return (1 - part) * series[self.row, i] + part * series[self.row, np.minimum(i + 1, SPAN - 1)]

    def predict(self, axis, band, gain, offset, loosen):
        """What telemetry reads at every sample, one column per candidate."""
        servo = Servo(SERVO.lag[axis], *(np.atleast_1d(v) for v in (band, gain, offset, loosen)), SERVO.delay)
        ticks, part = divmod(servo.delay / DT, 1)
        lagged = [np.maximum(np.arange(SPAN) - int(ticks) - k, 0) for k in (0, 1)]
        u = (1 - part) * self.u[:, lagged[0], axis] + part * self.u[:, lagged[1], axis]
        speed = (1 - part) * self.shake[:, lagged[0]] + part * self.shake[:, lagged[1]]
        state = servo.target(u[:, :1])
        out = np.empty((len(u), SPAN, len(servo.band)))
        for t in range(SPAN):
            state = servo.follow(state, servo.target(u[:, t, None]), speed[:, t, None])
            out[:, t] = state
        return self.at(out, self.tick)

    def fit(self, axis, keep, rounds=8, many=120):
        """Random search, robust loss, quick movement counting as much as rest."""
        rng = np.random.default_rng(0)
        free = axis not in (BODY, 4, 5)
        low, high = np.array([0, 0.8, -4, 0]), np.array([8, 1.35, 4, 0.3 if free else 0])
        quick = self.quick[:, axis]
        weight = np.where(quick, 1 / quick.mean(), 1 / (1 - quick.mean())) * keep
        guess, best = rng.uniform(low, high, (many, 4)), (np.inf, None)
        for _ in range(rounds):
            loss = weight @ (np.hypot(1, self.predict(axis, *guess.T) - self.measured[:, axis, None]) - 1)
            order = np.argsort(loss)
            best = min(best, (loss[order[0]], tuple(guess[order[0]])))
            elite = guess[order[:14]]
            step = np.maximum(elite.std(0), (high - low) * 0.004) * 0.7
            guess = np.clip(elite[rng.integers(0, 14, many)] + rng.normal(size=(many, 4)) * step, low, high)
            guess[0] = best[1]
        return best[1]


def report_axis(job):
    data, axis = job
    truth, lines, own = data.measured[:, axis], [], []
    plain = [data.at(data.u, np.maximum(data.tick - k, 0))[:, axis] - truth for k in (10, 0)]
    for session in dict.fromkeys(data.session):
        out = data.session == session
        error = data.predict(axis, *data.fit(axis, ~out))[out, 0] - truth[out]
        own.append(data.fit(axis, out))
        lines.append(f"       {session}  " + "  ".join(
            f"{np.sqrt(np.mean(e**2)):.2f}/{np.median(np.abs(e)):.2f}" for e in (error, plain[0][out], plain[1][out])))
    band, gain, offset, loosen = data.fit(axis, np.ones(len(truth), bool))
    between = np.std(own, axis=0)
    return "\n".join([f"{FIELDS[axis]:6s} band {band:.2f} gain {gain:.3f} offset {offset:+.2f} loosen {loosen:.3f}"
                      f"  between sessions: band {between[0]:.2f} gain {between[1]:.3f} offset {between[2]:.2f}", *lines])


def report(directory):
    data = Recorded({p.stem: windows(p) for p in sorted(Path(directory).glob("2*.npz"))})
    print("rms/median error with that session left out, then for a plain 0.2 s delay, then for the ideal linkage")
    with Pool(3) as pool:
        for text in pool.imap(report_axis, [(data, axis) for axis in range(9)]):
            print(text, flush=True)


if __name__ == "__main__":
    report(sys.argv[1])
