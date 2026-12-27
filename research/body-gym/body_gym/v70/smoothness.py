"""How smooth a commanded path is, and the same 40 intents played as today and as a motion stream.

``python -m body_gym.v70.smoothness [--bank bank.npz]`` prints both, measured after the production
writer, and how much of a gesture survives when the head is already turned.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from loopy.motion.body import AWAKE, Pose
from loopy.motion.body_policy import decode_plan
from loopy.motion.expression import CLAMP, FIELDS
from loopy.motion.generated import rehearsal_check, validate_path
from loopy.motion.motion import Motion
from loopy.motion.motion_stream import AWAKE as REST
from loopy.motion.motion_stream import EVERY, MOODS, MotionStream
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.speech_motion import _BEATS, _NARRATION

from .contract import HZ, Reaction

# The speeds and lengths used to measure Play: degrees or metres per second, ticks, seconds.
MOVING = np.array([3., 3., 3., 3., 10., 10., .002, .002, .002])
SHORTEST, RESTART_S = 3, .4


def bursts(speed, threshold):
    """[(first, end, direction)] runs of one-way movement above the threshold."""
    way = np.sign(speed) * (abs(speed) > threshold)
    edges = np.flatnonzero(np.diff(np.r_[0., way, 0.]))
    return [(a, b, int(way[a])) for a, b in zip(edges, edges[1:], strict=False) if way[a] and b - a >= SHORTEST]


def smoothness(rows, hz=HZ):
    """{axis: metrics} for (T, 9) commands. Angles in degrees, translations in metres.

    ``restart`` is the share of bursts that resume in the same direction within 0.4 s of the last.
    ``jerk`` is the median over bursts of sqrt(integral(jerk^2) T^5 / 2 A^2). A minimum-jerk movement
    gives 19, or about 10 once the threshold has cut its slow ends. Rougher or longer ones give more.
    """
    rows, out = np.asarray(rows, float), {}
    speed, accel, jerk = (np.diff(rows, n, axis=0) * hz**n for n in (1, 2, 3))
    for i, name in enumerate(FIELDS):
        runs = bursts(speed[:, i], MOVING[i])
        again = sum(b[2] == a[2] and b[0] - a[1] <= RESTART_S * hz for a, b in zip(runs, runs[1:], strict=False))
        rough = []
        for a, b, _ in runs:
            seconds, travel = (b - a) / hz, abs(rows[b, i] - rows[a, i])
            rough.append(np.sqrt((jerk[max(a - 1, 0):b, i]**2).sum() / hz * seconds**5 / 2) / travel)
        out[name] = dict(bursts=len(runs), burst_s=float(np.median([b - a for a, b, _ in runs]) / hz) if runs else 0.,
                         restart=again / len(runs) if runs else 0.,
                         peak_accel=float(abs(accel[:, i]).max()), jerk=float(np.median(rough)) if rough else 0.,
                         excursion=float(np.ptp(rows[:, i])))
    return out


# ----- the same intents, two ways -----------------------------------------------------------------


@dataclass(frozen=True)
class Intent:
    at: float
    reaction: Reaction


@dataclass(frozen=True, eq=False)
class Phrase:
    """What MotionStream needs of a bank's clip, for a phrase without music."""

    id: str
    samples: np.ndarray  # (T, 9) at 50 Hz
    accents: tuple[tuple[float, float], ...]
    beats: int = 0
    tempo: float = 0.
    first_beat: float = 0.
    rate: tuple[float, float] = (.75, 1.33)

    @property
    def seconds(self):
        return (len(self.samples) - 1) / HZ

    def sample(self, second):
        at = min(max(second, 0.), self.seconds) * HZ
        i = min(int(at), len(self.samples) - 2)
        return self.samples[i] + (self.samples[i + 1] - self.samples[i]) * (at - i)


class Phrases:
    """The repository's own spoken beats as a small bank, for when no recorded bank is at hand."""

    SKILLS = dict(nod="nod", shake="shake", tilt="delivery-curiosity", perk_up="delivery-pleased",
                  droop="delivery-disappointment", listen="quotation", doubt="double-take")

    def __init__(self):
        self.all = {}
        for skill, name in self.SKILLS.items():
            timing, axes = {**_BEATS, **_NARRATION}[name]
            rows, last, accents = [np.zeros(9)], np.zeros(9), []
            for i, (travel, hold) in enumerate(timing):
                goal = np.array([axes.get(f, [0.] * 4)[i] - (REST[j] if f in ("right", "left") and f in axes else 0.)
                                 for j, f in enumerate(FIELDS)])
                u = np.arange(1, 2 * travel + 1) / (2 * travel)
                rows += [*(last + (goal - last) * (.5 - .5 * np.cos(np.pi * u))[:, None]), *[goal] * (2 * hold)]
                last = goal
                accents.append((len(rows) / HZ, 1.))
            self.all[skill] = Phrase(name, np.array(rows), tuple(accents))

    def clips(self, skill):
        return tuple(self.all[s] for s in (skill,) if s in self.all)

    def pick(self, skill, *_, **__):
        return self.all.get(skill)


def script(bank, n=40, seed=7):
    """A conversation's worth of intents: looks, gestures on top of them and changes of mind."""
    rng, at, out = random.Random(seed), .5, []
    gestures = [s for s in ("nod", "shake", "tilt", "perk_up", "droop", "doubt", "lean_in", "giggle", "agree_big",
                            "think", "proud", "greet") if bank.clips(s)]
    for i in range(n):
        skill = "look" if i % 4 == 0 else rng.choice(gestures)
        look = i % 4 == 0 or rng.random() < .3
        out.append(Intent(at, Reaction(
            "start", skill, about="p" if look else "", bearing=round(rng.uniform(-35, 35), 1) if look else None,
            mood=rng.choice(("calm", "curious", "playful", "tender", "sad", "proud")),
            intensity=rng.uniform(.3, 1.), tempo=rng.uniform(.3, .8))))
        at += rng.uniform(.6, 2.2)
    return out, at + 1.5


def _writer(start=AWAKE):
    motion = Motion(start, track=False, reach_model="refined")
    motion.reach.reset({k: getattr(start, k) for k in ("roll", "pitch", "yaw", "body", "x", "y", "z")}, 0.)
    return motion


def _play(motion, sample, ticks, before):
    motion.body_policy = SimpleNamespace(sample=sample, can_follow_face=lambda now: False, effect=None)
    rows = []
    for tick in range(ticks):
        before(tick / HZ, tick)
        pose = motion.step(tick / HZ, 1 / HZ)
        rows.append([getattr(pose, f) for f in FIELDS])
    return np.array(rows)


def as_stream(bank, intents, seconds, start=AWAKE, **options):
    motion = _writer(start)
    stream = MotionStream(bank, motion.reach, **options)
    waiting = list(intents)

    def before(now, tick):
        while waiting and waiting[0].at <= now:
            stream.react(now, waiting.pop(0).reaction)
        if tick % EVERY == 0:
            stream.refresh(now, motion.pose)

    rows = _play(motion, lambda now, hold: Pose(*stream.sample(now).tolist()), int(seconds * HZ), before)
    return rows, stream


class Waypoints:
    """Today's format: at most four eased pose goals from where the head is, replaced on every pass."""

    def __init__(self, bank, motion, intents, seed=0):
        self.bank, self.motion, self.waiting = bank, motion, list(intents)
        self.rng, self.next_pass = random.Random(seed), 0.
        self.look, self.posture, self.clip, self.began = np.array([motion.pose.yaw, motion.pose.pitch]), REST, None, 0.
        self.neck = 12.  # degrees left to the neck once the torso has followed
        self.samples, self.start = (), 0.
        self.passes = self.refused = 0

    def before(self, now, tick):
        while self.waiting and self.waiting[0].at <= now:
            r = self.waiting.pop(0).reaction
            if r.bearing is not None:
                self.look = np.array([r.bearing, -9.])
            self.posture = REST + (.4 + .6 * r.intensity) * (MOODS[r.mood] - REST)
            self.clip, self.began, self.size = None, now, .5 + .5 * r.intensity
            if r.skill != "look":
                self.clip = self.bank.pick(r.skill, r.mood, r.intensity, r.tempo, self.rng)
        if now >= self.next_pass:
            self.next_pass = now + self.rng.uniform(.25, .4)
            self.decide(now)

    def goal(self, offsets):
        pose = self.posture + offsets
        yaw = self.look[0]
        pose[1:4] += self.look[1], yaw, yaw - np.clip(yaw, -self.neck, self.neck)
        return pose

    def decide(self, now):
        goals, here = [], now - self.began
        if self.clip is not None and here < self.clip.seconds - .1:
            # A few of the clip's own turning points, as a model trained on waypoints would give.
            t = np.arange(here, self.clip.seconds, .04)
            path = np.array([self.clip.sample(s) for s in t]) / np.array([CLAMP[f] for f in FIELDS])
            turn = np.r_[False, (np.diff(np.sign(np.diff(path, axis=0)), axis=0) != 0).any(axis=1), True]
            at = here
            for s in t[np.flatnonzero(turn)]:
                if s - at >= .24 and len(goals) < 4 and s - here <= 1.9:
                    goals.append((s - at, self.goal(self.size * self.clip.sample(s))))
                    at = s
        if not goals:
            goal = self.goal(np.zeros(9))
            far = max(abs(goal[1:4] - np.array([getattr(self.motion.pose, f) for f in FIELDS[1:4]])))
            goals = [(min(1.8, max(.5, far / 35)), goal)]
        names = list(ConversationalGoals.axes)
        packet = dict(count=len(goals), axes=np.zeros((4, 9), int), target=np.zeros((4, 9)), seconds=np.zeros((4, 2)))
        for i, (travel, pose) in enumerate(goals):
            packet["seconds"][i, 0] = travel
            for j, name in enumerate(names):
                field, _, factor = ConversationalGoals.axes[name]
                packet["axes"][i, j] = 1
                packet["target"][i, j] = np.clip(pose[FIELDS.index(field)] * factor / ConversationalGoals.limits[name],
                                                 -1, 1)
        self.passes += 1
        try:
            samples, _ = decode_plan(packet, self.motion.pose, self.motion.pose, ConversationalGoals, writer_origin=True)
            validate_path(samples, self.motion.pose, rehearsal_check(self.motion.reach), {})
        except ValueError:
            self.refused += 1
        else:
            self.samples, self.start = samples, now

    def sample(self, now, hold):
        return self.samples[min(round((now - self.start) * HZ), len(self.samples) - 1)] if self.samples else hold


def as_waypoints(bank, intents, seconds):
    motion = _writer()
    today = Waypoints(bank, motion, intents)
    return _play(motion, today.sample, int(seconds * HZ), today.before), today


def survival(bank, neck, pitch=-9., each=4):
    """Gestures begun with the head ``neck`` degrees off the torso: (plans accepted today, travel kept, clips).

    Travel is that of the clip's main head axis, as a median share of the recording's own.
    """
    accepted, kept = [], []
    start = replace(AWAKE, yaw=neck, pitch=pitch)
    for skill in ("nod", "shake", "tilt", "lean_in", "agree_big", "perk_up", "doubt", "giggle", "droop", "proud"):
        for clip in bank.clips(skill)[:each]:
            only = SimpleNamespace(clips=lambda _, c=clip: (c,), pick=lambda *_, c=clip, **__: c)
            intents = [Intent(0., Reaction("start", skill, intensity=1.))]
            today = Waypoints(only, _writer(start), intents)
            today.neck = 90.
            today.before(0., 0)
            accepted.append(not today.refused)
            rows, _ = as_stream(only, intents, clip.seconds + 1.5, start)
            native, played = (abs(np.diff(r[:, :3], axis=0)).sum(axis=0) for r in (clip.samples, rows))
            axis = int(native.argmax())
            kept.append(played[axis] / native[axis])
    return float(np.mean(accepted)), float(np.median(kept)), len(kept)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", help="a motion bank; the repository's spoken beats when absent")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.bank:
        from .bank import Bank

        bank = Bank(args.bank)
    else:
        bank = Phrases()
    intents, seconds = script(bank)
    old, today = as_waypoints(bank, intents, seconds)
    new, stream = as_stream(bank, intents, seconds)
    took = np.array(stream.took) * 1000
    result = dict(seconds=round(seconds, 1), intents=len(intents), waypoints=smoothness(old), stream=smoothness(new),
                  passes=today.passes, refused=today.refused, stats=stream.stats,
                  refresh_ms=dict(p50=float(np.median(took)), p99=float(np.percentile(took, 99)), most=float(took.max())))
    result["turned"] = {neck: survival(bank, neck) for neck in (0., 16., 26.)}
    if args.json:
        return print(json.dumps(result))
    print(f"{len(intents)} intents in {seconds:.0f} s. Waypoints: {today.passes} passes, {today.refused} refused. "
          f"Stream: {stream.stats}")
    print("refresh ms", {k: round(v, 2) for k, v in result["refresh_ms"].items()})
    print(f"{'axis':6s} {'':9s} bursts  median s  restart  peak accel    jerk  excursion")
    for name in FIELDS:
        for label, side in (("waypoints", "waypoints"), ("stream", "stream")):
            m, k = result[side][name], 1000 if name in "xyz" else 1
            print(f"{name:6s} {label:9s} {m['bursts']:6d}  {m['burst_s']:8.2f}  {m['restart']:7.0%}  "
                  f"{k * m['peak_accel']:10.0f}  {m['jerk']:6.0f}  {k * m['excursion']:9.1f}")
    for neck, (accepted, kept, n) in result["turned"].items():
        print(f"head {neck:2.0f} deg off the torso, {n} clips: waypoint plans accepted {accepted:.0%}, "
              f"stream plays all with {kept:.0%} of the clip's travel")


if __name__ == "__main__":
    main()
