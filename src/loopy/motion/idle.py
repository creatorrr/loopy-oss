"""Secondary movements while the learned controller leaves the body idle."""

import math
import random
from copy import copy
from dataclasses import dataclass, replace

from loopy.motion.expression import CLAMP


@dataclass
class TorsoTurn:
    start: float
    body: float
    heading: float
    pitch: float
    peak_speed: float = 12.
    relief: float = 0.

    def sample(self, now):
        # The derivative of the cosine reaches its peak halfway through.
        travel = max(1.35 if self.peak_speed > 12 else 2.4,
                     math.pi * abs(self.heading - self.body) / (2 * self.peak_speed))
        relief = self.relief
        prep = (.4 if self.peak_speed > 12 else .7) if relief else 0.
        age = now - self.start

        def ease(t):
            return .5 - .5 * math.cos(math.pi * max(0., min(1., t)))

        body = self.body + (self.heading - self.body) * ease((age - prep) / travel)
        bias = relief * (ease(age / prep) - ease((age - prep - travel) / prep)) if prep else 0.
        return body, self.pitch + bias, age >= 2 * prep + travel


class IdlePulse:
    """One raised-cosine excursion with a new duration and amplitude each cycle."""

    def __init__(self, rng, durations, amplitudes):
        self.rng = rng
        self.durations = durations
        self.amplitudes = amplitudes
        self.start = None

    def sample(self, now):
        if self.start is None or now >= self.start + self.duration:
            self.start = now
            self.duration = self.rng.uniform(*self.durations)
            self.amplitude = self.rng.choice((-1, 1)) * self.rng.uniform(*self.amplitudes)
        phase = (now - self.start) / self.duration
        return self.amplitude * math.sin(math.pi * phase) ** 2


class IdleMotion:
    balance_rest_s = (1., 2.5)
    balance_tau_s = (6., 9.)

    def __init__(self, rng=None, *, balance_yaw=True, responsive=False, assist=False):
        self.rng = rng if rng is not None else random.Random()
        self.balance_yaw = balance_yaw
        self.assist = assist
        self.responsive = responsive
        self.turn_speed = 24. if responsive else 12.
        self.balance_rng = random.Random(copy(self.rng).getrandbits(128))
        self.swivel = (IdlePulse(self.rng, (2.2, 4.5), (4.5, 8.)) if responsive else
                       IdlePulse(self.rng, (3.2, 6.), (2.5, 4.)))
        self.sway = (IdlePulse(self.rng, (1.35, 3.), (8., 15.)) if responsive else
                     IdlePulse(self.rng, (2.8, 4.8), (2., 4.)))
        self.turns_completed = 0
        self.reset()

    def reset(self):
        self.anchor = None
        self.balance_clock = self.balance_end = self.balance_rest = 0.
        self.last_step = None
        self.center = None
        self.glance_anchor = None
        self.glance_side = 1.
        self.emphasis = self.emphasis_rate = self.roll_offset = 0.
        self.roll_side = 1.
        self.right_offset = self.left_offset = 0.
        self.paused_at = None
        self.swivel.start = self.sway.start = None
        self.glance = self.body_offset = self.ear_offset = 0.
        self.face_reference = self.turn = None
        self.aligning = False
        self.turn_rate = 0.
        self.empty_since = None

    def assist_gaze(self, now, dt, pose, current, *, watching, empty):
        """Unwind a turned neck under the camera without driving the gaze.

        The follower already filters and debounces a person's bearing. Follow
        its attained yaw instead of starting a fixed trajectory over on every
        noisy exposure. The writer checks both current and lagged clearance.
        """
        dt = min(.04, max(0., dt))
        if empty:
            if self.empty_since is None:
                self.empty_since = now
            # A low incidental glance can leave someone's eyes above the
            # image forever. Restore the desk sightline on fresh frames.
            if now - self.empty_since > .55 and pose.pitch > -11.:
                pose = replace(pose, pitch=pose.pitch - min(18., 3. * (pose.pitch + 11.)) * dt)
        else:
            self.empty_since = None
        if not watching:
            self.aligning = False
            self.turn_rate = 0.
            return pose
        heading = max(-CLAMP['body'], min(CLAMP['body'], pose.yaw))
        if abs(heading) < 3.:
            heading = 0.
        delta = heading - current.body
        if not self.aligning and abs(delta) >= 10.:
            self.aligning = True
        if self.aligning and abs(delta) < 1.5 and abs(self.turn_rate) < 6.:
            self.aligning = False
            self.turns_completed += 1
        rate = max(-28., min(28., 4. * delta)) if self.aligning else 0.
        self.turn_rate += max(-85. * dt, min(85. * dt, rate - self.turn_rate))
        self.center = max(-CLAMP['body'], min(CLAMP['body'], current.body + dt * self.turn_rate))
        if self.anchor is not None:
            self.body_offset = self.center - self.anchor.body
        self.swivel.start = None
        return replace(pose, body=self.center)

    def _release_turn(self, current):
        if self.turn is not None:
            self.center = current.body
            self.body_offset = current.body - self.anchor.body
            self.swivel.start = None
        self.turn = self.face_reference = None

    def _face_turn(self, now, pose, current, fixation, goal_clear):
        if self.assist and fixation is not None:
            return current.body, pose.pitch, pose.roll
        if fixation is None or not self.balance_yaw:
            self._release_turn(current)
            return None
        yaw, pitch, seen = fixation
        ref = self.face_reference
        if ref is None or max(abs(yaw - ref[0]), abs(pitch - ref[1])) > 3.:
            self._release_turn(current)
            self.face_reference = (yaw, pitch, seen)
        if self.turn is None:
            if abs(pose.yaw - current.body) < 16.:
                return None
            self.center = current.body
            if seen - self.face_reference[2] < .55:
                return current.body, pose.pitch, pose.roll
            heading = max(-CLAMP["body"], min(CLAMP["body"], pose.yaw))
            # At a wide neck angle looking down before turning can move
            # *closer* to the side rim. In that case turn at the eye line.
            relief = 0.
            if pose.pitch <= -8. and goal_clear(dict(
                    roll=pose.roll, pitch=pose.pitch + 2., yaw=pose.yaw,
                    body=current.body, x=pose.x, y=pose.y, z=pose.z)):
                relief = 2.
            self.turn = TorsoTurn(now, current.body, heading, pose.pitch, self.turn_speed, relief)

        body, adjusted_pitch, done = self.turn.sample(now)
        values = dict(roll=pose.roll, pitch=adjusted_pitch, yaw=pose.yaw, body=body,
                      x=pose.x, y=pose.y, z=pose.z)
        if not goal_clear(values):
            # A held roll may already have been clipped by the writer.
            # Try the attained roll before giving up on facing the person.
            values["roll"] = current.roll
            if not goal_clear(values):
                self._release_turn(current)
                return current.body, pose.pitch, pose.roll
        self.center = body
        if done:
            self.turn = None
            self.swivel.start = None
            self.turns_completed += 1
        return body, adjusted_pitch, values["roll"]

    def _glance_yaw(self, now, yaw, explore, can_glance):
        self.glance = 0.
        if not can_glance or explore <= 0:
            self.glance_anchor = None
            return yaw
        if self.glance_anchor is None:
            self.glance_anchor = yaw
            if self.responsive:
                self.glance_side = self.rng.choice((-1., 1.))
            self.glance_start = now + 0.9
            self.glance_duration = self.rng.uniform(2.4, 3.4)
        age = now - self.glance_start
        if age >= self.glance_duration:
            self.glance_side *= -1
            self.glance_start = now + self.rng.uniform(2.5, 4.5)
            self.glance_duration = self.rng.uniform(2.4, 3.4)
        elif age > 0.:
            if self.responsive:
                # From the centre, explore both sides. From a wide turn only
                # glance inwards. Never follow the previous tick's offset.
                side = self.glance_side if abs(self.glance_anchor) < 12 else -math.copysign(1., self.glance_anchor)
                amplitude = side * (5. + 12. * explore)
            else:
                amplitude = -math.copysign(min(10., abs(self.glance_anchor) * .30) * explore, self.glance_anchor)
            self.glance = amplitude * math.sin(math.pi * age / self.glance_duration) ** 2
        return self.glance_anchor + self.glance

    def pause(self, now, pose, *, current=None):
        self.glance_anchor = None
        self.glance = 0.
        if self.anchor is None:
            return pose
        self._release_turn(current or pose)
        if self.paused_at is None:
            self.paused_at = now
        return replace(pose, body=self.anchor.body + self.body_offset, roll=self.anchor.roll + self.roll_offset,
                       right=self.anchor.right + self.right_offset, left=self.anchor.left + self.left_offset)

    def _balanced_center(self, dt, gaze):
        self.balance_clock += dt
        if self.balance_clock >= self.balance_end + self.balance_rest:
            self.balance_duration = self.balance_rng.uniform(3., 6.)
            self.balance_end = self.balance_clock + self.balance_duration
            self.balance_rest = self.balance_rng.uniform(*self.balance_rest_s)
            self.balance_tau = self.balance_rng.uniform(*self.balance_tau_s)
        left = self.balance_end - self.balance_clock
        if left <= 0 or abs(gaze / 2 - self.center) < .5:
            return self.center
        # Smoothly join the quiet intervals. Randomness changes when the torso
        # relaxes, never which side it turns to or where the camera points.
        ramp = min(1., left / .65, (self.balance_duration - left) / .65)
        gain = math.sin(math.pi * max(0., ramp) / 2) ** 2
        delta = (gaze / 2 - self.center) * -math.expm1(-gain * dt / self.balance_tau)
        return self.center + max(-2. * dt, min(2. * dt, delta))

    def _phrase(self, speech, dt):
        # Exact critically damped step. A loud first syllable used to ask the
        # antennas for full velocity on the first frame. Keep velocity continuous
        # through the attack, short pauses and release, even with irregular ticks.
        rate = 1 / (.068 if speech > self.emphasis else .125)
        error = self.emphasis - speech
        slope = self.emphasis_rate + rate * error
        decay = math.exp(-rate * dt)
        self.emphasis = speech + (error + slope * dt) * decay
        self.emphasis_rate = (self.emphasis_rate - rate * slope * dt) * decay
        if self.emphasis < 0. or self.emphasis > 1.:
            self.emphasis = min(1., max(0., self.emphasis))
            self.emphasis_rate = 0.

    def step(self, now, pose, *, explore, can_glance, goal_clear, can_balance=True,
             fixation=None, current=None, speech=0.):
        # The policy can return the writer's last output as its hold. Remember
        # the entry posture so secondary offsets never integrate into that output.
        if self.anchor is None:
            self.anchor = pose
            self.center = (current or pose).body
        if self.paused_at is not None:
            if self.swivel.start is not None:
                self.swivel.start += now - self.paused_at
            self.sway.start += now - self.paused_at
            self.paused_at = None
            self.last_step = now
        dt = 0. if self.last_step is None else max(0., min(.05, now - self.last_step))
        self.last_step = now
        yaw = self._glance_yaw(now, pose.yaw, explore, can_glance)
        base = self.anchor
        if self.responsive:
            # Follow phrase stresses, never individual waveform cycles. Roll
            # and antenna offsets leave face tracking's pitch and yaw intact.
            if self.emphasis < .02:
                self.roll_side = math.copysign(1., self.sway.amplitude if self.sway.start is not None else 1.)
            self._phrase(speech, dt)
            roll = 5.75 * self.roll_side * self.emphasis
            if abs(base.roll) > 8:
                roll = -math.copysign(abs(roll), base.roll)
            self.roll_offset += max(-18 * dt, min(18 * dt, roll - self.roll_offset))
            pose = replace(pose, roll=base.roll + self.roll_offset)
        turn = self._face_turn(now, pose, current or pose, fixation, goal_clear)
        offset = self.swivel.sample(now) if turn is None else 0.
        if turn is not None:
            pose = replace(pose, pitch=turn[1], roll=turn[2])
        clearance_pose = dict(roll=pose.roll, pitch=pose.pitch, yaw=yaw, x=pose.x, y=pose.y, z=pose.z)
        if fixation is None and self.balance_yaw and can_balance and abs(self.glance) < .001 and dt > 0.:
            candidate = self._balanced_center(dt, yaw)
            if candidate != self.center and goal_clear({**clearance_pose, "body": candidate}):
                self.center = candidate
        body = max(-CLAMP["body"], min(CLAMP["body"], self.center + offset))
        # The head command is base-relative. Give up swivel if it would
        # force the final clearance check to change the camera's heading.
        if not goal_clear({**clearance_pose, "body": body}):
            lo, hi = self.center, body
            if goal_clear({**clearance_pose, "body": lo}):
                for _ in range(7):
                    mid = (lo + hi) / 2
                    if goal_clear({**clearance_pose, "body": mid}):
                        lo = mid
                    else:
                        hi = mid
            body = lo
        self.body_offset = body - base.body
        # Limit the shared offset as a pair to preserve left minus right at the stops.
        lower = max(-CLAMP["right"] - base.right, -CLAMP["left"] - base.left)
        upper = min(CLAMP["right"] - base.right, CLAMP["left"] - base.left)
        self.ear_offset = max(lower, min(upper, self.sway.sample(now)))
        self.right_offset = min(CLAMP["right"] - base.right, self.ear_offset + 16 * self.emphasis)
        self.left_offset = max(-CLAMP["left"] - base.left, self.ear_offset - 12 * self.emphasis)
        return replace(pose, yaw=yaw, body=body, right=base.right + self.right_offset,
                       left=base.left + self.left_offset)

    def status(self):
        balance = self.center - self.anchor.body if self.anchor is not None else 0.
        return dict(active=self.anchor is not None and self.paused_at is None, glance_deg=self.glance,
                    balance_deg=balance, swivel_deg=self.body_offset - balance, antenna_sway_deg=self.ear_offset,
                    speech_emphasis=self.emphasis, speech_roll_deg=self.roll_offset,
                    facing_person=self.turn is not None or self.aligning, torso_turns_completed=self.turns_completed,
                    torso_assist=self.assist)
