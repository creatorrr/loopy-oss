"""Compile the v8 gesture families against the current writer pose."""
from __future__ import annotations

import math
from dataclasses import asdict, replace

from loopy.motion.body import Pose
from loopy.motion.expression import CLAMP
from loopy.motion.generated import (
    fit_pose_goals,
    limit_goal_speed,
    rehearsal_check,
    validate_path,
)
from loopy.motion.pose_goals import FPS, MAX_SECONDS, ConversationalGoals, Waypoint
from loopy.motion.reach import tilt_apex
from loopy.motion.view import HORIZONTAL_MAX

# Repeated cycles return to the initial pose between legs. Right tilt is positive roll.
PATTERNS = {
    'shake': ('yaw_deg', (1, -1, 0), 16),
    'wiggle': ('yaw_deg', (1, -1, 0), 10),
    'tilt_left': ('roll_deg', (-1,), 15),
    'tilt_right': ('roll_deg', (1,), 15),
    'look_left': ('yaw_deg', (1,), 30),
    'look_right': ('yaw_deg', (-1,), 30),
    'look_up': ('pitch_deg', (-1,), 15),
    'look_down': ('pitch_deg', (1,), 12),
    'sleepy': ('pitch_deg', (1,), 8),
}
# How far a movement of each size goes, as a share of its normal distance.
SIZES = {'small': .45, 'normal': 1., 'large': 1.8, 'maximum': 4.}
SHORT_DEG = 4.  # a turn that ends so much before it was told to has not found the room for it. Less is made good once it is measured


def _nod(intent, origin, check, tied=None):
    """Fit an entire rhythm. A separate clearance fit per beat can fade to nothing."""
    distance = {'small': 7., 'normal': 16., 'large': 22., 'maximum': 28.}[intent.get('size', 'normal')]
    count = intent.get('cycles', 1)
    pace = {'slow': 20, 'normal': 10, 'fast': 5}[intent.get('speed', 'normal')]
    state = asdict(origin)
    aligned = origin.body if tied else max(-CLAMP['body'], min(CLAMP['body'], origin.yaw))

    def attempt(depth, body, pitch, center=False, restore_lean=True):
        # Bring the torso under the gaze before dipping a turned head. Give
        # it the same lag window used by the writer rehearsal. Keep the gaze
        # bearing throughout and return to the original posture afterwards.
        setup, restore = [], []
        adjustment, original = [], []
        if abs(body - origin.body) >= .5:
            adjustment.append(('body_yaw_deg', body))
            original.append(('body_yaw_deg', origin.body))
        if center:
            adjustment.extend((('forward_mm', 0.), ('lateral_mm', 0.), ('roll_deg', 0.)))
            if restore_lean:
                original.extend((('forward_mm', 1000 * origin.x), ('lateral_mm', 1000 * origin.y),
                                 ('roll_deg', origin.roll)))
        align = bool(adjustment)
        if pitch != origin.pitch:
            adjustment.append(('pitch_deg', pitch))
            original.append(('pitch_deg', origin.pitch))
        if adjustment:
            # Lift into the first beat while centering. A separate, silent
            # half-second of torso preparation can outlast a spoken "yes".
            setup.append(Waypoint('absolute', tuple(adjustment), 5, 7 if align else 1))
            if original:
                restore.append(Waypoint('absolute', tuple(original), 5, 1))
        beat = [Waypoint('absolute', (('pitch_deg', p),), 5, 1) for p in (pitch + depth, pitch)]
        plan = limit_goal_speed(ConversationalGoals(tuple(setup + beat * count + restore)), state)
        ticks = sum(w.travel + w.hold for w in plan.waypoints)
        extra = max(0, min(pace - plan.waypoints[len(setup)].travel, (FPS * MAX_SECONDS - ticks) // (2 * count)))
        if extra:
            plan = ConversationalGoals(tuple(
                replace(w, travel=w.travel + extra) if len(setup) <= i < len(setup) + 2 * count else w
                for i, w in enumerate(plan.waypoints)))
        poses = tuple(Pose(**p) for p in plan.samples(state, samples_per_tick=2))
        validate_path(poses, origin, rehearsal_check(check), {})
        return poses

    leaned = max(abs(origin.x), abs(origin.y)) > .001 or abs(origin.roll) > 1.
    for depth in dict.fromkeys((distance, min(distance, 19.), min(distance, 12.), min(distance, 8.))):
        # A lean from the previous expression can halve a nod even with
        # the torso aligned. Undo that lean before sacrificing beat height.
        # Restoring an incidental lean can be the only blocked step. Keep
        # the original gaze and rhythm even if we have to finish upright.
        for center, restore in ([(False, True), (True, True), (True, False)] if leaned else [(False, True)]):
            # Unrolling a lean at maximum upward gaze can itself hit the
            # rim. Let the first dip start as the torso comes underneath.
            level = max(-11., origin.pitch) if center else origin.pitch
            for body, pitch in dict.fromkeys(((origin.body, origin.pitch),
                                             (origin.body, min(origin.pitch, 12. - depth)),
                                             (aligned, min(level, 12. - depth)),
                                             (aligned, origin.pitch), (aligned, min(origin.pitch, 10. - depth)),
                                             (aligned, min(origin.pitch, 4. - depth)))):
                try:
                    return attempt(depth, body, pitch, center, restore)
                except ValueError as exc:
                    if str(exc) not in ('clearance', 'pose_or_rate_limit', 'inverse_kinematics'):
                        raise
    raise ValueError('Insufficient room for every requested nod')


def _wave(origin, check):
    """Two asymmetric antenna beats and a tilt, then return to the held gaze."""
    state = asdict(origin)
    # Choose the roomier direction on each axis. At the shell boundary
    # preserve both antenna beats even if the tilt has no clearance.
    right = -1 if origin.right >= 0 else 1
    left = 1 if origin.left <= 0 else -1
    for tilt in (-8 if origin.roll > 0 else 8, 0):
        steps = tuple(Waypoint('start_offset', (
            ('right_antenna_deg', right * ear),
            ('left_antenna_deg', left * accent),
            ('roll_deg', tilt * lean),
        ), travel, 1) for ear, accent, lean, travel in (
            (42, 7, 1., 9), (6, 13, .35, 8), (39, 5, .9, 8), (0, 0, 0., 10)))
        plan = limit_goal_speed(ConversationalGoals(steps), state)
        poses = tuple(Pose(**p) for p in plan.samples(state, samples_per_tick=2))
        try:
            validate_path(poses, origin, rehearsal_check(check), {})
        except ValueError as exc:
            if not tilt or str(exc) not in ('clearance', 'inverse_kinematics'):
                raise
        else:
            return poses


def _make_room(goals, state, axis, check):
    """Leave the upper rim before rolling or turning, then restore the gaze."""
    if axis == 'pitch_deg':
        return goals
    pitch = state['pitch']
    targets = [target for *_, target in goals.schedule(state)]
    if axis == 'roll_deg':
        apex, pitch = tilt_apex(state, targets[0]['roll'], check.goal_clear)
    elif pitch < -8:
        # The torso lags during a sweep. Two clear endpoints can still
        # pinch the path in between when looking up near the rim.
        shared = any('body_yaw_deg' in dict(w.target) for w in goals.waypoints)
        reliefs = (1., 2., 3., 4.) if shared and pitch < -14 else (0., 1., 2., 3.)
        for relief in reliefs:
            if all(check.goal_clear(dict(p, pitch=pitch + relief)) for p in targets):
                pitch += relief
                break
    if pitch == state['pitch'] or not check.goal_clear(dict(state, pitch=pitch)):
        return goals
    # Moving both axes together can make the first few degrees of roll
    # impossible even if the apex fits. Lead once for the whole rhythm.
    steps = [Waypoint('absolute', (('pitch_deg', pitch),), 4, 1)]
    for waypoint in goals.waypoints:
        if axis == 'roll_deg' and waypoint.target[0][1]:
            waypoint = replace(waypoint, target=((axis, apex - state['roll']),))
        steps.append(waypoint)
    if targets[-1] == state:
        steps.append(Waypoint('absolute', (('pitch_deg', state['pitch']),), 4, 1))
    return ConversationalGoals(tuple(steps))


def _wanted(intent, origin):
    """Where a turn to one side is to end. "All the way" is that from wherever she looks."""
    _, (sign,), normal = PATTERNS[intent['movement']]
    if intent.get('degrees') is None and intent.get('size') == 'maximum':
        return sign * 2 * HORIZONTAL_MAX
    return origin.yaw + sign * (intent.get('degrees') or normal * SIZES[intent.get('size', 'normal')])


def _as_far_as_it_goes(intent, origin, check, far):
    """A held turn that the head alone, or tilted and shifted as it was, has no room for: the torso comes along, and the head
    comes upright over it, because then the neck turns twice as far. ``far`` is (pitch, degrees aside) of where it has most room."""
    axis, (sign,), normal = PATTERNS[intent['movement']]
    pitch, most = far
    limits = {**CLAMP, 'yaw': HORIZONTAL_MAX}
    yaw = max(-most, min(most, _wanted(intent, origin)))
    torso = max(-CLAMP['body'] + 2., min(CLAMP['body'] - 2., yaw - sign * normal * .45))
    aside = (axis, yaw), ('body_yaw_deg', torso)
    upright = (('pitch_deg', pitch), ('roll_deg', 0.), ('forward_mm', 0.), ('lateral_mm', 0.), ('height_mm', 0.))
    state, best = asdict(origin), None
    # Both at once looks best and clears from most poses, and upright first from all that were tried.
    for steps in ([Waypoint('absolute', (*aside, *upright), 9, 1)], [Waypoint('absolute', upright, 6, 1), Waypoint('absolute', aside, 9, 1)]):
        try:
            goals = limit_goal_speed(ConversationalGoals(tuple(steps)), state, limits)
            factor = {'slow': 1.8, 'normal': 1.15, 'fast': 1.}[intent.get('speed', 'normal')]
            goals = ConversationalGoals((*goals.waypoints[:-1], replace(goals.waypoints[-1], travel=round(factor * goals.waypoints[-1].travel))))
            goals = fit_pose_goals(goals, origin, check, limits=limits)
        except ValueError:
            continue
        poses = tuple(Pose(**v) for v in goals.samples(state, samples_per_tick=2))
        if best is None or sign * (poses[-1].yaw - best[-1].yaw) > SHORT_DEG:
            best = poses
        if abs(best[-1].yaw - yaw) < SHORT_DEG:
            break
    return best


def compile_request(intent, origin, check, far=None, tied=None):
    """The poses of a named movement. With ``far`` a held turn that would end short goes on with the torso, as ``_as_far_as_it_goes``.
    ``tied`` is for somebody's hands: the torso stays as it is, and a look goes no farther from it than so many degrees, and at so many a second."""
    if tied is not None:
        return _compile(intent, origin, check, tied)
    if far is None or intent['movement'] not in ('look_left', 'look_right'):
        return _compile(intent, origin, check)
    sign, wanted, poses, fault = PATTERNS[intent['movement']][1][0], _wanted(intent, origin), None, None
    if abs(wanted) <= CLAMP['yaw']:
        try:
            poses = _compile(intent, origin, check)
        except ValueError as exc:
            fault = exc
        if poses is not None and sign * (wanted - poses[-1].yaw) < SHORT_DEG:
            return poses
    farther = _as_far_as_it_goes(intent, origin, check, far)
    if farther is not None and (poses is None or sign * (farther[-1].yaw - poses[-1].yaw) > SHORT_DEG):
        return farther
    if fault is not None:
        raise fault
    return _compile(intent, origin, check) if poses is None else poses


def _compile(intent, origin, check, tied=None):
    if intent['movement'] == 'nod':
        return _nod(intent, origin, check, tied)
    if intent['movement'] == 'wave':
        return _wave(origin, check)
    axis, pattern, normal = PATTERNS[intent['movement']]
    distance = intent.get('degrees') or normal * SIZES[intent.get('size', 'normal')]
    speed = intent.get('speed', 'normal')
    pace = {'slow': 20, 'normal': 9, 'fast': 5}[speed]
    count = intent.get('cycles', 1)
    if tied and intent['movement'].startswith('look_'):
        if axis == 'yaw_deg':
            distance = min(distance, tied[0] - pattern[0] * (origin.yaw - origin.body))
            if distance < 1.:
                raise ValueError('Insufficient room for every requested movement')
        speed, pace = 'slow', max(pace, math.ceil(math.pi / 2 * distance / tied[1] * FPS))  # eased by a cosine, it is so much faster in the middle
    # Leave enough neck travel for the next instruction. A head-only
    # sweep near the top of the envelope often ends a few degrees in.
    share = not tied and intent['movement'] in ('look_left', 'look_right') and (
        distance > normal or count == 1 and intent.get('endpoint') == 'hold')
    state = asdict(origin)
    steps = []
    for cycle in range(count):
        leg = pattern
        if pattern[-1] and (cycle < count - 1 or intent.get('endpoint') == 'return'):
            leg = (*leg, 0)
        for sign in leg:
            target = ((axis, sign * distance),)
            if share:
                # Share a wide turn with the torso in the same rehearsed path.
                # Returning restores the original body heading as well as gaze.
                yaw = max(-CLAMP['yaw'], min(CLAMP['yaw'], origin.yaw + sign * distance))
                # A fixed fraction left nearly 30 degrees in the neck
                # when crossing the desk, so the clearance fit shortened
                # both axes. Leave at most one small turn in the neck.
                delta = yaw - origin.body
                fraction = .30 if distance > normal else .45 if distance == normal else 1.
                neck = max(-normal * .45, min(normal * .45, delta * fraction))
                target += (('body_yaw_deg', delta - neck if sign else 0.),)
            steps.append(Waypoint('start_offset', target, 5, 1))
    goals = ConversationalGoals(tuple(steps)).clamp_targets(state, state)
    goals = _make_room(goals, state, axis, check)
    # Fit left and right travel independently. The shell limit depends on pitch,
    # roll and recent torso motion. Keep every return and count intact.
    goals = limit_goal_speed(goals, state)
    if speed != 'fast':
        # Start with the fastest feasible legs. Spread spare time across them
        # so even wide turns change pace and a long count keeps every cycle.
        spare = FPS * MAX_SECONDS - sum(w.travel + w.hold for w in goals.waypoints)
        factor = 1.8 if speed == 'slow' else 1.15
        extra = [max(pace, round(factor * w.travel)) - w.travel if w.target[0][0] == axis else 0
                 for w in goals.waypoints]
        scale = min(1., spare / sum(extra))
        goals = ConversationalGoals(tuple(
            replace(w, travel=w.travel + int(scale * ticks))
            for w, ticks in zip(goals.waypoints, extra, strict=True)))
    goals = fit_pose_goals(goals, origin, check)
    poses = tuple(Pose(**v) for v in goals.samples(state, samples_per_tick=2))
    field = goals.axes[axis][0]
    movements = (row for w, row in zip(goals.waypoints, goals.schedule(state), strict=True)
                 if w.target[0][0] == axis)
    for expected, (_, _, _, actual) in zip(steps, movements, strict=True):
        sign = expected.target[0][1]
        if sign and (actual[field] - state[field]) * (1 if sign > 0 else -1) < .5:
            raise ValueError('Insufficient room for every requested movement')
    return poses
