"""Shape a learned greeting into distinct head and antenna phrases at the held gaze."""

from dataclasses import dataclass

import numpy as np

from loopy.contracts.embodiment import WAVE_VARIANTS
from loopy.motion.body import Pose
from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action
from .conversation_contract import AXES
from .waypoint_timing import fit_packet_time, rehearses

HEAD = [AXES.index(k) for k in ("pitch_deg", "roll_deg", "height_mm")]
EARS = [AXES.index(k) for k in ("right_antenna_deg", "left_antenna_deg")]
LIMIT = np.array([ConversationalGoals.limits[k] for k in AXES])


@dataclass(frozen=True)
class WavePhrase:
    # Pitch, roll and height multipliers for the first three beats.
    head: tuple
    # Right and left antenna displacement in SDK degrees.
    ears: tuple
    # Pitch toward level and roll on the freer side of an inclined neck.
    accent: tuple
    # Pitch and roll in degrees for the alternative that moves toward a level gaze.
    bow: tuple
    # Two neck beats after the first waypoint gives the torso time to catch up.
    aligned_bow: tuple
    travel: tuple
    holds: tuple


PHRASES = {
    "peek": WavePhrase(
        ((-0.85, -0.68, 0.45), (0.95, 1.50, 1.0), (-0.45, -1.04, 0.65)),
        ((-29.0, 3.0), (-11.0, 7.0), (-26.0, 4.0)),
        ((7.0, 5.0), (12.0, 12.0), (4.0, -5.0)),
        ((3.0, 2.0), (11.0, 5.0), (4.0, 1.0)),
        ((10.0, 3.5), (3.5, 1.0)),
        (0.24, 0.38, 0.42, 0.36),
        (0.08, 0.12, 0.0, 0.0),
    ),
    "bounce": WavePhrase(
        ((-1.30, 1.15, 1.15), (1.80, -1.25, 0.30), (-1.55, 1.10, 1.2)),
        ((-22.0, 22.0), (10.0, -10.0), (-24.0, 24.0)),
        ((8.0, 5.0), (4.0, -2.0), (14.0, 12.0)),
        ((9.0, 3.0), (2.0, 1.0), (11.0, 4.0)),
        ((10.0, 4.0), (1.0, 1.5)),
        (0.28, 0.32, 0.32, 0.32),
        (0.0, 0.0, 0.08, 0.0),
    ),
    "sweep": WavePhrase(
        ((0.80, -1.60, 1.10), (-0.83, 1.60, 1.15), (-0.35, 0.65, 0.85)),
        ((-25.0, -16.0), (22.0, 26.0), (9.0, 14.0)),
        ((7.0, 5.0), (12.0, 15.0), (4.0, -5.0)),
        ((4.0, 3.0), (11.0, 6.0), (6.0, 2.0)),
        ((9.0, 6.0), (5.0, 3.5)),
        (0.42, 0.62, 0.24, 0.40),
        (0.0, 0.08, 0.0, 0.0),
    ),
}


def wave_order(modes, tempo, recent):
    valence, arousal, _ = modes
    if tempo > 0:
        preferred = "bounce"
    elif tempo < 0:
        preferred = "peek"
    elif arousal >= 0.65 and valence >= 0:
        preferred = "bounce"
    elif valence < 0 or arousal < 0.45:
        preferred = "peek"
    else:
        preferred = "sweep"
    # Consider unused shapes first. The least recently admitted comes next.
    seen = [name for name in recent if name in WAVE_VARIANTS]
    ordered = dict.fromkeys((preferred, *WAVE_VARIANTS))
    return [name for name in ordered if name not in seen] + list(dict.fromkeys(seen))


def head_greeting(samples):
    # Score the actual fitted neck samples after origin clamping and interpolation.
    roll, pitch = np.ptp([(p.roll, p.pitch) for p in samples], axis=0)
    start, end = samples[0], samples[-1]
    returns_to_gaze = (
        max(
            abs(end.pitch - start.pitch),
            abs(end.yaw - start.yaw),
            abs(end.roll - start.roll),
        )
        <= 1.0
    )
    return returns_to_gaze and (roll >= 10.0 or (pitch >= 8.0 and roll >= 2.0))


def wave_packet(phrase, beats, origin, strength, tempo, body_progress):
    action = empty_action(9)
    action["count"] = 4
    pace = 1.12 if tempo < 0 else 0.70 - 0.10 * tempo
    action["seconds"][:, 0] = np.asarray(phrase.travel) * pace
    # Keep holds on the 25 Hz grid. A gentle request retains the longer pause.
    hold_ticks = np.rint(np.asarray(phrase.holds) * 25)
    action["seconds"][:, 1] = (
        hold_ticks if tempo < 0 else np.ceil(hold_ticks / 2)
    ) / 25
    head_start = [origin.pitch, origin.roll, origin.z * 1000]
    ears_start = [origin.right, origin.left]
    ears = np.vstack((np.asarray(phrase.ears) * strength, [0.0, 0.0]))
    action["axes"][:, HEAD + EARS] = 1
    action["target"][:, HEAD] = np.clip((head_start + beats) / LIMIT[HEAD], -1.0, 1.0)
    action["target"][:, EARS] = np.clip((ears_start + ears) / LIMIT[EARS], -1.0, 1.0)
    if body_progress is not None:
        body = AXES.index("body_yaw_deg")
        turn = np.clip(origin.yaw - origin.body, -12.0, 12.0)
        action["axes"][:, body] = 1
        action["target"][:, body] = np.clip(
            (origin.body + turn * np.asarray(body_progress)) / LIMIT[body],
            -1.0,
            1.0,
        )
    return fit_packet_time(action, origin)


def wave_candidates(base, state, modes, tempo, name, *, commanded_state=None):
    origin = Pose(*(state if commanded_state is None else commanded_state))
    head_start = np.array([origin.pitch, origin.roll, origin.z * 1000])
    if np.any(np.abs(head_start) > LIMIT[HEAD]) or np.any(
        np.abs([origin.right, origin.left]) > LIMIT[EARS]
    ):
        return None
    span = np.array([3.5, 7.5, 2.5])
    if base is not None:
        learned = base["target"][:, HEAD] * LIMIT[HEAD] - head_start
        span = np.clip(
            [np.ptp(learned[:, 0]) / 2, np.ptp(learned[:, 1]) / 2, learned[:, 2].max()],
            span,
            [6.0, 10.0, 7.0],
        )
    strength = np.clip(0.82 + 0.25 * modes[1] + 0.10 * modes[0], 0.72, 1.15)
    toward_level = -np.sign(origin.pitch) or 1.0
    preferred_roll = -np.sign(origin.roll) or 1.0
    phrase = PHRASES[name]
    full = np.vstack((np.asarray(phrase.head) * span * strength, [0.0, 0.0, 0.0]))
    candidates = [("full", full, None)]
    if tempo >= 0:
        for sign in (preferred_roll, -preferred_roll):
            accent = np.zeros((4, 3))
            accent[:3, :2] = np.asarray(phrase.accent) * [toward_level, sign] * strength
            candidates.append(("accent", accent, None))
            if abs(origin.yaw - origin.body) > 2.0:
                candidates.append(("accent_with_torso", accent, (0.30, 0.80, 1.0, 1.0)))
    relieved = full.copy()
    relieved[:3, 0] += 3.5 * toward_level
    candidates.append(("relieved", relieved, None))
    mirrored = relieved.copy()
    mirrored[:, 1] *= -1
    candidates.append(("relieved", mirrored, None))
    candidates.append(("compact", 0.78 * full, None))
    for sign in (preferred_roll, -preferred_roll):
        bow = np.zeros((4, 3))
        bow[:3, :2] = np.asarray(phrase.bow) * [toward_level, sign] * strength
        # Finish within a degree of the original fixation. Exact boundary
        # postures can clear one approach and reject a return from the other.
        bow[-1, :2] = [toward_level * 0.6, preferred_roll * 0.5]
        candidates.append(("bow", bow, None))
        if abs(origin.yaw - origin.body) > 2.0:
            candidates.append(("bow_with_torso", bow, (0.45, 0.75, 1.0, 1.0)))
            aligned = np.zeros((4, 3))
            aligned[1:3, :2] = np.asarray(phrase.aligned_bow) * [toward_level, sign]
            aligned[-1, 0] = 0.55 * toward_level
            candidates.append(("align_then_bow", aligned, (0.8, 1.0, 1.0, 1.0)))
    for shape, beats, body_progress in candidates:
        action = wave_packet(phrase, beats, origin, strength, tempo, body_progress)
        if action is not None:
            yield shape, action


def expressive_wave(base, state, modes, tempo, recent, *, commanded_state=None, student=None, style=8):
    command = state if commanded_state is None else commanded_state
    for name in wave_order(modes, tempo, recent):
        candidates = wave_candidates(
            base, state, modes, tempo, name, commanded_state=commanded_state
        )
        if student is not None:
            from .wave_student import candidate_vector, context

            proposals = list(candidates)
            if not proposals:
                continue
            features = np.stack([candidate_vector(shape, action, command) for shape, action in proposals])
            scores = student.output(context(state, command, style, modes, tempo, name), features)
            candidates = (proposals[i] for i in np.argsort(-scores, kind="stable"))
        for shape, action in candidates:
            if rehearses(
                action,
                state,
                commanded_state=commanded_state,
                check_samples=head_greeting,
            ):
                return dict(action, wave_variant=name, wave_shape=shape)
    return None
