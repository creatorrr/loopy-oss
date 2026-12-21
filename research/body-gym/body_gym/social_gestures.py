"""Optional supervised head movements for admitted social cues."""

import re

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action
from .conversation_contract import AXES, audible_playback
from .waypoint_timing import fit_packet_time, rehearses

FAMILIES = ("defer", "nod", "happy", "wave")
CHANNELS = tuple(AXES.index(k) for k in ("pitch_deg", "roll_deg", "height_mm"))
LIMITS = np.asarray([ConversationalGoals.limits[AXES[i]] for i in CHANNELS])
FEATURE_COUNT = 21


def directed_family(instruction):
    text = " ".join(instruction.casefold().strip(" .?!").split())
    text = re.sub(
        r"^(?:please )?(?:(?:could|can|would|will) you )?(?:please )?", "", text
    )
    text = re.sub(r"(?: please)?$", "", text)
    text = re.sub(r"^(?:slowly|gently|quickly) | (?:slowly|gently|quickly)$", "", text)
    if re.fullmatch(r"nod(?: your head)?(?: (?:once|yes))?", text):
        return "nod"
    if re.fullmatch(r"wave(?: back| hello| (?:back )?(?:at|to) me)?|give me a wave", text):
        return "wave"
    if re.fullmatch(
        r"show (?:me )?(?:how happy you are|your happy face)|look happy|celebrate", text
    ):
        return "happy"
    return None


def conditions(state, style, modes, tempo=0):
    roll, pitch, yaw, body, _, _, _, _, z = state
    valence, arousal, _ = modes
    return np.r_[
        1.0,
        arousal,
        valence,
        tempo,
        roll / 20,
        pitch / 30,
        (yaw - body) / 50,
        z / 0.012,
        arousal**2,
        tempo * arousal,
        np.eye(10)[style],
        (-1.0) ** style * arousal,
    ]


def packet(state, values, scale=1.0):
    """Realize the relative supervised output at the current measured pose."""
    roll, pitch, _, _, _, _, _, _, z = state
    start = np.array([pitch, roll, z * 1000.0])
    action = empty_action(9)
    action["count"] = 4
    action["axes"][:, CHANNELS] = 1
    action["target"][:, CHANNELS] = np.clip(
        (start + scale * values[:, :3]) / LIMITS, -1, 1
    )
    action["seconds"][:, 0] = np.clip(np.rint(values[:, 3] * 25) / 25, 0.16, 0.76)
    return fit_packet_time(action, Pose(*state))


def recovery_conditions(state, origin, style, modes, tempo):
    # The writer starts at its last command. Tracking lag can change which
    # beat is reachable even when pose, personality and tempo look identical.
    difference = np.asarray(state) - np.asarray(origin)
    return np.r_[conditions(origin, style, modes, tempo),
                 difference[[0, 1, 2, 8]] / [5., 5., 8., .004]]


class SocialGestures:
    def __init__(self, path, *, student_path=None):
        self.wave_student = None
        if student_path is not None:
            from .wave_student import WaveStudent

            self.wave_student = WaveStudent(student_path)
            if self.wave_student.direct:
                raise ValueError("the live wave checkpoint requires a candidate selector")
        with np.load(path, allow_pickle=False) as data:
            weights = data["weights"]
            self.wave_recovery = data.get("wave_recovery")
        if (
            weights.shape != (len(FAMILIES), FEATURE_COUNT, 16)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("invalid social gesture weights")
        self.weights = weights
        if self.wave_recovery is not None and (
            self.wave_recovery.shape != (FEATURE_COUNT + 4, 16)
            or not np.isfinite(self.wave_recovery).all()
        ):
            raise ValueError("invalid wave recovery weights")

    def propose(self, kind, state, style, modes, tempo=0, *, commanded_state=None):
        if kind == "defer":
            return None
        values = (
            conditions(state, style, modes, tempo) @ self.weights[FAMILIES.index(kind)]
        ).reshape(4, 4)
        # The physical writer plays relative beats from its last command.
        # Its clearance table already accounts for sag in the measured pose.
        origin = state if commanded_state is None else commanded_state
        for scale, lift_mm in (
            (1.0, 0.0),
            (1.0, 3.0),
            (0.80, 3.0),
            (0.58, 2.0),
            (0.38, 0.0),
        ):
            # A nod toward the rim or a rolled wave can need extra extension.
            # Raise its moving beats together, preserving the measured endpoint.
            adjusted = values.copy()
            adjusted[:3, 2] += lift_mm
            action = packet(origin, adjusted, scale)
            if action is not None and rehearses(action, state, commanded_state=commanded_state):
                return action
        if kind == "wave" and self.wave_recovery is not None:
            inputs = recovery_conditions(state, origin, style, modes, tempo)
            values = (inputs @ self.wave_recovery).reshape(4, 4)
            action = packet(origin, values)
            if action is not None and rehearses(action, state, commanded_state=commanded_state):
                return action
        return None

    def fresh_directed_wave(self, policy, obs):
        """A recognized, unopposed explicit wave can go directly to its motor head."""
        if (obs.get("system2_directed") and obs.get("system2_first_observation")
                and "recent_wave_variants" in obs and not obs.get("playback_turn") and not audible_playback(obs)
                and "room_onset_age" not in obs and "celebration_phase" not in obs
                and directed_family(obs["instruction"]) == "wave"):
            return self.replace(policy, obs, empty_action(9))
        return None

    def replace(self, policy, obs, original):
        # Only replace a fresh explicit request, a directed emotion change or a
        # marked phrase the existing model actually admitted. All other owners
        # (including a hold, a speaker and room impact) retain their packet.
        instruction = obs["instruction"]
        kind = None
        if obs.get("system2_directed"):
            # The directive can outlive its gesture. Re-reading it must not
            # append a second movement from the ordinary command decoder.
            family = directed_family(instruction)
            negation = re.fullmatch(
                r"(?:please )?(?:do not|don't|never) (.+?)[.?!]?",
                instruction.strip(),
                re.I,
            )
            if negation and directed_family(negation[1]):
                return empty_action(9)
            if family and not obs.get("system2_first_observation"):
                return empty_action(9)
            kind = family
            if (
                kind is None
                and obs.get("affect") == "joyful"
                and obs.get("system2_first_observation")
                and policy.style_bank.request(instruction) == "release"
                and original["count"]
            ):
                kind = "happy"
        marked = (
            original.get("playback_gesture") if original.get("playback_turn") else None
        )
        if marked == "delivery-delight" and "celebration_phase" in original:
            # The reviewed multi-burst celebration already lifts and dips the
            # head. Keep its larger performance and its interruption boundaries.
            return original
        if (
            obs.get("joy_onset")
            and not obs.get("system2_directed")
            and not marked
            and not original.get("room_impact")
            and not original.get("listener_tone")
            and "room_onset_age" not in obs
            and not obs.get("playback_turn")
        ):
            kind = "happy"
        if (
            "hand_wave_stamp" in obs
            and not obs.get("system2_directed")
            and not obs.get("playback_turn")
            and not original.get("listener_tone")
            and not original.get("room_impact")
            and not all(obs.get("sound_direction", (0, 0))[:2])
            and "room_onset_age" not in obs
            and (obs["remaining"][0] <= 0.06 or obs.get("wave_may_interrupt", False))
            and policy.style_bank.request(instruction) == "release"
        ):
            kind = "wave"
        if (
            marked in ("nod", "delivery-delight")
            and original["count"]
            and "playback_phrase" in original
        ):
            kind = "nod" if marked == "nod" else "happy"
        if kind is None or original.get("celebration_yield"):
            return original
        bank = policy.style_bank
        style_text = bank.language.resolve(policy, [obs["system"]])[0]
        style = bank.style_index(dict(obs, performance_style=style_text))
        words = instruction.casefold().split()
        tempo = (
            -1
            if any(w.strip(".,!") in ("slowly", "gently") for w in words)
            else int("quickly" in instruction.casefold())
        )
        origin = obs.get("wave_command_origin") if kind == "wave" else None
        action = self.propose(kind, obs["state"], style, obs["modes"], tempo, commanded_state=origin)
        if kind == "wave" and "recent_wave_variants" in obs:
            from .wave_variations import expressive_wave

            action = expressive_wave(action, obs["state"], obs["modes"], tempo,
                                     obs["recent_wave_variants"], commanded_state=origin,
                                     student=getattr(self, "wave_student", None), style=style)
            if action is None:
                fallback = empty_action(9) if obs.get("system2_directed") else original
                return dict(fallback, wave_deferred_reason="no_clear_head_path")
        if action is None:
            return original
        if (
            "hand_wave_stamp" in obs
            and kind == "wave"
            and not obs.get("system2_directed")
        ):
            action["hand_wave_stamp"] = obs["hand_wave_stamp"]
        for key in ("playback_gesture", "playback_turn", "playback_phrase"):
            if key in original:
                action[key] = original[key]
        return action
