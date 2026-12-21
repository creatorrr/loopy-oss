"""A causal impact readout and a pose-relative reaction while attending to speech."""

import json

import numpy as np
import torch

from loopy.motion.body import Pose

from .actions import empty_action
from .conversation_contract import AXES, fresh_directive
from .style_bank import action_key, origin
from .waypoint_timing import rehearses, retime

HEADING = [AXES.index("yaw_deg"), AXES.index("body_yaw_deg")]
EARS = [AXES.index("right_antenna_deg"), AXES.index("left_antenna_deg")]


def demonstrated_offsets(sample):
    """Reconstruct the relative pose at each waypoint of a sparse demonstration."""
    start = np.asarray(sample["origin"])
    action = sample["action"]
    previous = start
    path = []
    for mask, target in zip(action["axes"][: action["count"]], action["target"][: action["count"]], strict=True):
        previous = np.where(mask, target, previous)
        path.append(previous - start)
    return np.asarray(path)


class TemporalImpact:
    def __init__(self, path):
        spec = json.loads((path / "impact-temporal.json").read_bytes())
        self.proposed = None
        self.follow_speaker = spec.get("follow_speaker", False)
        self.cutoff = float(spec["cutoff"])
        self.antenna_beat = spec["antenna_beat"]
        if (not 0 < self.cutoff <= 1 or type(self.antenna_beat) is not bool
                or type(self.follow_speaker) is not bool):
            raise ValueError("Invalid conversational impact configuration")
        self.model = torch.jit.load(
            str(path / "impact-temporal.pt"), map_location="cpu"
        ).eval()

    def detected(self, audio, *, window=.16):
        samples = torch.from_numpy(np.asarray(audio, np.float32)).unsqueeze(0)
        with torch.inference_mode():
            # A camera/model decision may arrive after the short acoustic peak.
            frames = max(4, min(18, int(np.ceil(window / .04))))
            logits = self.model(samples)[:, :, -frames:]
            impact = logits.softmax(1)[:, 1:4].sum(1)
        return float(impact.max()) >= self.cutoff

    def response(self, bank, observation):
        valid, speech, _, age = observation.get("sound_direction", (0, 0, 0, 0))
        onset = observation.get("room_onset_age", np.inf)
        recent_onset = 0 <= onset <= .6
        if (
            (not recent_onset and not (valid and speech and age <= 1))
            or fresh_directive(observation)
            or (recent_onset and observation.get("system2_directed"))
            or observation.get("playback_turn")
            or observation.get("playback_words_tail")
        ):
            return None

        if observation["remaining"][0] > 0.06:
            if observation.get("room_impact_owned") or (observation.get("listener_tone_active") and not recent_onset):
                return self.recover_toward_speaker(bank, observation)
            if not recent_onset:
                return None
        heard = (self.detected(observation["audio"], window=onset + .12)
                 if recent_onset else self.detected(observation["audio"]))
        if not heard:
            return None

        # This bearing belongs to the speaker. The impact has no measured
        # bearing. Retain heading while performing the retrieved neck trajectory.
        neutral = dict(observation, sound_direction=(0, 0, 0, 0))
        path = demonstrated_offsets(bank.sample("startle", neutral))
        if not len(path):
            return None
        peak = int(np.argmax(np.max(np.abs(path), axis=1)))
        offsets = path[[0, peak] if peak else [0]].copy()
        offsets[:, HEADING] = 0
        if self.antenna_beat:
            ear_sample = bank.sample("ear", neutral)
            ears = demonstrated_offsets(ear_sample)
            if len(ears):
                ear_mask = np.asarray(ear_sample["action"]["axes"])[: len(ears), EARS]
                ear_moves = np.where(ear_mask, ears[:, EARS], 0)
                beat = ear_moves[np.argmax(np.abs(ear_moves).sum(axis=1))]
                offsets[0, EARS] = np.where(
                    abs(beat) > abs(offsets[0, EARS]), beat, offsets[0, EARS]
                )

        current = origin(observation["state"])
        arousal = float(np.clip(observation["modes"][1], 0, 1))
        measured = Pose(*observation["state"])
        for gain in (0.65 + 0.55 * arousal, 0.55, 0.30):
            targets = np.vstack([np.clip(current + gain * offsets, -1, 1), current])
            active = np.abs(np.diff(np.vstack([current, targets]), axis=0)) > 1e-4
            moving = active.any(axis=1)
            targets, active = targets[moving], active[moving]
            count = len(targets)
            if count < 2:
                continue
            action = empty_action(9)
            action["count"] = count
            action["axes"][:count] = active
            action["target"][:count] = targets * active
            action["seconds"][:count, 0] = 0.24
            action["seconds"][0, 1] = 0.12
            action["seconds"][count - 1, 0] = 0.40
            plan = retime(action, measured, 1)
            if plan is not None and rehearses(plan, observation["state"]):
                self.proposed = action_key(plan)
                return plan
        return None

    def recover_toward_speaker(self, bank, observation):
        """Finish the recoil during a fresh listening turn if the person moved."""
        from .speaker_attention import attend

        if not self.follow_speaker:
            return None
        # Inside the normal listening deadband, let the original gesture finish.
        turn = attend(bank, dict(observation, remaining=[0.0]))
        if turn is None or not turn["count"]:
            return None
        previous = observation["plan"]
        last = turn["count"] - 1
        # Restore the neck and ears on axes the new listening turn does not own.
        restore = np.array(previous["axes"][previous["count"] - 1], dtype=bool, copy=True)
        restore &= ~np.any(turn["axes"][: last + 1], axis=0)
        turn["axes"][last, restore] = 1
        turn["target"][last, restore] = np.asarray(previous["target"][previous["count"] - 1])[restore]
        plan = retime(turn, Pose(*observation["state"]), 1)
        if plan is not None and rehearses(plan, observation["state"]):
            return plan
        return None
