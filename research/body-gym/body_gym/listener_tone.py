"""An optional listening response to the audible delivery of a room utterance."""

import json

import numpy as np
import torch

from loopy.motion.body import Pose

from .actions import empty_action
from .conversation_contract import AXES, fresh_directive
from .social_startle import demonstrated_offsets
from .style_bank import LIMIT, action_key, origin
from .waypoint_timing import rehearses, retime


def paused_speech(audio, minimum_frames=4):
    """Return a two-second crop at the last audible syllable of a short pause."""
    wave = np.asarray(audio, np.float32)
    if wave.shape != (32000,) or not np.isfinite(wave).all():
        return None
    rms = np.sqrt(np.mean(wave.reshape(-1, 320) ** 2, axis=1))
    active = rms > max(.003, float(np.percentile(rms, 94)) * .065)
    frames = np.flatnonzero(active)
    if len(frames) < 22 or not minimum_frames <= len(active) - 1 - frames[-1] <= 25:
        return None
    end = (frames[-1] + 1) * 320
    aligned = np.zeros_like(wave)
    samples = min(end, 28800)
    aligned[28800-samples:28800] = wave[end-samples:end]
    return aligned


class ListenerTone:
    prefix = None
    attention_window = 0.

    def __init__(self, path):
        spec = json.loads((path / "listener-tone.json").read_bytes())
        self.cutoff = np.asarray(spec["cutoffs"], np.float32)
        if self.cutoff.shape != (3,) or not np.all((self.cutoff >= 0) & (self.cutoff <= 1)):
            raise ValueError("Invalid listener tone thresholds")
        self.model = torch.jit.load(str(path / "listener-tone.pt"), map_location="cpu").eval()
        if "prefix_thresholds" in spec:
            from .listener_prefix import PrefixTone

            self.prefix = PrefixTone(path / "listener-prefix.pt", spec["prefix_thresholds"])
        self.attention_window = float(spec.get("listener_attention_seconds", 0.))
        if not 0 <= self.attention_window <= 2.:
            raise ValueError("Invalid listener attention window")
        self.minimum_frames = spec.get("minimum_pause_frames", 4)
        self.mix = float(spec.get("expert_mix", 0))
        if (not 0 <= self.mix <= 1 or type(self.minimum_frames) is not int
                or not 4 <= self.minimum_frames <= 16):
            raise ValueError("Invalid listener tone configuration")
        if self.mix:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            self.expert = ort.InferenceSession(
                str(path / "listener-emotion2vec.onnx"), options, providers=["CPUExecutionProvider"]
            )
            with np.load(path / "listener-head.npz") as head:
                self.mean, self.scale = head["mean"], head["std"]
                self.coef, self.bias = head["coef"], head["bias"]
            if (self.mean.shape != (9,) or self.scale.shape != (9,)
                    or self.coef.shape != (3, 9) or self.bias.shape != (3,)
                    or not np.all(self.scale > 0)):
                raise ValueError("Invalid nine-class listener readout")
        self.pleasure = None
        self.listener_pleasure = None
        if spec.get("listener_pleasure"):
            from .listener_pleasure import ListenerPleasure

            self.listener_pleasure = ListenerPleasure(path / "listener-pleasure.npz")
        labels = spec.get("respond_to", ["warm", "downcast"])
        if not isinstance(labels, list) or not labels or any(
            label not in ("warm", "downcast") for label in labels
        ):
            raise ValueError("Unknown listener response label")
        self.respond_to = frozenset(labels)
        if spec.get("graded_pleasure"):
            from .speech_motor import load_conditioned_shapes

            motor = path / "speech-motor"
            self.pleasure = load_conditioned_shapes(motor)["delivery-delight"]
            layout = json.loads((motor / "action-layout.json").read_bytes())
            index = layout["acts"].index("delight")
            self.pleasure_axes = np.asarray(layout["masks"][index], dtype=bool)
        self.proposed = None

    def probabilities(self, wave):
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(wave)[None]).float()[0].numpy()
        if self.mix:
            normalized = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-5)
            probs = self.expert.run(["probs"], {"wav": normalized[None]})[0][0]
            inputs = (np.log(np.maximum(probs, 1e-9)) - self.mean) / self.scale
            expert = self.coef @ np.clip(inputs, -8, 8) + self.bias
            logits = (1 - self.mix) * logits + self.mix * expert
        p = np.exp(logits - logits.max())
        return p / p.sum()

    def response(self, bank, obs):
        valid, speech, lateral, age = obs.get("sound_direction", (0, 0, 0, 0))
        if not (valid and speech and age <= 1):
            valid, speech, lateral, age = obs.get("recent_speaker", (0, 0, 0, 0))
        if (
            not valid or not speech or age > 1
            or abs(np.degrees(np.arcsin(np.clip(lateral, -1, 1)))) > bank.listening["deadband_deg"] + 3
            or fresh_directive(obs) or obs.get("playback_turn") or obs.get("playback_words_tail")
            or 0 <= obs.get("playback_cut_age", -1) <= .65
            or obs["remaining"][0] > .06 or obs.get("listener_tone_age", 10) < 2.4
        ):
            return None
        wave = paused_speech(obs["audio"], self.minimum_frames)
        k = 0
        if wave is not None:
            p = self.probabilities(wave)
            if p.shape != (3,) or not np.isfinite(p).all():
                return None
            candidate = int(p.argmax())
            if p[candidate] >= self.cutoff[candidate]:
                k = candidate
        if not k and self.prefix is not None:
            k = self.prefix.classify(
                obs["audio"], obs.get("listener_turn_age", 0.0), obs["modes"][2]
            )
        if not k:
            return None
        name = ("other", "warm", "downcast")[k]
        if name not in self.respond_to or name in obs.get("listener_acknowledged", ()):
            return None
        if name == "warm" and self.listener_pleasure is not None:
            action = self.listener_pleasure.action(bank.style_index(obs), obs)
        elif name == "warm" and self.pleasure is not None:
            action = self.graded_pleasure(bank.style_index(obs), obs)
        else:
            action = self.performance(bank, obs, name)
        if action is not None:
            self.proposed = (action_key(action), name)
        return action

    def graded_pleasure(self, style, obs):
        """Play the trained preparation and rise, then settle facing the speaker."""
        from .speech_motor import celebration_features

        if style is None:
            return None
        pose = origin(obs["state"])
        modes = obs["modes"]
        raw = (celebration_features(style, modes, pose) @ self.pleasure).reshape(4, 11)
        axes = self.pleasure_axes[style].copy()
        axes[:, [AXES.index("yaw_deg"), AXES.index("body_yaw_deg")]] = False
        measured = Pose(*obs["state"])
        for gain in (.40 + .31 * np.clip(modes[1], 0, 1), .34, .24):
            plan = empty_action(9)
            plan["count"] = 4
            plan["axes"][:] = axes
            target = pose + gain * (np.clip(raw[:, :9], -1, 1) - pose)
            # The speech decoder can leave its last lift for the next phrase.
            # A listener's last step restores all channels owned by this phrase.
            target[-1] = pose
            plan["axes"][-1] = axes.any(axis=0)
            plan["target"][:] = target * plan["axes"]
            plan["seconds"][:] = np.clip(np.rint(raw[:, 9:] * 25) / 25, [.16, 0], [1.5, .24])
            fitted = retime(plan, measured, 1)
            if fitted is not None and rehearses(fitted, obs["state"]):
                return fitted
        return None

    @staticmethod
    def performance(bank, obs, tone):
        # A brief acknowledgement preserves the person's heading. A sympathetic
        # lean stays oriented toward them as the head and antennas soften.
        kind = "delivery-delight" if tone == "warm" else "delivery-disappointment"
        path = demonstrated_offsets(bank.sample(kind, obs))
        if not len(path):
            return None
        current = origin(obs["state"])
        i = int(np.argmax(np.max(abs(path), axis=1)))
        offset = path[i].copy()
        offset[[AXES.index("yaw_deg"), AXES.index("body_yaw_deg")]] = 0
        if tone == "downcast":
            fwd = AXES.index("forward_mm")
            offset[fwd] = max(2.5 / LIMIT[fwd], abs(offset[fwd]))
        arousal = float(np.clip(obs["modes"][1], 0, 1))
        for gain in (.56 + .36 * arousal, .48, .30):
            peak = np.clip(current + gain * offset, -1, 1)
            axes = np.abs(peak - current) > .001
            if not np.any(axes):
                return None
            plan = empty_action(9)
            plan["count"] = 2
            plan["axes"][:2] = axes
            plan["target"][:2] = np.stack([peak, current]) * axes
            plan["seconds"][:2] = ((.28 if tone == "warm" else .40, .16), (.40, 0))
            fitted = retime(plan, Pose(*obs["state"]), 1)
            if fitted is not None and rehearses(fitted, obs["state"]):
                return fitted
        return None
