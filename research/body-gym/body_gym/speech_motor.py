"""Inference for the optional Gemma E4B speech-to-waypoint adapter."""

import json
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from loopy.motion.body import Pose

from .actions import empty_action
from .speech_commit import CommitReadout
from .speech_stance import MAX_SPEECH_TOKENS, StanceReadout, encode_words
from .style_bank import action_key, origin
from .waypoint_timing import retime

GESTURES = (
    "plain",
    "nod",
    "shake",
    "uncertain",
    "delivery-curiosity",
    "delivery-delight",
    "delivery-disappointment",
)


def celebration_features(style, modes, pose):
    valence, arousal, _ = modes
    persona = np.eye(10)[style]
    inputs = np.r_[
        1,
        arousal,
        valence,
        arousal * valence,
        persona,
        persona * arousal,
        persona * valence,
        pose,
    ]
    low = float(arousal < 0.32)
    return np.r_[inputs * low, inputs * (1 - low)]


def load_conditioned_shapes(path):
    """Read the waypoint regressions shipped by a speech checkpoint."""
    files = {"delivery-delight": path / "celebration.npy"}
    for gesture, filename in (
        ("uncertain", "uncertainty.npy"),
        ("delivery-curiosity", "curiosity.npy"),
        ("delivery-disappointment", "disappointment.npy"),
    ):
        source = path / filename
        if source.is_file():
            files[gesture] = source
    shapes = {}
    for gesture, source in files.items():
        weights = np.load(source, allow_pickle=False)
        if (
            weights.shape != (86, 44)
            or weights.dtype.kind not in "fiu"
            or not np.isfinite(weights).all()
        ):
            raise ValueError(f"Invalid {gesture} decoder weights")
        shapes[gesture] = weights
    return shapes


class SpeechMotor(nn.Module):
    def __init__(self, path, policy):
        super().__init__()
        layout = json.loads((path / "action-layout.json").read_bytes())
        if layout["acts"] != [
            "still",
            "yes",
            "no",
            "unsure",
            "curiosity",
            "delight",
            "disappointment",
        ]:
            raise ValueError("Unrecognized speech motor action vocabulary")
        self.counts = np.asarray(layout["counts"])
        self.masks = np.asarray(layout["masks"])
        self.offsets = np.asarray(layout["offsets"])
        hidden = policy.norm.normalized_shape[0]
        self.head = nn.Sequential(
            nn.LayerNorm(hidden + 12), nn.Linear(hidden + 12, 256), nn.SiLU()
        )
        self.act = nn.Linear(256, 7)
        self.style = nn.Linear(256, 10)
        self.motor = nn.Sequential(
            nn.Linear(268, 192), nn.SiLU(), nn.Linear(192, 7 * 44)
        )
        self.register_buffer("proto", torch.empty((7, 10, 4, 11)))
        self.load_state_dict(
            torch.load(path / "head.pt", map_location="cpu", weights_only=True)
        )
        stance_path = path / "attribution.npz"
        self.stance = (
            StanceReadout(stance_path, hidden) if stance_path.is_file() else None
        )
        commit_path = path / "speech-commit.pt"
        self.commit = (
            CommitReadout.load(commit_path, hidden) if commit_path.is_file() else None
        )
        self.epistemic = None
        epistemic_path = path / "epistemic.npz"
        if epistemic_path.is_file():
            from .epistemic_speech import EpistemicSpeech

            self.epistemic = EpistemicSpeech(epistemic_path, hidden)
        self.to(policy.device)
        self.conditioned_shapes = load_conditioned_shapes(path)
        self.positive_delivery = None
        grade_path = path / "positive-delivery.npz"
        if grade_path.is_file():
            from .positive_delivery import PositiveDelivery

            self.positive_delivery = PositiveDelivery(grade_path, hidden)
        self.deliveries = deque(maxlen=128)
        previous = policy.backbone.active_adapter
        try:
            policy.backbone.load_adapter(
                str(path / "adapter"), adapter_name="speech_motor", is_trainable=False
            )
        finally:
            policy.backbone.set_adapter(previous)

    def owns(self, turn, plan):
        return (turn, action_key(plan)) in self.deliveries

    @torch.inference_mode()
    def propose(self, policy, observation, *, evidence_only=False):
        director = getattr(self, "director", None)
        commit = getattr(self, "commit", None)
        delivery = getattr(self, "positive_delivery", None)
        epistemic = getattr(self, "epistemic", None)
        words = observation["playback_words"]
        revisiting = director is not None and bool(observation.get("playback_previous_gesture"))
        if revisiting and (not observation.get("playback_phrase") or not words.strip()):
            return empty_action(9), "plain"
        clause = director is not None and director.new_clause(observation)
        if clause:
            words = words.strip()
        elif commit is not None or delivery is not None or epistemic is not None or director is not None:
            words = observation.get("playback_prior_words", "") + words
        tokens, mask = encode_words(
            policy.processor.tokenizer,
            [(observation["system"], words)],
            policy.device,
            locate_words=any(
                head is not None for head in (self.stance, commit, delivery, epistemic, director)
            ),
        )
        if revisiting and (tokens["input_ids"].shape[-1] >= MAX_SPEECH_TOKENS or not mask.any()):
            # v62 skips these requests. A truncated or empty prefix cannot
            # establish a new speaker or override the performed action.
            return empty_action(9), "plain"
        previous = policy.backbone.active_adapter
        text_config = policy.backbone.config.text_config
        attention = text_config._attn_implementation
        try:
            policy.backbone.set_adapter("speech_motor")
            if policy.device.type == "mps":
                # The MPS SDPA path changes Gemma's speech decisions for the
                # same input and weights. Eager attention matches the H100 fit.
                text_config._attn_implementation = "eager"
            sequence = policy.backbone(**tokens, use_cache=False).last_hidden_state
        finally:
            text_config._attn_implementation = attention
            policy.backbone.set_adapter(previous)
        if revisiting and director.uses_handoff:
            # The original packet would be discarded, so skip the legacy
            # heads and their side effects on the delivery ledger.
            original = None
        else:
            original = self._decode(policy, observation, sequence, mask, tokens, evidence_only)
        if director is None or tokens["input_ids"].shape[-1] >= MAX_SPEECH_TOKENS or not mask.any():
            return original
        return director.apply_to_speech(observation, director.read(sequence, mask, clause=clause), original)

    def _decode(self, policy, observation, sequence, mask, tokens, evidence_only):
        commit = getattr(self, "commit", None)
        delivery = getattr(self, "positive_delivery", None)
        epistemic = getattr(self, "epistemic", None)
        code = None
        later_grade = delivery is not None and commit is None and observation.get("playback_phrase")
        if later_grade and (not mask.any() or tokens["input_ids"].shape[-1] >= MAX_SPEECH_TOKENS):
            return None
        if commit is not None:
            # Long turns can exceed this adapter's training context. A cut-off
            # conclusion cannot establish a new later-clause gesture.
            if tokens["input_ids"].shape[-1] < MAX_SPEECH_TOKENS:
                code = commit.choose(sequence, mask, observation)
            elif observation.get("playback_phrase"):
                return None
        hidden = sequence[:, -1].float()
        pose = origin(observation["state"])
        modes = observation["modes"]
        numeric = hidden.new_tensor(np.r_[pose, modes]).unsqueeze(0)
        fused = self.head(
            torch.cat([F.layer_norm(hidden, hidden.shape[-1:]), numeric * 4], dim=1)
        )
        if code is None:
            codes = self.act(fused).argmax(dim=1)
            if self.stance is not None:
                codes = codes.masked_fill(self.stance.reported(sequence, mask), 0)
            code = int(codes.item())
        soft = False
        correction = None
        if (
            epistemic is not None
            and tokens["input_ids"].shape[-1] < MAX_SPEECH_TOKENS
            and mask.any()
        ):
            correction = epistemic.choose(sequence, mask, code)
        if evidence_only and correction not in (3, 4):
            return None
        if correction is not None:
            code = correction
        elif (
            epistemic is not None
            and observation.get("playback_phrase")
            and commit is None
            and delivery is None
        ):
            return None
        elif delivery is not None and (later_grade or code in (0, 5)) and mask.any():
            grade = delivery.choose(policy, sequence, mask, observation)
            if later_grade and not grade:
                # Keep the established later-clause nod, shake and doubt decisions.
                return None
            code = 5 if grade else 0
            soft = grade == 1
        action = empty_action(9)
        if not code:
            return action, GESTURES[code]
        style = int(self.style(fused).argmax())
        if (
            GESTURES[code] == "delivery-curiosity"
            and policy.style_bank.curiosity is not None
        ):
            curious = policy.style_bank.curiosity.action(observation, style)
            if curious is not None:
                self.deliveries.append(
                    (observation["playback_turn"], action_key(curious))
                )
                return curious, GESTURES[code]
        weights = self.conditioned_shapes.get(GESTURES[code])
        if weights is not None:
            features = celebration_features(style, modes, pose)
            raw = np.einsum("i,ij->j", features, weights).reshape(4, 11)
        else:
            residual = self.motor(torch.cat([fused, numeric], dim=1)).reshape(7, 4, 11)[
                code
            ]
            raw = (self.proto[code, style] + residual).cpu().numpy()
        count = int(self.counts[code, style])
        mask = self.masks[code, style]
        action["count"] = count
        action["axes"][:] = mask
        action["target"][:] = (
            np.clip(raw[:, :9] + pose * self.offsets[code] * mask, -1, 1) * mask
        )
        seconds = np.round(raw[:count, 9:] * 25) / 25
        action["seconds"][:count] = np.clip(seconds, [0.16, 0], [1.5, 0.24])
        if soft:
            # Retain the personality-conditioned trajectory and its relative timing.
            # The modest performance travels about a third of the single-phrase path.
            targets = action["target"][:count]
            targets[:] = (pose + 0.34 * (targets - pose)) * mask[:count]
        fitted = retime(action, Pose(*observation["state"]), 1)
        if fitted is None:
            return empty_action(9), GESTURES[code]
        if GESTURES[code].startswith("delivery-"):
            self.deliveries.append((observation["playback_turn"], action_key(fitted)))
        return fitted, "delivery-pleased" if soft else GESTURES[code]
