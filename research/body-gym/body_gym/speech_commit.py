"""Learn when to make the first gesture during Loopy's own speech."""

import numpy as np
import torch
from torch import nn

from .speech_stance import stance_features
from .streaming_speech import audible_prefix


def evidence_features(observation, wave):
    """Timing, word rate and recent energy from the audio already played."""
    tail = np.asarray(wave, np.float32)[-16000:]
    tail = np.pad(tail, (16000 - len(tail), 0))
    energy = np.sqrt(np.mean(tail.reshape(50, 320) ** 2, axis=1) + 1e-9)
    peak = max(0.012, np.quantile(energy, 0.9))
    age = observation["playback_turn_age"]
    words = observation.get("playback_prior_words", "") + observation["playback_words"]
    count = len(words.split())
    return np.asarray(
        [
            min(age / 8, 2),
            min(observation.get("playback_words_age", 0), 1.5),
            min(observation.get("playback_phrase_age", age), 4) / 4,
            min(count / 24, 2),
            min(count / max(0.2, age) / 6, 2),
            float(bool(observation.get("playback_phrase"))),
            *(min(2, float(value / peak)) for value in energy.reshape(5, 10).mean(1)),
            float((energy[-10:] < peak * 0.12).mean()),
        ],
        dtype=np.float32,
    )


class CommitReadout(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.words = nn.Linear(3 * hidden, 7)
        self.timing = nn.Sequential(nn.Linear(19, 32), nn.SiLU(), nn.Linear(32, 7))
        self.cutoff = 0.0

    @classmethod
    def load(cls, path, hidden):
        spec = torch.load(path, weights_only=True, map_location="cpu")
        result = cls(hidden)
        result.load_state_dict(spec["state"])
        result.cutoff = float(spec["cutoff"])
        if not np.isfinite(result.cutoff) or not all(
            weight.isfinite().all() for weight in result.parameters()
        ):
            raise ValueError("Non-finite speech commitment readout")
        return result

    def forward(self, features, timing):
        logits = self.words(features)
        return logits + self.timing(torch.cat((logits, timing), dim=1))

    def choose(self, sequence, mask, observation):
        features = (
            stance_features(sequence, mask).flatten(1) * sequence.shape[-1] ** 0.5
        )
        timing = evidence_features(observation, audible_prefix(observation))
        logits = self(features, features.new_tensor(timing).unsqueeze(0))
        logits[:, 0] += self.cutoff
        return int(logits[0].argmax())
