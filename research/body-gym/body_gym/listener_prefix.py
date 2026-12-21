"""Recognize a continuing vocal delivery from two overlapping audible prefixes."""

import numpy as np
import torch


def speech_prefixes(audio, turn_age):
    """Exclude sound from the previous bearing and align the two 1.28 s crops."""
    audio = np.asarray(audio, dtype=np.float32)
    if (audio.shape != (32000,) or not np.isfinite(audio).all()
            or not np.isfinite(turn_age) or turn_age < .44):
        return None
    turn_start = max(0, 32000 - round(min(turn_age, 2) * 16000))
    crops = np.zeros((2, 32000), dtype=np.float32)
    for j, end in enumerate((28160, 32000)):
        start = max(turn_start, end - 20480)
        if end <= start:
            return None
        crops[j, 28800 - (end - start):28800] = audio[start:end]
        rms = np.sqrt(np.mean(crops[j, 8320:28800].reshape(-1, 320) ** 2, axis=1))
        active = rms > max(.004, float(np.percentile(rms, 90)) * .085)
        if active.sum() < 22 or not active[-5:].any():
            return None
    return crops


class PrefixTone:
    def __init__(self, path, thresholds):
        self.thresholds = np.asarray(thresholds, dtype=np.float32)
        if (self.thresholds.shape not in ((2,), (3, 2))
                or not np.all((self.thresholds > .5) & (self.thresholds <= 1))):
            raise ValueError("Invalid listener prefix confidence thresholds")
        if self.thresholds.ndim == 2 and np.any(np.diff(self.thresholds, axis=0) > 0):
            raise ValueError("Listener confidence thresholds must decrease with exploration")
        self.model = torch.jit.load(str(path), map_location="cpu").eval()

    def classify(self, audio, turn_age, exploration=.5):
        crops = speech_prefixes(audio, turn_age)
        if crops is None:
            return 0
        with torch.inference_mode():
            probabilities = self.model(torch.from_numpy(crops)).float().softmax(-1).numpy()
        if probabilities.shape != (2, 3) or not np.isfinite(probabilities).all():
            return 0
        first, second = probabilities.argmax(axis=1)
        if first != second or not first:
            return 0
        cutoffs = self.thresholds[..., first - 1]
        if self.thresholds.ndim == 2 and not np.isfinite(exploration):
            return 0
        cutoff = (np.interp(exploration, (0., .5, 1.), cutoffs)
                  if self.thresholds.ndim == 2 else cutoffs)
        if probabilities[:, first].min() < cutoff:
            return 0
        return int(first)
