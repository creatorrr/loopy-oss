"""Learn the strength of positive expression from the words and voice already audible."""

import numpy as np

from .delivery import prosody
from .speech_stance import stance_features
from .streaming_speech import audible_prefix


class PositiveDelivery:
    def __init__(self, path, hidden):
        with np.load(path, allow_pickle=False) as data:
            widths = data["widths"].tolist()
            mean, scale, coef, self.bias = (data[k] for k in ("mean", "scale", "coef", "bias"))
        if (
            len(widths) != 3 or widths[0] != 3 * hidden or widths[1] <= 0 or widths[2] != 51
            or mean.shape != (sum(widths),) or scale.shape != mean.shape
            or coef.shape != (len(mean), 3) or self.bias.shape != (3,)
            or not all(np.isfinite(x).all() for x in (mean, scale, coef, self.bias))
            or np.any(scale <= 0)
        ):
            raise ValueError("Invalid positive delivery readout")
        cuts = np.cumsum(widths)[:-1]
        self.blocks = list(zip(np.split(mean, cuts), np.split(scale, cuts), np.split(coef, cuts)))

    def choose(self, policy, sequence, mask, observation):
        wave = audible_prefix(observation)
        values = (
            lambda: stance_features(sequence, mask)[0].flatten().float().cpu().numpy(),
            lambda: policy.playback_encoder([wave])[0].float().cpu().numpy(),
            lambda: prosody(wave),
        )
        scores = self.bias.copy()
        for (mean, scale, coef), get in zip(self.blocks, values, strict=True):
            if np.any(coef):
                features = np.clip((get() - mean) / scale, -5, 5)
                scores += np.einsum("i,ij->j", features, coef)
        return int(scores.argmax())
