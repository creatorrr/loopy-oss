"""Distinguish Loopy's own doubt and investigation from attributed speech."""

import numpy as np
import torch
from torch import nn

from .speech_stance import stance_features


class EpistemicSpeech(nn.Module):
    def __init__(self, path, hidden):
        super().__init__()
        with np.load(path, allow_pickle=False) as bundle:
            weights = bundle["weights"]
            bias = bundle["bias"]
            margin = bundle["margin"]
            first = np.asarray(bundle.get("first_across_clauses", False))
        if (
            weights.shape != (3 * hidden, 4)
            or bias.shape != (4,)
            or margin.shape not in ((), (4,))
            or first.shape != ()
            or first.dtype.kind != "b"
            or not np.isfinite(weights).all()
            or not np.isfinite(bias).all()
            or not np.isfinite(margin).all()
            or np.any(margin < 0)
        ):
            raise ValueError("Invalid epistemic speech readout")
        self.register_buffer("weights", torch.from_numpy(weights).float())
        self.register_buffer("bias", torch.from_numpy(bias).float())
        self.register_buffer(
            "margins", torch.from_numpy(np.broadcast_to(margin, (4,)).copy()).float()
        )
        self.first_across_clauses = bool(first)

    def choose(self, sequence, mask, original):
        if original not in (0, 3, 4):
            return None
        features = stance_features(sequence, mask).flatten(1)
        scores, labels = (features @ self.weights + self.bias)[0].topk(2)
        if scores[0] - scores[1] < self.margins[labels[0]]:
            return None
        label = int(labels[0])
        if label == 1:
            return 3  # Own doubt.
        if label == 2:
            return 4  # Own investigation.
        if label == 3 or original in (3, 4):
            return 0  # Reported speech or an unsupported doubt/curiosity proposal.
        return None
