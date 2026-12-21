"""Identify another speaker's quoted stance from the audible words in a Gemma pass."""

import numpy as np
import torch
from torch.nn import functional as F

MAX_SPEECH_TOKENS = 138


def encode_words(tokenizer, utterances, device, *, locate_words):
    prompts, spans = [], []
    for system, words in utterances:
        lead = system + "\nThe following words are my own audible speech. "
        prompts.append(
            lead + words + "\nChoose how my body should respond to my own speech."
        )
        spans.append((len(lead), len(lead) + len(words)))
    tokens = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SPEECH_TOKENS,
        return_offsets_mapping=locate_words,
    )
    mask = None
    if locate_words:
        offsets = tokens.pop("offset_mapping")
        span = torch.tensor(spans)
        mask = (
            (offsets[:, :, 0] < span[:, 1:2])
            & (offsets[:, :, 1] > span[:, :1])
            & (offsets[:, :, 1] > offsets[:, :, 0])
        ).to(device)
    return tokens.to(device), mask


def stance_features(sequence, mask):
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = (positions * mask).amax(dim=1)
    rows = torch.arange(len(last), device=mask.device)
    word_sum = (sequence.float() * mask.unsqueeze(-1)).sum(dim=1)
    features = torch.stack(
        (sequence[:, -1].float(), sequence[rows, last].float(), word_sum), dim=1
    )
    return F.normalize(features, dim=-1)


class StanceReadout(torch.nn.Module):
    def __init__(self, path, hidden):
        super().__init__()
        with np.load(path, allow_pickle=False) as data:
            weights = data["weights"]
            bias = float(data["bias"])
            if (
                weights.shape != (3, hidden)
                or not np.isfinite(weights).all()
                or not np.isfinite(bias)
            ):
                raise ValueError("Invalid speech attribution readout")
            self.register_buffer("weights", torch.from_numpy(weights).float())
            self.register_buffer("bias", torch.tensor(bias, dtype=torch.float32))
            self.last_only = not np.any(weights[1:])

    def reported(self, sequence, mask):
        if self.last_only:
            summary = F.normalize(sequence[:, -1].float(), dim=-1)
            evidence = (summary * self.weights[0]).sum(dim=-1)
        else:
            evidence = (stance_features(sequence, mask) * self.weights).sum(dim=(1, 2))
        return (evidence + self.bias >= 0) | ~mask.any(dim=1)
