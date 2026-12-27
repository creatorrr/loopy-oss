"""The slow reader: pictures, two sound tracks and words in, one vector out that says what is happening.

``Reader`` is EmbeddingGemma 2 in PyTorch, stock or tuned by ``train_context``. It gives four averages of its last
layer: over everything, the pictures, the sounds and the words. Stock is the control for every claim that tuning helped.
It only ever says what is happening. What Loopy does about it is for ``rules.py``. In Play the same weights run in
``loopy.judgment.looks``, which also holds the text of the question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from loopy.judgment.looks import AGO, SOUND_S, question

from .contract import EVENT_KINDS, RATE
from .mind import SLOW

NAME, REVISION = "google/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e"
FRAMES, PATCHES, WIDTH = len(AGO), 70, 4 * 768  # pictures in one look, tokens in a picture, numbers in one state
# Loopy's own words and its requests are written in the prompt, and the last two are no event at all.
TOLD = frozenset({"own_speech", "directive"})
NAMES = tuple(k for k in (*EVENT_KINDS, "music") if k not in TOLD | {"silence", "nothing"})


@dataclass
class Moment:
    """Everything a reader may see at one instant. All of it is already perceivable then."""

    frames: np.ndarray  # FRAMES, H, W, 3 uint8, oldest first
    room: np.ndarray  # SOUND_S of int16 or float audio, ending with the newest that has arrived
    own: np.ndarray
    heads: list  # roll, pitch and yaw of Loopy's head in each picture
    direction: str = ""  # the current System 2 direction, in its own words
    said: str = ""  # Loopy's own words that have been heard so far


def _float(x):
    x = np.asarray(x)
    x = x.astype(np.float32) / 32768 if x.dtype == np.int16 else x.astype(np.float32)
    n = int(SOUND_S * RATE)
    return np.pad(x[-n:], (max(0, n - len(x)), 0))


def stock() -> Path:
    """The folder of the model as Google published it, which must have been downloaded before."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(NAME, revision=REVISION, local_files_only=True))


def processor():
    from transformers import AutoProcessor

    p = AutoProcessor.from_pretrained(stock())
    p.tokenizer.padding_side = "right"
    return p


def encode(p, moments):
    """One batch for ``Reader``, made on the CPU."""
    return p(text=[question(m.heads, m.direction, m.said, p.image_token, p.audio_token) for m in moments], images=[list(m.frames) for m in moments],
             audio=[x for m in moments for x in (_float(m.room), _float(m.own))], images_kwargs={"max_soft_tokens": PATCHES},
             text_kwargs={"padding": True}, return_tensors="pt")


class Reader:
    """``tuned`` is a folder of weights from ``train_context fit``. Weights whose name matches ``learn`` can be trained."""

    def __init__(self, device="cuda", tuned: Path | None = None, *, learn=""):
        import torch
        from transformers import AutoModel

        self.torch, self.device, self.processor = torch, device, processor()
        # Weights that learn need more digits. The audio tower gives different features under SDPA, as v62 found.
        self.model = AutoModel.from_pretrained(stock(), dtype=torch.float32 if learn else torch.bfloat16, attn_implementation={
            "audio_config": "eager", "text_config": "sdpa", "vision_config": "sdpa"}).to(device).eval()
        if tuned is not None:
            from safetensors.torch import load_file

            if strange := self.model.load_state_dict(load_file(tuned / "weights.safetensors"), strict=False).unexpected_keys:
                raise ValueError(f"{tuned} holds weights this reader does not have: {strange[:3]}")
        for name, p in self.model.named_parameters():
            p.requires_grad_(bool(learn) and re.match(learn, name) is not None)

    def learning(self):
        return {k: p for k, p in self.model.named_parameters() if p.requires_grad}

    def __call__(self, batch):
        """One state for each moment, (B, width), from ``encode`` or from ``given``."""
        return self.state(*(batch if isinstance(batch, tuple) else self.given(batch)))

    def given(self, batch):
        """What the language layers are given, and which token each is, -1 for none."""
        from transformers.modeling_outputs import BaseModelOutput

        batch, inner = batch.to(self.device, dtype=self.torch.bfloat16), self.model.language_model
        inner.forward = lambda inputs_embeds, **_: BaseModelOutput(inputs_embeds)
        try:
            with self.torch.autocast(self.torch.device(self.device).type, self.torch.bfloat16):
                return self.model(**batch).last_hidden_state, batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -1)
        finally:
            del inner.forward

    def state(self, given, ids):
        given, ids = given.to(self.device, non_blocking=True), ids.to(self.device, non_blocking=True)
        some, image, audio = ids >= 0, ids == self.processor.image_token_id, ids == self.processor.audio_token_id
        inner = self.model.language_model
        with self.torch.autocast(self.torch.device(self.device).type, self.torch.bfloat16):
            h = inner(inputs_embeds=given.to(inner.dtype), attention_mask=some.long()).last_hidden_state.float()
        return four(h, some, image, audio, some & ~image & ~audio)


def four(h, *parts):
    """The average over each part of the tokens, every one normalised by itself so that none drowns the others."""
    import torch

    means = [(h * p[..., None]).sum(1) / p.sum(1, keepdim=True).clamp_min(1) for p in parts]
    return torch.cat([torch.nn.functional.layer_norm(m, m.shape[-1:]) for m in means], -1)


def heads(width=WIDTH):
    """What is read from a state: a compact vector for a network that follows, and the chance of each of ``NAMES``."""
    from torch import nn

    return nn.ModuleDict(dict(squeeze=nn.Linear(width, SLOW), now=nn.Linear(SLOW, len(NAMES))))
