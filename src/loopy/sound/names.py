"""Names for sounds: what the newest one was, from the last four seconds of the microphone.

The ears say at once THAT something began. ``Namer`` says WHAT, about half a second and again about a second
later, with a chance for every name that can be believed, or "unsure". It says what is happening and never
what to do about it. The first four layers of the encoder of openai/whisper-base.en listen, each with a small
change learned in the body gym, and one layer names what they heard. It needs numpy alone.

    python -m loopy.sound.names fetch            the encoder, 290 MB, once on every computer, pinned and checked
    python -m loopy.sound.names LAYER ENCODER [LOOK]    private stdin/stdout worker, which ``room.NamerWorker`` starts

A question is ASK and then 16-bit sound at 16 kHz. Each gets one line of JSON: {"n": its number, "what": [[name,
chance], [the next likeliest, chance]], "ms": of work}. With STOP instead of a time ``stops.Look`` answers.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from loopy.paths import CHECKOUT_ROOT
from loopy.sound.hearing import RATE

LAYER = CHECKOUT_ROOT / "assets/sound/names.npz"  # what was learned
MODEL, REVISION = "openai/whisper-base.en", "911407f4214e0e1d82085af863093ec0b66f9cd6"  # Apache-2.0
SHA256 = "d4dd5542fd6a1d35639e21384238f3bfe6c557c849d392b5905d33ee29e71db5"
WINDOW_S, PLACES = 4.0, 200  # the encoder's positions, cut from 30 s to 4 s
NAMES = ("bang", "alarm", "laugh", "clap", "tapping", "animal", "odd", "background", "speech", "music")
UNSURE = "unsure"
SURE = 0.3  # a name needs this chance to be given
BELIEVED = 0.6  # and this one to count. In whole scenes a lower bar takes shouts for speech and laughter
ASK = struct.Struct("<IdI")  # number, seconds since the sound began, bytes to follow
STOP = -1.0


@dataclass(frozen=True)
class Named:
    what: str  # one of NAMES, or UNSURE
    sure: float  # the chance of the likeliest name
    chances: dict[str, float]  # of every name, summing to one


# The encoder ---------------------------------------------------------------------------------


def fetch() -> Path:
    """The encoder's file in the Hugging Face cache, downloaded once. A file that is not exactly the pinned one is refused."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(MODEL, "model.safetensors", revision=REVISION))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the pinned {MODEL}")
    return path


def fetched() -> Path | None:
    """The same file if it is here already. Never downloads."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(MODEL, "model.safetensors", revision=REVISION)
    return Path(path) if isinstance(path, str) else None


def _tensors(path, prefix="model.encoder."):
    raw = np.memmap(path, np.uint8, "r")
    size = int(raw[:8].view("<u8")[0])
    head, body = json.loads(raw[8 : 8 + size].tobytes()), raw[8 + size :]
    return {k.removeprefix(prefix): np.array(body[slice(*v["data_offsets"])].view("<f4").reshape(v["shape"]))
            for k, v in head.items() if k.startswith(prefix)}


def _mel_filters(bands=80, size=400):
    """Slaney's scale, as Whisper was trained: even steps up to 1 kHz, even ratios above."""
    step, ratio = 200 / 3, np.log(6.4) / 27
    top = 15 + np.log(RATE / 2 / 1000) / ratio
    at = np.linspace(0, top, bands + 2)
    edges = np.where(at < 15, at * step, 1000 * np.exp(ratio * (at - 15)))
    freq = np.arange(size // 2 + 1) * RATE / size
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    w = np.clip(np.minimum((freq - lo) / (mid - lo), (hi - freq) / (hi - mid)), 0, None)
    return (w * 2 / (hi - lo)).T.astype(np.float32)


HANN = np.hanning(401)[:-1].astype(np.float32)
MEL = _mel_filters()


def spectrum(pcm, seconds=WINDOW_S) -> np.ndarray:
    """(400, 80) log-mel frames of the last four seconds, or of so many, as Whisper computes them. ``pcm`` is int16."""
    n = round(seconds * RATE)
    x = np.asarray(pcm[-n:], np.float32) / 32768
    x = np.pad(np.pad(x, (n - len(x), 0)), 200, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[:-1:160]
    power = np.abs(np.fft.rfft(frames * HANN)) ** 2
    level = np.log10(np.maximum(power.astype(np.float32) @ MEL, 1e-10))
    return (np.maximum(level, level.max() - 8) + 4) / 4


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def _softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


class Encoder:
    """Whisper's encoder on 200 positions or fewer instead of 1500. ``changes`` holds what was learned for some matrices, as two thin ones each."""

    def __init__(self, path, changes=()):
        self.w = _tensors(path)
        for name in (k.removesuffix(".down") for k in changes if k.endswith(".down")):
            self.w[name + ".weight"] += changes[name + ".up"] @ changes[name + ".down"]
        self.kernels = [self.w[f"conv{i}.weight"].transpose(2, 1, 0).reshape(-1, 512) for i in (1, 2)]

    def _lin(self, x, name):
        y = x @ self.w[name + ".weight"].T
        return y + self.w[name + ".bias"] if name + ".bias" in self.w else y

    def _norm(self, x, name):
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _conv(self, x, i):
        x = np.pad(x, ((1, 1), (0, 0)))
        return _gelu(np.concatenate([x[:-2], x[1:-1], x[2:]], 1)[::i] @ self.kernels[i - 1] + self.w[f"conv{i}.bias"])

    def states(self, mel):
        """(200, 512) after each of the six layers in turn, so that a caller can stop early. Half as many rows as ``mel`` has."""
        x = self._conv(self._conv(mel, 1), 2)
        x, places = x + self.w["embed_positions.weight"][:len(x)], len(x)
        for i in range(6):
            at = f"layers.{i}."
            h = self._norm(x, at + "self_attn_layer_norm")
            q, k, v = (self._lin(h, f"{at}self_attn.{c}_proj").reshape(places, 8, 64).transpose(1, 0, 2) for c in "qkv")
            seen = _softmax(q @ k.transpose(0, 2, 1) / 8) @ v
            x = x + self._lin(seen.transpose(1, 0, 2).reshape(places, 512), at + "self_attn.out_proj")
            x = x + self._lin(_gelu(self._lin(self._norm(x, at + "final_layer_norm"), at + "fc1")), at + "fc2")
            yield x


# The namer -----------------------------------------------------------------------------------

HEARD = (2, 3, 4)  # the layers listened to. Later ones hear words, and cost more
TENTHS = 16  # a sound's first 1.6 s, in tenths of a second


def fresh(since) -> np.ndarray:
    """Which of the last tenths of a second belong to a sound that began ``since`` seconds ago."""
    return 0.1 * (np.arange(TENTHS)[::-1] + 0.5) < max(since + 0.02, 0.2)


class Namer:
    """Call it with the newest audio when the ear reports a sound, about 0.5 s and again about 1 s after its start.

    ``room`` is the microphone up to now, int16 at 16 kHz. Four seconds are used, and less will do. Below ``SURE``
    the answer is UNSURE, and ``chances`` still holds what it leant to. The chances suppose that every name is as
    common as any other. ``layer`` is what was learned and ``encoder`` the file that ``fetch`` gets.
    """

    def __init__(self, layer, encoder):
        with np.load(layer) as f:
            self.w = {k: f[k].astype(np.float32) for k in f.files}
        self.encoder = Encoder(encoder, self.w)

    def __call__(self, room, since) -> Named:
        p = _softmax(self.scores(spectrum(room), since))
        best = int(p.argmax())
        return Named(NAMES[best] if p[best] >= SURE else UNSURE, float(p[best]), dict(zip(NAMES, p.tolist(), strict=True)))

    def scores(self, mel, since):
        layers = [x for i, x in enumerate(islice(self.encoder.states(mel), HEARD[-1]), 1) if i in HEARD]
        x, w, k = np.concatenate(layers, 1), self.w, 5 * TENTHS
        new = x[-k:].reshape(TENTHS, 5, -1).mean(1)[fresh(since)]
        return _softmax(new @ w["look"]) @ new @ w["new"] + x[:-k].mean(0) @ w["before"] + w["bias"]


# The worker ----------------------------------------------------------------------------------


def run(layer, encoder, look=None):
    from loopy.sound.stops import Look  # which hears with the encoder from here

    name, look, pipe = Namer(layer, encoder), look and Look(look, encoder), sys.stdin.buffer
    quiet = np.zeros(RATE, np.int16)
    name(quiet, 1.0), look and look(quiet)  # the first is slow
    print(json.dumps({"ready": True}), flush=True)
    while len(head := pipe.read(ASK.size)) == ASK.size:
        number, since, size = ASK.unpack(head)
        pcm, began = np.frombuffer(pipe.read(size), "<i2"), time.perf_counter()
        best = look(pcm) if since == STOP else sorted(name(pcm, since).chances.items(), key=lambda c: -c[1])[:2]
        print(json.dumps(dict(n=number, what=[[k, round(p, 3)] for k, p in best], ms=round(1000 * (time.perf_counter() - began), 1))), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        print(fetch())
    else:
        run(*sys.argv[1:])
