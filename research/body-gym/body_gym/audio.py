"""Deterministic mono speech with split-disjoint voices and causal waveform windows."""

import shutil
import subprocess
import wave
from functools import lru_cache
from io import BytesIO
from math import gcd

import numpy as np
from scipy.signal import resample_poly

RATE = 16000
VOICES = {
    "train": ("en-us", "en-us+m2", "en-us+f3"),
    "validation": ("en-gb+f2",),
    "test": ("en-gb+m3",),
}


@lru_cache(maxsize=96)
def speak(voice, phrase, fast):
    executable = shutil.which("espeak-ng") or shutil.which("espeak")
    if not executable:
        raise RuntimeError("install espeak-ng to render the speech fixtures")
    wav = subprocess.check_output(
        [
            executable,
            "--stdout",
            "-v",
            voice,
            "-s",
            "205" if fast else "135",
            "-p",
            "68" if fast else "37",
            phrase,
        ]
    )
    with wave.open(BytesIO(wav)) as src:
        freq = src.getframerate()
        pcm = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
    g = gcd(freq, RATE)
    return np.clip(
        resample_poly(pcm.astype(np.float32) / 32768, RATE // g, freq // g), -1, 1
    )


PHRASES = {
    "train": (
        "Look over here.",
        "There it goes.",
        "Can you see it?",
        "Hello, little one.",
    ),
    "validation": ("Well, hello there.", "Did you catch that?"),
    "test": ("Look at that one.", "It is your turn now."),
}


def soundtrack(rng, split, seconds, silent=False, fast_override=None):
    audio = np.zeros(int(seconds * RATE), np.float32)
    if not silent:
        sampled_fast = bool(rng.integers(2))
        fast = sampled_fast if fast_override is None else fast_override
        phrase = str(rng.choice(PHRASES[split]))
        clip = speak(str(rng.choice(VOICES[split])), phrase, fast)
        start = int(RATE * rng.uniform(0.35, 1.5))
        n = max(0, min(len(clip), len(audio) - start))
        audio[start : start + n] = clip[:n]
    return audio
