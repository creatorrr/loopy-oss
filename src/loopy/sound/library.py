"""Decode library2 takes to 24 kHz float PCM, trimmed and pre-gained."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from loopy.sound.catalog import HERO, library_root, load_manifest
from loopy.sound.mix import RATE, prepare

KEEP_LEAD_S = {"womp-womp": 0.20}


def _mono(samples: np.ndarray) -> np.ndarray:
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return data.reshape(-1)


def decode_ogg(path: Path) -> tuple[np.ndarray, int]:
    samples, rate = sf.read(path, always_2d=False, dtype="float32")
    return _mono(samples), int(rate)


def to_playback_rate(samples: np.ndarray, sr: int) -> np.ndarray:
    samples = _mono(samples)
    if sr == RATE:
        return samples
    return soxr.resample(samples, sr, RATE, quality="HQ").astype(np.float32)


class SoundLibrary:
    def __init__(self, root: Path | None = None, *, relative_db: float | None = None, optional=False):
        """``relative_db`` is for a library of her own voice, as in ``mix.clip_gain``."""
        self.root, self.relative_db = Path(root) if root is not None else library_root(), relative_db
        self.entries = [] if optional and not (self.root / "manifest.json").is_file() else load_manifest(self.root)
        if optional:
            self.entries = [e for e in self.entries if e["takes"] and all((self.root / t["ogg"]).is_file() for t in e["takes"])]
        self.by_name = {entry["name"]: entry for entry in self.entries}
        self._pcm: dict[str, np.ndarray] = {}

    def prepared(self, ogg_name: str, *, primary: str, name: str) -> np.ndarray:
        cached = self._pcm.get(ogg_name)
        if cached is not None:
            return cached
        path = self.root / ogg_name
        samples, sr = decode_ogg(path)
        pcm = prepare(
            to_playback_rate(samples, sr),
            RATE,
            primary=primary,
            hero=name in HERO,
            keep_lead_s=KEEP_LEAD_S.get(name, 0.0),
            relative_db=self.relative_db,
        )
        self._pcm[ogg_name] = pcm
        return pcm

    def preload(self) -> None:
        for entry in self.entries:
            for take in entry["takes"]:
                self.prepared(take["ogg"], primary=entry["primary"], name=entry["name"])
