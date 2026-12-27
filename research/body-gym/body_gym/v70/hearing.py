"""The gym's side of ``loopy.sound.hearing``: the code Play hears with, and the weights the gym trains."""

from __future__ import annotations

import os
from pathlib import Path

from loopy.sound import hearing as live
from loopy.sound.hearing import (  # noqa: F401
    BANDS,
    COL,
    FEATURES,
    HOP,
    SCALARS,
    TICK,
    WIN,
)

HOME = Path(os.environ.get("LOOPY_V70_SOUND", Path.home() / "loopy-gym/sound"))
WEIGHTS = Path(live.__file__).parents[3] / "assets/sound/ear.npz"  # Play's own file, as ``beat`` has it


class Hearing(live.Hearing):
    def __init__(self, weights: Path = WEIGHTS):
        super().__init__(weights)


def features(pcm, own_pcm=None, weights: Path = WEIGHTS):
    return live.features(pcm, own_pcm, weights)
