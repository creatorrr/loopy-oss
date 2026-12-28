"""An ear for nothing but "stop", "freeze", "hold still", "wait", "halt", "ruko" and "bas", a third of a second after the word at the latest.

Whoever writes down what people say needs longer, and one shouted word among music and motors may escape them. This ear knows
these words alone and seldom what comes after them, so it is wrong now and then: whoever acts on it has to be ready to go on.

It listens twice. ``Watch`` is one small net on spectra that ``room_worker`` has anyway, with Loopy's own voice taken out of them.
It costs nothing, misses little and takes much for one of these words. ``Look`` then hears the last two seconds with the encoder
that ``names`` runs, changed a little to know these words, and says whether it was one. That takes 20 ms, and only now and then.
``research/body-gym/body_gym/v70/stops.py`` teaches both. The two files of weights are not in the public repository (see NOTICE.md).
Without the first this ear hears nothing, without the second only its plainest words count, and all else waits until the words are written down.
"""

from __future__ import annotations

from itertools import islice

import numpy as np

from loopy.paths import CHECKOUT_ROOT
from loopy.sound.hearing import Net
from loopy.sound.names import Encoder, _softmax, spectrum

LOOK = CHECKOUT_ROOT / "assets/sound/stop_look.npz"
WORDS = ("stop", "freeze", "hold still", "wait", "halt", "ruko", "bas")


class Watch:
    def __init__(self, path):
        self.net = Net(path) if path.is_file() else None
        if self.net:
            with np.load(path) as f:
                self.bar = float(f["bar"])  # how likely a word has to be to be worth a look

    def __call__(self, room):
        """10 ms of the room in dB per band. How likely one of the words has just been said, or 0 if that is not worth a look."""
        if self.net is None:
            return 0.0
        likely = float(self.net(room).max())
        return likely if likely > self.bar else 0.0


class Look:
    SPAN_S = 2.0
    FRESH = 50  # places of 20 ms in which the word may be. What comes before says whether it belongs to a sentence

    def __init__(self, weights, encoder):
        with np.load(weights) as f:
            self.w = {k: f[k].astype(np.float32) for k in f.files}
        self.encoder, self.layers = Encoder(encoder, self.w), int(self.w["layers"])

    def __call__(self, pcm):
        """[[the likeliest of ``WORDS``, how likely it is that any of them has just been said]]. ``pcm`` is int16."""
        w, (x,) = self.w, islice(self.encoder.states(spectrum(pcm, self.SPAN_S)), self.layers - 1, self.layers)
        x = x - x.mean(-1, keepdims=True)
        x = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w["even"] + w["level"]
        new = x[-self.FRESH :]
        seen = _softmax((new @ w["look"] + w["where"]).T) @ new
        chances = _softmax(seen.ravel() @ w["word"] + x[: -self.FRESH].mean(0) @ w["before"] + w["bias"])  # of each, and last of none
        return [[WORDS[int(chances[:-1].argmax())], float(chances[:-1].sum())]]
