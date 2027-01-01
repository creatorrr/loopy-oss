"""Whether a sentence was over by the sound of it: Smart Turn v3.2, Pipecat's small open model, on eight seconds of the microphone.

    tune = Turns(path)
    tune.hear(pcm, captured_at)       every packet that goes to the conversation, 16-bit at 16 kHz
    tune.ask(began, ended)            in a thread of its own, some 30 ms. ``ended`` is when the last word had been said
    tune.of(ended)                    0 to 1, or None before it is known
    python -m loopy.sound.turns fetch        the model, 8.7 MB, once on every computer, pinned and checked

It listens to the melody and the length of the last words and knows nothing of what they mean. Without its file, or once it has failed, nothing is known.
"""

from __future__ import annotations

import hashlib
import logging
import sys
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from loopy.sound.hearing import RATE
from loopy.sound.names import spectrum
from loopy.sound.room_worker import MIC_LATE_S

LOG = logging.getLogger("loopy.voice")
PLACE = Path.home() / ".local/share/loopy/turns/smart-turn-v3.2-cpu.onnx"
SOURCE = "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"  # BSD 2-Clause
SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
SPAN_S = 8.  # what it was taught with
AFTER_S = .6  # of the quiet after the last word it needs no more than this


def fetched():
    """The model's file if it is here and is the pinned one. Never downloads."""
    return PLACE if PLACE.is_file() and hashlib.sha256(PLACE.read_bytes()).hexdigest() == SHA256 else None


def fetch():
    data = urllib.request.urlopen(SOURCE, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("That is not the pinned model")
    PLACE.parent.mkdir(parents=True, exist_ok=True)
    PLACE.write_bytes(data)
    return PLACE


class Turns:
    def __init__(self, path, late_s=MIC_LATE_S):
        self.path, self.late_s, self.model, self.fault = path, late_s, None, None
        self.heard, self.known, self.asked = deque(maxlen=round((SPAN_S + 4) * 50)), {}, None
        self.worker = ThreadPoolExecutor(1, "turns")
        self.worker.submit(self._load)

    def _load(self):
        try:
            import onnxruntime
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self.model = onnxruntime.InferenceSession(str(self.path), options, providers=["CPUExecutionProvider"])
            self.model.run(None, {"input_features": np.zeros((1, 80, 800), np.float32)})
        except Exception as wrong:
            self.model, self.fault = None, type(wrong).__name__
            LOG.warning("Nobody tells by the tune whether a sentence is over (%s). The words have to do", self.fault)

    def hear(self, pcm, captured_at):
        self.heard.append((captured_at - self.late_s, pcm))

    def ask(self, began, ended):
        """Once for every last word."""
        if self.model is None or self.asked == ended:
            return
        self.asked = ended
        self.worker.submit(self._listen, [pcm for at, pcm in tuple(self.heard) if max(began - .3, ended - SPAN_S) < at < ended + AFTER_S], ended)

    def of(self, ended):
        return self.known.get(ended)

    def _listen(self, sound, ended):
        try:
            if sound:
                self.known = dict([*self.known.items()][-7:]) | {ended: self.sure(np.frombuffer(b"".join(sound), "<i2"))}
        except Exception as wrong:
            self.model, self.fault = None, type(wrong).__name__

    def sure(self, pcm):
        """As the model's own preparation does it: the last eight seconds, silence before a shorter piece, evenly loud."""
        n = round(SPAN_S * RATE)
        x = np.zeros(n, np.float32)
        x[n - len(pcm[-n:]):] = pcm[-n:]
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        mel = spectrum(x * 32768, SPAN_S)
        return float(self.model.run(None, {"input_features": mel.T[None].astype(np.float32)})[0].ravel()[0])

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["fetch"]:
        raise SystemExit(__doc__)
    print(fetched() or fetch())
