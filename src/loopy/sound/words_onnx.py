"""The quick words on any computer: ``words_worker`` with onnxruntime in place of MLX. The same model, asked and answering in the same way.

    python -I -u words_onnx.py MODEL_FOLDER

The folder holds ``encoder.onnx`` and ``pieces.onnx``, which ``tools/dev/onnx/words.py`` makes from NVIDIA's own weights, and ``tokens.txt``, the model's
pieces. None of them is supplied. It needs onnxruntime and numpy, no Apple silicon and no graphics card.
"""

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # else numpy's threads turn round and round on the cores that onnxruntime works on

import numpy as np  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))  # which ``-I`` leaves out. Last, so that nothing here stands before a library

import words_worker

THREADS = 4


class Mel:
    """The log-mel spectrum that the model was taught with, as the sound comes in: 128 bands of 25 ms, every 10 ms, not levelled."""

    HOP, FFT, WIDE = 160, 512, 400

    def __init__(self):
        self.window = np.zeros(self.FFT, np.float32)
        self.window[56:456] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.WIDE) / (self.WIDE - 1))
        step, log = 200 / 3, math.log(6.4) / 27  # Slaney's scale: even up to 1000 Hz, then by a constant factor
        bend = 1000 / step
        edge = np.linspace(0, bend + math.log(8) / log, 130)
        edge = np.where(edge < bend, edge * step, 1000 * np.exp(log * (edge - bend)))
        low, mid, high, at = edge[:-2], edge[1:-1], edge[2:], np.linspace(0, 8000, 257)[:, None]
        bands = np.maximum(0, np.minimum((at - low) / (mid - low), (high - at) / (high - mid))) * 2 / (high - low)
        self.bands = bands.astype(np.float32)
        self.sound, self.before = np.zeros(self.FFT // 2, np.float32), np.float32(0)

    def push(self, sound):
        """Takes samples from -1 to 1 and returns every row of 128 that they complete."""
        sound = np.asarray(sound, np.float32)
        if len(sound):
            self.sound = np.concatenate([self.sound, sound - np.float32(0.97) * np.concatenate([[self.before], sound[:-1]])])
            self.before = sound[-1]
        n = max(0, (len(self.sound) - self.FFT) // self.HOP + 1)
        if not n:
            return np.zeros((0, 128), np.float32)
        rows = np.lib.stride_tricks.sliding_window_view(self.sound, self.FFT)[: n * self.HOP : self.HOP]
        power = (np.abs(np.fft.rfft(rows * self.window)) ** 2).astype(np.float32)
        self.sound = self.sound[n * self.HOP :]
        return np.log(power @ self.bands + np.float32(2**-24))


class Reader(words_worker.Reader):
    """The keys and values of the last 70 looks are kept and not worked out again, as MLX does, so that a processor keeps up. New ones are written over the oldest."""

    KEPT = 70  # looks
    BEHIND = 9  # rows of the spectrum before a look that it needs too

    def __init__(self, folder, name=words_worker.Reader.NAME, *, threads=None, encoder="encoder.onnx"):
        import onnxruntime as ort

        def net(file, n):
            how = ort.SessionOptions()
            how.intra_op_num_threads, how.log_severity_level = n, 3
            how.add_session_config_entry("session.intra_op.allow_spinning", "0")  # a thread that waits by turning round and round takes the time of her eyes and ears
            return ort.InferenceSession(str(Path(folder) / file), how, providers=["CPUExecutionProvider"])

        self.net = net(encoder, threads or max(1, min(THREADS, (os.cpu_count() or 2) // 2)))
        self.next = net("pieces.onnx", 1)
        lines = (Path(folder) / "tokens.txt").read_text("utf-8").splitlines()
        self.pieces = [line.rsplit(" ", 1)[0] for line in lines[:-1]]  # the last one is the blank
        self.blank = len(self.pieces)
        self.names, self.boost = [self._spell("\u2581" + n) for n in words_worker.NAMES], name
        self.inside = np.array([p.isalnum() for p in self.pieces] + [False])
        self.begin()

    def begin(self):
        """As if nothing had ever been heard."""
        self.ear, self.mel, self.frame = Mel(), np.zeros((0, 128), np.float32), 0
        self.old = 0  # rows at the front of ``mel`` that were read before
        self.keys, self.values = np.zeros((2, 24, 8, self.KEPT, 128), np.float32)
        self.tail = np.zeros((24, 1024, 8), np.float32)
        self.forget()

    def forget(self):
        super().forget()
        self.last, self.hidden = self.blank, (np.zeros((2, 1, 640), np.float32),) * 2

    def read(self, sound):
        """Samples from -1 to 1, any number. Returns how many looks were taken."""
        self.mel, looks = np.concatenate([self.mel, self.ear.push(sound)]), 0
        while True:
            new = len(self.mel) - self.old
            n = min(self.MOST, (new + 7) // 8 if not self.frame else new // 8)  # the first look of all has one row, every other eight
            if n < 1:
                return looks
            end = self.old + (8 * n if self.frame else 8 * n - 7)
            skip = (end - 1) // 8 + 1 - n  # looks before these, which the rows behind give once more
            full = min(self.frame, self.KEPT)
            ages = (self.frame - 1 - np.arange(full)) % self.KEPT + 1  # how many looks ago each place was written
            seen, keys, values, self.tail = self.net.run(
                None, dict(mel=self.mel[None, :end], skip=np.array([skip]), ages=ages, keys=self.keys[:, :, :full], values=self.values[:, :, :full], tail=self.tail)
            )
            oldest = (self.frame + np.arange(n)) % self.KEPT
            self.keys[:, :, oldest], self.values[:, :, oldest] = keys, values
            self.old = min(self.BEHIND, end)
            self.mel = self.mel[end - self.old :]
            for one in seen:
                self._write(one[None])
                self.frame += 1
            looks += n

    def _write(self, seen):
        for _ in range(10):
            odds, h, c = self.next.run(None, dict(seen=seen, piece=np.array([self.last]), h=self.hidden[0], c=self.hidden[1]))
            piece = self._pick(odds[0])
            if piece is None:
                break
            self.said.append((piece, self.frame))
            self.last, self.hidden = piece, (h, c)


if __name__ == "__main__":
    words_worker.main(Reader)
