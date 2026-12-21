"""Streaming 20 ms features with shared finite-history state for both speakers."""

import numpy as np
from scipy.signal import lfilter

FRAME = 320
BLOCK = 5 * FRAME
BANDS = np.array([1, 3, 5, 7, 9, 12, 15, 19, 24, 30, 38, 48, 61, 77, 97, 122, 146])
# Five binary decisions and four exponentially weighted memories in front of the spectra.
MEMORY = (0.4, 2.0, 8.0, 32.0)
VAD_WIDTH = 5 + len(MEMORY)
DIM = VAD_WIDTH + 5 * (len(BANDS) + 3) + len(MEMORY)


def spectral(windows):
    """Input is integer PCM shaped [time, 2]. Each 100 ms row only uses its own samples."""
    pcm = (
        windows.reshape(-1, 5, FRAME, 2).astype(np.float32).transpose(0, 3, 1, 2)
        / 32768.0
    )
    x = pcm - np.mean(pcm, axis=-1, keepdims=True)
    p = np.abs(np.fft.rfft(x * np.hanning(FRAME).astype(np.float32), axis=-1)) ** 2
    bank = np.add.reduceat(p, BANDS, axis=-1)
    energy = np.log(np.mean(x * x, axis=-1) + 1e-11)
    # Level-relative spectral envelope and pitch-strength proxy. No full-clip normalization.
    shape = (np.log(bank + 1e-8) - np.log(p.sum(-1, keepdims=True) + 1e-7) + 4) / 4
    corr = np.fft.irfft(p, axis=-1)[..., :152]
    peak = 32 + corr[..., 32:].argmax(-1)
    strength = np.take_along_axis(corr, peak[..., None], axis=-1)[..., 0] / (
        corr[..., 0] + 1e-8
    )
    extra = np.stack(
        [(energy + 11) / 6, (peak - 75) / 45 * strength, strength], axis=-1
    )
    return np.concatenate((shape, extra), -1).reshape(len(pcm), 2, -1).astype(
        np.float32
    ), energy.mean(-1)


class History:
    """Start with an uninformative 50% occupancy and moderate background level."""

    def __init__(self):
        self.rate = np.exp(-0.1 / np.array(MEMORY))
        self.state = np.zeros((2, 2, len(MEMORY)), np.float64)
        self.state[0] = 0.5

    def update(self, audio, activity):
        feat, energy = spectral(audio)
        gates = activity.reshape(-1, 5, 2).transpose(0, 2, 1).astype(np.float32)
        now = np.stack([gates.mean(-1), (energy + 11) / 6], axis=1)
        past = []
        for i, a in enumerate(self.rate):
            out, z = lfilter(
                [1 - a], [1, -a], now, axis=0, zi=self.state[None, :, :, i] * a
            )
            self.state[:, :, i] = z[0] / a
            past.append(out)
        hist = np.stack(past, -1)
        return np.concatenate((gates, hist[:, 0], feat, hist[:, 1]), -1).astype(
            np.float32
        )


def integer_pcm(audio):
    if audio.dtype == np.int16:
        return audio
    if not np.issubdtype(audio.dtype, np.floating) or not np.isfinite(audio).all():
        raise ValueError("Expected normalized finite floats or signed int16")
    return np.rint(np.clip(audio * 32768, -32768, 32767)).astype(np.int16)


class Streaming:
    def __init__(self):
        import webrtcvad

        self.vad = [webrtcvad.Vad(2), webrtcvad.Vad(2)]
        self.memory = History()
        self.tail = np.empty((0, 2), np.int16)

    def push(self, wave):
        wave = np.asarray(wave)
        if wave.ndim != 2 or wave.shape[1] != 2:
            raise ValueError("Expected two channels")
        x = np.concatenate((self.tail, integer_pcm(wave)))
        n = len(x) // BLOCK * BLOCK
        self.tail = x[n:].copy()
        if not n:
            return np.empty((0, 2, DIM), np.float32)
        v = np.column_stack(
            [
                [
                    d.is_speech(frame.tobytes(), 16000)
                    for frame in channel[:n].reshape(-1, FRAME)
                ]
                for d, channel in zip(self.vad, x.T, strict=True)
            ]
        )
        return self.memory.update(x[:n], v)
