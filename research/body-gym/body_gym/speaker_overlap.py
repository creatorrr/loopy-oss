"""Distinguish a second voice from playback leaking into the room microphone."""

import numpy as np
from scipy.signal import correlate


def _explained_energy(reference, signal):
    window = len(signal)
    square_sum = np.r_[0., np.cumsum(reference.astype(float) ** 2)]
    power = np.maximum(square_sum[window:] - square_sum[:-window], 0.)
    correlation = correlate(reference, signal, mode="valid", method="fft")
    return float(np.max(correlation ** 2 / (power + 1e-8)))

def overlap_features(room, playback):
    # Both histories end at the observation clock, after removing playback preview.
    # Compare the loudest 80 ms of the last 200 ms with up to 240 ms of echo delay.
    room = np.pad(np.asarray(room, np.float32)[-3200:], (3200, 0))[-3200:]
    own = np.pad(np.asarray(playback, np.float32)[-7040:], (7040, 0))[-7040:]
    frames = np.lib.stride_tricks.sliding_window_view(room, 1280)[::320]
    energy = (frames * frames).mean(axis=1)
    peak_frame = int(energy.argmax())
    signal = frames[peak_frame] - frames[peak_frame].mean()
    start = peak_frame * 320
    reference = own[start : start + 3840 + len(signal)]
    signal_power = float(signal @ signal)
    explained = _explained_energy(reference, signal)
    similarity = np.sqrt(np.clip(explained / (signal_power + 1e-8), 0., 1.))
    # The microphone and playback clocks can shift a few samples across packets.
    # Compare each 20 ms packet separately as well as comparing the full window.
    packet_energy = 0.
    for i in range(0, len(signal), 320):
        packet_energy += _explained_energy(reference[i:i + 4160], signal[i:i + 320])
    unexplained = np.clip(1. - packet_energy / (signal_power + 1e-8), 0., 1.)
    rms = np.sqrt(signal_power / len(signal))
    spectrum = abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2 + 1e-12
    band = spectrum[6:480]
    flatness = np.exp(np.log(band).mean()) / band.mean()
    ac = correlate(signal, signal, mode="full", method="fft")[len(signal)-1:]
    periodicity = ac[38:240].max() / max(signal_power, 1e-8)
    envelope = np.sqrt(energy)
    return np.array([
        np.log(rms + 1e-6), similarity, np.log(rms * np.sqrt(max(0., 1 - similarity**2)) + 1e-6),
        flatness, periodicity, np.std(envelope) / (envelope.mean() + 1e-6),
        np.log(unexplained + 1e-4),
    ])


class SpeakerOverlap:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as model:
            self.weights = model["weights"]
            self.bias = float(model["bias"].item())
        if self.weights.shape not in ((6,), (7,)) or not np.isfinite(self.weights).all() or not np.isfinite(self.bias):
            raise ValueError("Invalid simultaneous speaker readout")

    def present(self, observation):
        valid, speech, _, age = observation.get("sound_direction", (0, 0, 0, 0))
        if not valid or not speech or age > 1:
            return False
        from .streaming_speech import audible_prefix

        features = overlap_features(observation["audio"], audible_prefix(observation))
        return bool(features[:len(self.weights)] @ self.weights + self.bias >= 0)
