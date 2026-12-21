"""Acoustic features and a fitted emotional-delivery readout for marked playback."""

from pathlib import Path
import numpy as np

LABELS = ("delight", "curiosity", "disappointment", "plain")


def prosody(pcm):
    # Periodicity, pitch contour, energy and spectral balance. Silence takes
    # its own mask so a microphone gain change is distinct from a pause.
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(pcm, np.float32), 640)[
        ::320
    ]
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
    spectrum = (
        abs(
            np.fft.rfft(
                (frames - frames.mean(1, keepdims=True)) * np.hanning(640), n=1024
            )
        )
        ** 2
    )
    corr = np.fft.irfft(spectrum, n=1024)
    local = corr[:, 36:205]
    maxima = (local[:, 1:-1] >= local[:, :-2]) & (local[:, 1:-1] > local[:, 2:])
    peaks = np.where(maxima, local[:, 1:-1], 0)
    period = peaks.argmax(1) + 37
    strength = peaks.max(1) / (corr[:, 0] + 1e-9)
    f0 = np.log2(16000 / period)
    voice = (strength > 0.32) & (rms > 0.006)
    level = np.maximum(-65, 20 * np.log10(rms))
    pitch0 = np.median(f0[voice]) if voice.any() else 7.4
    brightness = np.log10((spectrum[:, 128:].sum(1) + 1e-9) / (spectrum.sum(1) + 1e-8))
    features = [pitch0, voice.mean(), np.ptp(f0[voice]) if voice.any() else 0]
    for group in np.array_split(np.arange(len(rms)), 8):
        active = group[voice[group]]
        features.extend(
            (
                np.mean(level[group]),
                np.std(level[group]),
                voice[group].mean(),
                np.mean(f0[active] - pitch0) if len(active) else 0,
                np.mean(strength[group]),
                np.median(brightness[group]),
            )
        )
    return np.array(features, dtype=np.float32)


class DeliveryReadout:
    def __init__(self, path):
        with np.load(Path(path)) as f:
            self.mean, self.scale, self.coef, self.bias, self.threshold = (
                f[k] for k in ("mean", "scale", "coef", "bias", "threshold")
            )

            self.threshold = np.broadcast_to(self.threshold, (3,))
            self.guard = None
            if "guard" in f:
                self.guard = f["guard"]
                cutoff = float(f["guard_threshold"])
                self.guard_margin = np.log(cutoff / (1 - cutoff)) - float(
                    f["guard_bias"]
                )

    def classify(self, embeddings, waves):
        x = np.concatenate(
            (embeddings, np.stack([prosody(wav) for wav in waves])), axis=1
        )
        features = np.clip((x - self.mean) / self.scale, -6, 6)
        logits = features @ self.coef + self.bias
        score = np.exp(logits - logits.max(1, keepdims=True))
        prob = score / score.sum(1, keepdims=True)
        order = prob.argmax(1)
        if self.guard is not None:
            # Suppress emotional performances on uncertain partial words or
            # quoted speech even when their delivery resembles a positive cue.
            order = np.where(features @ self.guard >= self.guard_margin, order, 3)
        return [
            LABELS[k] if k < 3 and s[k] >= self.threshold[k] else None
            for k, s in zip(order, prob, strict=True)
        ]


class AffectEncoder:
    """Frozen speech-emotion encoder, pooling only audible PCM through the prefix end."""

    def __init__(self, path, device):
        from transformers import Wav2Vec2Model

        self.model = Wav2Vec2Model.from_pretrained(path).to(device).eval()
        self.device = device

    def __call__(self, waves):
        import torch

        # Shift initial padding away from the signal and exclude trailing
        # silence from pooling. This is computed entirely from observed samples.
        inputs = []
        lengths = []
        for wave in waves:
            audible = np.flatnonzero(abs(wave) > 0.008)
            seg = (
                wave[max(0, audible[0] - 320) : audible[-1] + 321]
                if len(audible)
                else np.zeros(640, np.float32)
            )
            seg = np.pad(seg, (0, max(0, 640 - len(seg))))
            lengths.append(len(seg))
            inputs.append((seg - seg.mean()) / np.sqrt(seg.var() + 1e-7))
        longest = max(lengths)
        x = torch.as_tensor(
            np.stack([np.pad(a, (0, longest - len(a))) for a in inputs]),
            device=self.device,
        )
        sizes = torch.tensor(lengths, device=self.device)
        mask = torch.arange(longest, device=self.device)[None, :] < sizes[:, None]
        with torch.inference_mode():
            y = self.model(x, attention_mask=mask.long(), output_hidden_states=True)
            n = self.model._get_feat_extract_output_lengths(sizes)
            parts = []
            for layer in (y.hidden_states[6], y.last_hidden_state):
                time = torch.arange(layer.shape[1], device=self.device)[None, :]
                for begin, end in ((0.0, 0.5), (0.5, 1.0)):
                    use = (time >= torch.floor(n[:, None] * begin)) & (
                        time < torch.ceil(n[:, None] * end)
                    )
                    parts.append(
                        (layer * use[:, :, None]).sum(1)
                        / use.sum(1, keepdim=True).clamp_min(1)
                    )
            return torch.cat(parts, dim=1)
