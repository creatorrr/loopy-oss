"""Causal speech-act readout trained on two-second windows of Loopy's playback."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from torch import nn
from torch.nn import functional as F

from .backbones import weights
from .conversation_contract import RATE

ACTS = ("background", "yes", "no", "unsure")


def available_window(pcm, end):
    out = np.zeros(2 * RATE, np.float32)
    start = end - len(out)
    lo, hi = max(0, start), min(end, len(pcm))
    if hi > lo:
        out[lo - start : hi - start] = pcm[lo:hi]
    return out


class PlaybackEncoder(nn.Module):
    def __init__(self, device):
        super().__init__()
        from transformers import WhisperFeatureExtractor, WhisperModel

        base = weights("openai/whisper-base.en")
        self.processor = WhisperFeatureExtractor.from_pretrained(base)
        self.encoder = WhisperModel.from_pretrained(base).encoder.to(device).eval()
        self.encoder.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, windows):
        device = self.encoder.conv1.weight.device
        mel = self.processor(
            windows, sampling_rate=RATE, return_tensors="pt"
        ).input_features
        states = self.encoder(mel.to(device)).last_hidden_state[:, :100]
        return torch.stack(
            [part.mean(1) for part in states.tensor_split(8, dim=1)], dim=1
        ).flatten(1)


class CueReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.head = nn.Sequential(
            nn.Dropout(0.12),
            nn.Linear(width, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, len(ACTS)),
        )

    def forward(self, x):
        return self.head(((x - self.mean) / self.scale).clamp(-6, 6))


def audible_prefix(obs):
    wave = np.asarray(obs["own_audio"], np.float32)
    # Playback preview is supplied to the older readouts. The completion
    # detector waits until the corresponding samples are actually audible.
    preview = min(len(wave), max(0, round(float(obs.get("preview", 0)) * RATE)))
    if not preview:
        return wave
    return np.pad(wave[:-preview], (preview, 0))


def cut_features(age):
    return [float(age >= 0), min(2.0, max(0.0, age))]


def windows(roots, split, cuts=False):
    for root in roots:
        index = json.loads((root / "alignments.json").read_bytes())
        audit = root / "speech-audit.json"
        excluded = (
            set(json.loads(audit.read_bytes())["exclude"]) if audit.exists() else set()
        )
        for key, entry in sorted(index.items()):
            if key in excluded or not key.startswith(split + "/"):
                continue
            act, mark = entry["act"], entry["word_end"]
            positive = act in ACTS[1:]
            if positive and mark is None:
                continue
            rate, raw = wavfile.read(root / key)
            if rate != RATE or raw.ndim != 1:
                raise ValueError("expected 16 kHz mono")
            pcm = raw.astype(np.float32)
            if np.issubdtype(raw.dtype, np.integer):
                pcm /= np.iinfo(raw.dtype).max + 1
            # Fixed clock independent of the evaluator's landmark. Sample beyond
            # the final phoneme with true trailing silence, as the live worker does.
            scenarios = [("whole", None, act)]
            if cuts and mark is not None:
                scenarios.extend(
                    [
                        ("before", max(0, mark - 0.10), "background"),
                        ("after", min(len(pcm) / RATE, mark + 0.10), act),
                    ]
                )
            for condition, cut, role in scenarios:
                heard = pcm if cut is None else pcm[: round(cut * RATE)]
                for end in range(0, len(heard) + RATE, round(0.16 * RATE)):
                    t = end / RATE
                    threshold = 0.08 if cuts else -0.12
                    label = (
                        ACTS.index(role)
                        if role in ACTS[1:] and threshold <= t - mark <= 0.80
                        else 0
                    )
                    age = t - cut if cut is not None and t >= cut else -1.0
                    # Precut portions are identical to the full clip. Keep the
                    # whole trajectory's labels until the public cut actually occurs.
                    if condition != "whole" and age < 0:
                        continue
                    yield (
                        f"{root.name}/{key}/{condition}",
                        t,
                        mark,
                        role,
                        label,
                        available_window(heard, end),
                        age,
                    )


def extract(roots, split, out, batch, device, cuts):
    encoder = PlaybackEncoder(device)
    buf, meta, features, ages = [], [], [], []
    for name, t, mark, act, label, wave, age in windows(roots, split, cuts):
        buf.append(wave)
        ages.append(cut_features(age))
        meta.append((name, t, mark, act, label))
        if len(buf) == batch:
            features.append(encoder(buf).cpu())
            buf = []
    if buf:
        features.append(encoder(buf).cpu())
    x = torch.cat(features)
    if cuts:
        x = torch.cat([x, torch.tensor(ages, dtype=x.dtype)], dim=1)
    tmp = out.with_suffix(".partial")
    torch.save(dict(x=x, rows=meta), tmp)
    tmp.replace(out)
    print(split, len(meta), flush=True)


def operating_point(probs, rows, threshold):
    recorded = {}
    for p, (key, t, mark, act, _) in zip(probs, rows, strict=True):
        record = recorded.setdefault(key, dict(act=act, prediction=None, lag=None))
        if record["prediction"] is None:
            cls = int(np.argmax(p))
            if cls and p[cls] >= threshold:
                record.update(
                    prediction=ACTS[cls], lag=None if mark is None else t - mark
                )
    positive = [r for r in recorded.values() if r["act"] in ACTS[1:]]
    negative = [r for r in recorded.values() if r["act"] not in ACTS[1:]]
    hits = sum(
        r["act"] == r["prediction"] and -0.16 <= r["lag"] <= 1.2 for r in positive
    )
    wrong = sum(
        r["prediction"] is not None and r["prediction"] != r["act"] for r in positive
    )
    false = sum(r["prediction"] is not None for r in negative)
    return dict(
        hits=hits,
        positive=len(positive),
        wrong=wrong,
        false=false,
        negative=len(negative),
        recordings=recorded,
    )


def fit(args):
    train, val = [
        torch.load(args.work / (s + ".pt"), weights_only=True)
        for s in ("train", "validation")
    ]
    torch.manual_seed(args.seed)
    x = train["x"].to(args.device)
    y = torch.tensor([r[-1] for r in train["rows"]], device=args.device)
    v = val["x"].to(args.device)
    model = CueReadout(x.shape[1]).to(args.device)
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(0.05))
    opt = torch.optim.AdamW(model.parameters(), lr=0.00025)
    weight = torch.tensor([1.0, 3.0, 3.0, 3.0], device=args.device)
    best = None
    for epoch in range(24):
        model.train()
        for ids in torch.randperm(len(x), device=args.device).split(128):
            loss = F.cross_entropy(model(x[ids]), y[ids], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            prob = model(v).softmax(1).cpu().numpy()
        for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
            row = operating_point(prob, val["rows"], threshold)
            score = (
                row["hits"] - 2 * row["false"] - row["wrong"],
                row["hits"],
                -row["false"],
            )
            if best is None or score > best:
                best = score
                torch.save(
                    dict(
                        width=x.shape[1],
                        weights=model.state_dict(),
                        threshold=threshold,
                        cuts=args.cuts,
                    ),
                    args.work / "readout.pt",
                )
                (args.work / "validation.json").write_text(
                    json.dumps(dict(epoch=epoch, threshold=threshold, **row), indent=2)
                )
    print("validation", best)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--voices", nargs="+", type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument(
        "--cuts",
        action="store_true",
        help="Train on audible prefixes and observed playback cuts",
    )
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        cuts=args.cuts,
        version=2,
        inputs={
            str(p.resolve()): {
                k: hashlib.sha256((p / k).read_bytes()).hexdigest()
                for k in ("alignments.json", "speech-audit.json")
                if (p / k).is_file()
            }
            for p in args.voices
        },
    )
    meta = args.work / "sources.json"
    if meta.exists() and json.loads(meta.read_bytes()) != manifest:
        p.error("feature directory belongs to different sources or cue timing")
    if not meta.exists() and any(args.work.glob("*.pt")):
        p.error("use a fresh directory for an unversioned feature cache")
    meta.write_text(json.dumps(manifest, indent=2))
    for split in ("train", "validation"):
        out = args.work / (split + ".pt")
        if not out.exists():
            extract(args.voices, split, out, args.batch, args.device, args.cuts)
    fit(args)
