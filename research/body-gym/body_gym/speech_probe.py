"""Validation-only frozen-feature probe of speech acts under identical visual and body context."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from .conversation import RATE, sound_window
from .policy import Policy
from .speech_bank import ACTS


def run(args):
    index = json.loads((args.voices / "alignments.json").read_text())
    excluded = set(
        json.loads((args.voices / "speech-audit.json").read_text())["exclude"]
    )
    with np.load(args.observation) as f:
        base = json.loads(str(f["metadata"]))
        base.update(rgb=f["rgb"], audio=np.zeros(2 * RATE, np.float32))
    policy = Policy("cuda", args.checkpoint).eval()
    splits = {}
    for split in ("train", "validation"):
        batch, features, labels = [], [], []
        for name, row in sorted(index.items()):
            if (
                "session" not in row
                or name in excluded
                or not name.startswith(split + "/")
            ):
                continue
            sr, pcm = wavfile.read(args.voices / name)
            end = (row["word_end"] or len(pcm) / sr) + args.offset
            obs = dict(
                base,
                own_audio=sound_window(pcm.astype(np.float32) / 32768, round(end * sr)),
            )
            batch.append(obs)
            labels.append(ACTS.index(row["act"]))
            if len(batch) == args.batch:
                with torch.no_grad():
                    features.extend(
                        policy.conversation_features(batch).float().cpu().numpy()
                    )
                batch = []
        if batch:
            with torch.no_grad():
                features.extend(
                    policy.conversation_features(batch).float().cpu().numpy()
                )
        splits[split] = np.stack(features), np.asarray(labels)
    x, y = splits["train"]
    v, vy = splits["validation"]
    mean = x.mean(0)

    def normalize(a):
        a = a - mean
        return a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)

    x, v = normalize(x), normalize(v)
    pred = (
        v @ x.T @ np.linalg.solve(x @ x.T + 0.1 * np.eye(len(x)), np.eye(len(ACTS))[y])
    ).argmax(-1)
    matrix = np.zeros((len(ACTS), len(ACTS)), int)
    np.add.at(matrix, (vy, pred), 1)
    args.out.write_text(
        json.dumps(
            dict(
                classes=ACTS,
                confusion=matrix.tolist(),
                correct=int((pred == vy).sum()),
                total=len(vy),
                training=len(y),
                offset_seconds=args.offset,
                landmark="Evaluator-selected prefix, with identical non-speech inputs.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "voices", "observation", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument(
        "--offset",
        type=float,
        default=0.12,
        help="Seconds from the evaluator's acoustic landmark",
    )
    run(p.parse_args())
