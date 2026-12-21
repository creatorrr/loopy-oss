"""Cached trailing YAMNet features for the AMI laughter experiment."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

if __package__:
    from .fit_laugh import files
    from .yam import SAMPLES, Yam
else:
    from fit_laugh import files
    from yam import SAMPLES, Yam


def level(x):
    scale = (0.05 / x.square().mean(-1, keepdim=True).clamp_min(1e-9).sqrt()).clamp(
        0.1, 32.0
    )
    return (x * scale).clamp(-1, 1)


@torch.inference_mode()
def run(args):
    net = Yam.load(args.out / "yam.pt").cuda().to(memory_format=torch.channels_last)
    for r in files(args.root)[args.rank :: args.jobs]:
        rate, pcm = wavfile.read(args.root / Path(r["url"]).name)
        assert rate == 16000
        step = 1280 if r["split"] == "train" else 3840
        t = np.arange(step, len(pcm) + 1, step)
        x = torch.from_numpy(pcm.astype(np.float32) / 32768).cuda()
        pad = torch.nn.functional.pad(x, (SAMPLES - step, 0))
        seq = pad.unfold(0, SAMPLES, step)
        z = []
        for batch in seq.split(256):
            p, h = net(level(batch))
            z.append(torch.cat((p[:, :22], h), dim=1).cpu().numpy())
        rows = np.concatenate(z)
        if not np.isfinite(rows).all() or len(rows) != len(t):
            raise ValueError("Invalid features")
        np.savez(
            args.folder / (r["name"] + ".npz"), z=rows.astype(np.float16), t=t / 16000
        )
        print(r["name"], rows.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("rank", type=int)
    p.add_argument("jobs", type=int)
    run(p.parse_args())
