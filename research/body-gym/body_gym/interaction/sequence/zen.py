"""Evaluate a pretrained laughter localizer using trailing PCM at 240 ms cadence.

Each request is independently zero-padded on the right. No future samples are
available. Window selection and event thresholds are fitted on development only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

if __package__:
    from .fit_laugh import files
    from .score_laugh import evaluate
else:
    from fit_laugh import files
    from score_laugh import evaluate

WIDTH = 64000
FRAME = 2560
STEP = 3840
REPO = "zencastr/laughter-detection"
REVISION = "849623f8338341d7e07be00a487337e0086ec14d"


def session(folder, gpu=False):
    if gpu:
        pass
    import onnxruntime as rt

    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1 if gpu else 3
    opts.inter_op_num_threads = 1
    provider = "CUDAExecutionProvider" if gpu else "CPUExecutionProvider"
    file = folder / ("model_fp16.onnx" if gpu else "model.onnx")
    sess = rt.InferenceSession(str(file), sess_options=opts, providers=[provider])
    if sess.get_providers()[0] != provider:
        raise RuntimeError(provider)
    return sess


def probabilities(sess, wave, frames):
    if frames < 1 or frames > 24 or wave.ndim != 2 or wave.shape[1] != FRAME * frames:
        raise ValueError("Bad window")
    feed = dict(
        waveform=np.pad(
            wave.astype(np.float32, copy=False), ((0, 0), (0, WIDTH - frames * FRAME))
        ),
        n_valid=np.full(len(wave), frames * FRAME, np.int64),
    )
    p = sess.run(["frame_probs"], feed)[0][:, :frames]
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite evidence")
    return p


def query(sess, x, frames, tail):
    n = frames * FRAME
    wave = np.pad(x[-n:], (max(0, n - len(x)), 0))
    return float(probabilities(sess, wave[None], frames)[0, -tail:].mean())


def predictions(sess, path, info, n):
    sr, w = wavfile.read(path / Path(info["url"]).name)
    if sr != 16000 or w.ndim != 1:
        raise ValueError("Expected 16 kHz mono")
    ix = np.arange(STEP, len(w) + 1, STEP)
    samples = n * FRAME
    clips = np.lib.stride_tricks.sliding_window_view(
        np.pad(w.astype(np.float32) / 32768, (samples - STEP, 0)), samples
    )[::STEP]
    p = np.vstack(
        [probabilities(sess, clips[i : i + 96], n) for i in range(0, len(clips), 96)]
    )
    assert len(p) == len(ix)
    return info["name"], len(w) / sr, info["intervals"], ix / sr, p


def run(args):
    folder = args.out
    sess = session(folder, True)
    grid = []
    if args.split == "dev":
        lengths = [5, 10, 24]
        tails = [1, 2, 3]
        choices = [
            0.05,
            0.1,
            0.15,
            0.2,
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.5,
            0.55,
            0.6,
            0.65,
            0.7,
            0.75,
            0.8,
            0.85,
            0.875,
            0.9,
            0.925,
            0.95,
            0.975,
            0.99,
            0.995,
            0.999,
        ]
    else:
        lock = json.loads((folder / "dev.json").read_bytes())["selected"]
        lengths = [lock["frames"]]
        tails = [lock["tail"]]
        choices = [lock["cutoff"]]
    for n in lengths:
        rows = [
            predictions(sess, args.root, r, n) for r in files(args.root, args.split)
        ]
        for tail in tails:
            records = [(k, d, i, t, p[:, -tail:].mean(-1)) for k, d, i, t, p in rows]
            for threshold in choices:
                grid.append(dict(frames=n, tail=tail, **evaluate(records, threshold)))
        print(n, len(grid), flush=True)
    valid = [r for r in grid if r["false_per_10min"] <= 1 and r["precision"] >= 0.8]
    best = max(
        valid or grid,
        key=lambda r: (
            (r["timely_long"], r["timely"], r["precision"])
            if valid
            else (r["precision"], r["timely"])
        ),
    )
    result = dict(
        passed=bool(valid), selected=best, grid=grid if args.split == "dev" else []
    )
    (folder / (args.split + ".json")).write_text(json.dumps(result, indent=2))
    print(args.split, {k: v for k, v in best.items() if k != "per_meeting"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=("dev", "test"))
    run(p.parse_args())
