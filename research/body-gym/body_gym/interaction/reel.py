"""Prepare randomized comparison pairs locally with the original audible clocks."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from loopy.motion.body import Pose

from .evaluate import stream, trace
from .panel import NEUTRAL, audio, cases
from .probes import JOKE, branch_audio
from .runtime import Trial

# Fixed scenes include negative controls and unchanged trials.
SCENES = [
    ("own-28-0-direct-delight", "Delivery", "ordinary"),
    ("listen-2", "Listening", "ordinary"),
    ("own-31-0-direct-curiosity", "Question", "ordinary"),
    ("listen-0", "Listening", "ordinary"),
    (JOKE, "After a punchline", "silence"),
    ("own-28-0-oppose-disappointment", "Two voices", "overlap"),
    ("listen-1", "Listening", "ordinary"),
    (JOKE, "After a punchline", "laughter"),
    ("own-28-0-direct-curiosity", "Interruption", "cancel"),
]


def place(track, t, controls):
    start = round(t * 50)
    ix = np.clip(np.arange(len(track) - start), 0, len(controls) - 1)
    track[start:] = controls[ix]


def assemble(out):
    rng = np.random.default_rng(731)
    data = {}
    answers = []
    captions = []
    pcm = []
    catalog = list(cases())
    index = {c["id"]: i for i, c in enumerate(catalog)}
    room = [audio(c)[round(c["on"] * 16000) :] for c in catalog if c["role"] == "room"]
    audit = json.loads((out / "audit.json").read_text())
    worker = {
        r["id"]: r["history"]
        for r in map(json.loads, (out / "worker.jsonl").read_text().splitlines())
    }
    probes = json.loads((out / "probes.json").read_text())

    def controls(key, arm):
        return np.load(out / "traces" / (key + "-" + arm + ".npz"))["controls"]

    rest = controls(JOKE, "v62")[0]
    for i, (key, title, mode) in enumerate(SCENES):
        idx = index[key]
        c = catalog[idx]
        r = audit[idx]
        assert r["id"] == key
        t = r["start"]
        if key == JOKE:
            pair = branch_audio(out, c, mode == "laughter")
        else:
            pair = stream(c, audio(c))
        if mode in ("overlap", "cancel"):
            sample = room[idx % len(room)]
            if mode == "overlap":
                probe = next(p for p in probes["overlap"] if p["id"] == key)
                assert probe["now"] == t
                insert = round((t - 0.6) * 16000)
            else:
                insert = round((t + 0.24) * 16000)
            n = min(len(sample), len(pair) - insert)
            pair[insert : insert + n, 0] = sample[:n]
        duration = (
            round(
                max(len(pair) / 16000, t + 2.3 if r["arms"]["v62"]["started"] else 0)
                * 25
            )
            * 2
        )
        tracks = np.tile(rest, (2, duration, 1))
        order = rng.permutation(["v62", "AB"]).tolist()
        for j, arm in enumerate(order):
            if not r["arms"][arm]["started"]:
                continue
            if mode in ("cancel", "overlap"):
                if mode == "overlap" and (
                    not probe["action"]["count"]
                    or arm == "AB"
                    and probe["decision"] != "pass"
                ):
                    continue
                a = probe["action"] if mode == "overlap" else worker[key][-1]["action"]
                path, b, _ = Trial(out / "trial", arm).proposal(
                    a, Pose(*NEUTRAL), Pose(*NEUTRAL)
                )
                _, ctrl = trace(path, b, cut=12 if mode == "cancel" else None)
            else:
                ctrl = controls(key, arm)
            place(tracks[j], t, ctrl)
            if key == JOKE:
                item = probes["branches"][mode][-1]
                if item.get(arm) == "started":
                    place(tracks[j], item["t"], controls(mode, arm))
        # Same fixed lead-in and separation in each pair. Preserve onset relative to the waveform.
        start = 80 if c["role"] == "room" else 0
        tracks = np.pad(tracks[:, start:], ((0, 0), (12, 24), (0, 0)), mode="edge")
        pair = np.pad(
            pair[: duration * 320], ((0, max(0, duration * 320 - len(pair))), (0, 0))
        )
        sound = np.pad(pair[start * 320 :], ((12 * 320, 24 * 320), (0, 0)))
        assert len(sound) == tracks.shape[1] * 320
        pcm.append(sound.sum(1))
        data["scene_" + str(i)] = tracks
        levels = np.sqrt(np.mean(sound.reshape(-1, 640, 2) ** 2, axis=1))
        data["levels_" + str(i)] = levels
        captions.append(title)
        answers.append(
            dict(
                scene=i + 1,
                title=title,
                id=key,
                mode=mode,
                X=order[0],
                Y=order[1],
                identical=bool(np.allclose(tracks[0], tracks[1], atol=1e-6)),
            )
        )
    np.savez_compressed(out / "scenes.npz", titles=np.asarray(captions), **data)
    (out / "review-key.json").write_text(json.dumps(answers, indent=2))
    x = np.concatenate(pcm)
    wavfile.write(out / "review.wav", 16000, np.int16(np.clip(x * 0.90, -1, 1) * 32767))
    print(len(x) / 16000, "seconds")


if __name__ == "__main__":
    assemble(Path(sys.argv[1]))
