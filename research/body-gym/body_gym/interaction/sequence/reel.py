"""Align controls from two complete replays, render order randomized by scene."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .scenes import catalog


def selection(root, panel, include):
    if not include:
        for s in catalog(panel, root):
            yield panel, s
        return
    panels = {}
    for key in include:
        name, sep, scene = key.partition("/")
        if not sep:
            raise ValueError("Expected panel/scene")
        if name not in panels:
            panels[name] = {s.key: s for s in catalog(name, root)}
        yield name, panels[name][scene]


def quiet_end(signal, tracks):
    """Keep both complete performances, trimming only the shared static tail."""
    audio = np.flatnonzero(np.max(abs(signal).reshape(-1, 640), axis=1) > 1e-4)
    stop = int(audio[-1] + 1) if len(audio) else 0
    for trajectory in tracks:
        moving = np.flatnonzero(np.max(abs(trajectory - trajectory[-1]), axis=1) > 1e-4)
        if len(moving):
            stop = max(stop, int(moving[-1] + 2))
    return min(len(tracks[0]), stop + 12)


def assemble(
    root, folder, panel, arms, seed, *, fixed=False, include=None, compact=False
):
    rng = np.random.default_rng(seed)
    data = {}
    order = []
    audio = []
    titles = []
    for i, (name, s) in enumerate(selection(root, panel, include)):
        tracks = []
        labels = list(arms) if fixed else rng.permutation(arms).tolist()
        for arm in labels:
            file = root / name / arm / (s.key + ".npz")
            with np.load(file) as f:
                track = f["controls"][1:]
                if len(track) * 320 != len(s.pair) or not np.isfinite(track).all():
                    raise ValueError(file)
            tracks.append(track)
        first = 75 if s.role == "room" else 220 if s.role == "pause" else 0
        last = len(track)
        # Frame-accurate, equal trims. Keep the complete release up to the final 2.5 s tail.
        if compact:
            last = max(first + 1, quiet_end(s.pair, tracks))
            pad = (8, 10 + (last - first) % 2)
        else:
            pad = (10, 20 + (last - first) % 2)
        sound = np.pad(
            s.pair[first * 320 : last * 320], ((pad[0] * 320, pad[1] * 320), (0, 0))
        )
        paths = np.pad(
            np.array(tracks)[:, first:last], ((0, 0), pad, (0, 0)), mode="edge"
        )
        audio.append(sound.sum(1))
        assert paths.shape[1] * 320 == len(sound)
        data[f"levels_{i}"] = np.sqrt(np.mean(sound.reshape(-1, 640, 2) ** 2, axis=1))
        data[f"scene_{i}"] = paths
        title = s.subtitle or "Conversation"
        if name == "prefix":
            title = {
                "simple-00": "Yes",
                "simple-01": "No",
                "negation-02": "Positive answer",
                "negation-03": "Negative answer",
            }.get(s.key.rsplit("-", 1)[0], "Short opening")
        if name in ("generated-test", "generated-prospective"):
            source = s.key.split("-")[3]
            title = {
                "neutral": "A factual reply",
                "report": "Quoting another speaker",
                "adopt": "Agreeing with a speaker",
                "direct": "A direct reply",
                "oppose": "Disagreeing with a speaker",
            }.get(source, "Spoken reply")
        if name in ("audition", "encore", "answer", "forks", "finals", "curtain"):
            line = "".join(m["text"] for m in s.speaker[0][2]).strip()
            title = line if len(line) <= 50 else line[:46].rsplit(" ", 1)[0] + "..."
        if name in ("brief", "extras", "palette", "registers"):
            marks = s.speaker[0][2]
            title = "".join(m["text"] for m in marks).strip()
            if s.key.startswith("gap-"):
                title = "A pause before " + (
                    "agreement" if s.target == "nod" else "refusal"
                )
        if compact and name in (
            "audition",
            "encore",
            "answer",
            "forks",
            "finals",
            "curtain",
        ):
            # Title the setup without revealing a punchline or the last word.
            title = {
                "encore-06-0": "What happened to my shadow?",
                "encore-04-1": "The repaired telescope",
                "encore-12-0": "Found the key!",
                "answer-02-1": "Can we leave early?",
                "forks-06-0": "The trip is over  /  First ending",
                "forks-07-0": "The trip is over  /  Second ending",
                "encore-18-1": "The towels are in the top drawer.",
                "answer-11-0": "An empty nest",
                "audition-14-1": "Take the first left",
                "curtain-00-0": "Cinnamon rolls  /  First ending",
                "curtain-01-0": "Cinnamon rolls  /  Second ending",
                "curtain-17-1": "The host is happy",
                "curtain-06-0": "One word from the director",
                "curtain-22-0": "The actors are sad",
                "curtain-23-1": "The last word",
            }.get(s.key, title)
        titles.append(title)
        order.append(
            dict(
                scene=i + 1,
                id=s.key,
                panel=name,
                X=labels[0],
                Y=labels[1],
                seconds=len(sound) / 16000,
                lead_s=(pad[0] - first) / 50,
                identical=bool(np.array_equal(paths[0], paths[1])),
            )
        )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "key.json").write_text(json.dumps(order, indent=2))
    np.savez_compressed(folder / "scenes.npz", titles=titles, **data)
    x = np.concatenate(audio)
    wavfile.write(
        folder / "review.wav", 16000, np.int16(np.clip(x * 0.90, -1, 1) * 32767)
    )
    print(folder, len(x) / 16000, "seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder")
    p.add_argument("arms", nargs=2)
    p.add_argument("--seed", type=int, default=3791)
    p.add_argument("--panel", default="review")
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--compact", action="store_true")
    p.add_argument("--include", nargs="+")
    a = p.parse_args()
    assemble(
        a.root,
        a.root / a.folder,
        a.panel,
        a.arms,
        a.seed,
        fixed=a.fixed,
        include=a.include,
        compact=a.compact,
    )
