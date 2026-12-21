"""Fit and calibrate an ambient sound readout using disjoint ESC source folds."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.ensemble import RandomForestClassifier

from .room_sound import features

TRANSIENT = {"door_wood_knock", "clapping", "glass_breaking", "fireworks"}
CONTROL = {
    "rain",
    "vacuum_cleaner",
    "washing_machine",
    "wind",
    "pouring_water",
    "keyboard_typing",
    "laughing",
    "breathing",
    "brushing_teeth",
    "snoring",
}


def load(path):
    rate, pcm = wavfile.read(path)
    g = np.gcd(rate, 16000)
    audio = pcm.astype(np.float32) / 32768
    return resample_poly(audio, 16000 // g, rate // g) if rate != 16000 else audio


def example(pcm, kind, gain, rng, background):
    # Use the same edit and level distribution for foregrounds and controls.
    length = 4480
    env = np.convolve(np.abs(pcm), np.ones(160) / 160, mode="same")
    peak = int(np.argmax(env))
    start = np.clip(peak - 640, 0, max(0, len(pcm) - length))
    clip = pcm[start : start + length].copy()
    clip = np.pad(clip, (0, max(0, length - len(clip))))
    clip[:160] *= np.linspace(0, 1, 160)
    clip[-160:] *= np.linspace(1, 0, 160)
    clip *= gain / max(0.001, np.sqrt(np.mean(clip**2)))
    t = rng.integers(23700, 25800)
    audio = background.copy()
    audio[t : t + len(clip)] += clip
    xx = features(np.clip(audio, -1, 1))
    ends = np.arange(1, len(xx) + 1) * 640
    active = (
        (ends > t)
        & (ends < t + length + 320)
        & (xx[:, 0] > 20 * np.log10(max(0.025, gain * 0.4)))
    )
    return xx, active & kind, bool(kind)


def dataset(esc, voices, fold, rng):
    with (esc / "meta/esc50.csv").open() as f:
        entries = [
            r
            for r in csv.DictReader(f)
            if int(r["fold"]) in fold and r["category"] in TRANSIENT | CONTROL
        ]
    phase = "train" if 1 in fold else "validation" if 4 in fold else "test"
    speech = [load(p) for p in sorted((voices / phase).glob("live-session-*.wav"))]
    xs, ys, acts = [], [], []

    def background():
        a = rng.normal(0, rng.uniform(0.0005, 0.006), 32000).astype(np.float32)
        if rng.random() < 0.5:
            s = speech[rng.integers(len(speech))]
            b = rng.integers(max(1, len(s) - 32000 + 1))
            seg = s[b : b + 32000]
            a[: len(seg)] += rng.uniform(0.1, 0.75) * seg
        return a

    def add(pcm, kind, gain):
        x, y, act = example(pcm, kind, gain, rng, background())
        xs.append(x)
        ys.append(y)
        acts.append(act)

    for r in entries:
        real = load(esc / "audio" / r["filename"])
        for gain in (0.045, 0.10, 0.19):
            add(real, r["category"] in TRANSIENT, gain * rng.uniform(0.82, 1.18))
        if r["category"] in TRANSIENT:
            add(real, False, 0.007)
    for i in range(len(entries)):
        # Control for ordinary speech over the same edit and loudness range.
        add(speech[i % len(speech)], False, rng.uniform(0.035, 0.20))
        n = rng.integers(700, 2400)
        noise = rng.normal(0, 1, n) * np.exp(-np.arange(n) / rng.uniform(600, 20000))
        add(np.pad(noise, (1200, 2000)), True, rng.uniform(0.07, 0.20))
    return np.stack(xs), np.stack(ys), np.array(acts), entries


def run(esc, voices, out):
    split = [
        dataset(esc, voices, fold, np.random.default_rng(seed))
        for fold, seed in [((1, 2, 3), 711), ((4,), 341), ((5,), 535)]
    ]
    x, y, _, _ = split[0]
    X, Y = x.reshape(-1, x.shape[-1]), y.ravel()
    rng = np.random.default_rng(4)
    keep = Y | (rng.random(len(Y)) < 0.22)
    clf = RandomForestClassifier(
        n_estimators=32,
        max_depth=9,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=92,
        n_jobs=8,
    )
    clf.fit(X[keep], Y[keep])

    def events(data):
        x, y, act, _ = data
        score = clf.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:2])
        return score[:, -11:].max(1), act

    val, act = events(split[1])
    cuts = np.linspace(0.50, 0.99, 100)
    best = max(
        cuts,
        key=lambda c: (
            (val[~act] >= c).mean() <= 0.02,
            (val[act] >= c).mean() - 2 * (val[~act] >= c).mean(),
            c,
        ),
    )
    trees = [t.tree_ for t in clf.estimators_]
    width = max(t.node_count for t in trees)

    def pad(get):
        return np.stack([np.pad(get(t), (0, width - t.node_count)) for t in trees])

    np.savez_compressed(
        out,
        feature=pad(lambda t: t.feature),
        threshold=pad(lambda t: t.threshold),
        left=pad(lambda t: t.children_left),
        right=pad(lambda t: t.children_right),
        value=pad(lambda t: t.value[:, 0, 1] / t.value[:, 0, :].sum(1)),
        depth=max(t.max_depth for t in trees),
        cutoff=best,
    )
    report = {}
    for name, group in zip(("train", "validation", "test"), split, strict=True):
        s, a = events(group)
        report[name] = dict(
            positive=[int((s[a] >= best).sum()), int(a.sum())],
            false=[int((s[~a] >= best).sum()), int((~a).sum())],
            sources=sorted({r["src_file"] for r in group[3]}),
        )
    assert not set(report["train"]["sources"]) & set(report["test"]["sources"])
    out.with_suffix(".json").write_text(
        json.dumps(dict(cutoff=best, splits=report), indent=2)
    )
    for k, v in report.items():
        print(k, v["positive"], v["false"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("esc", "voices", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.esc, a.voices, a.out)
