"""Recognize short, salient room sounds from the observed two-second mono window."""

import numpy as np


def features(audio):
    # Each 40 ms row uses only audio up to the end of that row.
    x = np.asarray(audio, np.float32).reshape(-1, 640)
    blocks = x.reshape(len(x), 4, 160)
    sub = np.sqrt(np.mean(blocks**2, axis=2) + 1e-10)
    peak = np.max(sub, axis=1)
    db = 20 * np.log10(peak)
    power = abs(np.fft.rfft(x * np.hanning(640), axis=1)) ** 2 + 1e-10
    total = power.sum(1)
    previous = np.pad(db, (10, 0), mode="edge")
    history = np.lib.stride_tricks.sliding_window_view(previous, 11)
    columns = [
        db,
        db - history[:, :-1].mean(1),
        db - history[:, :7].max(1),
        20 * np.log10(sub.min(1)) - db,
        np.max(abs(x), axis=1) / (peak + 1e-5),
        np.mean(np.signbit(x[:, 1:]) != np.signbit(x[:, :-1]), axis=1),
        np.log(power).mean(1) - np.log(total / power.shape[1]),
    ]
    for lo, hi in ((1, 10), (10, 32), (32, 80), (80, 160), (160, 321)):
        columns.append(np.log(power[:, lo:hi].sum(1) / total + 1e-8))
    return np.stack(columns, axis=-1).astype(np.float32)


class RoomSound:
    def __init__(self, path):
        self.proposed = None
        with np.load(path) as f:
            self.feature, self.threshold, self.left, self.right, self.value = (
                f[k] for k in ("feature", "threshold", "left", "right", "value")
            )
            self.cutoff = float(f["cutoff"])
            self.depth = int(f["depth"])

    def probabilities(self, audio):
        x = features(audio)
        t = np.arange(len(self.feature))[:, None]
        nodes = np.zeros((len(t), len(x)), dtype=np.int32)
        ix = np.arange(len(x))[None, :]
        for _ in range(self.depth):
            col = self.feature[t, nodes]
            nxt = np.where(
                x[ix, col] <= self.threshold[t, nodes],
                self.left[t, nodes],
                self.right[t, nodes],
            )
            nodes = np.where(col < 0, nodes, nxt)
        return self.value[t, nodes].mean(0)

    def cue(self, audio):
        p = self.probabilities(audio)
        # One event can occupy multiple adjacent frames. A second onset is
        # a habituation cue only after a quiet gap separates it from the first.
        hits = np.flatnonzero(p >= self.cutoff)
        if not len(hits) or hits[-1] < len(p) - 11:
            return None
        starts = hits[np.r_[True, np.diff(hits) > 6]]
        if starts[-1] < len(p) - 11:
            return None
        return "ear" if len(starts) > 1 else "startle"


def reaction(bank, obs, kind, held):
    from .actions import empty_action
    from .conversation_contract import AXES

    if held:
        kind = "ear"
    a = bank.action(kind, obs)
    if not a["count"]:
        return a
    if kind == "ear":
        # An acknowledgement of a repeated sound retains the measured gaze.
        ears = [AXES.index("right_antenna_deg"), AXES.index("left_antenna_deg")]
        mask = np.zeros(9, np.int8)
        mask[ears] = 1
        a["axes"] *= mask
        a["target"] *= a["axes"]
        if not a["axes"][: a["count"]].any(axis=1).all():
            return empty_action(9)
    if obs["remaining"][0] > 0.06:
        prev = obs["plan"]
        if held or (
            prev["count"] == a["count"]
            and np.array_equal(prev["axes"], a["axes"])
            and np.allclose(prev["target"], a["target"], atol=0.005)
        ):
            return empty_action(9)
    return a
