"""The learned judgment: a small causal network that decides 12.5 times a second, with Gemma as slow context.

It hears the 50 Hz features, sees the tracks and knows what the body is doing. Gemma's reading of the
pictures, sound and words arrives late and may be missing, so it is an input with an age and never a gate.
Trained against sets of acceptable reactions from ``rules.py``. Runs on the CPU in plain numpy when deployed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contract import EVENT_KINDS, MAX_TRACKS, MOODS, MOTION_EVERY, PHASES, SKILLS

HEAR = 44  # hearing.FEATURES
TRACK = 20
SELF = 40
SLOW = 256  # Gemma's vector after a fixed projection
ABOUT = MAX_TRACKS + 4  # track slots, sound, speaker, self, nothing
SOUND, SPEAKER, ME, NOTHING = range(MAX_TRACKS, MAX_TRACKS + 4)
KINDS = tuple(EVENT_KINDS) + ("music",)
HEADS = dict(phase=len(PHASES), skill=len(SKILLS), about=ABOUT, mood=len(MOODS), kind=len(KINDS), size=2, tempo=2, hold=1)
WIDTH = 256
LEAST = 0.03  # smallest spread of a gesture's size or tempo


@dataclass
class Batch:
    """(B, T, ...) float32 arrays on the 12.5 Hz clock, with labels where the rules gave an answer."""

    hear: np.ndarray  # B, T, 4 * HEAR
    tracks: np.ndarray  # B, T, MAX_TRACKS, TRACK
    me: np.ndarray  # B, T, SELF
    slow: np.ndarray  # B, T, SLOW + 2 (age, present)
    accept: np.ndarray  # B, T, K, 4 ints: phase, skill, about, mood; -1 pads
    weight: np.ndarray  # B, T, K
    shape: np.ndarray  # B, T, K, 3: size, tempo, hold
    forbid: np.ndarray  # B, T, skills, bool
    kind: np.ndarray  # B, T int: what the evidence is, -1 when nothing is evident
    use: np.ndarray  # B, T: how much this tick counts


def network():
    import torch
    from torch import nn

    class Mind(nn.Module):
        def __init__(self):
            super().__init__()
            self.hear = nn.Sequential(nn.Linear(4 * HEAR, 192), nn.SiLU(), nn.Linear(192, 128))
            self.track = nn.Sequential(nn.Linear(TRACK, 96), nn.SiLU(), nn.Linear(96, 96))
            self.me = nn.Sequential(nn.Linear(SELF, 64), nn.SiLU())
            self.slow = nn.Sequential(nn.Linear(SLOW + 2, 128), nn.SiLU())
            self.mix = nn.Linear(128 + 96 + 64 + 128, WIDTH)
            self.memory = nn.GRU(WIDTH, WIDTH, 2, batch_first=True)
            self.ask = nn.Linear(WIDTH, 96)
            self.other = nn.Linear(WIDTH, ABOUT - MAX_TRACKS)
            self.out = nn.ModuleDict({k: nn.Linear(2 * WIDTH, n) for k, n in HEADS.items() if k != "about"})
            for name in ("size", "tempo"):  # begin with a plausible spread of about 0.15
                nn.init.constant_(self.out[name].bias[1], -2.0)

        def forward(self, hear, tracks, me, slow, state=None):
            each = self.track(tracks) * tracks[..., :1]  # the first number says whether the slot is filled
            seen = each.amax(-2)
            x = torch.cat([self.hear(hear), seen, self.me(me), self.slow(slow)], -1)
            x = nn.functional.silu(self.mix(x))
            h, state = self.memory(x, state)
            both = torch.cat([h, x], -1)
            out = {k: head(both) for k, head in self.out.items()}
            slots = (each * self.ask(h).unsqueeze(-2)).sum(-1) / math.sqrt(96)
            out["about"] = torch.cat([slots.masked_fill(tracks[..., 0] < 0.5, -1e4), self.other(h)], -1)
            return out, state

    return Mind()


def loss(out, b, *, forbid_weight=0.5):
    """Any acceptable answer is right, and the mix of answers should match the rules' weights.

    Rewarding only the total mass on the set would let one answer win every time, which reads as a tic.
    """
    import torch
    from torch.nn import functional as F

    logp = {k: F.log_softmax(out[k].float(), -1) for k in ("phase", "skill", "about", "mood")}
    keep = b["accept"][..., 0] >= 0
    pick = b["accept"].clamp_min(0)
    parts = [logp[k].gather(-1, pick[..., i]) for i, k in enumerate(("phase", "skill", "about", "mood"))]
    # A wait or a carry-on has no target or mood worth learning from.
    moving = ((pick[..., 0] == PHASES.index("start")) | (pick[..., 0] == PHASES.index("revise"))).float()
    joint = parts[0] + parts[1] + moving * (parts[2] + 0.3 * parts[3])
    prior = torch.log(b["weight"].clamp_min(1e-4))
    share = b["weight"] * keep / (b["weight"] * keep).sum(-1, keepdim=True).clamp_min(1e-6)
    mass = 0.7 * (share * joint).sum(-1) + 0.3 * torch.logsumexp(joint.masked_fill(~keep, -1e4), -1)
    answered = keep.any(-1) & (b["use"] > 0)
    use = b["use"] * answered
    total = -(mass * use).sum() / use.sum().clamp_min(1)
    # The size and tempo of a movement are judged only for the answer it most resembles.
    best = (joint + prior).masked_fill(~keep, -1e4).argmax(-1, keepdim=True)
    want = b["shape"].gather(-2, best.unsqueeze(-1).expand(*best.shape, 3)).squeeze(-2)
    is_start = moving.gather(-1, best).squeeze(-1) * use
    # Size and tempo are learned as a middle and a spread. A middle alone would make every gesture medium.
    pair = torch.stack([out["size"], out["tempo"]], -2).float()
    middle, spread = pair[..., 0].sigmoid(), F.softplus(pair[..., 1]) + LEAST
    # Weighted by the spread it states (beta-NLL), so near certainty does not drown the choice of what to do.
    apart = (spread.detach() ** 2 * (0.5 * ((want[..., :2] - middle) / spread) ** 2 + spread.log())).sum(-1)
    hold = F.smooth_l1_loss(out["hold"][..., 0].float().sigmoid(), (want[..., 2] / 8).clamp(0, 1), reduction="none")
    shape = ((apart + hold) * is_start).sum() / is_start.sum().clamp_min(1)
    wrong = (logp["skill"].exp() * b["forbid"]).sum(-1)
    wrong = -(torch.log1p(-wrong.clamp(max=0.999)) * use).sum() / use.sum().clamp_min(1)
    named = b["kind"] >= 0
    kind = F.cross_entropy(out["kind"][named].float(), b["kind"][named].long()) if named.any() else 0.0 * total
    parts = dict(answer=total, shape=shape, wrong=wrong, kind=kind)
    return total + 2 * shape + forbid_weight * wrong + 0.3 * kind, {k: float(v.detach()) for k, v in parts.items()}


def export(model, path: Path):
    np.savez_compressed(path, **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()})


class Runner:
    """The same network without torch, one step at a time. A test holds the two equal."""

    def __init__(self, path: Path):
        with np.load(path) as f:
            self.w = {k: f[k] for k in f.files}
        self.reset()

    def reset(self):
        self.h = np.zeros((2, WIDTH), np.float32)

    def _lin(self, name, x):
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    @staticmethod
    def _silu(x):
        return x / (1 + np.exp(-np.clip(x, -60, 60)))

    def _gru(self, layer, x):
        w, h = self.w, self.h[layer]
        a = w[f"memory.weight_ih_l{layer}"] @ x + w[f"memory.bias_ih_l{layer}"]
        b = w[f"memory.weight_hh_l{layer}"] @ h + w[f"memory.bias_hh_l{layer}"]
        (ar, az, an), (br, bz, bn) = np.split(a, 3), np.split(b, 3)
        r, z = 1 / (1 + np.exp(-(ar + br))), 1 / (1 + np.exp(-(az + bz)))
        self.h[layer] = (1 - z) * np.tanh(an + r * bn) + z * h
        return self.h[layer]

    def step(self, hear, tracks, me, slow) -> dict:
        s = self._silu
        each = self._lin("track.2", s(self._lin("track.0", tracks))) * tracks[:, :1]
        x = np.concatenate([self._lin("hear.2", s(self._lin("hear.0", hear))), each.max(0),
                            s(self._lin("me.0", me)), s(self._lin("slow.0", slow))])
        x = s(self._lin("mix", x))
        h = self._gru(1, self._gru(0, x))
        both = np.concatenate([h, x])
        out = {k: self._lin(f"out.{k}", both) for k in HEADS if k != "about"}
        slots = each @ self._lin("ask", h) / math.sqrt(96)
        out["about"] = np.concatenate([np.where(tracks[:, 0] < 0.5, -1e4, slots), self._lin("other", h)])
        return out


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


class Decider:
    """Turns the network's opinions into one steady decision. Sampling is seeded so replays agree.

    The rules decide once per opportunity, also when they would move only half of the time. Asking for even odds
    on every tick instead would never let Loopy do anything for its own pleasure. So one bar is drawn for each
    opportunity and stands until the next: a sudden rise of the wish to move, or ``EVERY`` ticks of the same.
    """

    EVERY = 50  # ticks, the four seconds after which the rules ask a quiet moment again
    RISE = 0.25

    def __init__(self, *, start=0.5, seed=0, warmth=0.7):
        self.start, self.warmth, self.rng = start, warmth, np.random.default_rng(seed)
        self.bar, self.least, self.ticks = start, 1.0, self.EVERY

    def _wants(self, go):
        self.ticks += 1
        if self.ticks > self.EVERY or go > self.least + self.RISE:
            self.bar, self.least, self.ticks = min(self.start, float(self.rng.random())), go, 0
        self.least = min(self.least, go)
        if go < self.bar:
            return False
        self.bar = self.start  # this opportunity has been taken
        return True

    def _pick(self, scores, never=()):
        """One of the good answers, in proportion. Never a long shot."""
        p = softmax(np.asarray(scores, float) / self.warmth)
        p[list(never)] = 0
        p[p < 0.25 * p.max()] = 0
        return int(self.rng.choice(len(p), p=p / p.sum()))

    def _amount(self, pair):
        middle, spread = 1 / (1 + np.exp(-pair[0])), np.logaddexp(0, pair[1]) + LEAST
        return float(np.clip(middle + np.clip(self.rng.normal(), -1.5, 1.5) * spread, 0.05, 1))

    def __call__(self, out):
        phase = softmax(out["phase"])
        go = phase[PHASES.index("start")] + phase[PHASES.index("revise")]
        if not self._wants(go):
            rest = [p for p in ("wait", "continue", "finish")]
            return dict(phase=rest[int(np.argmax([phase[PHASES.index(p)] for p in rest]))], go=float(go))
        # It has decided to move, so resting is no longer an option. Remove it before weighing what is left.
        skill = SKILLS[self._pick(out["skill"], [SKILLS.index(n) for n in ("hold", "still", "settle")])]
        sig = lambda v: float(1 / (1 + np.exp(-v)))  # noqa: E731
        return dict(phase="start" if phase[PHASES.index("start")] >= phase[PHASES.index("revise")] else "revise", go=float(go),
                    skill=skill, about=int(np.argmax(out["about"])), mood=MOODS[self._pick(out["mood"])],
                    kind=KINDS[int(np.argmax(out["kind"]))], sure=float(softmax(out["kind"]).max()),
                    intensity=self._amount(out["size"]), tempo=self._amount(out["tempo"]), hold_s=8 * sig(out["hold"][0]))


def pack(hear50):
    """(T50, HEAR) features to (T50 // 4, 4 * HEAR). Each row ends at the tick it is used."""
    n = len(hear50) // MOTION_EVERY
    return hear50[: n * MOTION_EVERY].reshape(n, -1)
