"""Teach the ear for stops (``loopy.sound.stops``) from made-up speech in made-up rooms.

    python -m body_gym.v70.stops watch HOME --steps 10000     the small net that listens all the time
    python -m body_gym.v70.stops look HOME --steps 7000       small changes to the encoder that ``names`` uses, and a layer on top
    python -m body_gym.v70.stops export HOME                  both as Play reads them, into assets/sound

HOME/sound.i16 holds 16 kHz samples and HOME/rows.json what they are: {"set": order, not, talk, meeting, music, made song or noise,
"split", "voice", "at", "n", "marks": [[number of the word, "order" | "maybe" | "not", begins, ends], ..]} in samples and seconds. On
25 December 2026 that was, 81 hours of it for teaching:

- ``stop_lines`` spoken by Piper's voices of VCTK, LibriTTS-R and CMU Arctic (1,031 people, every tenth kept back), which say when every
  phoneme ends, and 2,500 lines acted by OpenAI's realtime voices, shouted, called from the kitchen, as a child and in Hindi
- the single words of Speech Commands (CC BY 4.0), "stop" as an order, LibriSpeech and the AMI meetings (both CC BY 4.0)
- music from the Free Music Archive that may be used for anything (CC BY, CC0 and public domain), the gym's songs and its FSD50K clips
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from loopy.paths import CHECKOUT_ROOT
from loopy.sound.hearing import BANDS, FLOOR, HANN, HOP, MEL, RATE, WIN
from loopy.sound.names import HANN as SPAN_HANN
from loopy.sound.names import MEL as SPAN_MEL
from loopy.sound.names import _tensors, fetched
from loopy.sound.stops import LOOK, WORDS, Look

LONG, CLIP = 6 * RATE, 51200  # samples of a room, and of one thing that sounds in it
FRAMES = LONG // HOP
EARLY, LATE, AFTER = 3, 11, 50  # frames around the end of a word in which it is to be told, and for how long after that nothing counts
SPAN, PLACES, HEADS, RANK = int(Look.SPAN_S * RATE), 100, 4, 8
CHANGED = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2")


class Rooms:
    """Six seconds of somewhere: something in the background, and three things that somebody says or that happen, one after the other."""

    def __init__(self, home, split="train", seed=0, device="cuda"):
        rows, raw = json.loads((home / "rows.json").read_text()), np.memmap(home / "sound.i16", "<i2", "r")
        self.rows, parts, at = [r for r in rows if r["split"] == split and r["n"] > 3000], [], 0
        for r in self.rows:
            parts.append(raw[r["at"] : r["at"] + r["n"]])
            r["at"], at = at, at + r["n"]
        self.pcm, self.d = torch.from_numpy(np.concatenate(parts)).to(device), torch.device(device)
        self.at, self.n = (np.array([r[k] for r in self.rows]) for k in ("at", "n"))
        self.rng, self.g = np.random.default_rng(seed), torch.Generator(self.d).manual_seed(seed)
        acted, person = (lambda r, who=who: r["voice"].startswith(who) for who in ("openai", "person"))
        self.words = {w: self.of("order", test=lambda r, w=w: any(m[:2] == [w, "order"] for m in r["marks"])) for w in range(len(WORDS))}
        self.acted = {w: [i for i in v if acted(self.rows[i])] for w, v in self.words.items()}
        self.people = [i for i in self.words[0] if person(self.rows[i])]
        others = self.of("not", test=lambda r: not person(r)), self.of("not", test=acted), self.of("not", test=person), self.of("talk"), self.of("noise")
        self.others = [(share, pool) for share, pool in zip((0.45, 0.15, 0.15, 0.12, 0.13), others, strict=True) if len(pool)]
        self.behind = [self.of("noise"), np.concatenate([self.of("music"), *[self.of("made song")] * 2]), self.of("meeting"), self.of("talk")]
        self.hann, self.mel = self.tensor(HANN), self.tensor(MEL * 32768.0**2)
        t, k = torch.arange(9600, device=self.d) / RATE, 1024
        echo = torch.randn(k, len(t), device=self.d, generator=self.g) * torch.exp(-6.9 * t / self.u(0.1, 0.8, k, 1))
        echo[:, :48] = 0
        dull = torch.fft.rfft(echo)
        echo = torch.fft.irfft(dull / (1 + (torch.linspace(0, 8, dull.shape[1], device=self.d) / self.u(1.2, 7, k, 1)) ** 2), n=len(t))
        self.echoes = 10 ** self.u(-1.4, 0.35, k, 1) * echo / echo.norm(dim=1, keepdim=True)
        self.echoes[:, 0] = 1.0

    def of(self, *sets, test=lambda r: True):
        return np.array([i for i, r in enumerate(self.rows) if r["set"] in sets and test(r)], int)

    def tensor(self, x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.d)

    def u(self, a, b, *n):
        return torch.empty(*n, device=self.d).uniform_(a, b, generator=self.g)

    def pick(self, k):
        out, share = [], np.array([s for s, _ in self.others])
        for order in self.rng.random(k) < 0.45:
            if order:
                w, v = int(self.rng.choice(len(WORDS), p=[0.3, 0.16, 0.14, 0.14, 0.08, 0.09, 0.09])), self.rng.random()
                pool = self.people if w == 0 and v < 0.3 and self.people else self.acted[w] if v < 0.55 and self.acted[w] else self.words[w]
            else:
                pool = self.others[self.rng.choice(len(share), p=share / share.sum())][1]
            out.append(int(pool[self.rng.integers(len(pool))]))
        return np.array(out)

    def cut(self, idx, begin, speed, n):
        """(k, n) samples of these clips from ``begin``, played ``speed`` times as fast, which also makes a child of a grown-up."""
        at, size, begin, speed = (torch.as_tensor(np.asarray(v), device=self.d) for v in (self.at[idx], self.n[idx], begin, speed))
        p = begin.double()[:, None] + torch.arange(n, device=self.d, dtype=torch.float64) * speed.double()[:, None]
        i, there = p.long(), p < size[:, None] - 1
        share, i = (p - i).float(), i.minimum(size[:, None] - 2) + at[:, None]
        a, b = self.pcm[i].float(), self.pcm[i + 1].float()
        return (a + (b - a) * share) * there / 32768

    def paint(self, x, tilt=8.0, lift=0.0, wet=True):
        """Another microphone, another room and another place in it."""
        size = 2 * LONG if x.shape[1] > CLIP else 65536
        X, knots = torch.fft.rfft(x, n=size), self.tensor([0.0, 0.15, 0.4, 0.8, 1.5, 3.0, 5.0, 8.0])
        f = torch.linspace(0, 8, X.shape[1], device=self.d)
        y = self.u(-6, 6, len(x), 8) + (lift + self.u(-tilt, tilt, len(x), 1)) * torch.linspace(-0.5, 0.5, 8, device=self.d)
        j = torch.searchsorted(knots, f, right=True).clamp(1, 7) - 1
        w = (f - knots[j]) / (knots[j + 1] - knots[j])
        X = X * 10 ** ((y[:, j] * (1 - w) + y[:, j + 1] * w) / 20)
        if wet:
            X = X * torch.fft.rfft(self.echoes[torch.randint(len(self.echoes), (len(x),), device=self.d, generator=self.g)], n=size)
        return torch.fft.irfft(X, n=size)[:, : x.shape[1]]

    @staticmethod
    def loud(x):
        """dBFS of the part in which something sounds."""
        p = x[:, : x.shape[1] // 400 * 400].reshape(len(x), -1, 400).square().mean(2)
        on = p > 0.02 * p.amax(1, keepdim=True)
        return 10 * torch.log10((p * on).sum(1) / on.sum(1).clamp(min=1) + 1e-9)

    def level(self, x, db):
        return x * 10 ** ((self.tensor(db) - self.loud(x)) / 20)[:, None]

    def motors(self, k):
        """A made-up whirr: noise of some colour, and a hum that changes with every movement."""
        def wander(a, b, n):
            return F.interpolate(self.u(a, b, k, 1, n), size=LONG, mode="linear")[:, 0]
        noise = self.paint(0.05 * torch.randn(k, LONG, device=self.d, generator=self.g), tilt=14, wet=False)
        turn = torch.cumsum(wander(80, 700, 9), 1) / RATE * 2 * math.pi
        hum = sum(torch.sin(h * turn) / h for h in (1, 2, 3, 5)) * 0.05 * self.u(0, 1, k, 1)
        return (noise + hum) * (0.15 + wander(0, 1, 14))

    def bed(self, k):
        """What else can be heard, and how loud it is."""
        kind, x = self.rng.choice(6, k, p=[0.17, 0.28, 0.14, 0.10, 0.14, 0.17]), torch.zeros(k, LONG, device=self.d)
        for j, pool in enumerate(self.behind):
            if len(w := np.flatnonzero(kind == j)) and len(pool):
                idx = pool[self.rng.integers(len(pool), size=len(w))]
                x[self.where(w)] = self.paint(self.cut(idx, self.rng.random(len(w)) * np.maximum(0, self.n[idx] - LONG), np.ones(len(w)), LONG))
        if len(w := np.flatnonzero(kind == 4)):
            x[self.where(w)] = self.motors(len(w))
        db = np.where(kind == 5, -90.0, np.where(np.isin(kind, (0, 4)), self.rng.uniform(-60, -22, k), self.rng.uniform(-55, -14, k)))
        x = self.level(x, db)
        if len(w := np.flatnonzero(self.rng.random(k) < 0.35)):  # and the motors as well
            more = self.rng.uniform(-60, -28, len(w))
            x[self.where(w)] += self.level(self.motors(len(w)), more)
            db[w] = np.maximum(db[w], more)
        return x, db

    def where(self, w):
        return torch.as_tensor(w, device=self.d)

    def batch(self, k):
        """(features (k, frames, bands), [(room, word, first and last frame in which it is to be told)], which frames count for nothing)."""
        rng, (x, below) = self.rng, self.bed(k)
        free, orders = torch.zeros(k, FRAMES, len(WORDS), device=self.d, dtype=torch.bool), []
        at, voice = rng.uniform(0, 1.6, k), rng.uniform(-46, -11, k)
        for _ in range(3):
            idx = self.pick(k)
            speed = np.where(rng.random(k) < 0.2, rng.uniform(1.18, 1.45, k), np.exp(rng.normal(0, 0.07, k)))
            begin = np.where(self.n[idx] > 1.4 * CLIP, rng.random(k) * np.maximum(0, self.n[idx] - 1.5 * CLIP), 0.0)
            y = self.paint(self.cut(idx, begin, speed, CLIP), tilt=7)
            if len(w := np.flatnonzero(rng.random(k) < 0.3)):  # a shout is sharp, and too much for the microphone
                shout = self.paint(y[self.where(w)], tilt=6, lift=10, wet=False)
                y[self.where(w)] = torch.tanh(2.2 * self.level(shout, np.full(len(w), -9.0)))
            db = np.minimum(np.maximum(voice + rng.uniform(-4, 4, k), below + rng.uniform(-4, 6, k)), -7.0)
            place = torch.arange(CLIP, device=self.d) + self.where((at * RATE).astype(int))[:, None]
            x.scatter_add_(1, place.clamp(max=LONG - 1), self.level(y, db) * (place < LONG))
            for j, i in enumerate(idx):
                for w, kind, b, e in self.rows[i]["marks"]:
                    b, e = (at[j] + (s - begin[j] / RATE) / speed[j] for s in (b, e))
                    p, q = round(100 * e) - EARLY, round(100 * e) + LATE
                    if kind == "not" or q < 0:
                        continue
                    free[j, max(0, round(50 * (b + e))) : q + AFTER] = True
                    if kind == "order" and db[j] > below[j] + 1.5 and p > 20 and q < FRAMES - 5:
                        orders.append((j, w, p, q))
            at = at + np.minimum(self.n[idx] / RATE / speed, CLIP / RATE) + rng.uniform(-0.05, 1.1, k)
        x = x + torch.randn_like(x) * 10 ** (self.u(-78, -58, k, 1) / 20)
        self.wave = (x * 10 ** (self.u(-5, 3, k, 1) / 20)).clamp(-1, 1)
        return self.features(self.wave), orders, free

    def features(self, x):
        """The same dB as ``hearing.Hearing`` has while Loopy says nothing."""
        x = F.pad(x, (WIN - HOP, 0))
        return torch.cat([10 * torch.log10((torch.fft.rfft(p.unfold(1, WIN, HOP) * self.hann).abs() ** 2) @ self.mel + FLOOR) for p in x.split(64)])


class Small(torch.nn.Module):
    """``hearing.Net`` as it is taught."""

    MEAN, SCALE = -45.0, 1 / 15

    def __init__(self, hidden=128):
        super().__init__()
        self.gru, self.out = torch.nn.GRU(BANDS, hidden, batch_first=True), torch.nn.Linear(hidden, len(WORDS))
        torch.nn.init.constant_(self.out.bias, -5.0)

    def forward(self, x, h=None):
        parts = []
        for piece in x.split(150, 1):  # a word is shorter than this, and gradients through more of it burst
            y, h = self.gru((piece - self.MEAN) * self.SCALE, h if h is None else h.detach())
            parts.append(self.out(y))
        return torch.cat(parts, 1)

    def numbers(self):
        s = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        even = {k: np.full(BANDS, v, np.float32) for k, v in (("mean", self.MEAN), ("scale", self.SCALE))}
        return dict(wi=s["gru.weight_ih_l0"], bi=s["gru.bias_ih_l0"], wh=s["gru.weight_hh_l0"], bh=s["gru.bias_hh_l0"], wo=s["out.weight"], bo=s["out.bias"], **even)


def told(logits, orders, free, against=1.0):
    """Every order is to be told once near its end, and nothing else ever. What is quite wrong counts for more than what is nearly right."""
    j, w, p, q = (torch.tensor(v, device=logits.device) for v in zip(*orders, strict=True))
    best = logits[j[:, None], p[:, None] + torch.arange(EARLY + LATE + 1, device=logits.device), w[:, None]].amax(1)
    hit = (F.softplus(-best) * (1 + (best < 0))).mean()
    quiet = (F.softplus(logits) * torch.sigmoid(logits).detach() ** 0.5 * ~free).sum(2).mean() * 18
    return hit + against * quiet, hit, quiet


class Sure(torch.nn.Module):
    """``stops.Look`` as it is taught. The encoder stays as it was but for two thin matrices beside each of its large ones."""

    def __init__(self, layers=4):
        super().__init__()
        self.layers, fixed = layers, {k.replace(".", "/"): torch.from_numpy(v) for k, v in _tensors(fetched()).items()}
        for k, v in fixed.items():
            self.register_buffer("fixed/" + k, v, persistent=False)
        self.down, self.up = torch.nn.ParameterDict(), torch.nn.ParameterDict()
        for name in (f"layers/{i}/{part.replace('.', '/')}" for i in range(layers) for part in CHANGED):
            wide, high = fixed[name + "/weight"].shape
            self.down[name], self.up[name] = torch.nn.Parameter(torch.randn(RANK, high) / high**0.5), torch.nn.Parameter(torch.zeros(wide, RANK))
        self.even, self.look, self.where = torch.nn.LayerNorm(512), torch.nn.Parameter(0.02 * torch.randn(512, HEADS)), torch.nn.Parameter(torch.zeros(Look.FRESH, HEADS))
        self.word, self.before = torch.nn.Linear(512 * HEADS, len(WORDS) + 1), torch.nn.Linear(512, len(WORDS) + 1, bias=False)  # the first is for none of them
        for k, v in (("hann", SPAN_HANN), ("mel", SPAN_MEL)):
            self.register_buffer(k, torch.tensor(v, dtype=torch.float32), persistent=False)

    def fixed(self, name):
        return self.get_buffer("fixed/" + name)

    def lin(self, x, name, bias=True):
        return F.linear(x, self.fixed(name + "/weight"), self.fixed(name + "/bias") if bias else None) + (x @ self.down[name].T) @ self.up[name].T

    def norm(self, x, name):
        return F.layer_norm(x, (512,), self.fixed(name + "/weight"), self.fixed(name + "/bias"))

    def forward(self, x, drop=0.0):
        """(n, SPAN) samples to (n, 1 + words) scores."""
        x, n = F.pad(x[:, None], (200, 200), mode="reflect")[:, 0], len(x)
        x = torch.log10(((torch.fft.rfft(x.unfold(1, 400, 160)[:, :-1] * self.hann).abs() ** 2) @ self.mel).clamp(min=1e-10))
        x = ((torch.maximum(x, x.amax((1, 2), keepdim=True) - 8) + 4) / 4).transpose(1, 2)
        for i in (1, 2):
            x = F.gelu(F.conv1d(x, self.fixed(f"conv{i}/weight"), self.fixed(f"conv{i}/bias"), stride=i, padding=1), approximate="tanh")
        x = x.transpose(1, 2) + self.fixed("embed_positions/weight")[:PLACES]
        for at in (f"layers/{i}/" for i in range(self.layers)):
            h = self.norm(x, at + "self_attn_layer_norm")
            q, k, v = (self.lin(h, f"{at}self_attn/{c}_proj", c != "k").view(n, PLACES, 8, 64).transpose(1, 2) for c in "qkv")
            x = x + self.lin(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, PLACES, 512), at + "self_attn/out_proj")
            x = x + self.lin(F.gelu(self.lin(self.norm(x, at + "final_layer_norm"), at + "fc1"), approximate="tanh"), at + "fc2")
        x = F.dropout(self.even(x), drop, self.training)
        new = x[:, -Look.FRESH :]
        seen = torch.einsum("bte,bth->bhe", new, (new @ self.look + self.where).softmax(1))
        return self.word(seen.flatten(1)) + self.before(x[:, : -Look.FRESH].mean(1))

    def numbers(self):
        s, last = {k: v.detach().float().cpu().numpy() for k, v in self.state_dict().items()}, [*range(1, len(WORDS) + 1), 0]
        out = dict(layers=np.int32(self.layers), even=s["even.weight"], level=s["even.bias"], look=s["look"], where=s["where"],
                   word=s["word.weight"][last].T, before=s["before.weight"][last].T, bias=s["word.bias"][last])
        return out | {f"{k.split('.')[1].replace('/', '.')}.{side}": v for side in ("down", "up") for k, v in s.items() if k.startswith(side + ".")}


def spans(rooms, small, k, low=0.12):
    """(n, SPAN) of sound and which word has just ended in it, 0 for none: after orders, where the small net takes something for one, and anywhere."""
    x, orders, free = rooms.batch(k)
    rng, d = rooms.rng, rooms.d
    likely, quiet = (torch.sigmoid(small(x)) * ~free).amax(2), (~free.any(2)).cpu().numpy()
    likely[:, :60] = 0
    tops = ((likely == F.max_pool1d(likely[:, None], 41, 1, 20)[:, 0]) & (likely > low)).nonzero().cpu().numpy()
    jobs = [(j, p + EARLY + int(rng.integers(-1, 25)), w + 1) for j, w, p, _ in orders for _ in range(2)]
    jobs += [(j, min(FRAMES, int(t) + int(rng.integers(0, 22))), 0) for j, t in tops] + [(j, int(rng.integers(100, FRAMES)), 0) for j in range(k)]
    jobs = [(j, t, y) for j, t, y in jobs if 60 <= t <= FRAMES and (y or quiet[j, max(0, t - 12) : t].all())]
    j, t, y = (torch.as_tensor(np.array(v), device=d) for v in zip(*(jobs[i] for i in rng.permutation(len(jobs))[:320]), strict=True))
    return F.pad(rooms.wave, (SPAN, 0))[j[:, None], t[:, None] * HOP + torch.arange(SPAN, device=d)], y


def pace(step, steps, warm):
    return min(1, (step + 1) / warm) * (0.02 + 0.98 * (0.5 + 0.5 * math.cos(math.pi * step / steps)))


def fit_watch(home, steps, size=224):
    rooms, small = Rooms(home), Small().cuda()
    opt = torch.optim.AdamW(small.parameters(), lr=1.6e-3, weight_decay=1e-3)
    for step in range(steps):
        opt.param_groups[0]["lr"] = 1.6e-3 * pace(step, steps, 500)
        with torch.no_grad():
            x, orders, free = rooms.batch(size)
        loss, hit, quiet = told(small(x), orders, free, min(1.0, 0.25 + step / 4000))
        opt.zero_grad()
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(small.parameters(), 1.0)):
            opt.step()
        if step % 250 == 249:
            print(step + 1, f"missed {hit.item():.2f} wrong {quiet.item():.2f}", flush=True)
            torch.save(small.state_dict(), home / "watch.pt")


def fit_look(home, steps, size=72):
    rooms, small, sure = Rooms(home, seed=50), Small().cuda().eval(), Sure().cuda()
    small.load_state_dict(torch.load(home / "watch.pt"))
    changes = [*sure.down.parameters(), *sure.up.parameters()]
    top = [p for n, p in sure.named_parameters() if not n.startswith(("down", "up"))]
    opt = torch.optim.AdamW([dict(params=top, lr=2e-3, weight_decay=0.05), dict(params=changes, lr=5e-4, weight_decay=0.01)])
    first, mean = [g["lr"] for g in opt.param_groups], {k: v.clone() for k, v in sure.state_dict().items()}
    for step in range(steps):
        for g, lr in zip(opt.param_groups, first, strict=True):
            g["lr"] = lr * pace(step, steps, 300)
        with torch.no_grad():
            x, y = spans(rooms, small, size)
        loss = F.cross_entropy(sure(x, 0.1), y, label_smoothing=0.01)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sure.parameters(), 1.0)
        opt.step()
        for k, v in sure.state_dict().items():  # a running average guesses less wildly
            mean[k].lerp_(v, 1 - min(0.999, (step + 1) / (step + 10)))
        if step % 200 == 199:
            print(step + 1, f"loss {loss.item():.3f}", flush=True)
            torch.save(mean, home / "look.pt")


def export(home, bar):
    small, sure = Small(), Sure()
    for net, name in ((small, "watch"), (sure, "look")):
        net.load_state_dict(torch.load(home / f"{name}.pt", map_location="cpu"))
    for path, numbers in ((CHECKOUT_ROOT / "assets/sound/stop.npz", small.numbers() | dict(bar=np.float32(bar))), (LOOK, sure.numbers())):
        np.savez_compressed(path, **{k: v.astype(np.float16) if np.ndim(v) == 2 else v for k, v in numbers.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("watch", "look", "export"))
    p.add_argument("home", type=Path)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--bar", type=float, default=0.3, help="how likely the small net has to find a word for the encoder to have a look")
    a = p.parse_args()
    dict(watch=lambda: fit_watch(a.home, a.steps), look=lambda: fit_look(a.home, a.steps), export=lambda: export(a.home, a.bar))[a.what]()


if __name__ == "__main__":
    main()
