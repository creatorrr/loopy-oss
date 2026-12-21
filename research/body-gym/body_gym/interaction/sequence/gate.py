"""A single cached Gemma speech pass feeds two views of the audible prefix.

The small gate sees only the current normalized feature vector and the number
of words already played. No knowledge of speaker, test panel or final text.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from body_gym.speech_stance import stance_features


def factors(raw, count, rule):
    which = rule["feature"]
    if which == "constant":
        return raw * 0.0 + rule["mid"]
    values = raw if which == "projection" else count
    return ((values - rule["mid"]) * rule["scale"] + 0.5).clip(0.0, 1.0)


class StyleReadout(nn.Module):
    """A single linear read from the same three speech features as the gate."""

    def __init__(self, file, hidden, *, parts=3):
        super().__init__()
        with np.load(file, allow_pickle=False) as data:
            self.register_buffer("weight", torch.from_numpy(data["weight"]).float())
            self.register_buffer("bias", torch.from_numpy(data["bias"]).float())
            self.labels = data["names"].tolist()
        if (
            self.weight.shape != (23, parts * hidden)
            or self.bias.shape != (23,)
            or len(self.labels) != 23
            or len(set(self.labels)) != 23
            or self.labels[-1] != "none"
            or not self.weight.isfinite().all()
            or not self.bias.isfinite().all()
        ):
            raise ValueError("Invalid speech style weights")

    def forward(self, z):
        p = nn.functional.linear(z, self.weight, self.bias).softmax(-1)[0, :-1]
        value, label = p.max(0)
        return self.labels[int(label)], float(value)


class Gate(nn.Module):
    def __init__(self, state, hidden):
        super().__init__()
        self.register_buffer("matrix", state["matrix"])
        self.register_buffer("bias", state["bias"])
        self.style = None
        self.focus = False
        self.tokenizer = None
        self.interpretation = None
        self.rule = state["choice"]["rule"]
        self.offset = state["choice"]["offset"]
        if self.matrix.shape != (15, 3 * hidden) or self.bias.shape != (15,):
            raise ValueError("Gate shape")
        if not self.matrix.isfinite().all() or not self.bias.isfinite().all():
            raise ValueError("Gate nonfinite")

    @classmethod
    def load(cls, path, hidden):
        gate = cls(torch.load(path, map_location="cpu", weights_only=True), hidden)
        variant = Path(path).with_name("sequence-style.npz")
        shorter = Path(path).with_name("sequence-focus.npz")
        if shorter.is_file():
            if variant.is_file():
                raise ValueError("Ambiguous style readouts")
            gate.style = StyleReadout(shorter, hidden, parts=2)
            gate.focus = True
        elif variant.is_file():
            gate.style = StyleReadout(variant, hidden)
        return gate

    def forward(self, x, count):
        all_logits = nn.functional.linear(x, self.matrix, self.bias)
        a, b, raw = all_logits.split([7, 7, 1], -1)
        alpha = factors(raw, count, self.rule)
        result = alpha * a + (1 - alpha) * b
        result[:, 0] += self.offset
        return result

    def choose(self, sequence, mask, observation):
        z = stance_features(sequence, mask).flatten(1)
        words = (
            observation.get("playback_prior_words", "") + observation["playback_words"]
        )
        code = self(z, z.new_full((1, 1), len(words.split()))).argmax(-1).item()
        self.interpretation = None
        if (
            code == 5
            and self.style is not None
            and (
                not observation.get("playback_prior_words")
                or observation.get("sequence_context")
            )
        ):
            # Every feature comes from this same audible speech query.
            used = False
            if self.focus:
                from .focus import features

                z, used = features(self.tokenizer, observation, words, sequence, mask)
            label, prob = self.style(z)
            self.interpretation = dict(
                label=label,
                probability=prob,
                opening=used,
                words=words,
                turn=observation.get("playback_turn"),
                phrase=observation.get("playback_phrase"),
            )
        return code


def fit(root):
    from scipy.linalg import solve

    from ..panel import BASE
    from .commit import metric
    from .curriculum import groups
    from .encode import LABELS
    from .mixed_readout import parameters

    with np.load(root / "activation.npz") as a, np.load(root / "v5.npz") as b:
        tx, y, vx, vy, by, split, paths = parameters(a, b)
    x = tx.reshape(len(tx), -1).astype(np.float64)
    v = vx.reshape(len(vx), -1).astype(np.float64)
    text = [
        r["text"].strip()
        for p in sorted(
            (BASE / "loopy-speech-commit-v13/prefix/validation").glob("*.json")
        )
        for r in json.loads(p.read_bytes())["rows"]
    ]
    text.extend(s for f, s, _ in groups(BASE, LABELS) if f == "validation")
    counts = np.array([len(s.split()) for s in text])[:, None]
    if len(counts) != len(v):
        raise ValueError("Prefix alignment")
    # Learn the distinction between the two training tasks, without any
    # examples from either corresponding validation set.
    group = (np.arange(len(x)) < split).astype(float)
    weight = (
        np.where(group > 0, len(group) / split, len(group) / (len(group) - split)) * 0.5
    )
    center = np.average(x, axis=0, weights=weight)
    centered = (x - center) * np.sqrt(weight[:, None])
    kernel = centered @ centered.T
    kernel.flat[:: len(kernel) + 1] += 2.0
    projection = centered.T @ solve(
        kernel,
        (group - 0.5) * np.sqrt(weight),
        assume_a="pos",
        overwrite_a=True,
        check_finite=False,
    )
    intercept = 0.5 - projection @ center
    matrices = []
    bias = []
    for name in ("speech-commit", "mix"):
        obj = torch.load(root / (name + ".pt"), weights_only=True, map_location="cpu")
        weights = obj["state"]
        if any(
            t.count_nonzero() for k, t in weights.items() if k.startswith("timing.")
        ):
            raise ValueError("Requires frozen linear heads")
        matrices.append(weights["words.weight"].numpy() * tx.shape[-1] ** 0.5)
        offset = weights["words.bias"].numpy().copy()
        offset[0] += obj["cutoff"]
        bias.append(offset)
    m = np.vstack([*matrices, projection[None]])
    b = np.concatenate([*bias, [intercept]])
    z = v @ m.T + b
    a, both, raw = np.split(z, [7, 14], axis=1)
    choices = [
        dict(feature="constant", mid=t, scale=0.0) for t in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    for kind, mids, steps in [
        ("projection", (0.25, 0.4, 0.55, 0.7), (1.0, 2.0, 6.0)),
        ("words", (5.0, 7.0, 9.0, 11.0, 13.0), (0.125, 0.25, 0.5)),
    ]:
        choices.extend(dict(feature=kind, mid=c, scale=s) for c in mids for s in steps)
    scores = []
    best = float("inf")
    singles = [[i] for i in range(len(by))]
    for config in choices:
        alpha = factors(raw, counts, config)
        for offset in (-0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06):
            pred = alpha * a + (1 - alpha) * both
            pred[:, 0] += offset
            original = metric(pred[: len(vy)] * 6, vy, paths)
            additional = metric(pred[len(vy) :] * 6, by, singles)
            loss = original["loss"] / len(paths) + additional["loss"] / len(singles)
            item = dict(
                loss=loss, v13=original, v5=additional, rule=config, offset=offset
            )
            scores.append(item)
            if loss < best:
                best = loss
                choice = item
                expected = pred.copy()
    spec = dict(
        matrix=torch.from_numpy(m).float(),
        bias=torch.from_numpy(b).float(),
        choice=choice,
    )
    checkpoint = root / "gate.pt"
    torch.save(spec, checkpoint)
    model = Gate.load(checkpoint, tx.shape[-1])
    with torch.inference_mode():
        actual = model(
            torch.from_numpy(v).float(), torch.from_numpy(counts).float()
        ).numpy()
        np.testing.assert_allclose(actual, expected, atol=3.0e-5, rtol=2.0e-4)
    (root / "gate-validation.json").write_text(
        json.dumps(dict(choice=choice, rows=scores), indent=2)
    )
    print(choice, flush=True)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
