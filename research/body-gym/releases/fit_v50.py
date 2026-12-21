"""One anchored ridge fit for current intent, retaining the model's Yes/No judgment."""

from pathlib import Path
import argparse, json, math, torch
import torch.nn.functional as F

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("features", type=Path)
parser.add_argument("prior", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
d, v = args.features, args.prior
recipe = Path(__file__).resolve().parent
args.output.mkdir(parents=True, exist_ok=False)
base = torch.load(v / "checkpoint/tilt-language.pt", weights_only=True)
load = lambda f: torch.load(f, weights_only=True, map_location="cuda")
fs = {}
for i in range(8):
    tab = load(d / f"chat-{i}.pt")
    fs.update(zip(tab["texts"], tab["intent"], strict=True))
scope = json.loads((recipe / "scope.json").read_text())
prior = load(d / "answer-token-weights.pt")
dim = prior.shape[1]
native = (prior[1] - prior[0]) * math.sqrt(dim)


def batch(split):
    legacy = json.loads((v / f"tilt-training/{split}.json").read_text())
    rs = legacy + scope[split]
    h = torch.stack([fs[r["text"]] for r in rs]).float()
    return (
        F.normalize(h.clamp(-8, 8)),
        torch.tensor([1.0 if r["role"] else -1.0 for r in rs], device="cuda"),
        len(legacy),
    )


x, y, n = batch("train")
s = x @ native
# Fit only the correction needed to give a correct response a margin of two logits.
# High-confidence correct native judgments contribute zero correction targets.
delta = y * (2.0 - y * s).clamp(0, 9)
weights = torch.ones(len(y), device="cuda")
for sign in [-1, 1]:
    idx = torch.arange(len(y), device="cuda").ge(n) & y.eq(sign)
    weights[idx] = 0.5 * n / 2 / idx.sum()
z = x * weights.sqrt()[:, None]
gram = z.T @ z
gram.diagonal().add_(0.08)
correction = torch.linalg.solve(gram, z.T @ (weights.sqrt() * delta))
direction = native + correction
val, truth, nv = batch("validation")
g = val @ direction
index = torch.arange(len(truth), device="cuda")
choices = []
for cut in torch.linspace(-2.5, 3.5, 121).tolist():
    pred = g >= cut
    rates = []
    for m in [index < nv, index >= nv]:
        rates.append(
            (
                float(pred[m & truth.gt(0)].float().mean()),
                float(pred[m & truth.lt(0)].float().mean()),
            )
        )
    (a, fa), (b, fb) = rates
    rank = (fa <= 0.035 and fb <= 0.05, min(a, b), a + b - 4 * (fa + fb), -abs(cut))
    choices.append((rank, cut, rates))
_, cut, rates = max(choices)
base.update(
    intent=torch.stack([-direction / 2, direction / 2], 1).cpu(),
    prompt=(recipe / "chat-prompt.txt").read_text(),
    mean=torch.zeros(dim),
    scale=torch.ones(dim),
    yes=cut,
    no=cut - 1e-6,
)
with (args.output / "run2.pt").open("xb") as f:
    torch.save(base, f)
(args.output / "fit2.json").write_text(
    json.dumps(
        dict(
            fits=1,
            total_fits=2,
            original_training=n,
            new_training=len(y) - n,
            original_validation=nv,
            new_validation=len(truth) - nv,
            regularization=0.08,
            margin=2.0,
            max_correction_target=9.0,
            threshold=cut,
            validation_sensitivity_false_positive=rates,
        ),
        indent=2,
    )
)
