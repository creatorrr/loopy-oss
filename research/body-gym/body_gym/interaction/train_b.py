"""Matched residual and conditional flow fits. Select by dev phase trajectory error."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .decoder import Decoder, retrieve
else:
    from decoder import Decoder, retrieve


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    z = np.load("motion.npz")
    data = {k: torch.as_tensor(z[k], device="cuda") for k in ("x", "y", "prior")}
    x = data["x"]
    y = data["y"]
    prior = data["prior"]
    tr, dev, test = [
        torch.tensor(np.where(z["split"] == s)[0], device="cuda")
        for s in ("train", "dev", "test")
    ]
    rows = json.loads(Path("motion.json").read_text())["examples"]
    if not np.array_equal(z["split"], [r["split"] for r in rows]):
        raise ValueError("Motion archive and manifest disagree")
    public = torch.tensor(
        [r["source"].startswith("public/") for r in rows], device=test.device
    )[test]
    bank = dict(x=x[tr], offset=(y - prior)[tr])
    if args.kind == "residual":
        torch.save({k: v.cpu() for k, v in bank.items()}, args.out / "bank.pt")

    def score(ix, offset):
        path = prior[ix] + offset
        err = (y[ix] - path).square().mean((1, 2)).sqrt()
        amp = path.flatten(1).norm(dim=1) / y[ix].flatten(1).norm(dim=1).clamp_min(
            0.001
        )
        return dict(
            rmse=err.mean().item(), median_amp=amp.median().item(), count=len(ix)
        )

    for seed in args.seeds:
        torch.manual_seed(seed)
        net = Decoder(args.kind).cuda()
        folder = args.out / f"{args.kind}-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.001, weight_decay=0.01, fused=True
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        best = float("inf")
        curve = []
        for e in range(args.epochs):
            net.train()
            losses = []
            for ix in tr[torch.randperm(len(tr), device="cuda")].split(192):
                opt.zero_grad(set_to_none=True)
                loss = net.objective(x[ix], (y - prior)[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                losses.append(loss.detach())
            schedule.step()
            net.eval()
            with torch.no_grad():
                key = score(dev, net.sample(x[dev]))["rmse"]
                curve.append(dict(train=torch.stack(losses).mean().item(), dev=key))
            if key < best:
                best = key
                torch.save(
                    dict(
                        kind=args.kind, seed=seed, epoch=e + 1, model=net.state_dict()
                    ),
                    folder / "decoder.pt",
                )
        (folder / "curve.json").write_text(json.dumps(curve))
        chosen = Decoder.load(folder / "decoder.pt").cuda()
        result = dict(kind=args.kind, seed=seed, dev=best)
        with torch.no_grad():
            for tag, ix in (
                ("all", test),
                ("public", test[public]),
                ("rehearsed", test[~public]),
            ):
                result[tag] = dict(
                    cosine=score(ix, 0),
                    retrieval=score(ix, retrieve(x[ix], bank)),
                    predicted=score(ix, chosen.sample(x[ix])),
                )
                if args.kind == "flow":
                    draws = torch.stack(
                        [
                            chosen.sample(x[ix], torch.randn_like(y[ix]))
                            for _ in range(4)
                        ]
                    )
                    result[tag]["draw_std"] = draws.std(0).mean().item()
                    result[tag]["draw_error"] = float(
                        np.mean([score(ix, d)["rmse"] for d in draws])
                    )
        (folder / "scores.json").write_text(json.dumps(result, indent=2))
        print(args.kind, seed, result["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["residual", "flow"])
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--seeds", nargs="+", type=int, default=[731, 937, 1061])
    torch.set_float32_matmul_precision("high")
    run(p.parse_args())
