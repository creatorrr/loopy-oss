"""Generate actual model candidates and independent motion seeds; no robot imports."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from common.motion import to_move
from common.reach import Reach
from config import MODEL, PROMPTS, REVISION, SEEDS, UPSTREAM
from generator.sample import generate_batch, load
from inference.engine import Planner
from planner.dsl import expand, to_plan


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def plan(recipe, seed):
    rng = np.random.default_rng(seed)
    frames = expand(recipe, rng, amp=rng.uniform(.75, 1.25), tsc=rng.uniform(.8, 1.25))
    return to_plan(frames, rng, mirror=False, fc=2.0, kdt=.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=len(PROMPTS))
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--stage", choices=["recipes", "motions", "all"], default="all")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "moves").mkdir(exist_ok=True)
    manifest = dict(model=MODEL, revision=REVISION, upstream=UPSTREAM,
                    torch=torch.__version__, mps=torch.backends.mps.is_available(),
                    config_sha256=hashlib.sha256(Path(__file__).with_name("config.py").read_bytes()).hexdigest(),
                    generation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    python=os.sys.version, seeds=SEEDS, temperature=.8, candidates=args.candidates)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    recipes_path = args.out / "recipes.jsonl"
    rows = [json.loads(x) for x in recipes_path.read_text().splitlines()] if recipes_path.exists() else []
    existing = {(r["id"], r["candidate"]) for r in rows}
    if args.stage in ("recipes", "all"):
        print("loading planner", flush=True)
        t = time.monotonic()
        planner = Planner(str(args.bundle / "planner"), backend="hf", max_tokens=600)
        print(f"planner loaded in {time.monotonic()-t:.2f}s on {planner.llm.device}", flush=True)
        for item in PROMPTS[:args.limit]:
            for c in range(args.candidates):
                if (item["id"], c) in existing:
                    continue
                t = time.monotonic()
                seed = 10000 + PROMPTS.index(item) * 100 + c
                text = planner.complete([planner.text(item["prompt"])], 0 if c == 0 else .8, seed)[0]
                idea, recipe = planner.parse(text)
                row = dict(**item, candidate=c, seed=seed, raw=text, idea=idea, recipe=recipe,
                           valid=recipe is not None, seconds=round(time.monotonic()-t, 3))
                append(recipes_path, row)
                rows.append(row)
                print(json.dumps({k: row[k] for k in ("id", "candidate", "valid", "seconds")}), flush=True)
        del planner
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    if args.stage in ("motions", "all"):
        net, stats, dev = load(str(args.bundle / "generator.pt"))
        reach = Reach()
        wanted = {p["id"] for p in PROMPTS[:args.limit]}
        for row in rows:
            if not row["valid"] or row["id"] not in wanted or row["candidate"] >= args.candidates:
                continue
            pending = [s for s in SEEDS if not (args.out / "moves" / f'{row["id"]}__{row["candidate"]}__{s}.json').exists()]
            if not pending:
                continue
            t = time.monotonic()
            plans = [plan(row["recipe"], s) for s in pending]
            trajs = generate_batch(net, stats, plans, dev, seeds=pending, steps=8, cfg=1.5)
            for seed, traj in zip(pending, trajs, strict=True):
                move, fraction = reach.project(to_move(traj, row["prompt"]))
                target = args.out / "moves" / f'{row["id"]}__{row["candidate"]}__{seed}.json'
                target.write_text(json.dumps(dict(id=row["id"], candidate=row["candidate"], seed=seed,
                    projected_fraction=fraction, move=move), allow_nan=False))
            print(f'motions {row["id"]} candidate {row["candidate"]}: {len(pending)} in {time.monotonic()-t:.2f}s', flush=True)
    (args.out / "installed.txt").write_text(subprocess.check_output(["uv", "pip", "freeze", "--python", os.sys.executable], text=True))


if __name__ == "__main__":
    main()
