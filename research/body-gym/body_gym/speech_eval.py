"""Score independent live recordings, paired controls and true mid-stroke holds."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .actions import empty_action
from .conversation_env import ConversationGym
from .decision_timing import apply_timing, worker_timings
from .evaluate_conversation import volume_action
from .event_rewards import assess, episode_diagnostics
from .policy import Policy, predict


def summarize(rows, split, per_act=None):
    by = defaultdict(list)
    controls = defaultdict(list)
    for r in rows:
        condition = r["condition"]
        if condition == "own":
            by[r["act"]].append(r)
        else:
            controls[condition].append(r)
    total = per_act or (16 if split == "test" else 8)
    positive = {
        k: sum(
            r["success"] and r["latency_s"] is not None and 0 <= r["latency_s"] <= 0.6
            for r in by[k]
        )
        for k in ("yes", "no", "unsure")
    }
    negatives = [r for k in ("quote_yes", "quote_no", "neutral") for r in by[k]]
    holds = controls["interrupt"]
    negative_errors = sum(not r["success"] for r in negatives)
    hold_pass = sum(r["success"] for r in holds)
    complete = all(
        len(by[k]) == total
        for k in ("yes", "no", "unsure", "quote_yes", "quote_no", "neutral")
    )
    return dict(
        clips={k: len(v) for k, v in by.items()},
        timed=positive,
        false_gestures=[negative_errors, len(negatives)],
        midstroke_holds=[hold_pass, len(holds)],
        controls={
            k: [sum(r["success"] for r in v), len(v)] for k, v in controls.items()
        },
        speech_pass=complete
        and min(positive.values()) >= 0.75 * total
        and negative_errors <= 0.05 * len(negatives)
        and all(
            controls[k]
            and sum(not r["success"] for r in controls[k]) <= 0.05 * len(controls[k])
            for k in ("room", "before", "held")
        )
        and len(holds) == 2 * total
        and hold_pass >= 0.90 * len(holds),
    )


def run(args):
    import cv2

    cv2.setNumThreads(1)
    policy = Policy("cuda", args.checkpoint).eval() if args.mode == "model" else None
    timings = worker_timings(args.worker_timing)
    args.out.mkdir(parents=True, exist_ok=True)

    def gym():
        return ConversationGym(
            args.corpus,
            args.bakes,
            args.voices,
            split=args.split,
            reward_mode="events",
            latency_s=args.latency,
            hud=args.hud,
        )

    envs = [gym() for _ in range(args.batch)]
    keys = sorted(envs[0].keys)
    # Predeclare two interrupted cases per group of six recordings.
    quota = 2 * (args.per_act or (16 if args.split == "test" else 8))
    interrupted = [k for k in keys if k.endswith("-interrupt")]
    rng = np.random.default_rng(762)
    keep = set(
        rng.choice(interrupted, size=min(quota, len(interrupted)), replace=False)
    )
    keys = [k for k in keys if not k.endswith("-interrupt") or k in keep]
    if args.episodes:
        keys = args.episodes
        if not set(keys).issubset(envs[0].keys):
            raise ValueError("unknown rollout episode")
    rows, rejections, admissions = [], Counter(), Counter()
    for start in range(0, len(keys), args.batch):
        batch = keys[start : start + args.batch]
        active = {
            i: e.reset(options={"episode": k})[0]
            for i, (e, k) in enumerate(zip(envs, batch, strict=False))
        }
        results = defaultdict(list)
        diagnostics = {}
        receipts = defaultdict(Counter)
        if args.mode == "teacher":
            for i in active:
                g = envs[i]
                g.trace[:] = g.reference
                results[i] = [
                    assess(c, g.trace, g.reference, g.env.scene.mount[:3, 2])
                    for c in g.cues
                ]
            active.clear()
        while active:
            indices = list(active)
            observations = list(active.values())
            if policy:
                actions = predict(policy, observations)
            elif args.mode == "volume":
                actions = [volume_action(o) for o in observations]
            else:
                actions = [empty_action(9) for _ in observations]
            for i, a in zip(indices, actions, strict=True):
                apply_timing(envs[i], policy, active[i], timings)
                o, _, _, done, info = envs[i].step(a)
                rejections[info["rejection"] or "valid"] += 1
                status = info["rejection"] or ("accepted" if a["count"] else "continue")
                receipts[i][status] += 1
                admissions[status] += 1
                results[i].extend(info["outcomes"])
                if done:
                    diagnostics[i] = info["diagnostics"]
                    del active[i]
                else:
                    active[i] = o
        for i, key in enumerate(batch):
            g = envs[i]
            ev = g.env.events[0]
            kind = g.env.spec["condition"]
            reference = episode_diagnostics(g.reference, g.env)
            outcome = next(
                r
                for r in results[i]
                if (r["kind"] == "hold") == (kind == "interrupt")
                and (kind != "held" or r["kind"] == "held")
            )
            rows.append(
                dict(
                    key=key,
                    clip=ev["clip"],
                    act=ev["act"],
                    word_end_tick=ev.get("word_end"),
                    utterance_end_tick=ev["end"],
                    condition=kind,
                    profile=g.env.spec.get("profile", str(g.env.spec["personality"])),
                    modes=[g.env.spec["valence"], g.env.spec["arousal"], g.env.explore],
                    measured=diagnostics.get(i, reference),
                    reference=reference,
                    admissions=receipts[i],
                    **outcome,
                )
            )
            if args.traces:
                np.save(args.out / f"{key}.npy", g.trace)
        print(len(rows), len(keys), flush=True)
    summary = summarize(rows, args.split, args.per_act)
    (args.out / "scorecard.json").write_text(
        json.dumps(
            dict(
                split=args.split,
                summary=summary,
                mode=args.mode,
                latency_s=args.latency,
                worker_timings=timings,
                rejections=rejections,
                admissions=admissions,
                rows=rows,
            ),
            indent=2,
        )
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "bakes", "voices", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--mode", choices=("still", "teacher", "volume", "model"), required=True
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--latency", type=float, default=0.0)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument(
        "--per-act",
        type=int,
        help="Predeclared number of independent recordings per class",
    )
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--hud", action="store_true")
    p.add_argument("--worker-timing", type=Path)
    p.add_argument("--traces", action="store_true")
    p.add_argument("--episodes", nargs="+", help="Named clips for visual inspection")
    run(p.parse_args())
