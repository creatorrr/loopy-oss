"""Matched personality, emotional-state and held-head trials at the worker's measured latency."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .actions import empty_action
from .conversation_env import ConversationGym
from .decision_timing import apply_timing, worker_timings
from .event_rewards import assess, episode_diagnostics, gestures
from .personas import PROFILES

# Characteristic travel scales for angles (degrees) and translations (metres).
UNITS = np.array([5, 4, 8, 8, 18, 18, 0.004, 0.004, 0.004])


def window(trace, start, ticks=144):
    origin = np.median(trace[max(0, start - 15) : start], axis=0)
    return (trace[start : start + ticks] - origin) / UNITS


def evaluate(rows):
    free = [r for r in rows if r["condition"] == "free-low"]
    profiles = list(PROFILES)
    counts, moving, ratios = 0, 0, []
    for row in free:
        actual = row["response"]
        errors = [
            float(np.sqrt(np.mean((actual - gold["demo"]) ** 2))) for gold in free
        ]
        moved = np.abs(actual).max() >= 0.25
        moving += bool(moved)
        row["nearest_style"] = free[np.argmin(errors)]["profile"] if moved else None
        counts += row["nearest_style"] == row["profile"]
        ratios.append(
            float(
                np.sqrt(np.mean(actual**2))
                / max(1e-5, np.sqrt(np.mean(row["demo"] ** 2)))
            )
        )

    def projections(condition):
        changes = []
        for profile in profiles:
            base, changed = [
                next(r for r in rows if r["profile"] == profile and r["condition"] == c)
                for c in ("free-low", condition)
            ]
            observed = changed["response"] - base["response"]
            expected = changed["demo"] - base["demo"]
            projection = (observed * expected).sum() / max(1e-8, (expected**2).sum())
            changes.append(float(projection))
        return changes

    arousal = projections("free-high")
    valence = projections("free-low-valence")
    free_speech = [r for r in rows if r["condition"] in ("free-low", "free-high")]
    return dict(
        styles_correct=[int(counts), len(free)],
        perceptible_responses=[int(moving), len(free)],
        median_relative_motion=float(np.median(ratios)),
        affect_projections=arousal,
        valence_projections=valence,
        valence_changed_in_demonstrated_direction=[
            sum(p >= 0.2 for p in valence),
            len(valence),
        ],
        affect_changed_in_demonstrated_direction=[
            sum(p >= 0.2 for p in arousal),
            len(arousal),
        ],
        own_gestures=[
            sum(bool(r["own_correct"]) for r in free_speech),
            len(free_speech),
        ],
        head_held=[
            sum(bool(r["hold_ok"]) for r in rows if r["condition"] == "held"),
            len(free),
        ],
    )


def run(args):
    from .policy import Policy, predict

    cv2.setNumThreads(1)
    group = 6 if args.split == "validation" else 7
    keys = [
        (p, cond, f"{group:03d}-{v}-{p}-v-{valence}-a-{arousal}")
        for p in PROFILES
        for cond, v, valence, arousal in (
            ("free-low", 0, "high", "low"),
            ("free-low-valence", 0, "low", "low"),
            ("free-high", 0, "high", "high"),
            ("held", 2, "high", "low"),
        )
    ]
    if args.environment:
        design = json.loads((args.corpus / "design.json").read_bytes())["episodes"]
        keys = [
            (s["profile"], s["family"], s["id"])
            for s in design
            if s["split"] == args.split
            and s["family"] in ("environment", "explore")
            and s["variant"] in (0, 2)
        ]
        if not keys:
            raise ValueError("no matched environment and exploration episodes")
    args.out.mkdir(parents=True, exist_ok=True)
    policy = Policy("cuda", args.checkpoint).eval() if args.mode == "model" else None
    timings = worker_timings(args.worker_timing)
    prompts = json.loads(args.prompts.read_bytes()) if args.prompts else {}
    if args.prompts and set(prompts) != set(PROFILES):
        raise ValueError("provide one system prompt per profile")
    rows = []
    for offset in range(0, len(keys), args.batch):
        batch = keys[offset : offset + args.batch]
        envs = [
            ConversationGym(
                args.corpus,
                args.bakes,
                args.voices,
                split=args.split,
                reward_mode="events",
                latency_s=args.latency,
                hud=True,
            )
            for _ in batch
        ]
        active = {
            i: e.reset(options={"episode": key})[0]
            for i, (e, (_, _, key)) in enumerate(zip(envs, batch, strict=True))
        }
        if args.mode == "teacher":
            for e in envs:
                e.trace[:] = e.reference
            active.clear()
        while active:
            for i in active:
                if prompts:
                    active[i]["system"] = prompts[batch[i][0]]
            indices = list(active)
            actions = (
                predict(policy, list(active.values()))
                if policy
                else [empty_action(9) for _ in indices]
            )
            for i, a in zip(indices, actions, strict=True):
                apply_timing(envs[i], policy, active[i], timings)
                o, _, _, done, _ = envs[i].step(a)
                if done:
                    del active[i]
                else:
                    active[i] = o
        for e, (profile, condition, key) in zip(envs, batch, strict=True):
            if args.environment:
                events = [
                    assess(c, e.trace, e.reference, e.env.scene.mount[:3, 2])
                    for c in e.cues
                ]
                rows.append(
                    dict(
                        key=key,
                        profile=profile,
                        condition=condition,
                        events=events,
                        measured=episode_diagnostics(e.trace, e.env),
                    )
                )
                np.save(args.out / (key + ".npy"), e.trace)
                e.close()
                continue
            cue = e.env.events[0]["at"]
            own = next(
                a for a in e.env.events if a["role"] == "self" and a["act"] == "yes"
            )
            start, end = own["at"], min(e.env.ticks, own["end"] + 150)
            bout = e.trace[start - 1 : end]
            found = gestures(bout)
            # The head hold can coexist with a meaningful antenna response.
            hold_ok = (
                np.ptp(bout[:, :4], axis=0).max() <= 2
                and np.ptp(bout[:, 6:], axis=0).max() <= 0.0015
            )
            rows.append(
                dict(
                    key=key,
                    profile=profile,
                    condition=condition,
                    response=window(e.trace, cue),
                    demo=window(e.reference, cue),
                    own_correct=[k for k, _ in found] == ["nod"],
                    hold_ok=bool(hold_ok),
                )
            )
            np.save(args.out / (key + ".npy"), e.trace)
            e.close()
        print(len(rows), len(keys), flush=True)
    if args.environment:
        events = [event for r in rows for event in r["events"]]
        summary = {}
        for kind in sorted({event["kind"] for event in events}):
            trials = [event for event in events if event["kind"] == kind]
            summary[kind] = [sum(t["success"] for t in trials), len(trials)]
    else:
        summary = evaluate(rows)
        for row in rows:
            del row["response"], row["demo"]
    (args.out / "scorecard.json").write_text(
        json.dumps(
            dict(
                summary=summary,
                rows=rows,
                prompt_overrides=prompts,
                latency_s=args.latency,
                worker_timings=timings,
            ),
            indent=2,
        )
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("corpus", "bakes", "voices", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--mode", choices=("teacher", "still", "model"), default="model")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--prompts",
        type=Path,
        help="replace system prompts while scoring against the same demonstrations",
    )
    p.add_argument(
        "--environment",
        action="store_true",
        help="evaluate room speech, noise and exploration cues",
    )
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--worker-timing", type=Path)
    p.add_argument("--latency", type=float, default=0.38)
    p.add_argument("--batch", type=int, default=12)
    run(p.parse_args())
