"""Roll out paired situations against a frozen teacher trace and collect student-state corrections."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

from loopy.motion.pose_goals import ConversationalGoals

from .actions import empty_action, nine
from .controller import pack
from .conversation import AXES, FACTOR, FIELD, PACKET, RATE, specification
from .conversation_corpus import verified_target, verify
from .conversation_env import TOLERANCE
from .personas import name, world
from .policy import Policy, actions_from


def correction(env, t, args, reference):
    action, _, _ = verified_target(env, t, args.candidates)
    if action["count"] or t in env.beats or t < 24 or t - 24 not in env.beats:
        return action
    # A missed body orientation or incomplete hold can still be corrected after onset.
    # A late repeat of a nod or startle would itself be a timing mistake.
    if env.beats[t - 24][0] not in (
        "listen",
        "hold",
        "scan",
        "center",
        "explore",
        "uncertain",
        "recover",
    ):
        return action
    desired = reference[t - 1]
    from dataclasses import astuple

    actual = np.array(astuple(env.writer.measured))
    mask = abs(desired - actual) > TOLERANCE
    if not mask.any():
        return action
    axes = {
        axis: float(desired[field] * factor)
        for axis, field, factor in zip(AXES, FIELD, FACTOR, strict=True)
        if mask[field]
    }
    for duration in (0.64, 1.2, 1.92):
        try:
            return verify(env, pack([(axes, duration, 0)], ConversationalGoals), t)
        except ValueError:
            continue
    return action


def volume_action(obs):
    if obs["remaining"][0] > 0:
        return empty_action(9)
    loudness = max(
        np.sqrt(np.mean(obs[key][-1920:] ** 2)) for key in ("audio", "own_audio")
    )
    if loudness < 0.025:
        return empty_action(9)
    pitch = min(6, 40 * loudness)
    return pack(
        [({"pitch_deg": pitch}, 0.28, 0.04), ({"pitch_deg": 0}, 0.28, 0)],
        ConversationalGoals,
    )


def score(trace, path):
    reference = np.load(path / "measured.npy")
    events = json.loads((path / "teacher.json").read_bytes())["decisions"]
    active = np.zeros(len(trace), bool)
    rows = []
    for i, event in enumerate(events):
        if event["source"] == "blocked":
            continue
        t = event["tick"]
        end = min(t + 100, events[i + 1]["tick"] if i + 1 < len(events) else len(trace))
        active[t:end] = True
        expected = reference[t:end]
        actual = trace[t:end]
        axis = np.flatnonzero(np.ptp(expected, axis=0) / TOLERANCE > 0.5)
        # Stationary/hold events must maintain the pose in every axis.
        if not len(axis):
            axis = np.arange(9)
        error = (actual[:, axis] - expected[:, axis]) / TOLERANCE[axis]
        rmse = float(np.sqrt(np.mean(error**2)))
        # Require the gesture itself as well as pose agreement.
        excursion = np.ptp(expected, axis=0)
        dominant = int(np.argmax(excursion / TOLERANCE))
        significant = excursion[dominant] > TOLERANCE[dominant]
        moved = (
            np.ptp(actual[:, dominant]) >= 0.5 * excursion[dominant]
            if significant
            else True
        )
        rows.append(
            dict(
                kind=event["kind"], tick=t, matched=bool(rmse <= 1 and moved), rmse=rmse
            )
        )
    # Per 240 ms, over windows entirely outside any teacher movement.
    quiet = [i for i in range(0, len(trace) - 12, 12) if not active[i : i + 13].any()]
    unwanted = sum(np.any(abs(trace[i + 12] - trace[i]) > TOLERANCE / 2) for i in quiet)
    return dict(
        events=rows,
        quiet_intervals=len(quiet),
        unwanted_motion=int(unwanted),
        pose_rmse=float(np.sqrt(np.mean(((trace - reference) / TOLERANCE) ** 2))),
    )


def transferred(env, path):
    rate, samples = wavfile.read(path)
    signal = (
        samples.astype(np.float32) / 32768
        if samples.dtype == np.int16
        else samples.astype(np.float32)
    )
    signal = resample_poly(signal.reshape(-1), RATE, rate)
    # Replace the scored synthetic interactions entirely for this unlabelled transfer probe.
    env.room.fill(0)
    env.own.fill(0)
    env.events.clear()
    env.beats.clear()
    env.directives.clear()
    stream = env.own if env.spec["variant"] % 2 == 0 else env.room
    n = min(len(signal), len(stream) - RATE)
    stream[RATE : RATE + n] = signal[:n]
    if stream is env.own:
        env.room[2 * PACKET :] = 0.085 * env.own[: -2 * PACKET]


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    policy = Policy("cuda", args.checkpoint).eval() if args.checkpoint else None
    if args.mode == "model" and policy is None:
        raise ValueError("model requires a checkpoint")
    if args.collect and (
        args.split != "train" or not policy or policy.conversation_head is None
    ):
        raise ValueError(
            "corrections require a conversational student on the training split"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    design = args.corpus / "design.json"
    specs = (
        json.loads(design.read_bytes())["episodes"]
        if design.exists()
        else [specification(g, v) for g in range(192) for v in range(4)]
    )
    specs = [
        s
        for s in specs
        if s["split"] == args.split
        and (args.groups is None or s["group"] in args.groups)
        and (args.profiles is None or s.get("profile") in args.profiles)
    ]
    if not specs:
        raise ValueError("empty evaluation split")
    rows, features, targets = [], [], []
    for offset in range(0, len(specs), args.batch):
        envs = [
            world(s, args.bakes, args.voices)
            for s in specs[offset : offset + args.batch]
        ]
        if args.transfer:
            for env in envs:
                transferred(env, args.transfer)
        references = (
            [
                np.load(args.corpus / args.split / name(e.spec) / "measured.npy")
                for e in envs
            ]
            if args.collect
            else []
        )
        traces = [[] for _ in envs]
        decisions = [Counter() for _ in envs]
        for t in range(max(env.ticks for env in envs)):
            active = [i for i, e in enumerate(envs) if t < e.ticks]
            if not t % 50:
                for i in active:
                    envs[i].expose(t)
            if not t % 12:
                obs = [envs[i].observe(t) for i in active]
                x = None
                if policy and policy.conversation_head is not None:
                    x = policy.conversation_features(obs)
                    actions = actions_from(policy.conversation_outputs(x, obs))
                elif policy:
                    actions = [nine(a) for a in actions_from(policy(obs))]
                else:
                    actions = [volume_action(o) for o in obs]
                for j, (i, action) in enumerate(zip(active, actions, strict=True)):
                    e = envs[i]
                    if args.collect and (
                        t in e.beats
                        or t - 24 in e.beats
                        or t % 144 == 0
                        or (action["count"] and t % 36 == 0)
                    ):
                        target = correction(e, t, args, references[i])
                        features.append(x[j].cpu())
                        targets.append(nine(target))
                    if action["count"]:
                        decisions[i]["proposed"] += 1
                        try:
                            accepted = verify(e, action, t)
                            e.writer.submit(accepted)
                            decisions[i]["admitted"] += 1
                        except ValueError as err:
                            decisions[i][f"rejected/{err}"] += 1
            for i in active:
                e = envs[i]
                traces[i].append(e.writer.step((t + 1) / 50))
                e.pose_history.append(e.writer.measured.body)
        for e, trace, counts in zip(envs, traces, decisions, strict=True):
            trace = np.asarray(trace)
            key = name(e.spec)
            np.save(args.output / f"{key}.npy", trace)
            result = (
                score(trace, args.corpus / args.split / key)
                if not args.transfer
                else {}
            )
            rows.append(
                dict(key=key, family=e.spec["family"], admission=counts, **result)
            )
        print(args.output, len(rows), len(specs), flush=True)
    if args.collect:
        torch.save(dict(x=torch.stack(features), y=targets), args.collect)
    events = [event for r in rows for event in r.get("events", [])]
    by_kind = {
        k: [
            sum(e["matched"] for e in events if e["kind"] == k),
            sum(e["kind"] == k for e in events),
        ]
        for k in sorted({e["kind"] for e in events})
    }
    summary = dict(
        episodes=len(rows),
        events=len(events),
        matched=sum(e["matched"] for e in events),
        by_kind=by_kind,
        unwanted=sum(r.get("unwanted_motion", 0) for r in rows),
        quiet_intervals=sum(r.get("quiet_intervals", 0) for r in rows),
        admission=dict(sum((Counter(r["admission"]) for r in rows), Counter())),
        corrections=len(targets),
    )
    (args.output / "metrics.json").write_text(
        json.dumps(dict(summary=summary, episodes=rows), indent=2)
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "bakes", "voices", "candidates", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--split", choices=["train", "validation", "test"], default="test")
    p.add_argument("--groups", nargs="+", type=int)
    p.add_argument("--profiles", nargs="+")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--mode", choices=["energy", "model"], default="model")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--collect", type=Path)
    p.add_argument("--transfer", type=Path)
    run(p.parse_args())
