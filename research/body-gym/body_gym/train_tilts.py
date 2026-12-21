"""Supervise the optional Gemma waypoint readout on spoken head-tilt requests."""

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from torch.nn import functional as F

from .actions import empty_action, json_action
from .controller import pack
from .corpus import restore
from .env import BodyGym
from .policy import Policy, actions_from, loss

# These are demonstration captions. The deployed policy receives free text.
TRAIN = (
    (
        "Tilt your head to the {}.",
        "Tilt head {} and stay there.",
        "Lean your head {} a little.",
        "Make a curious head tilt towards your {} side.",
        "Cock your head to the {}.",
        "Roll the head gently to Loopy's {}.",
        "Hold your head at a {}ward slant.",
        "Tip one ear down on the {}.",
        "Give a small {} head tilt and pause.",
        "Lean sideways to your {} and hold the pose.",
        "Angle your head sideways to the {}.",
        "Drop the {} ear toward your shoulder.",
        "Tilt your head to your own {} side and keep it tilted.",
        "Would you tip your head slightly to the {}?",
        "Please give me a {}ward head lean.",
        "Roll {} for me.",
        "Lean the {} side of your head down, then stay there.",
    ),
    (
        "Straighten your head.",
        "Return your head to level.",
        "Undo the tilt and hold level.",
        "Bring both ears level.",
        "Center your head roll.",
        "Hold your head upright.",
        "Make the head level and keep it there.",
        "Straighten up from that lean.",
    ),
    (
        "Keep holding still.",
        "Don't tilt your head.",
        "Wait for me.",
        "Look to the {}.",
        "Turn your head {}.",
        "Track the person on the {}.",
        "Listen for my voice.",
        "Nod once.",
        "Raise the {} antenna.",
        "Tilt your head upward.",
        "Look down.",
        "Face me and show curiosity.",
        "Stay there.",
        "Rest quietly.",
        "Don't lean your head.",
        "Keep both cars in view.",
        "Please turn to your {} and hold.",
        "Look upward and pause.",
        "Leave your head alone and wiggle the {} antenna.",
        "Do not tilt {}.",
        "Freeze there.",
    ),
)
VALIDATION = (
    (
        "Tip your head over to the {} and stay like that.",
        "Hold a sideways tilt toward the {}.",
    ),
    ("Level your head again.", "Bring your tilted head back upright."),
    ("Look at the {} side of the room.", "Keep your head where it is.", "Nod yes."),
)
TEST = (
    (
        "Please tilt your head to your {} and hold that pose.",
        "Could you lean your head a little {} for me?",
        "Lower the {} side of your head slightly and hold.",
        "Cock the head {}ward for a moment.",
    ),
    ("Take the lean out of your head.", "Could you hold your head level now?"),
    (
        "Turn to face the chair on your {}.",
        "Don't lean to the {}.",
        "Lift your {} antenna a bit.",
        "Look at the ceiling.",
        "Stay still and listen.",
    ),
)
UNSPECIFIED = (
    "Tilt your head.",
    "Give me a little head tilt.",
    "Cock your head curiously.",
    "Show curiosity with a sideways tilt of the head.",
)


def captions(split):
    tilts, levels, other = {"train": TRAIN, "validation": VALIDATION, "test": TEST}[
        split
    ]
    result = [
        (s.format(side), roll)
        for s in tilts
        for side, roll in (("right", 10), ("left", -10))
    ]
    result.extend((s, 0) for s in levels)
    result.extend(
        (s.format(side), None)
        for s in other
        for side in (("right", "left") if "{}" in s else ("",))
    )
    if split == "train":
        result.extend((s, 10) for s in UNSPECIFIED)
    return result


def turned_observations(bakes, split, hud=False):
    env = BodyGym(bakes, split, seconds=5, hud=hud)
    result = []
    for i, yaw in enumerate((-26, -20, -12, 0, 12, 20, 26)):
        for body in (0, yaw / 2):
            seed = 70000 + i
            env.reset(seed=seed, options={"family": "idle"})
            setup = pack(
                [({"yaw_deg": yaw, "body_yaw_deg": body, "height_mm": 4}, 0.8, 0.4)]
            )
            obs, *_ = env.step(setup)
            for _ in range(4):
                obs, *_ = env.step(empty_action())
            result.append(
                (obs, dict(split=split, seed=seed, setup=json_action(setup), steps=5))
            )
    env.close()
    return result


@torch.no_grad()
def collect(policy, root, bakes, split, rng, manifest, hud=False):
    paths = sorted((root / split).glob("*/episode.json"))
    rng.shuffle(paths)
    prompts = captions(split)
    if policy.config["spatial"] and split == "train":
        prompts.extend(
            (s, None)
            for s in (
                "Shake your head no once, then hold still.",
                "Give a little side to side head shake.",
                "Show which side the voice is on with that antenna. Rest both when it is quiet.",
                "Raise the antenna on the side you hear speaking, then relax your antennas in silence.",
            )
        )
    # Repeat across all four affects, with independent source episodes, active
    # prior plans, audio and body states. Include the original eight task families.
    labels = [
        (s, r, a)
        for s, r in prompts
        for a in ("joyful", "calm", "concerned", "curious")
    ]
    labels += [(None, None, None)] * (64 if split == "train" else 32)
    rng.shuffle(labels)
    xs, ys, refs, targets, batch = [], [], [], [], []
    turned = turned_observations(bakes, split, hud)
    paired = {}
    records = []

    def collect_batch():
        fused = policy.features(batch)
        logits = policy.base_logits(batch, fused)
        xs.append(policy.directive_features(batch, fused, logits))
        batch.clear()

    for i, (text, roll, affect) in enumerate(labels):
        pair = (
            (text.replace("left", "{}").replace("right", "{}"), affect)
            if text
            else (None, i)
        )
        if pair not in paired:
            paired[pair] = (
                paths[i % len(paths)],
                rng.random(),
                rng.choice(turned)
                if roll is not None and rng.random() < 0.55
                else None,
            )
        path, fraction, preset = paired[pair]
        if preset is None:
            episode = json.loads(path.read_text())
            steps = episode["steps"]
            step = int(fraction * len(steps))
            row = steps[step]
            if text is None and episode.get("task") == "tilt":
                # This row was sampled as a negative, but its directive can request a tilt.
                continue
            row_audio = wavfile.read(path.parent / "audio.wav")[1]
            obs = restore(path.parent, row["observation"], row_audio)
            if hud:
                from .hud import add_dashboard

                add_dashboard(obs, bakes, episode["room"], episode["perch"])
            source = dict(episode=path.parent.relative_to(root).as_posix(), step=step)
        else:
            obs, source = preset
            obs = obs.copy()
        if text is not None:
            if split == "train" and affect in ("calm", "joyful"):
                text = (
                    "Please "
                    + text[:1].lower()
                    + text[1:].rstrip(".?")
                    + " for a moment."
                )
            obs.update(instruction=text, affect=affect)
            obs.update(plan=empty_action(), remaining=[0.0], issued=obs["time"])
        action = demo(roll, obs["state"]) if roll is not None else None
        records.append(
            dict(
                source=source,
                instruction=obs["instruction"],
                affect=obs["affect"],
                action=action,
            )
        )
        batch.append(obs)
        ys.append(roll)
        targets.append(action)
        refs.append(obs["instruction"])
        if len(batch) == 6:
            collect_batch()
    if batch:
        collect_batch()
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
    return torch.cat(xs), ys, refs, targets


def demo(roll, state):
    # Bringing the torso under the current gaze preserves horizontal aim and
    # leaves clearance for roll on either side. All four values are SFT labels.
    goal = {
        "roll_deg": roll,
        "body_yaw_deg": float(np.clip(state[2], -40, 40)),
        "pitch_deg": 0.0,
        "height_mm": 4.0,
    }
    return json_action(pack([(goal, 0.48, 0.24)]))


@torch.no_grad()
def assess(policy, features, labels, texts, targets):
    output = policy.directive_head(features)
    actions = actions_from(policy.unpack(output[:, 1:]))
    failures, errors = [], []
    positives = positive_passed = false_positives = 0
    for score, action, target, text, reference in zip(
        output[:, 0].cpu(), actions, labels, texts, targets, strict=True
    ):
        selected = score.item() > 0
        ok = selected == (target is not None)
        if target is not None:
            positives += 1
            roll = action["target"][0, 2] * 20
            errors.append(abs(float(roll) - target))
            ok &= (
                action["count"] == 1
                and action["axes"][0].tolist() == reference["axes"][0]
                and abs(roll - target) <= 3
            )
            positive_passed += int(ok)
        elif selected:
            false_positives += 1
        if not ok:
            failures.append(text)
    return {
        "examples": len(labels),
        "passed": len(labels) - len(failures),
        "mean_roll_error_deg": float(np.mean(errors)),
        "tilt_or_level": positives,
        "tilt_or_level_passed": positive_passed,
        "unrelated_requests_selected": false_positives,
        "failures": sorted(set(failures)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("episodes", type=Path)
    ap.add_argument("bakes", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--hud", action="store_true")
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output directory")
    torch.manual_seed(721)
    rng = random.Random(721)
    policy = Policy("cuda", args.checkpoint).eval()
    shutil.copytree(args.checkpoint, args.output)
    head = policy.new_directive_head()
    policy.directive_head = head
    train, labels, texts, actions = collect(
        policy,
        args.episodes,
        args.bakes,
        "train",
        rng,
        args.output / "train.jsonl",
        args.hud,
    )
    pos = [i for i, v in enumerate(labels) if v is not None]
    neg = [i for i, v in enumerate(labels) if v is None]
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0005)
    for _ in range(700):
        batch = rng.choices(pos, k=32) + rng.choices(neg, k=32)
        outputs = head(train[batch])
        target = torch.tensor([1.0] * 32 + [0.0] * 32, device=train.device)
        gate = F.binary_cross_entropy_with_logits(outputs[:, 0], target)
        action_loss = loss(
            policy.unpack(outputs[:32, 1:]), [actions[i] for i in batch[:32]]
        )
        optimizer.zero_grad()
        (gate + action_loss).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
    report = {
        "seed": 721,
        "training_examples": len(labels),
        "hud": args.hud,
        "train": assess(policy, train, labels, texts, actions),
    }
    print("train", report["train"], flush=True)
    for split in ("validation", "test"):
        report[split] = assess(
            policy,
            *collect(
                policy,
                args.episodes,
                args.bakes,
                split,
                rng,
                args.output / f"{split}.jsonl",
                args.hud,
            ),
        )
        print(split, report[split], flush=True)
    torch.save(head.state_dict(), args.output / "directive_head.pt")
    (args.output / "tilt-evaluation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
