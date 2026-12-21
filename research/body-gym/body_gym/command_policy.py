"""Learn deliberate command classes and their complete waypoint sequences from the motor corpus."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .actions import empty_action, nine
from .style_bank import origin


@torch.inference_mode()
def language_features(policy, texts, *, tilt_prompt=None):
    prompts = [
        f"Read this instruction to a tabletop robot. Identify the movement, direction and speed.\nInstruction: {t}\nMovement:"
        for t in texts
    ]
    if tilt_prompt is not None:
        prompts.extend(tilt_prompt.format(utterance=t) for t in texts)
    tokens = policy.processor.tokenizer(prompts, padding=True, return_tensors="pt").to(
        policy.device
    )
    hidden = policy.backbone(**tokens, use_cache=False).last_hidden_state[:, -1].float()
    mean, salient = policy.text_summary(texts)
    # Batch both readings of each new instruction in one backbone call. Later
    # decisions for the same instruction use the cached classification.
    normalized = policy.norm(hidden)
    features = torch.cat([normalized[:len(texts)], mean, salient], dim=1)
    if tilt_prompt is None:
        return features
    return features, normalized[len(texts):]


def head(width, classes):
    return nn.Sequential(
        nn.Linear(width, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, classes + 6)
    )


def examples(root):
    from .evaluate_curriculum import GESTURE_FIELDS

    rows = []
    for path in sorted((root / "train").glob("*/episode.json")):
        e = json.loads(path.read_bytes())
        for j, ev in enumerate(e["events"]):
            start = ev["step"]
            end = (
                e["events"][j + 1]["step"]
                if j + 1 < len(e["events"])
                else len(e["steps"])
            )
            steps = e["steps"][start:end]
            o = steps[0]["observation"]
            # Only static deliberate requests use this learned performance library.
            # Visual pursuit, face and stream-dependent tasks retain the visual branch.
            label = (
                f"{ev['task']}/{ev['sign']}"
                if ev["task"] in GESTURE_FIELDS
                else "other"
            )
            actions = [
                (
                    round(float(r["observation"]["time"][0]) - float(o["time"][0]), 2),
                    nine(r["action"]),
                )
                for r in steps
                if r["action"]["count"]
            ]
            rows.append(
                dict(
                    text=ev["instruction"],
                    label=label,
                    tempo=e["tempo"],
                    amount=e["amount"],
                    initial=origin(o["state"]).tolist(),
                    actions=actions if label != "other" else [],
                )
            )
    return rows


def build(args):
    from .policy import Policy

    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(433)
    rows = examples(args.legacy)
    policy = Policy("cuda", args.base).eval()
    texts = sorted({r["text"] for r in rows})
    lookup = {s: i for i, s in enumerate(texts)}
    x = torch.cat(
        [
            language_features(policy, texts[s : s + 32]).cpu()
            for s in range(0, len(texts), 32)
        ]
    ).cuda()
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.10)
    x = ((x - mean) / scale).clamp(-8, 8)
    classes = sorted({r["label"] for r in rows})
    # There can be multiple verified examples of the same instruction from different poses.
    ids = torch.tensor([lookup[r["text"]] for r in rows], device="cuda")
    tempos = sorted({r["tempo"] for r in rows})
    amounts = sorted({r["amount"] for r in rows})
    if len(tempos) != 3 or len(amounts) != 3:
        raise ValueError("expected the three curriculum speeds and amplitudes")
    y = torch.tensor(
        [
            [
                classes.index(r["label"]),
                tempos.index(r["tempo"]),
                amounts.index(r["amount"]),
            ]
            for r in rows
        ],
        device="cuda",
    )
    net = head(x.shape[1], len(classes)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
    for _ in range(32):
        for batch in torch.randperm(len(ids), device="cuda").split(96):
            out = net(F.dropout(x[ids[batch]], 0.08, training=True))
            c = len(classes)
            loss = (
                F.cross_entropy(out[:, :c], y[batch, 0])
                + 0.4 * F.cross_entropy(out[:, c : c + 3], y[batch, 1])
                + 0.25 * F.cross_entropy(out[:, c + 3 :], y[batch, 2])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    shutil.copytree(args.base, args.output)
    torch.save(
        dict(
            width=x.shape[1],
            classes=classes,
            tempos=tempos,
            amounts=amounts,
            mean=mean.cpu(),
            scale=scale.cpu(),
            weights=net.cpu().state_dict(),
        ),
        args.output / "command-readout.pt",
    )
    # Keep the complete admitted temporal pattern and its original starting pose.
    demonstrations = [r for r in rows if r["actions"]]
    (args.output / "command-examples.json").write_text(
        json.dumps(demonstrations, separators=(",", ":"))
    )
    config = json.loads((args.base / "backbone.json").read_bytes())
    config["command_memory"] = True
    (args.output / "backbone.json").write_text(json.dumps(config, indent=2))
    print(
        len(texts),
        "instructions,",
        len(demonstrations),
        "verified performances",
        len(classes),
        "classes",
    )


class CommandMemory:
    def __init__(self, path, device, *, tilt_torso=None):
        self.tilt_torso = tilt_torso
        profiles = path / "slow-tilts.json"
        self.slow_tilts = json.loads(profiles.read_bytes()) if profiles.is_file() else {}
        if self.slow_tilts and tilt_torso is None:
            raise ValueError("Slow tilt profiles require the trained torso calibration")
        d = torch.load(
            path / "command-readout.pt", map_location=device, weights_only=True
        )
        self.classes = d["classes"]
        self.tilt_classes = [
            k for k, name in enumerate(self.classes)
            if name in ("tilt/-1", "tilt/1", "sequence/-1", "sequence/1")
        ]
        self.tempos = d["tempos"]
        self.amounts = d["amounts"]
        self.net = head(d["width"], len(self.classes)).to(device).eval()
        self.net.load_state_dict(d["weights"])
        self.mean, self.scale = d["mean"], d["scale"]
        language = path / "tilt-language.pt"
        self.tilt_language = (
            torch.load(language, map_location=device, weights_only=True)
            if language.is_file() else None
        )
        self.cache = {}
        self.examples = {}
        for row in json.loads((path / "command-examples.json").read_bytes()):
            self.examples.setdefault(row["label"], []).append(row)
        self.origins = {
            c: np.array([r["initial"] for r in rs]) for c, rs in self.examples.items()
        }

    def classify(self, policy, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            if self.tilt_language is None:
                features = language_features(policy, missing)
            else:
                features, intent = language_features(
                    policy, missing, tilt_prompt=self.tilt_language["prompt"]
                )
            x = ((features - self.mean) / self.scale).clamp(-8, 8)
            logits = self.net(x)
            c = len(self.classes)
            best = logits[:, :c].argmax(1).tolist()
            speed = logits[:, c : c + 3].argmax(1).tolist()
            amp = logits[:, c + 3 :].argmax(1).tolist()
            if len(self.cache) + len(missing) > 512:
                self.cache.clear()
            predictions = [
                (self.classes[k], self.tempos[t], self.amounts[a])
                for k, t, a in zip(best, speed, amp, strict=True)
            ]
            if self.tilt_language is not None:
                alternatives = logits[:, :c].clone()
                alternatives[:, self.tilt_classes] = -torch.inf
                fallback = [self.classes[k] for k in alternatives.argmax(1).tolist()]
                predictions = read_tilts(x, intent, self.tilt_language, predictions, fallback)
            self.cache.update(zip(missing, predictions, strict=True))
        return [self.cache[t] for t in texts]

    def action(self, classification, o):
        label, tempo, amount = classification
        if label not in self.examples:
            return None
        rows = self.examples[label]
        issued = float(o["issued"][0])
        age = max(0, float(o["time"][0]) - issued)
        if o.get("system2_directed"):
            # A live sequence starts when its first decision is consumed. The
            # original receipt time below still identifies the starting pose.
            age = float(o.get("directive_elapsed", age))
        # Use a camera-time body sample at the request when available. Retain the
        # earliest observed pose after older samples have fallen out of history.
        history = [
            (t, p) for t, p in zip(o["exposure"], o["poses"], strict=True) if t >= 0
        ]
        state = (
            min(history, key=lambda sample: abs(sample[0] - issued))[1]
            if history
            else o["state"]
        )
        # In the motor curriculum the first directive of a "sequence" is a
        # tilt-and-hold. Its later turn arrives as a separate instruction.
        fit = self.tilt_torso if label in ("tilt/1", "tilt/-1", "sequence/1", "sequence/-1") else None
        if fit is not None:
            state = o.get("directive_pose", state)
            profile = self.slow_tilts.get(f"{label.split('/')[1]}/{amount}") if tempo == "slow" else None
            if profile is not None:
                from .tilt_performance import action_at

                at, chosen = action_at(profile, age, origin(state), fit, state[fit["input_index"]])
                return pending_action(chosen, o["plan"], age - at)
        distance = np.abs(self.origins[label] - origin(state)).mean(1)
        distance += np.asarray(
            [3 * (r["tempo"] != tempo) + 1.5 * (r["amount"] != amount) for r in rows]
        )
        selected = rows[int(np.argmin(distance))]
        actions = [(t, a) for t, a in selected["actions"] if t <= age + 0.03]
        if not actions:
            return empty_action(9)
        at, chosen = actions[-1]
        if fit is not None and len(selected["actions"]) == 1 and chosen["count"] == 1:
            axis = fit["output_index"]
            if chosen["axes"][0][axis]:
                # The tilt retains its demonstrated amplitude and duration. Its
                # supporting torso uses the heading at the start of this request.
                targets = np.array(chosen["target"], dtype=float)
                targets[0, axis] = np.clip(
                    state[fit["input_index"]] * fit["slope"] + fit["intercept"],
                    *fit["range"],
                )
                chosen = {**chosen, "target": targets.tolist()}
        return pending_action(chosen, o["plan"], age - at)


def read_tilts(features, intent, reader, original, fallback):
    """Resolve the speech act separately from its direction, amount and speed."""
    contextual = ((intent - reader["mean"]) / reader["scale"]).clamp(-8, 8)
    intent_scores = F.normalize(contextual, dim=1) @ reader["intent"]
    confidence = intent_scores[:, 1] - intent_scores[:, 0]
    scores = F.normalize(features, dim=1) @ reader["weight"]
    choices = torch.stack((
        confidence >= reader["yes"], confidence <= reader["no"], scores[:, :2].argmax(1),
        scores[:, 2:5].argmax(1), scores[:, 5:8].argmax(1),
    ), dim=1)
    result = []
    for previous, alternate, choice in zip(original, fallback, choices.tolist(), strict=True):
        accept, decline, side, speed, amount = choice
        sign = (-1, 1)[side]
        if decline:
            result.append((alternate, *previous[1:]))
        elif accept or previous[0] in (f"tilt/{sign}", f"sequence/{sign}"):
            result.append((f"tilt/{sign}", reader["tempos"][speed], reader["amounts"][amount]))
        else:
            result.append(previous)
    return result


def pending_action(chosen, pending, elapsed):
    # A plan is submitted once during its clock interval. A received command
    # may already be a few frames old when first observed by the controller.
    n = chosen["count"]
    same = (
        n == pending["count"]
        and np.array_equal(pending["axes"], chosen["axes"])
        and np.allclose(pending["target"], chosen["target"], atol=1e-5)
    )
    if same or elapsed > 0.80:
        return empty_action(9)
    return chosen


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "legacy", "output"):
        p.add_argument(k, type=Path)
    build(p.parse_args())
