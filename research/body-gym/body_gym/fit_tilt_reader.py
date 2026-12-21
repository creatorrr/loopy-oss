"""Fit the optional lateral-tilt reader from cached frozen E4B representations."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F


def ridge(x, labels, classes, regularization):
    kernel = x @ x.T
    kernel.diagonal().add_(regularization)
    targets = F.one_hot(labels, classes).float()
    return x.T @ torch.linalg.solve(kernel, targets)


def intent_inputs(features, mean, scale):
    return F.normalize(((features - mean) / scale).clamp(-8, 8))


def fit(train, validation, prompt):
    # Role is 0 for another request, 1 for left and 2 for right. The other
    # columns index speed and amount in the order stored below.
    labels = train["labels"]
    positive = labels[:, 0] != 0
    motion = F.normalize(train["movement"].float()[positive])
    controls = torch.cat([
        ridge(motion, labels[positive, 0] - 1, 2, .02),
        ridge(motion, labels[positive, 1], 3, .02),
        ridge(motion, labels[positive, 2], 3, .02),
    ], dim=1)
    raw = train["intent"].float()
    mean, scale = raw.mean(0), raw.std(0).clamp_min(.1)
    x = intent_inputs(raw, mean, scale)
    val = intent_inputs(validation["intent"].float(), mean, scale)
    old = validation["original"]
    truth = validation["labels"]
    modifiers = F.normalize(validation["movement"].float()) @ controls
    proposal = torch.stack((
        1 + modifiers[:, :2].argmax(1), modifiers[:, 2:5].argmax(1),
        modifiers[:, 5:].argmax(1),
    ), dim=1)
    is_request = truth[:, 0] != 0
    dialogue = validation["provider"]
    best = None
    for reg in (.004, .02, .08, .25, .8):
        intent = ridge(x, positive.long(), 2, reg)
        scores = val @ intent
        confidence = scores[:, 1] - scores[:, 0]
        for yes in (-.15, 0, .12, .24, .36, .48, .60, .72, .84):
            for no in (-.75, -.5, -.33, -.15, 0, .12, .24, .36, .48, .60, .72):
                if no >= yes:
                    continue
                accept = (confidence >= yes) | ((old[:, 0] == proposal[:, 0]) & (confidence > no))
                predicted = torch.where(accept[:, None], proposal, old)
                predicted[confidence <= no, 0] = 0
                correct = is_request & predicted.eq(truth).all(1)
                false = ~is_request & (predicted[:, 0] != 0)
                hits, errors = int(correct.sum()), int(false.sum())
                # Prioritize fewer false activations at >=80% complete command
                # accuracy on validation. Break ties using the dialogue subset.
                score = hits - 10 * errors + 3 * int((correct & dialogue).sum()) - 30 * int((false & dialogue).sum())
                rank = (hits >= .80 * int(is_request.sum()), -errors, score, -round(yes - no, 2), -reg)
                if best is None or rank > best[0]:
                    best = (rank, intent, yes, no)
    _, intent, yes, no = best
    return dict(
        prompt=prompt, intent=intent.cpu(), mean=mean.cpu(), scale=scale.cpu(),
        weight=controls.cpu(), yes=yes, no=no, tempos=["quick", "normal", "slow"],
        amounts=["small", "medium", "large"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="Directory containing train.pt, validation.pt and prompt.txt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = [
        torch.load(args.features / name, map_location=args.device, weights_only=True)
        for name in ("train.pt", "validation.pt")
    ]
    reader = fit(*data, (args.features / "prompt.txt").read_text())
    with args.output.open("xb") as f:
        torch.save(reader, f)
