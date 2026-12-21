"""Use the local Gemma language backbone to match new descriptions to demonstrated acting styles."""

import argparse
import json
import re
import shutil
import string
from itertools import pairwise
from pathlib import Path

import torch


def option_scores(policy, questions, weight):
    tokenizer = policy.processor.tokenizer
    prompts = [
        tokenizer.apply_chat_template(
            [dict(role="user", content=q)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q in questions
    ]
    encoded = tokenizer(prompts, padding=True, return_tensors="pt").to(policy.device)
    hidden = (
        policy.backbone(**encoded, use_cache=False).last_hidden_state[:, -1].float()
    )
    return hidden @ weight.T


class RoleReranker:
    """Resolve competing characters when a prompt assigns several roles."""

    def __init__(self, path):
        data = json.loads(path.read_bytes())
        self.weights = data["weights"]
        self.intercept = data["intercept"]
        self.threshold = data["threshold"]
        self.rerank_weight = data["rerank_weight"]

    def needs_comparison(self, text):
        words = re.findall(r"[\w]+|[^\w\s]", text.casefold())
        terms = set(words)
        terms.update(f"{a} {b}" for a, b in pairwise(words))
        return (
            self.intercept + sum(self.weights.get(t, 0) for t in terms)
            >= self.threshold
        )

    def choose(self, policy, texts, scores, choices, weight):
        selected = scores.argmax(1).tolist()
        indices = [i for i, text in enumerate(texts) if self.needs_comparison(text)]
        if not indices:
            return selected
        shortlist = torch.argsort(scores[indices], descending=True, stable=True)[
            :, :2
        ].tolist()
        details = [f"{o['name']}. {o['detail']}" for o in choices]
        gaps = []
        for first in (0, 1):
            questions = []
            for i, pair in zip(indices, shortlist, strict=True):
                a, b = pair[first], pair[1 - first]
                questions.append(
                    "What personality must the robot itself portray in the following scene? "
                    "Read the entire direction. A character that the robot meets, quotes, or "
                    "previously played should only influence the answer if it is also the robot’s "
                    f"CURRENT assignment.\n\n{texts[i]}\n\nThe robot itself is playing one of "
                    f"these two styles:\nA. {details[a]}\nB. {details[b]}\n"
                    "Which style did the director give the robot? Reply A or B."
                )
            result = option_scores(policy, questions, weight[:2])
            gaps.append(result[:, first] - result[:, 1 - first])
        binary = gaps[0] + gaps[1]
        for j, (i, (a, b)) in enumerate(zip(indices, shortlist, strict=True)):
            if -binary[j] > self.rerank_weight * (scores[i, a] - scores[i, b]):
                selected[i] = b
        return selected


def build(base, output):
    from .conversation import PERSONAS
    from .personas import PROFILES

    bank = json.loads((base / "style-bank.json").read_bytes())
    systems = {s["system"] for s in bank["samples"]}
    choices = [
        dict(
            name=p.name,
            detail=p.direction,
            system=f"You are Loopy. {p.direction} Respect a held head and deliberate instructions.",
        )
        for p in PROFILES.values()
    ]
    for name, system in zip(
        ("Shy playful companion", "Outgoing explorer"), PERSONAS, strict=True
    ):
        choices.append(
            dict(
                name=name, detail=system.removeprefix("You are Loopy. "), system=system
            )
        )
    if {c["system"] for c in choices} != systems:
        raise ValueError(
            "acting style options must correspond to the training performances"
        )
    shutil.copytree(base, output)
    (output / "style-language.json").write_text(json.dumps(choices, indent=2))


class StyleLanguage:
    def __init__(self, path):
        self.choices = json.loads(path.read_bytes())
        self.known = {r["system"] for r in self.choices}
        self.cache = {}
        roles = path.with_name("style-roles.json")
        self.roles = RoleReranker(roles) if roles.exists() else None

    @torch.inference_mode()
    def resolve(self, policy, texts):
        # A batch may include a cached hit just as its new descriptions fill the cache.
        resolved = {t: self.cache[t] for t in texts if t in self.cache}
        novel = list(
            dict.fromkeys(t for t in texts if t not in self.known and t not in resolved)
        )
        if novel:
            tokenizer = policy.processor.tokenizer
            count = len(self.choices)
            letters = string.ascii_uppercase[:count]
            tokens = [tokenizer.encode(c, add_special_tokens=False) for c in letters]
            if any(len(ids) != 1 for ids in tokens):
                raise ValueError(
                    "pinned tokenizer must have single-letter option tokens"
                )
            ids = [v[0] for v in tokens]
            weight = policy.backbone.get_input_embeddings().weight[ids].float()
            scores = None
            # Rotating the choices counteracts a decoder's preference for particular letters.
            for offset in (0, count // 2):
                order = list(range(offset, count)) + list(range(offset))
                options = "\n".join(
                    f"{letter}. {self.choices[j]['name']}. {self.choices[j]['detail']}"
                    for letter, j in zip(letters, order, strict=True)
                )
                questions = [
                    f"Choose the robot acting style closest to the requested personality. "
                    f"Compare attitude, timing and movements.\n{options}\nRequested personality: {t}"
                    "\nReply with a single option letter."
                    for t in novel
                ]
                logits = option_scores(policy, questions, weight)[
                    :, [order.index(j) for j in range(count)]
                ]
                scores = logits if scores is None else scores + logits
            chosen = (
                self.roles.choose(policy, novel, scores, self.choices, weight)
                if self.roles is not None
                else scores.argmax(1).tolist()
            )
            for t, j in zip(novel, chosen, strict=True):
                resolved[t] = self.choices[j]["system"]
                self.cache[t] = resolved[t]
            while len(self.cache) > 128:
                del self.cache[next(iter(self.cache))]
        return [resolved.get(t, t) for t in texts]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.checkpoint, args.output)
