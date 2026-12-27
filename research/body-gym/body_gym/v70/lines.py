"""What kind of line is being said: many written examples, and a small encoder that reads a line while it unfolds.

It answers what is happening (a joke, bad news, a call for Loopy), never what to do about it. Half of
the training lines are cut off at some word, so that its certainty grows as the words arrive.

    python -m body_gym.v70.lines write BOOK.json --per 320             # for training
    python -m body_gym.v70.lines write OTHER.json --per 16 --other     # by another writer, only ever for testing
    python -m body_gym.v70.lines label BOOK.json                       # a second opinion on what each line is doing
    python -m body_gym.v70.lines train VOICES.json BOOK.json OTHER.json OUT --base jhu-clsp/ettin-encoder-68m
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import numpy as np

from . import ledger
from .generate_voices import GOOGLE, LOOPY, ROOM, WRITER

OTHER, SECOND = "gpt-5.4-mini", "gpt-6.1-sol"
# Kinds the scenes do not voice yet, but a room is full of.
ACTS = dict(loopy=LOOPY, room=ROOM | {
    "scold": "scolding the robot, or being let down by something it did", "sorry": "apologising to the robot, comforting it or making up with it",
    "hello": "greeting the robot on coming in or waking up", "goodbye": "saying goodbye or good night to the robot",
    "play": "inviting the robot to play, dance, sing or copy them"})
PLACES = ("making dinner", "homework at the table", "a video call about work", "guests arriving for a party", "a rainy Sunday", "packing for a trip", "a board game",
          "someone home ill", "late at night", "early morning before coffee", "fixing something broken", "watching a match", "a student flat", "a workshop",
          "a hospital waiting room", "a birthday", "moving house", "a quiet office", "looking after a toddler", "after an exam", "a pet misbehaving", "a delivery at the door")
PEOPLE = ("a child of eight", "a teenager", "a tired parent", "a grandparent", "a flatmate", "a very dry engineer", "a nurse after a shift", "someone who learnt English late",
          "a cheerful neighbour", "a shy visitor", "a loud uncle", "a teacher", "a couple who know each other well", "a student", "a musician", "a shop owner")
SIZES = ("2 to 6 words", "5 to 12 words", "10 to 22 words", "2 to 30 words")
BATCH = 40


def order(who, act, k, rng):
    speaker = ("Loopy, a small desk robot chatting with a friend: plain, warm, curious, funny by understatement, short everyday sentences"
               if who == "loopy" else f"people such as {', '.join(rng.sample(PEOPLE, 3))}, in a room with a small desk robot called Loopy")
    return (f"Write {BATCH} different lines, as really spoken aloud. Speaker: {speaker}. In every line the speaker is {ACTS[who][act]}. "
            f"Moments to draw on: {'; '.join(rng.sample(PLACES, 4))}. Length: {rng.choice(SIZES)}. Batch {k}. Many should show what they are doing only by "
            "implication, without the obvious words for it. Include hesitations, half sentences and slang where natural. No two alike, no stage directions, "
            "no names of real people, brands or characters.")


async def ask(client, prompt, other):
    if other:
        r = await client.post("https://api.openai.com/v1/responses", headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}, json=dict(
            model=OTHER, input=prompt + " Answer with a JSON object {\"lines\": [strings]} only.", text=dict(format=dict(type="json_object"))))
        r.raise_for_status()
        reply = r.json()
        text = next(c["text"] for o in reply["output"] if o["type"] == "message" for c in o["content"])
        return json.loads(text)["lines"], (reply["usage"]["input_tokens"] + 6 * reply["usage"]["output_tokens"]) / 1e6  # at or above list price
    r = await client.post(f"{GOOGLE}{WRITER}:generateContent", headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, json=dict(
        contents=[dict(parts=[dict(text=prompt)])],
        generationConfig=dict(temperature=1.2, responseMimeType="application/json", responseSchema=dict(type="ARRAY", items=dict(type="STRING")))))
    r.raise_for_status()
    reply = r.json()
    use = reply.get("usageMetadata", {})
    return (json.loads(reply["candidates"][0]["content"]["parts"][-1]["text"]),
            (use.get("promptTokenCount", 0) * .75 + (use.get("candidatesTokenCount", 0) + use.get("thoughtsTokenCount", 0)) * 3.75) / 1e6)


async def label(path, size=30, parallel=24):
    """Adds ``seen``: what a strong model, which does not know the writer's order, hears in each line, as chances of two kinds."""
    rows, gate = json.loads(path.read_text()), asyncio.Semaphore(parallel)

    async def batch(client, who, part):
        kinds = "\n".join(f"{k}: {v}" for k, v in ACTS[who].items())
        speaker = "Loopy, a small desk robot, says" if who == "loopy" else "People in a room with a small desk robot called Loopy say"
        prompt = (f"{speaker} the lines below. For each, name the kind that fits best and the second best, with the chance of each.\nKINDS\n{kinds}\nLINES\n"
                  + "\n".join(f"{i}. {r['text']}" for i, r in enumerate(part))
                  + '\nAnswer with JSON {"answers": [[line number, best kind, chance, second kind, chance], ...]} for every line.')
        async with gate:
            for attempt in range(4):
                key = ledger.reserve("teacher", 0.08, f"second opinion {who}")
                try:
                    r = await client.post("https://api.openai.com/v1/responses", headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}, json=dict(
                        model=SECOND, input=prompt, reasoning=dict(effort="low"), text=dict(format=dict(type="json_object"))))
                    r.raise_for_status()
                    reply = r.json()
                    ledger.settle(key, (4 * reply["usage"]["input_tokens"] + 24 * reply["usage"]["output_tokens"]) / 1e6)  # at or above list price
                    text = next(c["text"] for o in reply["output"] if o["type"] == "message" for c in o["content"])
                    for i, *pairs in json.loads(text)["answers"]:
                        part[i]["seen"] = {k: float(p) for k, p in zip(pairs[::2], pairs[1::2], strict=False) if k in ACTS[who]}
                    return
                except (httpx.HTTPError, KeyError, IndexError, StopIteration, TypeError, ValueError):
                    ledger.settle(key, 0.08)
                    await asyncio.sleep(3 * 2**attempt)

    async with httpx.AsyncClient(timeout=180) as client:
        await asyncio.gather(*(batch(client, who, mine[i:i + size]) for who in ACTS for mine in [[r for r in rows if r["who"] == who]] for i in range(0, len(mine), size)))
    path.write_text(json.dumps(rows, indent=0))
    seen = [r for r in rows if r.get("seen")]
    print(len(seen), "of", len(rows), "labelled, agreeing with the writer", round(np.mean([max(r["seen"], key=r["seen"].get) == r["act"] for r in seen]), 3))


async def write(path, per, other, parallel=16):
    gate, found = asyncio.Semaphore(parallel), {}

    async def batch(client, who, act, k):
        async with gate:
            for attempt in range(4):
                key = ledger.reserve("teacher", 0.03, f"lines {who}/{act}")
                try:
                    texts, usd = await ask(client, order(who, act, k, random.Random(f"{who}{act}{k}{other}")), other)
                except (httpx.HTTPError, KeyError, IndexError, StopIteration, json.JSONDecodeError):
                    ledger.settle(key, 0.03)  # it may have been billed
                    await asyncio.sleep(3 * 2**attempt)
                    continue
                ledger.settle(key, usd)
                for text in (" ".join(str(t).split()) for t in texts):
                    if 1 <= len(text.split()) <= 60:
                        found.setdefault((who, text.lower()), dict(who=who, act=act, text=text))
                return
            print("lost a batch of", who, act, flush=True)

    async with httpx.AsyncClient(timeout=180) as client:
        await asyncio.gather(*(batch(client, who, act, k) for who, acts in ACTS.items() for act in acts for k in range(-(-per // BATCH))))
    path.write_text(json.dumps(list(found.values()), indent=0))
    print(len(found), "lines", Counter(r["act"] for r in found.values()).most_common()[-3:])


def words_of(text):
    return frozenset(re.findall(r"[a-z']+", text.lower().replace("’", "'")))


def without_copies(rows, held, most=0.6):
    """The rows that share few words with every held-out line, so that a test cannot be passed from memory."""
    held = [(w, len(w)) for w in {words_of(r["text"]) for r in held} if w]
    def fresh(w):
        return not any((same := len(w & h)) and same / (len(w) + n - same) >= most for h, n in held)
    return [r for r in rows if fresh(words_of(r["text"]))]


def heard(row, share=1.0, plain=False):
    """What a transcript holds after ``share`` of the line. A line that goes on ends in dots."""
    words = row["text"].split()
    k = max(1, round(share * len(words)))
    text = " ".join(words[:k])
    if plain:  # some recognisers give neither capitals nor marks
        text = re.sub(r"[^a-z' ]", "", text.lower().replace("’", "'"))
    return f"{row['who']}: {text}{' ...' if k < len(words) else ''}"


def meant(row):
    """{act: chance}, half from the writer and half from the second opinion. Many lines are honestly two things."""
    seen = row.get("seen") or {row["act"]: 1.0}
    out = Counter({k: 0.5 * p / max(1e-6, sum(seen.values())) for k, p in seen.items()})
    out[row["act"]] += 0.5
    return out


class Reader:
    """An encoder with one row of outputs for all acts. Those of the other speaker are ruled out."""

    def __init__(self, base, device="cuda"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.names = [(who, act) for who in ACTS for act in ACTS[who]]
        self.torch, self.device, self.heat = torch, device, 1.0
        self.tok = AutoTokenizer.from_pretrained(base)
        self.net = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(self.names)).to(device)
        self.allowed = {who: torch.tensor([w == who for w, _ in self.names], device=device) for who in ACTS}

    def logits(self, texts):
        x = self.tok(texts, padding=True, truncation=True, max_length=96, return_tensors="pt").to(self.device)
        out = self.net(**x).logits.float() / self.heat
        return out.masked_fill(~self.torch.stack([self.allowed[t.split(":")[0]] for t in texts]), -1e4)

    def chances(self, texts):
        self.net.eval()
        with self.torch.inference_mode():
            return self.torch.cat([self.logits(texts[i:i + 256]).softmax(-1) for i in range(0, len(texts), 256)]).cpu().numpy()

    def fit(self, rows, epochs=6, batch=64, rate=5e-5, seed=0):
        torch, rng = self.torch, np.random.default_rng(seed)
        opt = torch.optim.AdamW(self.net.parameters(), rate, weight_decay=0.01)
        steps = int(epochs * len(rows) / batch)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.1)
        count = Counter((r["who"], r["act"]) for r in rows)
        odds = np.array([count[r["who"], r["act"]] ** -0.5 for r in rows])
        self.net.train()
        for _ in range(steps):
            some = [rows[i] for i in rng.choice(len(rows), batch, p=odds / odds.sum())]
            texts = [heard(r, 1.0 if rng.random() < 0.5 else rng.uniform(0.1, 1.0), rng.random() < 0.4) for r in some]
            wanted = torch.zeros(batch, len(self.names), device=self.device)
            for i, r in enumerate(some):
                for act, p in meant(r).items():
                    wanted[i, self.names.index((r["who"], act))] = p
            with torch.autocast(self.device, torch.bfloat16, enabled=self.device == "cuda"):
                loss = torch.nn.functional.cross_entropy(self.logits(texts), wanted)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            plan.step()
            opt.zero_grad()

    def calibrate(self, rows):
        """One temperature, so that 0.7 means right seven times in ten."""
        wanted = np.array([self.names.index((r["who"], r["act"])) for r in rows for _ in range(4)])
        raw = np.log(self.chances([heard(r, s) for r in rows for s in (0.25, 0.5, 0.75, 1.0)]) + 1e-9)
        def cost(heat):
            p = np.exp(raw / heat)
            return -np.log(p[np.arange(len(p)), wanted] / p.sum(1)).mean()
        self.heat = float(min(np.linspace(0.6, 3, 49), key=cost))


def grade(reader, rows, share, plain=False):
    """(share right, share right among answers at 0.5 or surer, share of lines with such an answer)

    Right is what the writer meant or what the second opinion heard first.
    """
    p = reader.chances([heard(r, share, plain) for r in rows])
    right = np.array([reader.names[k][1] in (r["act"], max(r.get("seen") or [""], key=(r.get("seen") or {}).get)) for k, r in zip(p.argmax(1), rows, strict=True)])
    sure = p.max(1) >= 0.5
    return right.mean(), right[sure].mean() if sure.any() else np.nan, sure.mean()


def train(voices, book, other, out, base, epochs, device):
    voiced, more, outside = (json.loads(Path(p).read_text()) for p in (voices, book, other))
    voiced = [r for r in voiced if r["usable"]]
    dev = [r for r in voiced if r["split"] == "dev"]
    lines = [r for r in voiced if r["split"] == "train"] + without_copies(more, [r for r in voiced if r["split"] != "train"] + outside)
    np.random.default_rng(0).shuffle(lines)
    check, lines = lines[:600], lines[600:]
    print(f"{len(lines)} lines to learn from, {len(dev)} dev, {len(outside)} by another writer", flush=True)
    reader = Reader(base, device)
    reader.fit(lines, epochs)
    reader.calibrate(check)
    groups = {f"{name}, {who}": [r for r in rows if r["who"] == who] for name, rows in (("dev", dev), ("other writer", outside)) for who in ACTS}
    for name, rows in groups.items():
        print(name, len(rows), " ".join(f"{s:.0%}: {a:.2f} (sure {b:.2f} of {c:.2f})" for s in (0.25, 0.5, 0.75, 1.0) for a, b, c in [grade(reader, rows, s)]),
              f"no marks {grade(reader, rows, 1.0, True)[0]:.2f}", flush=True)
    mixed = defaultdict(Counter)
    p = reader.chances([heard(r) for r in outside]).argmax(1)
    for r, k in zip(outside, p, strict=True):
        mixed[r["act"]][reader.names[k][1]] += 1
    print("mostly taken for something else:", {k: v.most_common(3) for k, v in mixed.items() if v[k] < 0.6 * v.total()})
    out.mkdir(parents=True, exist_ok=True)
    reader.net.save_pretrained(out)
    reader.tok.save_pretrained(out)
    (out / "reader.json").write_text(json.dumps(dict(base=base, heat=reader.heat, names=reader.names)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    does = p.add_subparsers(dest="do", required=True)
    w = does.add_parser("write")
    w.add_argument("path", type=Path)
    w.add_argument("--per", type=int, default=320)
    w.add_argument("--other", action="store_true")
    does.add_parser("label").add_argument("path", type=Path)
    t = does.add_parser("train")
    for name in ("voices", "book", "other", "out"):
        t.add_argument(name, type=Path)
    t.add_argument("--base", default="jhu-clsp/ettin-encoder-68m")
    t.add_argument("--epochs", type=float, default=6)
    t.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.do == "write":
        asyncio.run(write(a.path, a.per, a.other))
    elif a.do == "label":
        asyncio.run(label(a.path))
    else:
        train(a.voices, a.book, a.other, a.out, a.base, a.epochs, a.device)


if __name__ == "__main__":
    main()
