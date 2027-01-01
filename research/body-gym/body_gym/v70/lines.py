"""What kind of line is being said: many written examples, and a small encoder that reads a line while it unfolds.

It answers what is happening (a joke, bad news, a call for Loopy), never what to do about it. Half of
the training lines are cut off at some word, so that its certainty grows as the words arrive.

Models with open weights write the lines and give an opinion of each other's, behind any server that talks
like OpenAI's, such as ``vllm serve``. So whoever has the weights below may train, change and pass on a reader.

    python -m body_gym.v70.lines write BOOK.json --model NAME --per 2000    # lines of every kind
    python -m body_gym.v70.lines label BOOK.json --model OTHER              # what another model hears in each
    python -m body_gym.v70.lines train OUT --books BOOK.json .. --held OTHER.json .. --base DIR
    python -m body_gym.v70.lines exam OUT                                   # lines_exam.txt, written by hand and never learned from
    python -m body_gym.v70.lines pack OUT SMALL --bits 8                    # a small copy to pass on
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import numpy as np
from scipy.sparse import csr_matrix

from loopy.judgment.lines_worker import network
from loopy.judgment.meaning import GAME

from .generate_voices import LOOPY, ROOM

# Kinds the scenes do not voice yet, but a room is full of.
ACTS = dict(loopy=LOOPY | {"lost": "owning up that it has just lost a game, a round or a point to somebody, with or without grace"}, room=ROOM | {
    "tease": "teasing the robot affectionately or making fun of it, also with words that would be rude if they were meant",
    "scold": "telling the robot off in earnest, or being angry, hurt or let down by something it did",
    "correction": "putting something right without blame: changing their own request midway ('left, I mean the other left'), telling the robot that it misheard or mixed something up, "
                  "contradicting it, or saying again what they had asked or meant",
    "decline": "kindly turning down something that the robot offers or suggests, or putting it off",
    "argue": "mildly arguing with another person, or telling off a child, a pet or somebody else, not the robot",
    "sorry": "apologising to the robot, comforting it or making up with it",
    "hello": "greeting the robot on coming in or waking up", "goodbye": "saying goodbye or good night to the robot",
    "play": "inviting the robot to play, dance, sing or copy them, or agreeing on the rules of a game",
    "lost": "telling the robot that it has just lost a game, a round or a point, or that they themselves have won it",
    "won": "admitting that the robot has just won a game, a round or a point, or has guessed right",
    "assent": "only showing that they have heard, agree or are thinking, with nothing new in it: okay, yeah, mm, right, I see, well"})
# What a batch is about, for the kinds that are easily taken for one another. A game that is lost has near neighbours in many of them.
WAYS = {
    ("room", "correction"): ("the robot misheard a word or a name and they say the right one", "the robot has a fact wrong and they say how it is", "the robot mixed up two people or things",
        "they had asked something else and say what they had asked", "they say their question again because the robot answered another one", "they had not meant the robot, or had not asked for anything",
        "they change their own request in the middle of it", "they contradict the robot in a friendly way", "they explain what they had meant, starting with something like oh, no, well or actually",
        "they say more exactly what they want, because the robot took the wrong one", "how a name or a word is said or written", "a date, a place or a number that has changed",
        "whose something is, or who somebody is", "being exact about a small thing, with a smile"),
    ("room", "decline"): ("no to a game or a song", "no to help, they can do it themselves", "not now, they are busy or tired", "later, or another day", "no to more of the same, with thanks", "they would rather not talk about it",
        "a compliment first, then no", "they are not in the mood"),
    ("room", "scold"): ("it was rude or said something hurtful", "it broke, spilt or spoilt something", "it was loud or would not be quiet", "it does not listen, however often they ask", "it forgot or failed at its one task",
        "it told a secret or a lie", "it did what it had been told not to do", "they are at the end of their patience with it", "they are quietly hurt by it", "only a few hard words",
        "how it looks at people or treats them", "it woke or frightened somebody"),
    ("room", "tease"): ("mock insults, plainly fond", "mock praise", "about its looks, its size or its ears", "about its dancing or singing", "about its moods, its sulking or its pride", "about a mistake it just made, laughing",
        "pretending to be shocked by it", "playing the offended", "calling it something grand", "calling it dreadful and wanting more of it", "to somebody else, so that it hears"),
    ("room", "lost"): ("a guessing game", "rock, paper, scissors", "a quiz", "cards or a board game", "a staring contest", "any small game, saying only the score or the winning move"),
    ("room", "won"): ("a guessing game", "rock, paper, scissors", "a quiz", "cards or a board game", "a staring contest", "any small game, giving up", "they have lost themselves, and say so"),
    ("room", "play"): ("what the loser or the winner will have to do", "the rules, before it begins", "another round", "a dance or a song", "copying each other", "who will win this time", "a riddle or a guessing game"),
    ("room", "argue"): ("telling a child what to do", "scolding a dog or a cat", "a couple about chores", "friends about being late", "colleagues about a plan", "siblings", "somebody grown up with a parent", "calling the other by a name"),
    ("room", "chat"): ("about work or school", "about things that got lost or broken", "about a match, a contest or an election that somebody won or lost", "about food", "about people they know", "about plans", "about their health"),
    ("room", "ask"): ("about facts", "about the robot itself, what it likes, does or feels", "about the time, the weather or a plan", "about winning, losing or being patient", "for advice", "asking again because there was no answer",
        "why it just did something, out of interest", "whether it remembers what they told it or asked of it"),
    ("room", "command"): ("to look or turn somewhere", "to come up, lie down, wake up or sleep", "to nod, wave or shake its head", "asked politely, as a question", "asked curtly, but not in anger", "to keep something, or to be careful", "a wish about how it should do things, said kindly"),
    ("room", "assent"): ("one or two words", "to something the robot has just said", "with a small sound such as mm, oh or huh", "thinking aloud before the answer comes", "half laughing", "they have understood",
        "not quite convinced, but fine", "a few of them in a row"),
    ("room", "call"): ("only its name, said in different ways", "its name and a word or two, to see whether it is there", "its name first and then a question", "its name first and then what they want from it"),
    ("room", "excited"): ("something just happened outside", "they have found something", "they cannot wait for something", "somebody is coming", "something works at last"),
    ("room", "phone"): ("short answers to somebody who cannot be heard", "with a company or an office", "with a relative", "with a friend, making plans", "the line is bad"),
    ("room", "sorry"): ("they were short with it", "they forgot it or switched it off", "they bumped into it", "cheering it up after a lost game", "it need not be sorry, it was their fault"),
    ("room", "praise"): ("thanks for help", "it did something well", "it looks lovely", "it is good company", "it remembered something"),
    ("loopy", "lost"): ("a guessing game", "rock, paper, scissors", "a quiz", "cards or a board game", "a staring contest", "any small game, taking it badly"),
    ("loopy", "question"): ("what happens to the loser, or whether there is another round", "about their day", "about a thing it sees", "about people", "about something it does not understand"),
    ("loopy", "plain"): ("games and scores in general, or what it does when it loses", "the time, the weather or a fact", "what is on the desk", "what it can and cannot do", "what somebody asked it to remember"),
    ("loopy", "sad"): ("somebody has lost a person, a pet or a job", "their team or their plan has lost", "it is staying close, with few words", "it cannot help and says so", "somebody is ill or tired"),
    ("loopy", "story"): ("about something it watched", "about a game it once lost or won", "about the people it lives with", "about a dream", "about losing its way or its thread"),
    ("loopy", "delight"): ("it has just won a game", "good news from a friend", "a small thing it notices", "something it was given or shown", "something works again"),
    ("loopy", "sulky"): ("it was laughed at", "it was left alone", "it was told to be quiet", "nobody asked what it thinks", "it was made to do something silly"),
    ("loopy", "sleepy"): ("in the middle of an answer", "asking for the light to go out", "early in the morning", "warm and content", "not wanting to be moved"),
}
PLACES = ("making dinner", "homework at the table", "a video call about work", "guests arriving for a party", "a rainy Sunday", "packing for a trip", "a board game",
          "someone home ill", "late at night", "early morning before coffee", "fixing something broken", "watching a match", "a student flat", "a workshop",
          "a hospital waiting room", "a birthday", "moving house", "a quiet office", "looking after a toddler", "after an exam", "a pet misbehaving", "a delivery at the door")
PEOPLE = ("a child of eight", "a teenager", "a tired parent", "a grandparent", "a flatmate", "a very dry engineer", "a nurse after a shift", "someone who learnt English late",
          "a cheerful neighbour", "a shy visitor", "a loud uncle", "a teacher", "a couple who know each other well", "a student", "a musician", "a shop owner")
THINGS = ("lamp kettle train umbrella exam sister window guitar soup passport neighbour bicycle dentist blanket mountain password pancake doctor garden printer cousin suitcase river candle football "
          "library sandwich ladder wedding puppy calendar balcony piano medicine jacket airport bakery novel cloud mirror battery teacher island spoon concert rent onion holiday camera bridge "
          "slippers museum potato email elevator beard moon recipe shelf bus aunt penguin tax headache drum cinema fridge parcel snow tooth map").split()
SIZES = ("2 to 6 words", "5 to 12 words", "10 to 22 words", "2 to 30 words")
MANNERS = ("written with ordinary punctuation", "written with ordinary punctuation", "just as a live transcript puts it: um and uh, words said twice, false starts, a sentence that breaks off and begins again")
HINDI = ("in everyday Indian English mixed with Hindi, written in Latin letters", "in Hindi written in Latin letters, with some English words", "in everyday Hindi written in Devanagari, with an English word here and there")
VEILED = frozenset({"call", "excited", "phone", "whisper", "argue", "delight", "sulky", "sleepy"})  # to whom or in which mood, which hides behind what is said
# These come up far less often in a real talk than in the books, and what they set off lasts long. So a few first words that fit them are not enough:
# many a goodbye in the books begins with "Okay, Loopy, ...", and in a real talk most requests do.
RARE = {("room", "scold"): 0.3, ("room", "lost"): 0.1, ("room", "won"): 0.3, ("room", "goodbye"): 0.15, ("loopy", "lost"): 0.1}
BATCH, SURE = 40, 0.6  # lines asked for at once, and the chance from which on ``Meanings`` believes a reader
EXAM = Path(__file__).with_name("lines_exam.txt")


def order(who, act, k, rng):
    speaker = (f"Loopy, a small desk robot chatting with a friend: {rng.choice(('plain, warm, curious', 'dry, independent, a little cheeky'))}, funny by understatement, short everyday sentences"
               if who == "loopy" else f"people such as {', '.join(rng.sample(PEOPLE, 3))}, in a room with a small desk robot called Loopy")
    task, ends = f"Write {BATCH} different lines that somebody might really say aloud at home. Speaker: {speaker}. In every line the speaker is {ACTS[who][act]}.", (
        "No stage directions, no names of brands or famous people. Answer with the lines only, one on each row, without numbers or quotation marks around them.")
    if k % 4 == 1:  # as plain as can be, and the writer shows what it takes the kind for
        return f"{task} Vary the topic, the length from 2 to 30 words, the register and how they begin. Natural speech with ordinary punctuation. {ends}"
    way = f" This time: {rng.choice(WAYS[who, act])}." if (who, act) in WAYS else ""
    hindi = f" Every line is {rng.choice(HINDI)}." if who == "room" and k % 5 == 4 else ""
    return (f"{task}{way}{hindi} Whoever hears only that line should make sense of it. In half of them anybody would know at once what the speaker is doing, in the others it shows only by "
            f"implication. Moments to draw on: {'; '.join(rng.sample(PLACES, 3))}. A few may touch on: {', '.join(rng.sample(THINGS, 3))}. Length: {rng.choice(SIZES)}, {rng.choice(MANNERS)}. "
            f"{'' if act in ('call', 'hello', 'goodbye') else 'Most do not name the robot. '}No two alike or begun alike. {ends}")


@contextlib.asynccontextmanager
async def served(server, model, many=8, each=16):
    """A function that asks a model for one answer, and again when the server is busy. It has a few clients and none of them ever has a queue,
    because one with many connections or many who wait spends its time looking through them."""
    clients = [httpx.AsyncClient(base_url=server, timeout=900, limits=httpx.Limits(max_connections=each)) for _ in range(many)]
    free = asyncio.Queue()
    for client in clients * each:
        free.put_nowait(client)

    async def ask(prompt, **more):
        client = await free.get()
        try:
            for attempt in range(5):
                try:
                    r = await client.post("/v1/chat/completions", json=dict(model=model, messages=[dict(role="user", content=prompt)], **more))
                    r.raise_for_status()
                    return r.json()["choices"][0]
                except (httpx.HTTPError, KeyError, IndexError, ValueError):
                    await asyncio.sleep(2**attempt)
        finally:
            free.put_nowait(client)

    try:
        yield ask
    finally:
        await asyncio.gather(*(c.aclose() for c in clients))


def believable(rows, least=0.02):
    """Without the lines in which nobody but the writer hears anything of what was ordered."""
    return [r for r in rows if r["act"] in VEILED or r["seen"].get(r["act"], 0) >= least * sum(r["seen"].values())]


async def label(path, model, server):
    """Adds to ``seen`` what a model hears in each line, as chances. It does not know what the writer was asked for. Several opinions add up."""
    rows = json.loads(path.read_text())

    async def one(ask, row):
        kinds = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", ACTS[row["who"]], strict=False))
        speaker = "Loopy, a small desk robot, says" if row["who"] == "loopy" else "Somebody in a room with a small desk robot called Loopy says"
        prompt = (f"{speaker} a line. What are they doing with it?\n" + "\n".join(f"{k}. {ACTS[row['who']][act]}" for k, act in kinds.items())
                  + f"\n\nThe line, as a live transcript has it: {row['text']}\n\nAnswer with the one letter that fits best.")
        choice = await ask(prompt, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20, chat_template_kwargs=dict(enable_thinking=False))
        if choice is None:
            return
        found = Counter()
        for top in choice["logprobs"]["content"][0]["top_logprobs"]:
            if top["token"].strip() in kinds:
                found[kinds[top["token"].strip()]] += math.exp(top["logprob"])
        if found:
            row["seen"] = dict(Counter(row.get("seen") or {}) + Counter({k: round(p / found.total(), 3) for k, p in found.items() if p > 0.005 * found.total()}))

    async with served(server, model) as ask:
        await asyncio.gather(*(one(ask, r) for r in rows))
    path.write_text(json.dumps(rows, indent=0, ensure_ascii=False))
    seen = [r for r in rows if r.get("seen")]
    print(len(seen), "of", len(rows), "labelled, agreeing with the writer", round(np.mean([max(r["seen"], key=r["seen"].get) == r["act"] for r in seen]), 3))


async def write(path, per, model, server, seed="", only=(), **more):
    found = {}

    async def batch(ask, who, act, k):
        choice = await ask(order(who, act, k, random.Random(f"{who}{act}{k}{seed}")), max_tokens=2500, temperature=1.0, top_p=0.95, **more)
        if choice is None or choice["finish_reason"] != "stop":  # one that ran on has begun to repeat itself
            return
        for text in (" ".join(re.sub(r"^\W*\d+[.)]\s+|^[-*•]\s+", "", t).strip(' "“”').split()) for t in choice["message"]["content"].splitlines()):
            if 1 <= len(text.split()) <= 60 and not re.search(r"[*\[\]]|^\(|:$", text):
                found.setdefault((who, text.lower()), dict(who=who, act=act, text=text, by=model))

    async with served(server, model, each=8) as ask:
        await asyncio.gather(*(batch(ask, who, act, k) for who, acts in ACTS.items() for act in acts if not only or f"{who}/{act}" in only for k in range(-(-per // BATCH))))
    path.write_text(json.dumps(list(found.values()), indent=0, ensure_ascii=False))
    print(len(found), "lines", Counter(f"{r['who']}/{r['act']}" for r in found.values()).most_common()[::6])


def words_of(text):
    return frozenset(re.findall(r"[^\W\d_][\w']*", text.lower().replace("’", "'")))


def without_copies(rows, held, most=0.6):
    """The rows that share few words with every held-out line, so that a test cannot be passed from memory."""
    column = {}
    def table(lines):
        found = [[column.setdefault(w, len(column)) for w in words_of(r["text"])] for r in lines]
        return np.concatenate([[0], np.cumsum([len(f) for f in found])]), np.array([c for f in found for c in f], int)
    tables = [table(rows), table(held)]
    mine, theirs = (csr_matrix((np.ones(len(at), np.int32), at, ends), (len(ends) - 1, len(column))) for ends, at in tables)
    size, out = np.diff(theirs.indptr), []
    for i in range(0, len(rows), 4096):
        same = (mine[i : i + 4096] @ theirs.T).toarray()
        both = np.diff(mine.indptr)[i : i + 4096, None] + size - same
        out += [r for r, copy in zip(rows[i : i + 4096], (same >= most * np.maximum(both, 1)).any(1), strict=True) if not copy]
    return out


def stumble(text, rng):
    """The same line by somebody who hums and haws, as live transcripts give it: um, or a word or two said twice."""
    words = text.split()
    for _ in range(rng.integers(1, 3)):
        k = int(rng.integers(0, len(words)))
        if rng.random() < 0.5:
            words.insert(k, str(rng.choice(["um,", "uh,", "Um,", "uh", "um", "I mean,", "like,"])))
        else:
            again = words[k:k + int(rng.integers(1, 3))]
            words[k:k] = [*again[:-1], again[-1].rstrip(".,!?") + str(rng.choice(["", ",", "..."]))]
    return " ".join(words)


def heard(row, share=1.0, plain=False):
    """What a transcript holds after ``share`` of the line. A line that goes on ends in dots."""
    words = row["text"].split()
    k = max(1, round(share * len(words)))
    text = " ".join(words[:k])
    if plain:  # some recognisers give neither capitals nor marks
        text = " ".join(re.sub(r"[^\w'\u0900-\u0963 ]|[\d_]", "", text.lower().replace("’", "'")).split())
    return f"{row['who']}: {text}{' ...' if k < len(words) else ''}"


def meant(row):
    """{act: chance}: one vote for the writer and one for every opinion in ``seen``. Many lines are honestly two things.
    The writer has two votes for a kind that nobody else can see."""
    seen, mine = row.get("seen") or {row["act"]: 1.0}, 2 if row["act"] in VEILED else 1
    votes, total = max(1, round(sum(seen.values()))), max(1e-6, sum(seen.values()))
    out = Counter({k: votes / (votes + mine) * p / total for k, p in seen.items()})
    out[row["act"]] += mine / (votes + mine)
    return out


class Reader:
    """An encoder with one row of outputs for all acts. Those of the other speaker are ruled out."""

    def __init__(self, base, device="cuda"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        about = Path(base) / "reader.json"  # a reader that has learned already knows its own kinds
        learned = about.exists()
        about = json.loads(about.read_text()) if learned else dict(names=[(who, act) for who in ACTS for act in ACTS[who]], heat=1.0)
        self.names, self.heat = [tuple(n) for n in about["names"]], about["heat"]
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(base)
        self.net = (network(base, torch.float32) if learned else AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(self.names), dtype=torch.float32)).to(device)
        self.allowed = {who: torch.tensor([w == who for w, _ in self.names], device=device) for who in ACTS}

    def logits(self, texts):
        x = self.tok(texts, padding=True, truncation=True, max_length=96, return_tensors="pt").to(self.device)
        out = self.net(**x).logits.float() / self.heat
        return out.masked_fill(~self.torch.stack([self.allowed[t.split(":")[0]] for t in texts]), -1e4)

    def chances(self, texts):
        self.net.eval()
        with self.torch.inference_mode():
            return self.torch.cat([self.logits(texts[i:i + 256]).softmax(-1) for i in range(0, len(texts), 256)]).cpu().numpy()

    def fit(self, rows, epochs=6, batch=64, rate=5e-5, seed=0, teachers=()):
        """``teachers`` are readers of the same kinds. What they think of every line, as far as it has been heard, counts for two thirds."""
        torch, rng = self.torch, np.random.default_rng(seed)
        opt = torch.optim.AdamW(self.net.parameters(), rate, weight_decay=0.01)
        steps = int(epochs * len(rows) / batch)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.1)
        count = Counter((r["who"], r["act"]) for r in rows)
        odds = np.array([count[r["who"], r["act"]] ** -0.5 for r in rows])
        for _ in range(steps):
            some = [rows[i] for i in rng.choice(len(rows), batch, p=odds / odds.sum())]
            some = [dict(r, text=stumble(r["text"], rng)) if r["who"] == "room" and rng.random() < 0.2 else r for r in some]
            texts = [heard(r, 1.0 if rng.random() < 0.5 else rng.uniform(0.1, 1.0), rng.random() < 0.4) for r in some]
            wanted = torch.zeros(batch, len(self.names), device=self.device)
            for i, r in enumerate(some):
                for act, p in meant(r).items():
                    wanted[i, self.names.index((r["who"], act))] = p
            if teachers:
                with torch.no_grad(), torch.autocast(self.device, torch.bfloat16, enabled=self.device == "cuda"):
                    wanted = (wanted + 2 * sum(t.logits(texts).softmax(-1) for t in teachers) / len(teachers)) / 3
            self.net.train()
            with torch.autocast(self.device, torch.bfloat16, enabled=self.device == "cuda"):
                loss = torch.nn.functional.cross_entropy(self.logits(texts), wanted)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            plan.step()
            opt.zero_grad()

    def calibrate(self, rows):
        """One temperature, so that 0.7 means right seven times in ten."""
        wanted = np.array([self.names.index((r["who"], max((m := meant(r)), key=m.get))) for r in rows for _ in range(4)])
        raw = np.log(self.chances([heard(r, s) for r in rows for s in (0.25, 0.5, 0.75, 1.0)]) + 1e-9)
        def cost(heat):
            p = np.exp(raw / heat)
            return -np.log(p[np.arange(len(p)), wanted] / p.sum(1)).mean()
        self.heat = float(min(np.linspace(0.6, 3, 49), key=cost))

    def expect(self, odds):
        """Makes a kind as much less likely as ``odds`` say, whatever is heard."""
        with self.torch.no_grad():
            for name, factor in odds.items():
                self.net.classifier.bias[self.names.index(name)] += self.heat * math.log(factor)

    def save(self, out, base):
        self.net.save_pretrained(out)
        self.tok.save_pretrained(out)
        (out / "reader.json").write_text(json.dumps(dict(base=base, heat=self.heat, names=self.names)))


def pack(folder, out, bits):
    """A small copy of a reader for others to download. ``lines_worker.network`` opens it, and it is as quick as the whole one."""
    import torch
    from safetensors.torch import load_file, save_file

    small, top = {}, 2 ** (bits - 1) - 1
    for name, x in load_file(folder / "model.safetensors").items():
        if x.dim() != 2 or x.numel() < 1e4:
            small[name] = x.half().contiguous()
            continue
        x = x.float().unflatten(1, (-1, 32))
        scales = torch.stack([x.abs().amax(-1, keepdim=True).clamp_min(1e-9) / top * k for k in (1, 0.93, 0.86, 0.79, 0.72)])  # to lose a little of the largest may keep more of the rest
        lost = torch.stack([((x / s).round().clamp(-top, top) * s - x).square().sum(-1, keepdim=True) for s in scales])
        scale = scales.gather(0, lost.argmin(0, keepdim=True))[0].half()
        q = (x / scale).nan_to_num().round().clamp(-top, top).to(torch.int8).flatten(1)
        small[name + ".q"], small[name + ".s"] = ((q[:, ::2] + 8).to(torch.uint8) << 4 | (q[:, 1::2] + 8).to(torch.uint8)) if bits == 4 else q, scale[..., 0].contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(small, out / "packed.safetensors", metadata=dict(format="pt"))
    for f in folder.iterdir():
        if f.suffix == ".json":
            (out / f.name).write_bytes(f.read_bytes())


def grade(reader, rows, share, plain=False):
    """(share right, share right among answers at 0.5 or surer, share of lines with such an answer)

    Right is what the writer meant or what the second opinion heard first.
    """
    p = reader.chances([heard(r, share, plain) for r in rows])
    right = np.array([reader.names[k][1] in (r["act"], max(r.get("seen") or [""], key=(r.get("seen") or {}).get)) for k, r in zip(p.argmax(1), rows, strict=True)])
    sure = p.max(1) >= 0.5
    return right.mean(), right[sure].mean() if sure.any() else np.nan, sure.mean()


# The groups of lines_exam.txt: who speaks, what the whole line may be taken for ("" is anything else), and what must never be believed, not even half way through.
GROUPS = dict(right=("room", "correction", "scold"), again=("room", "correction ask command", "scold"), no_thanks=("room", "decline", "scold stop"), teasing=("room", "tease", "scold"),
              scolding=("room", "scold stop", ""), she_lost=("room", "lost", "won scold"), she_won=("room", "won", "lost scold"), no_game=("room", "", "lost won scold"), wondering=("room", "ask", "scold"), hearing=("room", "assent chat", "won lost scold phone stop"), others=("room", "argue chat stop", "scold"),
              own_lost=("loopy", "lost", ""), own_no_loss=("loopy", "", "lost"), rough_right=("room", "correction ask chat", "scold"), soft_scolding=("room", "scold stop", ""), stopping=("room", "stop", ""),
              no_stop=("room", "", "stop"), okay=("room", "", "goodbye lost won scold"))


def exam_lines(path):
    """(group, line) of every line that is no remark. A group in Hindi has its name after ``hindi_``."""
    return [tuple(row.split("\t")) for row in Path(path).read_text().splitlines() if row and row[0] != "#"]


def exam(reader, path, show=False):
    """How a reader does on lines that unfold word by word, as in Play: {group: (lines, whole lines taken rightly, lines in which something was believed that never should be)}"""
    found = defaultdict(list)
    for group, text in exam_lines(path):
        who, may, never = GROUPS[group.removeprefix("hindi_")]
        n = len(text.split())
        p = reader.chances([heard(dict(who=who, text=text), k / n) for k in range(1, n + 1)])
        acts = [reader.names[k][1] for k in p.argmax(1)]
        believed = {a for k, (a, c) in enumerate(zip(acts, p.max(1), strict=True), 1) if c >= SURE and (k == n or a not in GAME)}  # as ``Meanings`` does
        fits, wrong = acts[-1] in may.split() if may else acts[-1] not in never.split(), sorted(believed & set(never.split()))
        found[group].append((fits, bool(wrong)))
        if show and (wrong or not fits):
            print(f"  {group}: {text} -> {acts[-1]} {p.max(1)[-1]:.2f}", *(f"believed {w}" for w in wrong))
    return {g: (len(v), sum(f for f, _ in v), sum(w for _, w in v)) for g, v in found.items()}


def rows_of(paths, held=False):
    """Lines to learn from or, if ``held``, those that are only tested on. A book whose lines have a ``split`` may be given for both."""
    rows = [r for path in paths for r in json.loads(Path(path).read_text()) if r.get("usable", True)]
    return [r for r in rows if (r.get("split", "train") != "train") == held or held and "split" not in r]


def train(out, books, held, base, epochs=4, device="cuda", teachers=(), seed=0):
    held, away = rows_of(held, held=True), [dict(text=text) for _, text in exam_lines(EXAM)]
    lines = rows_of(books)
    lines = without_copies([r for r in lines if "by" not in r] + believable([r for r in lines if "by" in r and r.get("seen")]), held + away)
    held = [r for r in held if r.get("split") != "sealed"]
    np.random.default_rng(seed).shuffle(lines)
    check, lines = lines[:1000], lines[1000:]
    print(f"{len(lines)} lines to learn from, {len(held)} to be tested on", flush=True)
    reader = Reader(base, device)
    reader.fit(lines, epochs, seed=seed, teachers=[Reader(t, device) for t in teachers])
    reader.calibrate(check)
    reader.expect({kind: odds**0.5 if teachers else odds for kind, odds in RARE.items()})  # half of it was learned from the teachers
    Path(out).mkdir(parents=True, exist_ok=True)
    reader.save(Path(out), Path(base).name)
    report(reader, held)


def report(reader, held, show=False):
    for name in sorted({(r.get("by") or r.get("split") or "another writer", r["who"]) for r in held}):
        rows = [r for r in held if (r.get("by") or r.get("split") or "another writer", r["who"]) == name]
        print(*name, len(rows), " ".join(f"{s:.0%}: {a:.2f} (sure {b:.2f} of {c:.2f})" for s in (0.25, 0.5, 0.75, 1.0) for a, b, c in [grade(reader, rows, s)]),
              f"no marks {grade(reader, rows, 1.0, True)[0]:.2f}", flush=True)
    for group, (n, fits, wrong) in exam(reader, EXAM, show).items():
        print(f"{group}: {fits} of {n} right, {wrong} believed to be what they never are", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    does = p.add_subparsers(dest="do", required=True)
    for name in ("write", "label"):
        w = does.add_parser(name)
        w.add_argument("path", type=Path)
        w.add_argument("--model", required=True)
        w.add_argument("--server", default="http://127.0.0.1:8101")
        w.add_argument("--per", type=int, default=2000)
        w.add_argument("--seed", default="")
        w.add_argument("--only", nargs="*", default=[], help="kinds such as room/ask, or else all")
        w.add_argument("--more", type=json.loads, default={}, help="JSON to go with every request for lines")
    t = does.add_parser("train")
    t.add_argument("out", type=Path)
    t.add_argument("--books", nargs="+", required=True)
    t.add_argument("--base", default="jhu-clsp/ettin-encoder-68m")
    t.add_argument("--epochs", type=float, default=4)
    t.add_argument("--teachers", nargs="*", default=[], help="folders of readers to learn from as well")
    t.add_argument("--seed", type=int, default=0)
    e = does.add_parser("exam")
    e.add_argument("reader", type=Path)
    for x in (t, e):
        x.add_argument("--held", nargs="*", default=[])
        x.add_argument("--device", default="cuda")
    s = does.add_parser("pack")
    s.add_argument("reader", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--bits", type=int, choices=(4, 8), default=8)
    a = p.parse_args()
    if a.do == "pack":
        pack(a.reader, a.out, a.bits)
    elif a.do == "write":
        asyncio.run(write(a.path, a.per, a.model, a.server, a.seed, a.only, **a.more))
    elif a.do == "label":
        asyncio.run(label(a.path, a.model, a.server))
    elif a.do == "train":
        train(a.out, a.books, a.held, a.base, a.epochs, a.device, a.teachers, a.seed)
    else:
        report(Reader(a.reader, a.device), [r for r in rows_of(a.held, held=True) if r.get("split") != "sealed"], show=True)


if __name__ == "__main__":
    main()
