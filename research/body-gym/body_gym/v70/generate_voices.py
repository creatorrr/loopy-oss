"""Write, voice and word-align short lines: Loopy's own replies in Marin, and many other people in the room."""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import random
import re
import wave
from pathlib import Path

import httpx
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from . import ledger
from .contract import RATE, split_of

WRITER, TTS, OWN = "gemini-3.8-flash", "gemini-3.8-flash-tts", "gpt-4o-mini-tts"
GOOGLE = "https://generativelanguage.googleapis.com/v1beta/models/"
VOICES = ("Zephyr Puck Charon Kore Fenrir Leda Orus Aoede Callirrhoe Autonoe Enceladus Iapetus Umbriel Algieba Despina "
          "Erinome Algenib Rasalgethi Laomedeia Achernar Alnilam Schedar Gacrux Pulcherrima Achird Zubenelgenubi "
          "Vindemiatrix Sadachbia Sadaltager Sulafat").split()
LOOPY = {
    "agree": "agreeing, warmly or eagerly", "disagree": "disagreeing or refusing, gently or theatrically",
    "doubt": "being unsure or skeptical", "delight": "being delighted or celebrating", "sad": "being disappointed or tender about sad news",
    "question": "asking a curious question", "quote": "quoting someone else's words in quotation marks and then giving its own different reaction",
    "correct": "starting to say one thing and correcting itself mid-line ('Yes. No, wait.')", "punchline": "telling a very short joke with a pause before the punchline",
    "story": "telling a three or four sentence story whose mood changes once", "greet": "greeting someone", "farewell": "saying goodbye",
    "plain": "stating plain facts with no emotional colour", "sulky": "being playfully sulky", "sleepy": "being sleepy", "sing": "introducing or singing a silly made-up line",
}
ROOM = {
    "call": "calling the robot by name, Loopy, to get its attention", "ask": "asking the robot a question", "praise": "praising or thanking the robot",
    "tease": "teasing the robot affectionately", "good_news": "sharing great news", "bad_news": "sharing sad or worrying news",
    "command": "asking the robot to do something physical", "stop": "telling the robot to stop, hold still or wait",
    "chat": "talking to another person about everyday things, not to the robot", "argue": "mildly arguing with another person",
    "joke": "telling another person a joke with a punchline at the end", "quoted_command": "reporting that somebody else said something like 'go to sleep' or 'turn around', not asking for it",
    "correction": "asking for one thing and correcting it ('left, no, the other left')", "whisper": "whispering a secret to another person",
    "excited": "bursting in with excitement", "phone": "talking on the phone, half a conversation", "count_in": "counting in music, like 'one, two, three, four'",
}


async def write(client, who, key, brief, count):
    speaker = ("Loopy, a small desk robot chatting with a friend. It talks plainly, in short everyday sentences with contractions. "
               "Warm, curious, quick to feel things, funny by understatement. No grand or old-fashioned words, no poetry, no baby talk"
               if who == "loopy" else "ordinary adults of varied ages and backgrounds in a room with a small desk robot called Loopy")
    out = []
    for part in range(0, count, 40):
        cost = ledger.reserve("audio", 0.03, f"lines {who}/{key}")
        body = dict(contents=[dict(parts=[dict(text=f"Write {min(40, count - part)} different spoken lines. Speaker: {speaker}. "
                    f"In every line the speaker is {brief}. Batch {part // 40}: vary topic, length (2 to 30 words), register and sentence openings. "
                    "Natural speech with ordinary punctuation. No stage directions, names of real people, brands or characters. "
                    "For each give 'tone': two to five words describing the vocal delivery.")])],
                    generationConfig=dict(temperature=1.1, responseMimeType="application/json", responseSchema=dict(type="ARRAY", items=dict(
                        type="OBJECT", properties=dict(text=dict(type="STRING"), tone=dict(type="STRING")), required=["text", "tone"]))))
        r = await client.post(f"{GOOGLE}{WRITER}:generateContent", json=body, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
        r.raise_for_status()
        reply = r.json()
        use = reply.get("usageMetadata", {})
        ledger.settle(cost, (use.get("promptTokenCount", 0) * .75 + (use.get("candidatesTokenCount", 0) + use.get("thoughtsTokenCount", 0)) * 3.75) / 1e6)
        out += json.loads(reply["candidates"][0]["content"]["parts"][-1]["text"])
    seen = {}
    for row in out:
        text = " ".join(row["text"].split())
        if 1 <= len(text.split()) <= 60:
            seen.setdefault(text.lower(), dict(who=who, act=key, text=text, tone=row["tone"]))
    return list(seen.values())


def assign(rows):
    by = {s: [v for v in VOICES if split_of(f"voice:{v}") == s] for s in ("train", "dev", "sealed")}
    for row in rows:
        row["id"] = hashlib.sha256(f"{row['who']}/{row['text']}".encode()).hexdigest()[:12]
        row["split"] = split_of(f"line:{row['text']}")
        row["voice"] = "marin" if row["who"] == "loopy" else random.Random(row["id"]).choice(by[row["split"]])
    return rows


def samples(raw):
    """24 kHz samples from a provider's reply: bare PCM, or a WAV file whose other chunks are not sound."""
    if raw[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw)) as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (24000, 1, 2):
                raise ValueError(f"unexpected audio {f.getparams()}")
            raw = f.readframes(f.getnframes())
    return np.frombuffer(raw[: len(raw) // 2 * 2], "<i2").astype(np.float32) / 32768


async def speak(client, gate, out, row):
    path = out / f"{row['id']}.wav"
    if path.exists():
        return
    async with gate:
        seconds = 1.5 + len(row["text"].split()) * .42
        key = ledger.reserve("audio", seconds * .0006 + .0005, f"voice {row['id']}")
        for attempt in range(5):
            try:
                if row["who"] == "loopy":
                    r = await client.post("https://api.openai.com/v1/audio/speech", headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                        json=dict(model=OWN, voice="marin", input=row["text"], instructions=f"Tone: {row['tone']}. A small, warm, playful robot.", response_format="pcm"))
                else:
                    r = await client.post(f"{GOOGLE}{TTS}:generateContent", headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, json=dict(
                        contents=[dict(parts=[dict(text=f"Say this, {row['tone']}: {row['text']}")])],
                        generationConfig=dict(responseModalities=["AUDIO"], speechConfig=dict(voiceConfig=dict(prebuiltVoiceConfig=dict(voiceName=row["voice"]))))))
                if r.status_code == 200:
                    raw = r.content if row["who"] == "loopy" else base64.b64decode(r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
                    pcm = resample_poly(samples(raw), 2, 3)
                    wavfile.write(path, RATE, (np.clip(pcm, -1, 1) * 32767).astype(np.int16))
                    ledger.settle(key, len(pcm) / RATE * (.00025 if row["who"] == "loopy" else .000225))
                    return
            except (httpx.HTTPError, KeyError, IndexError):
                pass
            await asyncio.sleep(3 * 2**attempt + random.random())
        ledger.settle(key, 0.0)
        print("failed", row["id"], r.status_code, r.text[:160], flush=True)


async def make(out, loopy, room, parallel):
    out.mkdir(parents=True, exist_ok=True)
    book = out / "lines.json"
    async with httpx.AsyncClient(timeout=120) as client:
        if not book.exists():
            jobs = [write(client, w, k, b, n) for w, table, n in (("loopy", LOOPY, loopy), ("room", ROOM, room)) for k, b in table.items()]
            book.write_text(json.dumps(assign([r for rows in await asyncio.gather(*jobs) for r in rows]), indent=0))
        rows = json.loads(book.read_text())
        print(len(rows), "lines", flush=True)
        gate = asyncio.Semaphore(parallel)
        await asyncio.gather(*(speak(client, gate, out, r) for r in rows))
    print("done", sum((out / f"{r['id']}.wav").exists() for r in rows), flush=True)


def viterbi(logp, target, blank=0):
    """Best monotone CTC path. Returns the first and last frame of every target symbol."""
    states = [blank]
    for t in target:
        states += [t, blank]
    T, S = len(logp), len(states)
    score = np.full((T, S), -np.inf)
    back = np.zeros((T, S), np.int8)
    score[0, :2] = logp[0, states[:2]]
    emit = logp[:, states]
    for t in range(1, T):
        for step in range(3):
            prev = np.full(S, -np.inf)
            prev[step:] = score[t - 1, :S - step]
            if step == 2:
                same = np.array([s < 2 or states[s] == blank or states[s] == states[s - 2] for s in range(S)])
                prev[same] = -np.inf
            better = prev > score[t]
            score[t, better], back[t, better] = prev[better], step
        score[t] += emit[t]
    s = S - 1 if score[-1, -1] >= score[-1, -2] else S - 2
    spans = [[None, None] for _ in target]
    for t in range(T - 1, -1, -1):
        if s % 2:
            k = s // 2
            spans[k][0] = t
            spans[k][1] = t if spans[k][1] is None else spans[k][1]
        s -= int(back[t, s])  # int8 storage must not leak into the index
    return spans, float(score[-1].max() / T)


def symbols(text, vocab):
    """CTC symbols for a line, and which of its words each belongs to."""
    chars, owner = [], []
    for i, word in enumerate(text.split()):
        plain = re.sub(r"[^A-Z']", "", word.upper().replace("’", "'"))
        for c in plain + "|" if plain else "":
            chars.append(vocab[c])
            owner.append(i)
    return chars, owner


def align(out):
    """Attach word times to every voiced line, on the GPU box.

    The room voices spoke their stage direction before the line. Aligning that too shows where the
    line itself starts, and ``trim`` cuts there. Word times are relative to the trimmed audio.
    """
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    name = "facebook/wav2vec2-large-960h-lv60-self"
    proc, model = AutoProcessor.from_pretrained(name), AutoModelForCTC.from_pretrained(name).cuda().eval()
    vocab = proc.tokenizer.get_vocab()
    rows = [r for r in json.loads((out / "lines.json").read_text()) if (out / f"{r['id']}.wav").exists()]
    for r in rows:
        pcm = wavfile.read(out / f"{r['id']}.wav")[1].astype(np.float32) / 32768
        with torch.inference_mode():
            x = proc(pcm, sampling_rate=RATE, return_tensors="pt").input_values.cuda()
            logp = model(x).logits[0].log_softmax(-1).float().cpu().numpy()
        scale = len(pcm) / RATE / len(logp)
        r.update(words=[], confidence=-99.0, cut=0.0)
        for lead in ("",) if r["who"] == "loopy" else ("", f"Say this, {r['tone']}: "):
            chars, owner = symbols(lead + r["text"], vocab)
            if len(chars) >= len(logp):
                continue
            spans, score = viterbi(logp, chars, vocab["<pad>"])
            if score <= r["confidence"]:
                continue
            skip, times = len(lead.split()), {}
            for span, o, c in zip(spans, owner, chars, strict=True):
                if o >= skip and c != vocab["|"]:
                    first, _ = times.get(o - skip, (span[0], 0))
                    times[o - skip] = first, span[1] + 1
            cut = max(0.0, min(t[0] for t in times.values()) * scale - 0.08) if lead else 0.0
            r.update(confidence=round(score, 3), cut=round(cut, 3), words=[
                [r["text"].split()[i], round(a * scale - cut, 3), round(b * scale - cut, 3)] for i, (a, b) in sorted(times.items())])
        r["seconds"] = round(len(pcm) / RATE - r["cut"], 3)
        r["usable"] = r["confidence"] > -0.5
    print("near copies of training lines set aside:", drop_twins(rows))
    (out / "voices.json").write_text(json.dumps(rows, indent=0))
    conf = np.array([r["confidence"] for r in rows])
    print(len(rows), "aligned, confidence p1/5/50", np.percentile(conf, [1, 5, 50]).round(3), "usable", sum(r["usable"] for r in rows),
          "cut", sum(r["cut"] > 0 for r in rows), flush=True)


def alike(a, b):
    """Share of words two lines have in common."""
    a, b = (set(re.findall(r"[a-z']+", x.lower().replace("’", "'"))) for x in (a, b))
    return len(a & b) / max(1, len(a | b))


def drop_twins(rows, most=0.6):
    """A held-out line that nearly repeats a training line tests memory, so it is not used. Returns how many."""
    train, gone = [r for r in rows if r["split"] == "train"], 0
    for r in rows:
        if r["split"] != "train" and r["usable"] and any(t["who"] == r["who"] and alike(t["text"], r["text"]) >= most for t in train):
            r["usable"], gone = False, gone + 1
    return gone


def trim(out):
    """Write the usable lines without their spoken stage directions to ``clean/``."""
    (out / "clean").mkdir(exist_ok=True)
    for r in json.loads((out / "voices.json").read_text()):
        if r["usable"]:
            pcm = wavfile.read(out / f"{r['id']}.wav")[1][round(r["cut"] * RATE):].astype(np.float32)
            fade = min(len(pcm), RATE // 100)
            pcm[:fade] *= np.linspace(0, 1, fade)
            wavfile.write(out / "clean" / f"{r['id']}.wav", RATE, pcm.astype(np.int16))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("make", "align", "trim"))
    p.add_argument("out", type=Path)
    p.add_argument("--loopy", type=int, default=80)
    p.add_argument("--room", type=int, default=120)
    p.add_argument("--parallel", type=int, default=12)
    a = p.parse_args()
    if a.mode == "make":
        asyncio.run(make(a.out, a.loopy, a.room, a.parallel))
    else:
        dict(align=align, trim=trim)[a.mode](a.out)
