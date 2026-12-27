"""What people say, spoken by OpenAI's realtime voices, and what a witness hears of it. Clips are kept and used again.

The keys come from the environment or the main checkout's .env and are never told. Every paid call is booked in the ledger first.
"""

from __future__ import annotations

import asyncio
import base64
import difflib
import hashlib
import io
import json
import os
import re
import wave
from pathlib import Path

import httpx
import numpy as np
from body_gym.v70 import ledger
from scipy.signal import resample_poly

HOME = Path(os.environ.get("LOOPY_TALK", Path.home() / "loopy-gym/talk"))
BOOK = os.environ.get("LOOPY_TALK_BOOK", "r2-talk")  # under whose name the ledger has it
SPEAKS, WRITES = "gpt-realtime-2.1", "gpt-transcribe"  # the current ones on 25 December 2026
WRITES_USD = .0045  # a minute
RATE = 16000
NOISES = dict(cough="Cough", laugh="Laughter", clap="Applause", bang="Slam", yell="Yell")


def keys():
    """Fill the environment from the main checkout's .env, and give the names of what is there."""
    import certifi
    from dotenv import dotenv_values

    from loopy.devices.devices import owner_lock_path
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())  # Python finds none by itself on NixOS
    saved = dotenv_values(owner_lock_path(Path(__file__).resolve().parents[3], "").parent / ".env")
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if saved.get(name):
            os.environ.setdefault(name, saved[name])
    return [name for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY") if os.environ.get(name)]


def plain(text):
    return re.sub(r"[^\w ]", "", text.lower().replace("-", " ").replace("’", "").replace("'", "")).split()


def alike(a, b):
    return difflib.SequenceMatcher(None, plain(a), plain(b)).ratio()


def clip(voice, tone, text):
    return HOME / "clips" / f"{voice}-{hashlib.sha256(json.dumps([voice, tone, text]).encode()).hexdigest()[:16]}.wav"


def read(path):
    with wave.open(str(path)) as f:
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
        return x if f.getframerate() == RATE else resample_poly(x, RATE, f.getframerate()).astype(np.float32)


def write(path, samples, rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


async def _act(voice, lines):
    """One actor says its lines. A clip counts only if the model's own transcript has the words asked for."""
    import websockets

    tokens = [0, 0]
    async with websockets.connect(f"wss://api.openai.com/v1/realtime?model={SPEAKS}", max_size=None,
                                  additional_headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}) as ws:
        await ws.send(json.dumps(dict(type="session.update", session=dict(type="realtime", audio=dict(
            output=dict(format=dict(type="audio/pcm", rate=24000), voice=voice), input=dict(turn_detection=None))))))
        for tone, text in lines:
            for _ in range(3):
                pcm, said = b"", ""
                await ws.send(json.dumps(dict(type="response.create", response=dict(
                    conversation="none", input=[], output_modalities=["audio"],
                    instructions=f"You are a voice actor, a person in their own living room. Tone: {tone}. Say exactly these words, once, and "
                                 f"nothing else, no greeting and no comment: \"{text}\""))))
                async with asyncio.timeout(45):
                    async for message in ws:
                        event = json.loads(message)
                        if event["type"] == "response.output_audio.delta":
                            pcm += base64.b64decode(event["delta"])
                        elif event["type"] == "response.output_audio_transcript.done":
                            said = event["transcript"]
                        elif event["type"] == "error":
                            raise RuntimeError(json.dumps(event["error"])[:300])
                        elif event["type"] == "response.done":
                            use = event["response"].get("usage") or {}
                            tokens[0] += use.get("input_tokens", 0)
                            tokens[1] += (use.get("output_token_details") or {}).get("audio_tokens", 0)
                            break
                foreign = not text.isascii()
                if pcm and (plain(said) == plain(text) or foreign and alike(said, text) > .6):
                    x = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
                    loud = np.flatnonzero(np.abs(x) > .02)  # no silence before and after, so that a moment asked for is the moment
                    write(clip(voice, tone, text), x[max(0, loud[0] - 240): loud[-1] + 2400], 24000)
                    break
    return tokens[0] * 4e-6 + tokens[1] * 64e-6


async def prepare(lines):
    """Have ready every (voice, tone, text) that has not been spoken yet. Raises for what no attempt got right."""
    missing = {}
    for voice, tone, text in dict.fromkeys(lines):
        if not clip(voice, tone, text).exists():
            missing.setdefault(voice, []).append((tone, text))
    if missing:
        n = sum(map(len, missing.values()))
        entry = ledger.reserve("judge", .02 * n + .02, f"{BOOK}: {n} lines of made-up talk spoken by {SPEAKS}")
        spent = await asyncio.gather(*(_act(voice, todo) for voice, todo in missing.items()), return_exceptions=True)
        ledger.settle(entry, sum(s if isinstance(s, float) else .02 for s in spent))
        for s in spent:
            if isinstance(s, BaseException):
                raise s
    bad = [line for line in lines if not clip(*line).exists()]
    if bad:
        raise RuntimeError(f"Nobody said these as they are written: {bad}")


def noise(name, take=0):
    """A sound from the gym's library. "music" is a tune of the gym's own."""
    from body_gym.v70.soundscape import Library

    library = Library()
    if name == "music":
        return library.load(f"tune-{take + 5}", 40.)
    kind = NOISES.get(name, name)
    found = sorted((r for split in ("dev", "train") for r in library.find(split, kind=kind)), key=lambda r: r["n"])
    if not found:
        raise ValueError(f"no sound called {name}. There are: {sorted(NOISES)}, music, {sorted({r['kind'] for r in library.rows.values()})}")
    return library.load("fsd/" + found[(len(found) // 3 + take) % len(found)]["id"])


def written_down(pieces):
    """What the transcription model hears in each (samples, rate). It knows nothing of the app or of what was meant."""
    minutes = sum(len(x) / rate for x, rate in pieces) / 60
    entry = ledger.reserve("judge", minutes * WRITES_USD * 1.2 + .001, f"{BOOK}: witness, {WRITES}, {minutes:.1f} minutes")
    out = []
    with httpx.Client(timeout=60) as client:
        for x, rate in pieces:
            file = io.BytesIO()
            with wave.open(file, "wb") as f:
                f.setparams((1, 2, rate, 0, "NONE", ""))
                f.writeframes(np.rint(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            try:
                answer = client.post("https://api.openai.com/v1/audio/transcriptions", headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
                                     files=dict(file=("heard.wav", file.getvalue(), "audio/wav")), data=dict(model=WRITES))
            except httpx.RequestError as wrong:  # the talk has been paid for, and its report can do without this
                out.append(f"(no answer: {type(wrong).__name__})")
                continue
            out.append(answer.json().get("text", "").strip() if answer.is_success else f"(no answer: {answer.status_code})")
    ledger.settle(entry, minutes * WRITES_USD)
    return out
