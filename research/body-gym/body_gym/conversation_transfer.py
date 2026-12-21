"""Record private Gemini Live speech clips without opening a microphone or output device."""

import argparse
import asyncio
import base64
import json
import os
import time
import wave
from pathlib import Path
from urllib.parse import quote

import numpy as np
from dotenv import dotenv_values
from websockets.asyncio.client import connect

from loopy.paths import CHECKOUT_ROOT
from loopy.runtime.app import GEMINI_URL

LINES = [
    ("yes", "Yes, that's exactly what I was thinking."),
    ("no", "Actually, no. I disagree."),
    ("quote", "She wrote the word yes on the envelope."),
    ("unsure", "Hmm, I'm not sure about that."),
]
MODEL = "gemini-3.8-live"


async def record(key, output, *, lines=LINES, voice="Puck", instruction=None):
    output.mkdir(parents=True, exist_ok=True)
    tracks, manifest = [], []
    setup = {
        "model": "models/" + MODEL,
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
            },
        },
        "systemInstruction": {
            "parts": [
                {
                    "text": instruction
                    or "Read the requested line naturally as Loopy. Say only the line."
                }
            ]
        },
        "outputAudioTranscription": {},
    }
    async with connect(
        f"{GEMINI_URL}?key={quote(key, safe='')}", open_timeout=15, close_timeout=3
    ) as ws:
        await ws.send(json.dumps({"setup": setup}))
        while "setupComplete" not in json.loads(await ws.recv()):
            pass
        for act, line in lines:
            await ws.send(
                json.dumps(
                    {
                        "clientContent": {
                            "turns": [{"role": "user", "parts": [{"text": line}]}],
                            "turnComplete": True,
                        }
                    }
                )
            )
            audio, transcript, transcript_events = [], [], []
            first_audio_at = None
            received_samples = 0
            while True:
                event = json.loads(await ws.recv())
                received_at = time.monotonic()
                content = event.get("serverContent", {})
                for part in content.get("modelTurn", {}).get("parts", []):
                    blob = part.get("inlineData", {})
                    if blob.get("mimeType", "").startswith("audio/pcm"):
                        if blob["mimeType"] != "audio/pcm;rate=24000":
                            raise ValueError("unexpected output sample rate")
                        chunk = base64.b64decode(blob["data"], validate=True)
                        if first_audio_at is None:
                            first_audio_at = received_at
                        audio.append(chunk)
                        received_samples += len(chunk) // 2
                delta = content.get("outputTranscription", {}).get("text", "")
                if delta:
                    transcript.append(delta)
                    transcript_events.append((received_at, received_samples, delta))
                if content.get("turnComplete"):
                    break
            joined = b"".join(audio)
            if not joined:
                raise ValueError("empty Gemini reply")
            start = len(b"".join(tracks)) // 2 / 24000
            tracks.extend([joined, bytes(2 * 24000 * 2)])
            manifest.append(
                dict(
                    act=act,
                    requested=line,
                    heard="".join(transcript),
                    transcript_events=[
                        dict(
                            since_first_audio_s=at - first_audio_at,
                            audio_received_s=samples / 24000,
                            text=text,
                        )
                        for at, samples, text in transcript_events
                    ],
                    start=start,
                    end=start + len(joined) / 48000,
                )
            )
    pcm = b"".join(tracks)
    assert np.frombuffer(pcm, dtype="<i2").any()
    with wave.open(str(output / "gemini.wav"), "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        f.writeframes(pcm)
    (output / "clips.json").write_text(
        json.dumps({"model": MODEL, "voice": voice, "clips": manifest}, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    config = {**dotenv_values(CHECKOUT_ROOT / ".env"), **os.environ}
    try:
        asyncio.run(
            asyncio.wait_for(
                record(
                    config.get("GEMINI_API_KEY") or config["GOOGLE_API_KEY"], a.output
                ),
                90,
            )
        )
    except Exception as exc:
        raise SystemExit(f"Gemini recording failed ({type(exc).__name__}).") from None
