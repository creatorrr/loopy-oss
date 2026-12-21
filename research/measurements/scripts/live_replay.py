"""Replay recorded outbound Live audio into a fresh Gemini Live session under a VAD/transcription variant.

Offline: reads ws/NN-live.out.wav from a recorded session and streams it in 20 ms frames at
real-time pace to a new Live connection (no robot, no running app). Records every server
message with the stream offset at receipt under ~/loopy-data/analysis/mishearing-2026-09-27/replay.

The system instruction is the recorded session's language paragraph only (plus a brevity rule to
keep output cheap); tools, camera frames and capability notices are not replayed.

Usage: python live_replay.py <session-stamp> <conn-label> <variant> [--speed 1.0]
Variants are defined in VARIANTS below. Requires GEMINI_API_KEY in the environment.
"""

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_mishearing import OUT_DIR, SESSIONS_DIR, read_pcm  # noqa: E402

URL = ("wss://generativelanguage.googleapis.com/ws/"
       "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")
MODEL = "models/gemini-3.8-live-extended-thinking"

LANGUAGE_RULES = (
    "You are Loopy, a small desk robot talking with Diwank. English is your only fluent spoken language. "
    "You understand Hindi better than you can speak it; answer Hindi in English. You do not converse in "
    "Spanish or other languages. Keep speaking English. For this session reply with at most five words.")

VARIANTS = {
    # what the app sent on 2026-09-27 (its default until 600 ms on 2026-09-28)
    "vad500": {"realtimeInputConfig": {"automaticActivityDetection": {"disabled": False, "silenceDurationMs": 500}}},
    # what the app sent before 223b66b
    "default": {},
    "vad700": {"realtimeInputConfig": {"automaticActivityDetection": {"disabled": False, "silenceDurationMs": 700}}},
    "vad800": {"realtimeInputConfig": {"automaticActivityDetection": {"disabled": False, "silenceDurationMs": 800}}},
    "vad500_startlow": {"realtimeInputConfig": {"automaticActivityDetection": {
        "disabled": False, "silenceDurationMs": 500, "startOfSpeechSensitivity": "START_SENSITIVITY_LOW"}}},
    "vad500_en": {"realtimeInputConfig": {"automaticActivityDetection": {"disabled": False, "silenceDurationMs": 500}},
                  "inputAudioTranscription": {"languageCodes": ["en-US"], "customVocabulary": ["Loopy", "Hey Loopy", "Diwank"]}},
    "vad700_startlow_en": {"realtimeInputConfig": {"automaticActivityDetection": {
        "disabled": False, "silenceDurationMs": 700, "startOfSpeechSensitivity": "START_SENSITIVITY_LOW"}},
        "inputAudioTranscription": {"languageCodes": ["en-US"], "customVocabulary": ["Loopy", "Hey Loopy", "Diwank"]}},
}


def setup_message(variant):
    setup = {
        "model": MODEL,
        "generationConfig": {"responseModalities": ["AUDIO"],
                             "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Laomedeia"}}},
                             "thinkingConfig": {"thinkingLevel": "LOW"}},
        "systemInstruction": {"parts": [{"text": LANGUAGE_RULES}]},
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
    }
    setup.update(json.loads(json.dumps(VARIANTS[variant])))
    return {"setup": setup}


async def replay(stamp, conn, variant, speed, probe=False):
    key = os.environ["GEMINI_API_KEY"]
    pcm = read_pcm(SESSIONS_DIR / stamp / "ws" / f"{conn}.out.wav")
    out_dir = OUT_DIR / "replay" / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{stamp[:16]}-{conn}.jsonl"
    sent = 0
    t0 = None
    async with websockets.connect(f"{URL}?key={quote(key, safe='')}", max_size=None) as ws:
        await ws.send(json.dumps(setup_message(variant)))
        first = json.loads(await ws.recv())
        if "setupComplete" not in first:
            raise RuntimeError(f"setup rejected: {str(first)[:300]}")
        if probe:
            print(variant, "setupComplete")
            return
        with open(log_path, "w") as log:
            log.write(json.dumps({"t": 0.0, "sent_s": 0.0, "variant": variant, "setup": setup_message(variant)}) + "\n")

            async def sender():
                nonlocal sent, t0
                t0 = time.monotonic()
                frame = 320
                for i in range(0, len(pcm), frame):
                    chunk = pcm[i:i + frame].astype("<i2").tobytes()
                    await ws.send(json.dumps({"realtimeInput": {"audio": {
                        "mimeType": "audio/pcm;rate=16000", "data": base64.b64encode(chunk).decode()}}}))
                    sent = i + frame
                    due = t0 + sent / 16000 / speed
                    delay = due - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                # trailing silence so the last activity can end
                silence = bytes(640)
                for _ in range(int(3.0 * 50)):
                    await ws.send(json.dumps({"realtimeInput": {"audio": {
                        "mimeType": "audio/pcm;rate=16000", "data": base64.b64encode(silence).decode()}}}))
                    await asyncio.sleep(0.02 / speed)
                await asyncio.sleep(6)

            async def receiver():
                async for raw in ws:
                    msg = json.loads(raw)
                    sc = msg.get("serverContent", {})
                    if "modelTurn" in sc:
                        for part in sc["modelTurn"].get("parts", []):
                            if "inlineData" in part:
                                part["inlineData"] = {"bytes": len(part["inlineData"].get("data", ""))}
                    now = time.monotonic() - (t0 or time.monotonic())
                    log.write(json.dumps({"t": now, "sent_s": sent / 16000, "msg": msg}) + "\n")
                    log.flush()

            recv = asyncio.create_task(receiver())
            try:
                await sender()
            finally:
                recv.cancel()
                await asyncio.gather(recv, return_exceptions=True)
    print(f"{variant} {stamp} {conn}: done, {sent / 16000:.1f} s streamed -> {log_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stamp")
    p.add_argument("conn")
    p.add_argument("variant", choices=sorted(VARIANTS))
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--probe", action="store_true", help="only check that the setup is accepted")
    a = p.parse_args()
    asyncio.run(replay(a.stamp, a.conn, a.variant, a.speed, a.probe))


if __name__ == "__main__":
    main()
