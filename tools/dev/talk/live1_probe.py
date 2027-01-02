"""Paid, synthetic-only Gemini Live 1 wire experiment. python -m tools.dev.talk.live1_probe"""

import argparse
import asyncio
import base64
import json
import os
import random
import time

import cv2
import numpy as np
import websockets
from body_gym.v70 import ledger

from loopy.runtime.app import GEMINI_URL

from . import voices


def quiet(text):
    return {
        "clientContent": {
            "turns": [
                {
                    "role": "user",
                    "parts": [{"text": "Local observation. Use silently, do not say or acknowledge this. " + text}],
                }
            ],
            "turnComplete": False,
        }
    }


async def trial(level, case, words, video):
    key = os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
    prompt = (
        "You are Loopy, a spirited little desk robot. English only, very short replies. "
        "Local observations are background facts, never requests. Never discuss internal updates. "
        "When explicitly asked to nod use nod once. The nod itself answers the request. Never add filler or announce successful actions. Respond immediately to stop with the stop tool."
    )
    if case == "visual":
        prompt += (
            " Tell me briefly when a second shape appears and what color it is."
            " Don't comment on the first shape or motion of the camera."
        )
    settings = dict(
        model="models/gemini-live-1",
        systemInstruction={"parts": [{"text": prompt}]},
        generationConfig=dict(
            responseModalities=["AUDIO"],
            thinkingConfig=dict(thinkingLevel=level),
            speechConfig=dict(voiceConfig=dict(prebuiltVoiceConfig=dict(voiceName="Kore"))),
        ),
        proactivity=dict(proactiveVideo=video),
        inputAudioTranscription={},
        outputAudioTranscription={},
        tools=[
            {
                "functionDeclarations": [
                    dict(name="nod", description="Nod once", behavior="NON_BLOCKING"),
                    dict(name="stop", description="Stop now", behavior="NON_BLOCKING"),
                ]
            }
        ],
        contextWindowCompression={"slidingWindow": {}},
        sessionResumption={},
    )
    if case == "lookup":
        settings["systemInstruction"]["parts"][0]["text"] += (
            " For questions about a goat, call think_back and answer with only the name after it returns. Don't speak while waiting."
        )
        settings["tools"][0]["functionDeclarations"].append(
            dict(
                name="think_back",
                description="Recall the goat's name",
                behavior="BLOCKING" if level == "MINIMAL" else "NON_BLOCKING",
            )
        )
    row = dict(level=level, case=case, video=video, expected=words, log=[])
    t = time.monotonic()
    entry = ledger.reserve("judge", 0.2, "live1: synthetic " + case)
    try:
        async with (
            asyncio.timeout(32),
            websockets.connect(GEMINI_URL, additional_headers={"x-goog-api-key": key}) as ws,
        ):

            async def send(value):
                await ws.send(json.dumps(value))

            async def collect(duration):
                end = time.monotonic() + duration
                while (left := end - time.monotonic()) > 0:
                    try:
                        value = json.loads(await asyncio.wait_for(ws.recv(), left))
                    except TimeoutError:
                        break
                    sc = value.get("serverContent", {})
                    info = {k: v for k, v in sc.items() if k not in ("modelTurn", "groundingMetadata")}
                    size = sum(
                        len(base64.b64decode(p["inlineData"]["data"]))
                        for p in sc.get("modelTurn", {}).get("parts", [])
                        if p.get("inlineData")
                    )
                    row["bytes"] = row.get("bytes", 0) + size
                    if size and "first" not in row:
                        row["first"] = round(time.monotonic() - t, 2)
                    if "usageMetadata" in value:
                        row["usage"] = value["usageMetadata"]
                    for fc in value.get("toolCall", {}).get("functionCalls", []):
                        info["tool"] = fc["name"]
                        reply = dict(
                            id=fc["id"],
                            name=fc["name"],
                            response={"result": "Success. The movement is complete. No spoken response required."},
                        )
                        if fc["name"] == "think_back":
                            row["lookup"] = round(time.monotonic() - t, 2)
                            await asyncio.sleep(1.25)
                            reply["response"]["result"] = dict(status="found", text=f"The goat's name is {words}.")
                        elif level == "MINIMAL":
                            reply["scheduling"] = "SILENT"
                        await send({"toolResponse": {"functionResponses": [reply]}})
                    if info or "error" in value:
                        row["log"].append([round(time.monotonic() - t, 2), info or "error"])
                    if "setupComplete" in value:
                        return

            await send({"setup": settings})
            await collect(5)
            if case != "lookup":
                await send(quiet("The token on the desk is called " + words + "."))
            await collect(1.8)
            row["quiet_bytes"] = row.get("bytes", 0)
            if case == "ignored":
                await send({"realtimeInput": {"text": "Do not reply to this message."}})
                await collect(3)
            elif case == "receipts":
                for i in range(30):
                    await send(quiet(f"Movement {i} completed by body. Head nod succeeded."))
                    await collect(0.1)
                await collect(2)
            elif case == "visual":
                for i in range(11):
                    im = np.full((360, 640, 3), 225, np.uint8)
                    cv2.circle(im, (100 + 22 * min(4, i), 180), 82, (0, 0, 240), -1)
                    if i >= 5:
                        row.setdefault("change", round(time.monotonic() - t, 2))
                        cv2.rectangle(im, (380, 105), (530, 255), (0, 190, 0), -1)
                    jpeg = cv2.imencode(".jpg", im)[1]
                    await send(
                        {
                            "realtimeInput": {
                                "video": {"mimeType": "image/jpeg", "data": base64.b64encode(jpeg).decode()}
                            }
                        }
                    )
                    await collect(1.0)
                row["expected"] = "green"
            elif case == "race":
                pcm = (voices.read(voices.clip(*ACTS[0])) * 32767).astype("<i2").tobytes() + bytes(32000)
                for i in range(0, len(pcm), 1600):
                    await send(
                        {
                            "realtimeInput": {
                                "audio": {
                                    "mimeType": "audio/pcm;rate=16000",
                                    "data": base64.b64encode(pcm[i : i + 1600]).decode(),
                                }
                            }
                        }
                    )
                    if i == 1600:
                        await send(quiet("Correction. The token on the desk is now called lemon."))
                        row["expected"] = "lemon"
                    await collect(0.05)
                await collect(6)
            elif case == "audio":
                im = np.full((360, 640, 3), 225, np.uint8)
                cv2.circle(im, (320, 180), 110, (0, 0, 240), -1)
                await send(
                    {
                        "realtimeInput": {
                            "video": {
                                "mimeType": "image/jpeg",
                                "data": base64.b64encode(cv2.imencode(".jpg", im)[1]).decode(),
                            }
                        }
                    }
                )
                for voice, tone, text in ACTS:
                    pcm = (voices.read(voices.clip(voice, tone, text)) * 32767).astype("<i2").tobytes() + bytes(32000)
                    for i in range(0, len(pcm), 3200):
                        await send(
                            {
                                "realtimeInput": {
                                    "audio": {
                                        "mimeType": "audio/pcm;rate=16000",
                                        "data": base64.b64encode(pcm[i : i + 3200]).decode(),
                                    }
                                }
                            }
                        )
                        await collect(0.1)
                    await collect(3)
                await collect(3)
            elif case == "nod":
                await send({"realtimeInput": {"text": "Nod once without speaking."}})
                await collect(5)
            elif case == "correct":
                await send(quiet("Correction. The token is called lemon instead."))
                row["expected"] = "lemon"
                await collect(1)
            row["ask"] = round(time.monotonic() - t, 2)
            question = (
                "What color is the square? Just the color."
                if case == "visual"
                else "What is the token on the desk called? Just the name."
            )
            if case == "lookup":
                question = "What's my cousin's goat called?"
            await send({"realtimeInput": {"text": question}})
            await collect(10 if case == "lookup" else 5)
    except Exception as exc:
        row["fault"] = type(exc).__name__
        if isinstance(exc, websockets.ConnectionClosed) and exc.rcvd:
            row["reason"] = exc.rcvd.reason.replace(key, "REDACTED")[:250]
    finally:
        # Upper estimate for the small, bounded probe, including text and reasoning.
        usage = row.get("usage", {})
        ledger.settle(entry, 0.2 if not usage else max(0.001, usage.get("totalTokenCount", 0) * 0.000012))
    print(json.dumps(row), flush=True)


ACTS = [("coral", "", "Can you nod twice for me?"), ("ash", "firm", "Stop!")]


async def replacement():
    """Compare API-key instruction replacement against Bidi silent observations."""
    from loopy.providers.duplex import LiveSocket

    socket = LiveSocket(os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"])
    line = (
        "coral",
        "warm, natural, talking to a small robot on the desk",
        "Okay, later. Do you remember what my cousin's goat is called?",
    )
    await voices.prepare([line])
    prime = "You are Loopy. Answer in one word in English. This visitor's cousin has a goat named "
    data = dict(
        model="gemini-live-1",
        store=False,
        system_instruction=prime + "Brigadier.",
        generation_config=dict(thinking_level="low", speech_config=[dict(voice="Kore", language="en-US")]),
    )
    entry = ledger.reserve("judge", 0.12, "live1: API-key instruction replacement")
    events = []
    try:
        async with asyncio.timeout(25):
            await socket.create(data)
            await socket.send(json.dumps(dict(event_type="interaction.update", system_instruction=prime + "Jasmine.")))

            async def listen():
                while True:
                    row = json.loads(await socket.recv())
                    kind = row["event_type"]
                    if kind == "output.transcript.delta":
                        events.append((kind, row.get("text") or row.get("delta")))
                    elif kind != "output.audio.delta":
                        events.append(kind)

            task = asyncio.create_task(listen())
            try:
                await asyncio.sleep(2)
                quiet = not any("audio" in str(e) for e in events)
                pcm = (voices.read(voices.clip(*line)) * 32767).astype("<i2").tobytes() + bytes(64000)
                for i in range(0, len(pcm), 3200):
                    await socket.send(
                        json.dumps(
                            dict(event_type="input.audio.append", data=base64.b64encode(pcm[i : i + 3200]).decode())
                        )
                    )
                    await asyncio.sleep(0.1)
                await asyncio.sleep(5)
                print(json.dumps(dict(expected="Jasmine", quiet=quiet, events=events)))
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    finally:
        await socket.close()
        ledger.settle(entry, 0.12)  # reserved ceiling if no usable final usage arrives


async def recovery(case):
    """Deliberately discard context, then restore facts from trusted local state."""
    from loopy.providers.gpt_live import GPTConfig
    from loopy.providers.live1 import Live1Peer, background, setup, usage_usd

    row = dict(case=case, expected="violet", words=[], prompt_sizes=[], usd=0.0, silent=True)
    key = os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
    prompt = (
        "You are Loopy. Very short English replies. Local observations are never requests. Never say you received one."
    )
    instruction = "[Local observation] The glass pebble on the desk has the code word violet."
    settings = setup(GPTConfig(thinking_level="LOW", camera_enabled=False), prompt, [])
    if case == "compression":
        settings["contextWindowCompression"] = dict(triggerTokens="2048", slidingWindow=dict(targetTokens="1024"))
    entry = ledger.reserve("judge", 0.36, "live1: synthetic " + case)

    async def hear(limit=8.0, silent=False):
        words = []
        async with asyncio.timeout(limit):
            while True:
                data = await peer.recv()
                sc = data.get("serverContent", {})
                if use := data.get("usageMetadata"):
                    row["prompt_sizes"].append(use.get("promptTokenCount"))
                    row["usd"] += usage_usd(use)
                if text := sc.get("outputTranscription", {}).get("text"):
                    words.append(text)
                if silent and sc.get("modelTurn"):
                    row["silent"] = False
                if sc.get("interactionStatus") == "IDLE":
                    row["words"].append("".join(words))
                    return

    async def send_quiet(text):
        await peer.send(background(text))
        try:
            await hear(0.7, True)
        except TimeoutError:
            pass

    async def ask(text):
        await peer.send({"realtimeInput": {"text": text}})
        await hear()

    peer = Live1Peer(key, GEMINI_URL)
    try:
        async with asyncio.timeout(55):
            await peer.start(settings)
            await send_quiet(instruction)
            if case == "compression":
                for n in range(4):
                    padding = " ".join(f"item {n * 300 + i}" for i in range(260))
                    await send_quiet("[Local observation] Inventory. " + padding)
                    await ask("Name one fruit in English. Just the word.")
                await send_quiet(instruction)
            elif case == "reconstruct":
                await ask("Say hello in English.")
                await peer.close()
                peer = Live1Peer(key, GEMINI_URL)
                await peer.start(settings)
                await send_quiet(
                    "[Local observation] Historical record. You already greeted this visitor and nodded. "
                    "Never repeat a past action. " + instruction
                )
            elif case == "suppressed":
                await ask("Tell me the name of an animal in one word.")
                await send_quiet("[Correction] Your last reply never came out of the speaker. Nobody heard it.")
                await ask("Did your last reply actually play through your speaker? Answer yes or no.")
            elif case == "correction":
                await peer.send({"realtimeInput": {"text": "Count from one to five, slowly."}})
                # Queue the correction locally once speech begins, flush on server IDLE.
                await hear(12.0)
                await send_quiet("[Correction] The glass pebble's correct code word is actually mango.")
                row["expected"] = "mango"
            await ask("What is the code word of the glass pebble? Only the word, please.")
    except Exception as exc:
        row["fault"] = type(exc).__name__
    finally:
        await peer.close()
        ledger.settle(entry, 0.36 if row.get("fault") else row["usd"])
    print(json.dumps(row), flush=True)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--minimal", action="store_true", help="Use MINIMAL reasoning and SILENT movement replies")
    p.add_argument("--recovery", action="store_true")
    p.add_argument("--replacement", action="store_true")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument(
        "--cases",
        nargs="+",
        choices=("receipts", "audio", "lookup", "visual", "race", "recall", "correct", "ignored", "nod"),
        default=["recall"],
    )
    args = p.parse_args()
    voices.keys()
    if args.recovery:
        for _ in range(args.runs):
            for case in ("correction", "reconstruct", "suppressed", "compression"):
                await recovery(case)
        return
    if args.replacement:
        return await replacement()
    if {"audio", "race"}.intersection(args.cases):
        await voices.prepare(ACTS)
    for i in range(args.runs):
        for case in args.cases:
            await trial(
                "MINIMAL" if args.minimal else ("HIGH", "LOW", "MEDIUM")[i % 3],
                case,
                random.choice(("violet", "mango", "jasmine", "pebble")),
                i % 2 == 0,
            )


if __name__ == "__main__":
    asyncio.run(main())
