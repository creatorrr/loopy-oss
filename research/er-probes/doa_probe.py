# ruff: noqa
import asyncio, json, sys, time
import numpy as np, websockets
sys.path.insert(0, "/tmp/er")
from probe import URL
from audio_probe import pcm, CH
from av_probe import IMG
TOOLS = [{"functionDeclarations": [
    {"name": "look_at", "behavior": "BLOCKING", "description": "Centre the camera on a point in the current frame, [y, x] normalised 0-1000.",
     "parameters": {"type": "OBJECT", "properties": {"y": {"type": "INTEGER"}, "x": {"type": "INTEGER"}, "label": {"type": "STRING"}}, "required": ["y", "x", "label"]}},
    {"name": "turn_toward", "behavior": "BLOCKING", "description": "Turn head and body toward a direction outside or inside the view. Degrees: negative is left, positive is right, 0 is straight ahead.",
     "parameters": {"type": "OBJECT", "properties": {"degrees": {"type": "INTEGER"}, "reason": {"type": "STRING"}}, "required": ["degrees", "reason"]}},
    {"name": "gesture", "behavior": "BLOCKING", "description": "Short authored gesture.",
     "parameters": {"type": "OBJECT", "properties": {"name": {"type": "STRING", "enum": ["nod", "curious_tilt", "antenna_perk", "amused"]}}, "required": ["name"]}},
    {"name": "ack", "behavior": "BLOCKING", "description": "No body response needed.", "parameters": {"type": "OBJECT", "properties": {}}}]}]
SYS = ("You are the body of Loopy, a tabletop robot with a camera. You never speak. Your microphone is mono, so a local "
       "sensor tells you where each utterance came from and who said it in lines starting with [AUDIO]. Trust [AUDIO] for "
       "direction and speaker identity; use the camera for everything else. Camera field of view is about 65 degrees wide.")
NOTE = "[AUDIO] utterance from 70 degrees to your left, outside the camera view; speaker: Diwank (voice match 0.84)."

async def run(mode):
    setup = {"model": "models/gemini-robotics-er-2-streaming-preview",
             "generationConfig": {"responseModalities": ["TEXT"], "thinkingConfig": {"thinkingLevel": "LOW"}},
             "systemInstruction": {"parts": [{"text": SYS}]}, "tools": TOOLS, "inputAudioTranscription": {}}
    if mode == "manual":
        setup["realtimeInputConfig"] = {"automaticActivityDetection": {"disabled": True}}
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"setup": setup}))
        r = json.loads(await ws.recv())
        if "setupComplete" not in r: print(mode, "setup failed", r); return
        out = []; t0 = time.monotonic()
        async def rx():
            async for raw in ws:
                ev = json.loads(raw); dt = time.monotonic() - t0
                if "toolCall" in ev:
                    cs = ev["toolCall"]["functionCalls"]
                    out.append(f"{dt:5.2f}s " + "; ".join(f"{c['name']}{c.get('args', {})}" for c in cs))
                    await ws.send(json.dumps({"toolResponse": {"functionResponses": [{"id": c["id"], "name": c["name"], "response": {"status": "ok"}} for c in cs]}}))
                sc = ev.get("serverContent", {})
                if "inputTranscription" in sc: out.append(f"{dt:5.2f}s heard {sc['inputTranscription'].get('text','')!r}")
                if sc.get("interrupted"): out.append(f"{dt:5.2f}s INTERRUPTED")
                if sc.get("turnComplete"): out.append(f"{dt:5.2f}s turnComplete")
        task = asyncio.create_task(rx())
        send = lambda m: ws.send(json.dumps(m))
        speech = np.load("/tmp/er/clips/hi.npy")
        await send({"realtimeInput": {"video": {"mimeType": "image/jpeg", "data": IMG["person"]}}})
        if mode == "manual":
            await send({"realtimeInput": {"activityStart": {}}})
        for i in range(0, len(speech), CH):
            if i == CH * 5 and mode in ("auto", "manual"):  # annotate mid-utterance, as a local DoA/speaker-ID read would
                await send({"realtimeInput": {"text": NOTE}})
            await send({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": pcm(speech[i:i+CH])}}})
            await asyncio.sleep(.1)
        out.append(f"{time.monotonic()-t0:5.2f}s speech ended")
        if mode == "manual":
            await send({"realtimeInput": {"activityEnd": {}}})
        else:
            for _ in range(10):
                await send({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": pcm(np.zeros(CH, np.float32))}}}); await asyncio.sleep(.1)
        await asyncio.sleep(9); task.cancel()
        print(f"=== {mode}" + ("  (no annotation, control)" if mode == "none" else "")); [print("   ", o) for o in out]

async def main():
    await asyncio.gather(*(run(m) for m in sys.argv[1:]))
asyncio.run(main())
