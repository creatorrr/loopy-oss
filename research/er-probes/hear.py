# ruff: noqa
import asyncio, json, sys, time
import numpy as np, websockets
sys.path.insert(0, "/tmp/er")
from probe import URL
from audio_probe import pcm, CH
async def ask(clip):
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"setup": {"model": "models/gemini-robotics-er-2-streaming-preview",
            "generationConfig": {"responseModalities": ["TEXT"]}}}))
        await ws.recv()
        x = np.concatenate([np.zeros(8000, np.float32), np.load(f"/tmp/er/clips/{clip}.npy") if clip != "silence" else np.zeros(19200, np.float32), np.zeros(8000, np.float32)])
        for i in range(0, len(x), CH):
            await ws.send(json.dumps({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": pcm(x[i:i+CH])}}}))
            await asyncio.sleep(.1)
        await ws.send(json.dumps({"clientContent": {"turns": [{"role": "user", "parts": [{"text":
            sys.argv[1]}]}], "turnComplete": True}}))
        out = ""
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), 30))
            ("usageMetadata" in ev) and print(clip, ev["usageMetadata"]); sc = ev.get("serverContent", {})
            out += "".join(p.get("text", "") for p in (sc.get("modelTurn") or {}).get("parts") or [] if not p.get("thought")) + sc.get("outputTranscription", {}).get("text", "")
            if sc.get("turnComplete") and out.strip(): break
        print(f"{clip}: {out.strip()[:200]}")
async def main():
    await asyncio.gather(*(ask(c) for c in sys.argv[2:]))
asyncio.run(main())
