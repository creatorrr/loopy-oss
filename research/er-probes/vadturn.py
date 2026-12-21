# ruff: noqa
import asyncio, json, sys, time
import numpy as np, websockets
sys.path.insert(0, "/tmp/er")
from probe import URL
from audio_probe import pcm, CH
SYS = ("After each thing you hear, reply with exactly one line: QUOTE: <words said, or none> | SOUNDS: <any non-speech sounds such as knocks, claps, taps, or none>.")
async def main():
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"setup": {"model": "models/gemini-robotics-er-2-streaming-preview",
            "generationConfig": {"responseModalities": ["TEXT"]}, "systemInstruction": {"parts": [{"text": SYS}]}}}))
        await ws.recv()
        async def rx():
            async for raw in ws:
                ev = json.loads(raw); sc = ev.get("serverContent", {})
                t = sc.get("outputTranscription", {}).get("text") or "".join(p.get("text","") for p in (sc.get("modelTurn") or {}).get("parts") or [] if not p.get("thought"))
                if t: print(f"  {time.monotonic()-t0:5.1f}s model: {t.strip()}")
                if "usageMetadata" in ev: print("  usage:", ev["usageMetadata"].get("promptTokensDetails"))
        t0 = time.monotonic(); task = asyncio.create_task(rx())
        z = lambda s: np.zeros(int(16000*s), np.float32)
        L = lambda c: np.load(f"/tmp/er/clips/{c}.npy")
        seq = [("knock alone", np.concatenate([z(.5), L("knock"), z(6)])),
               ("knock then speech", np.concatenate([L("knock"), z(.4), L("nod"), z(6)])),
               ("speech then knock", np.concatenate([L("doubt"), z(.2), L("knock"), z(6)]))]
        for name, x in seq:
            print(f"{time.monotonic()-t0:5.1f}s send {name}")
            for i in range(0, len(x), CH):
                await ws.send(json.dumps({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": pcm(x[i:i+CH])}}}))
                await asyncio.sleep(.1)
        await asyncio.sleep(3); task.cancel()
asyncio.run(main())
