# ruff: noqa
import asyncio, base64, json, sys, time
import cv2, numpy as np, websockets
sys.path.insert(0, "/tmp/er")
from probe import URL, TOOLS
from audio_probe import pcm, CH, SYS
# ground-truth boxes [y0, x0, y1, x1] in 0-1000, annotated by eye on the gridded sheet
GT = {"desk": {"mug": (390, 0, 700, 245), "notebook": (600, 535, 800, 995), "plant": (420, 355, 620, 450)},
      "banana": {"banana": (60, 420, 860, 670), "mug": (500, 15, 780, 235), "notebook": (680, 710, 900, 1000)},
      "person": {"face": (50, 380, 370, 540), "hand": (180, 160, 560, 320), "person": (30, 150, 1000, 720),
                 "mug": (530, 0, 840, 225), "notebook": (730, 575, 960, 995)}}
IMG = {k: base64.b64encode(cv2.imencode(".jpg", cv2.resize(cv2.imread(f"/tmp/er/scenes/{k}.png"), (768, 512)),
        [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode() for k in GT}
L = lambda c: np.load(f"/tmp/er/clips/{c}.npy")
Z = lambda s: np.zeros(int(16000*s), np.float32)
# (step name, scene shown while this audio plays, audio, expected target)
PLAN = [("settle", "desk", Z(3), None),
        ("mug", "desk", np.concatenate([L("mug"), Z(7)]), "mug"),
        ("write", "desk", np.concatenate([L("write"), Z(8)]), "notebook"),
        ("visual-only person appears", "person", Z(8), None),
        ("hi", "person", np.concatenate([L("hi"), Z(7)]), "face|person"),
        ("check (scene switches at onset)", "banana", np.concatenate([L("check"), Z(7)]), "banana"),
        ("visual-only banana removed", "desk", Z(6), None),
        ("where", "desk", np.concatenate([L("where"), Z(8)]), None)]

def hit(scene, y, x):
    return [k for k, (y0, x0, y1, x1) in GT[scene].items() if y0 <= y <= y1 and x0 <= x <= x1] or ["MISS"]

async def run(thinking):
    gc = {"responseModalities": ["TEXT"]}
    if thinking: gc["thinkingConfig"] = {"thinkingLevel": thinking}
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"setup": {"model": "models/gemini-robotics-er-2-streaming-preview", "generationConfig": gc,
            "systemInstruction": {"parts": [{"text": SYS}]}, "tools": TOOLS, "inputAudioTranscription": {}}}))
        assert "setupComplete" in json.loads(await ws.recv())
        st = {"step": "-", "scene": "desk", "t": time.monotonic()}; log = []
        async def rx():
            async for raw in ws:
                ev = json.loads(raw); dt = time.monotonic() - st["t"]; s = st["step"]
                if "toolCall" in ev:
                    calls = ev["toolCall"]["functionCalls"]
                    for c in calls:
                        a = c["args"]
                        extra = f" -> {hit(st['scene'], a['y'], a['x'])} on {st['scene']}" if c["name"] == "look_at" else ""
                        log.append((s, f"{dt:5.2f}s {c['name']}{a}{extra}"))
                    await ws.send(json.dumps({"toolResponse": {"functionResponses": [
                        {"id": c["id"], "name": c["name"], "response": {"result": "done"}} for c in calls]}}))
                elif "serverContent" in ev:
                    sc = ev["serverContent"]
                    if "inputTranscription" in sc: log.append((s, f"{dt:5.2f}s heard {sc['inputTranscription'].get('text','')!r}"))
                    t = sc.get("outputTranscription", {}).get("text") or "".join(p.get("text", "") for p in (sc.get("modelTurn") or {}).get("parts") or [] if not p.get("thought"))
                    if t.strip(): log.append((s, f"{dt:5.2f}s text {t.strip()[:100]!r}"))
        task = asyncio.create_task(rx()); last = 0.
        for name, scene, audio, _ in PLAN:
            st.update(step=name, scene=scene, t=time.monotonic()); last = 0.
            for i in range(0, len(audio), CH):
                if time.monotonic() - last >= 1.0:
                    await ws.send(json.dumps({"realtimeInput": {"video": {"mimeType": "image/jpeg", "data": IMG[scene]}}})); last = time.monotonic()
                await ws.send(json.dumps({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": pcm(audio[i:i+CH])}}}))
                await asyncio.sleep(CH/16000)
        await asyncio.sleep(2); task.cancel()
        print(f"\n===== thinking={thinking or 'default'}  (times from step start; speech starts at 0)")
        for name, scene, _, exp in PLAN:
            print(f"  [{scene}] {name}" + (f"   expect: {exp}" if exp else ""))
            for s, m in log:
                if s == name: print("       ", m)
if __name__ == "__main__":
    asyncio.run(run(None if sys.argv[1] == "default" else sys.argv[1]))
