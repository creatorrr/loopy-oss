# ruff: noqa
import asyncio, base64, json, os, sys, time
import cv2, websockets
sys.path.insert(0, "/tmp/er")
from probe import URL, TOOLS, jpeg
MODEL = "gemini-robotics-er-2-streaming-preview"
SYS = ("You control the body of a small tabletop robot with a camera in its head. Each turn you get the latest "
       "camera frame and a note. Use tools only when something warrants a body response; otherwise reply with the single word idle.")

async def run(thinking):
    async with websockets.connect(URL, max_size=None) as ws:
        gc = {"responseModalities": ["TEXT"]}
        if thinking: gc["thinkingConfig"] = {"thinkingLevel": thinking}
        await ws.send(json.dumps({"setup": {"model": f"models/{MODEL}", "generationConfig": gc,
            "systemInstruction": {"parts": [{"text": SYS}]}, "tools": TOOLS}}))
        r = json.loads(await ws.recv())
        if "setupComplete" not in r: print("setup failed", r); return
        prompts = ["Look at the free end of the white ribbon cable.",
                   "Look at the thumbnail.",
                   "Heartbeat: nothing new was said.",
                   "Heartbeat: nothing new was said.",
                   "The person says: see, it just peels right off! Isn't that neat?"]
        for p in prompts:
            await ws.send(json.dumps({"realtimeInput": {"video": {"mimeType": "image/jpeg", "data": jpeg()}}}))
            sent = time.monotonic()
            await ws.send(json.dumps({"clientContent": {"turns": [{"role": "user", "parts": [{"text": p}]}], "turnComplete": True}}))
            out = []
            while True:
                ev = json.loads(await asyncio.wait_for(ws.recv(), 40)); dt = time.monotonic() - sent
                if "toolCall" in ev:
                    calls = ev["toolCall"]["functionCalls"]
                    out.append(f"{dt:.2f}s " + ";".join(f"{c['name']}{c['args']}" for c in calls))
                    await ws.send(json.dumps({"toolResponse": {"functionResponses": [
                        {"id": c["id"], "name": c["name"], "response": {"result": "done"}} for c in calls]}}))
                elif "serverContent" in ev:
                    sc = ev["serverContent"]
                    for part in (sc.get("modelTurn") or {}).get("parts") or []:
                        if "text" in part and not part.get("thought"): out.append(f"{dt:.2f}s text:{part['text'].strip()[:120]!r}")
                    if sc.get("turnComplete"):
                        out.append(f"{dt:.2f}s done"); break
            print(f"[{thinking}] {p[:45]!r}\n    " + "\n    ".join(out))

for level in sys.argv[1:]:
    asyncio.run(run(None if level == "default" else level))
