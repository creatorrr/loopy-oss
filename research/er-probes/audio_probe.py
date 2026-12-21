# ruff: noqa
import asyncio, base64, json, sys, time
import numpy as np, websockets
sys.path.insert(0, "/tmp/er")
from probe import URL, TOOLS, jpeg
MODEL = "gemini-robotics-er-2-streaming-preview"
SYS = ("You control the body of a small tabletop robot named Loopy with a camera and microphone in its head. "
       "You hear the room and see the latest camera frame. Use tools only when something warrants a body response; "
       "otherwise reply with the single word idle. Never speak; another system handles speech.")
ORDER = ["knock", "aside", "look", "nod", "doubt", "joke"]
CH = 1600  # 100 ms

def pcm(x): return base64.b64encode((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()).decode()

async def run(mode, thinking, transcribe):
    gc = {"responseModalities": ["TEXT"]}
    if thinking: gc["thinkingConfig"] = {"thinkingLevel": thinking}
    setup = {"model": f"models/{MODEL}", "generationConfig": gc,
             "systemInstruction": {"parts": [{"text": SYS}]}, "tools": TOOLS}
    if transcribe: setup["inputAudioTranscription"] = {}
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"setup": setup}))
        r = json.loads(await ws.recv())
        if "setupComplete" not in r: print("setup failed", r); return
        log, mark = [], {"end": time.monotonic(), "clip": "-"}
        async def rx():
            async for raw in ws:
                ev = json.loads(raw); dt = time.monotonic() - mark["end"]; c = mark["clip"]
                if "toolCall" in ev:
                    calls = ev["toolCall"]["functionCalls"]
                    log.append((c, f"{dt:+.2f}s " + ";".join(f"{x['name']}{x['args']}" for x in calls)))
                    await ws.send(json.dumps({"toolResponse": {"functionResponses": [
                        {"id": x["id"], "name": x["name"], "response": {"result": "done"}} for x in calls]}}))
                elif "serverContent" in ev:
                    sc = ev["serverContent"]
                    if "inputTranscription" in sc: log.append((c, f"{dt:+.2f}s heard:{sc['inputTranscription'].get('text','')!r}"))
                    for p in (sc.get("modelTurn") or {}).get("parts") or []:
                        if "text" in p and not p.get("thought"): log.append((c, f"{dt:+.2f}s text:{p['text'].strip()[:80]!r}"))
                    if sc.get("turnComplete"): log.append((c, f"{dt:+.2f}s turnComplete"))
                    if sc.get("interrupted"): log.append((c, f"{dt:+.2f}s interrupted"))
                elif "sessionResumptionUpdate" not in ev:
                    log.append((c, f"{dt:+.2f}s {str(ev)[:150]}"))
        task = asyncio.create_task(rx())
        img = jpeg(); last_frame = 0.
        async def stream(x, clip=None):
            nonlocal last_frame
            for i in range(0, len(x), CH):
                if time.monotonic() - last_frame >= 1.0:
                    await ws.send(json.dumps({"realtimeInput": {"video": {"mimeType": "image/jpeg", "data": img}}}))
                    last_frame = time.monotonic()
                await ws.send(json.dumps({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": pcm(x[i:i+CH])}}}))
                await asyncio.sleep(CH / 16000)
        silence = np.zeros(16000 * 8, np.float32)
        await stream(silence[:16000*2])
        for clip in ORDER:
            mark["clip"] = clip
            await stream(np.load(f"/tmp/er/clips/{clip}.npy"))
            mark["end"] = time.monotonic()
            if mode == "heartbeat":
                await stream(silence[:int(16000*.6)])
                await ws.send(json.dumps({"clientContent": {"turns": [{"role": "user", "parts": [{"text": "Heartbeat."}]}], "turnComplete": True}}))
            await stream(silence)  # 8 s listening window
        task.cancel()
        print(f"\n=== mode={mode} thinking={thinking} transcribe={transcribe}")
        for clip in ORDER:
            print(f"  {clip}:"); [print("     ", m) for c, m in log if c == clip]
        pre = [m for c, m in log if c == "-"]
        if pre: print("  before clips:", pre)

if __name__ == "__main__":
  mode, thinking, tr = sys.argv[1], (None if sys.argv[2] == "default" else sys.argv[2]), sys.argv[3] == "1"
  asyncio.run(run(mode, thinking, tr))
