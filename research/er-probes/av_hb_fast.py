# ruff: noqa
"""Combined audio+video with the robotics-samples event-driven heartbeat pattern."""
import asyncio, json, sys, time
import numpy as np, websockets
sys.path.insert(0, "/tmp/er")
from probe import URL
from audio_probe import pcm, CH
from av_probe import GT, IMG, PLAN, hit

TOOLS = [{"functionDeclarations": [
    {"name": "look_at", "behavior": "BLOCKING",
     "description": "Turn the head so the camera centres on a point in the current frame. Point is [y, x] normalised 0-1000.",
     "parameters": {"type": "OBJECT", "properties": {"y": {"type": "INTEGER"}, "x": {"type": "INTEGER"}, "label": {"type": "STRING"}}, "required": ["y", "x", "label"]}},
    {"name": "gesture", "behavior": "BLOCKING", "description": "Perform a short authored body gesture.",
     "parameters": {"type": "OBJECT", "properties": {"name": {"type": "STRING", "enum": ["nod", "shake", "curious_tilt", "antenna_perk", "amused", "settle", "still"]}}, "required": ["name"]}},
    {"name": "ack", "behavior": "BLOCKING", "description": "Nothing needs a body response right now.",
     "parameters": {"type": "OBJECT", "properties": {}}},
]}]
SYS = """### PERSONA ###
You are the body of Loopy, a small tabletop robot with a camera and microphone in its head. Another system handles speech; you never speak.

### HEARTBEAT ###
You are operating in a closed-loop control system. You will be prompted at a regular frequency to make a decision. At each prompt, evaluate the latest frame and anything you just heard. If someone speaks to you, or something new happens in view (a person arrives, leaves, waves, holds something up, an object appears or disappears), respond with at most one look_at and one gesture. Otherwise call ack. Do not repeat a reaction to the same event."""
HB = "[HEARTBEAT] Observe the latest frame. If nothing new warrants a body response, call 'ack'."

async def run(thinking):
    gc = {"responseModalities": ["TEXT"], "thinkingConfig": {"thinkingLevel": thinking.upper()}}
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"setup": {"model": "models/gemini-robotics-er-2-streaming-preview", "generationConfig": gc,
            "systemInstruction": {"parts": [{"text": SYS}]}, "tools": TOOLS, "inputAudioTranscription": {}}}))
        assert "setupComplete" in json.loads(await ws.recv())
        lock = asyncio.Lock()
        async def send(m):
            async with lock: await ws.send(json.dumps(m))
        frame = lambda: {"realtimeInput": {"video": {"mimeType": "image/jpeg", "data": IMG[st["scene"]]}}}
        st = {"step": "-", "scene": "desk", "t": time.monotonic()}
        log, stats = [], {"hb": 0, "ack": 0, "turns": 0, "interrupted": 0, "img": 0, "prompt_tokens": 0}
        sig = asyncio.Event(); sig.set()
        state = {"tool_turn": False, "interrupted": False, "last_hb": 0., "executing": False}
        async def rx():
            async for raw in ws:
                ev = json.loads(raw); dt = time.monotonic() - st["t"]; s = st["step"]
                if "usageMetadata" in ev:
                    stats["prompt_tokens"] += ev["usageMetadata"].get("promptTokenCount", 0)
                if "toolCall" in ev:
                    state["tool_turn"] = True; state["executing"] = True
                    for c in ev["toolCall"]["functionCalls"]:
                        a = c.get("args", {})
                        if c["name"] == "ack": stats["ack"] += 1; continue
                        extra = f" -> {hit(st['scene'], a['y'], a['x'])}" if c["name"] == "look_at" else ""
                        log.append((s, f"{dt:5.2f}s {c['name']}{a}{extra}"))
                    await asyncio.sleep(.3)  # simulated motion time
                    await send(frame()); stats["img"] += 1  # post-action frame before response
                    await send({"toolResponse": {"functionResponses": [
                        {"id": c["id"], "name": c["name"], "response": {"status": "ok"}} for c in ev["toolCall"]["functionCalls"]]}})
                    state["executing"] = False
                sc = ev.get("serverContent", {})
                if "inputTranscription" in sc: log.append((s, f"{dt:5.2f}s heard {sc['inputTranscription'].get('text','')!r}"))
                if sc.get("interrupted"):
                    stats["interrupted"] += 1; state["interrupted"] = True; log.append((s, f"{dt:5.2f}s INTERRUPTED"))
                if sc.get("turnComplete"):
                    stats["turns"] += 1
                    had_tool, state["tool_turn"] = state["tool_turn"], False
                    if state["interrupted"]: state["interrupted"] = False; continue
                    if time.monotonic() - state["last_hb"] < .5: continue
                    sig.set()
        async def heartbeat():
            while True:
                try: await asyncio.wait_for(sig.wait(), 10)
                except asyncio.TimeoutError: pass
                sig.clear()
                if state["executing"]: continue
                await asyncio.sleep(max(0, 1.0 - (time.monotonic() - state["last_hb"])))
                await send(frame()); stats["img"] += 1
                await send({"clientContent": {"turns": [{"role": "user", "parts": [{"text": HB}]}], "turnComplete": True}})
                state["last_hb"] = time.monotonic(); stats["hb"] += 1
        tasks = [asyncio.create_task(rx()), asyncio.create_task(heartbeat())]
        t0 = time.monotonic()
        for name, scene, audio, _ in PLAN:
            st.update(step=name, scene=scene, t=time.monotonic())
            for i in range(0, len(audio), CH):
                await send({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": pcm(audio[i:i+CH])}}})
                await asyncio.sleep(CH/16000)
        await asyncio.sleep(2); [t.cancel() for t in tasks]
        dur = time.monotonic() - t0
        print(f"\n===== heartbeat pattern, thinking={thinking}  ({dur:.0f}s; {stats})")
        for name, scene, _, exp in PLAN:
            print(f"  [{scene}] {name}" + (f"   expect: {exp}" if exp else ""))
            for s, m in log:
                if s == name: print("       ", m)
if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))
