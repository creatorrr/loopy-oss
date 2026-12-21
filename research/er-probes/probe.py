# ruff: noqa
"""One-shot probe of gemini-robotics-er-2-streaming-preview over raw Live websocket."""
import asyncio, base64, json, os, sys, time
import cv2, websockets
from dotenv import load_dotenv

load_dotenv("/home/diwank/github.com/creatorrr/reachy/.env")
KEY = os.environ["GEMINI_API_KEY"]
URL = ("wss://generativelanguage.googleapis.com/ws/"
       "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=" + KEY)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-robotics-er-2-streaming-preview"
IMG = "/home/diwank/github.com/creatorrr/reachy/vendor/pollen-robotics/reachy_mini/docs/assets/peeling_rubber_case_1.jpg"

TOOLS = [{"functionDeclarations": [
    {"name": "look_at", "behavior": "BLOCKING",
     "description": "Turn the robot head so the camera centres on a point in the current frame. Point is [y, x] normalised 0-1000.",
     "parameters": {"type": "OBJECT", "properties": {
         "y": {"type": "INTEGER"}, "x": {"type": "INTEGER"}, "label": {"type": "STRING"}},
         "required": ["y", "x", "label"]}},
    {"name": "gesture", "behavior": "BLOCKING",
     "description": "Perform a short authored body gesture.",
     "parameters": {"type": "OBJECT", "properties": {
         "name": {"type": "STRING", "enum": ["nod", "shake", "curious_tilt", "antenna_perk", "amused", "settle", "still"]}},
         "required": ["name"]}},
]}]

def jpeg():
    im = cv2.imread(IMG); im = cv2.resize(im, (640, 482))
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()

async def main():
    t0 = time.monotonic()
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"setup": {
            "model": f"models/{MODEL}",
            "generationConfig": {"responseModalities": ["TEXT"]},
            "systemInstruction": {"parts": [{"text":
                "You control the body of a small tabletop robot with a camera in its head. "
                "Each turn you get the latest camera frame. Use tools to move; keep text replies to one short line."}]},
            "tools": TOOLS}}))
        print("setup ->", (await ws.recv())[:300], f"{time.monotonic()-t0:.2f}s")
        await ws.send(json.dumps({"realtimeInput": {"video": {"mimeType": "image/jpeg", "data": jpeg()}}}))
        sent = time.monotonic()
        await ws.send(json.dumps({"clientContent": {"turns": [{"role": "user", "parts": [{"text":
            "Someone is showing you something. Look at the thing they are holding, then react."}]}], "turnComplete": True}}))
        turns = 0
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), 30)
            except asyncio.TimeoutError:
                print("timeout"); break
            ev = json.loads(raw); dt = time.monotonic() - sent
            if "toolCall" in ev:
                calls = ev["toolCall"]["functionCalls"]
                print(f"[{dt:.2f}s] toolCall", json.dumps(calls))
                await ws.send(json.dumps({"toolResponse": {"functionResponses": [
                    {"id": c["id"], "name": c["name"], "response": {"result": "done"}} for c in calls]}}))
            elif "serverContent" in ev:
                sc = ev["serverContent"]
                for p in (sc.get("modelTurn") or {}).get("parts") or []:
                    if "text" in p: print(f"[{dt:.2f}s] text{' (thought)' if p.get('thought') else ''}:", p["text"][:400])
                if sc.get("turnComplete"):
                    print(f"[{dt:.2f}s] turnComplete"); turns += 1
                    if turns >= 2 or True: break
            else:
                print(f"[{dt:.2f}s]", raw[:300])
if __name__ == "__main__":
    asyncio.run(main())
