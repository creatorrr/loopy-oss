"""Text-only turns against gpt-live-1, for persona prompt work.

GPT-Live has no typed user turn. Each turn here opens a fresh session whose
`input` history ends with the user's text, nudges the model to answer, and reads
the reply from session.output_transcript.delta. Audio is discarded.
"""

import asyncio
import base64
import json
import sys
import time
from pathlib import Path

from dotenv import dotenv_values
from websockets.asyncio.client import connect

ROOT = Path(__file__).resolve().parents[3]
URL = "wss://api.openai.com/v1/live/sessions"
QUIET_S = 2.5  # transcript silence that ends a reply
NUDGE = "The person just said the last message above. Reply to it now, aloud, then listen."


def _msg(role, text):
    kind = "input_text" if role == "user" else "output_text"
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


async def turn(instructions, history, *, voice="marin", nudge=None, timeout=60, debug=False, **_):
    """history: [(role, text), ...] ending with a user message. Returns reply text."""
    key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    async with connect(URL, additional_headers={"Authorization": f"Bearer {key}"},
                       open_timeout=15, close_timeout=3, max_queue=64) as ws:
        await ws.send(json.dumps({"type": "session.start", "session": {
            "model": "gpt-live-1", "instructions": instructions,
            "audio": {"format": {"type": "audio/pcm", "rate": 24000}, "output": {"voice": voice}},
            "delegation": {"type": "client"},
            "input": [_msg(r, t) for r, t in history],
        }}))
        text, last, started, t0 = "", None, False, time.monotonic()
        silence = base64.b64encode(bytes(4800)).decode()  # 100 ms of 24 kHz PCM16

        async def feed():
            while True:
                await ws.send(json.dumps({"type": "session.input_audio.append", "audio": silence}))
                await asyncio.sleep(0.1)

        feeder = None
        while time.monotonic() - t0 < timeout:
            try:
                raw = await asyncio.wait_for(ws.recv(), 0.4)
            except asyncio.TimeoutError:
                if last and time.monotonic() - last > QUIET_S:
                    break
                continue
            if last and time.monotonic() - last > QUIET_S:
                break  # usage events keep recv() busy, so check quiet here too
            ev = json.loads(raw)
            kind = ev["type"]
            if debug and kind != "session.output_audio.delta":
                print("  <", kind, json.dumps(ev)[:200], file=sys.stderr)
            if kind == "error":
                raise RuntimeError(json.dumps(ev)[:400])
            if kind == "session.started" and not started:
                started = True
                feeder = asyncio.create_task(feed())
                if nudge:
                    await ws.send(json.dumps({"type": "session.commentary.append",
                                              "delegation_id": None, "content": nudge}))
            elif kind == "session.output_transcript.delta":
                text += ev["delta"]
                last = time.monotonic()
            elif kind == "session.delegation.created":
                text += " [DELEGATED]"
                last = time.monotonic()
        if feeder:
            feeder.cancel()
        return text.strip()


GEMINI_MODEL = "gemini-3.8-live-extended-thinking"
GEMINI_URL = ("wss://generativelanguage.googleapis.com/ws/"
              "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")


async def turn_gemini(instructions, history, *, voice="Laomedeia", timeout=90, debug=False,
                      thinking="MEDIUM", image=None, state=None, **_):
    """Same contract as turn(), against Gemini 3.8 Live extended thinking.

    `state` is a dict kept by the caller for one conversation. When it holds a
    session-resumption handle the real session is resumed and only the newest
    user line is sent, so the model keeps its own context instead of a replayed
    text history. Holding phrases spoken before the answer are returned inside
    ⟦…⟧ so they can be told apart from the reply.
    """
    state = state if state is not None else {}
    handle = state.get("handle")
    from urllib.parse import quote
    env = dotenv_values(ROOT / ".env")
    key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")
    async with connect(f"{GEMINI_URL}?key={quote(key, safe='')}", open_timeout=15,
                       close_timeout=3, max_queue=256, max_size=None) as ws:
        await ws.send(json.dumps({"setup": {
            "model": f"models/{GEMINI_MODEL}",
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "thinkingConfig": {"thinkingLevel": thinking},
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
            },
            "systemInstruction": {"parts": [{"text": instructions}]},
            "outputAudioTranscription": {},
            "sessionResumption": ({"handle": handle} if handle else {}),
        }}))
        if handle:
            history = history[-1:]
        text, utter, t0, sent = "", "", time.monotonic(), False
        while time.monotonic() - t0 < timeout:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout))
            if debug:
                print("  <", json.dumps({k: (v if k != "serverContent" else {kk: vv for kk, vv in v.items() if kk != "modelTurn"}) for k, v in ev.items()})[:200], file=sys.stderr)
            if "error" in ev:
                raise RuntimeError(json.dumps(ev)[:400])
            if "setupComplete" in ev and not sent:
                sent = True
                turns = [{"role": "user" if r == "user" else "model", "parts": [{"text": t}]}
                         for r, t in history]
                if image:
                    # A camera frame only joins a realtime turn, so the last user line
                    # goes in as realtime text right after the frame.
                    if turns[:-1]:
                        await ws.send(json.dumps({"clientContent": {
                            "turns": turns[:-1], "turnComplete": False}}))
                    frame = base64.b64encode(Path(image).read_bytes()).decode()
                    for _ in range(2):
                        await ws.send(json.dumps({"realtimeInput": {"video": {
                            "mimeType": "image/jpeg", "data": frame}}}))
                        await asyncio.sleep(1.0)
                    await ws.send(json.dumps({"realtimeInput": {"text": history[-1][1]}}))
                else:
                    await ws.send(json.dumps({"clientContent": {
                        "turns": turns, "turnComplete": True}}))
            upd = ev.get("sessionResumptionUpdate", {})
            if upd.get("resumable") and upd.get("newHandle"):
                state["handle"] = upd["newHandle"]
            sc = ev.get("serverContent", {})
            utter += sc.get("outputTranscription", {}).get("text", "")
            status = ev.get("interactionStatus") or sc.get("interactionStatus")
            if sc.get("turnComplete") and utter.strip():
                # An utterance that ends while the session is still busy is a filler.
                text += (f"⟦{utter.strip()}⟧ " if status != "IDLE" else utter.strip())
                utter = ""
            if status == "IDLE" and (text or utter):
                text += utter.strip()
                # give the server a moment to issue the post-turn resumption handle
                try:
                    while True:
                        ev = json.loads(await asyncio.wait_for(ws.recv(), 1.5))
                        upd = ev.get("sessionResumptionUpdate", {})
                        if upd.get("resumable") and upd.get("newHandle"):
                            state["handle"] = upd["newHandle"]
                            break
                except asyncio.TimeoutError:
                    pass
                break
        return text.strip()


TURNS = {"gpt": turn, "gemini": turn_gemini}

if __name__ == "__main__":
    ins = "You are a terse assistant. Speak English."
    print(asyncio.run(TURNS[sys.argv[1]](ins, [("user", sys.argv[2])], debug=True)))
