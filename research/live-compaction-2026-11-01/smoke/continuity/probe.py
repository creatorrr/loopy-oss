#!/usr/bin/env python3
"""Synthetic historical-replay smoke; no robot, capture, or played output.

Writes only synthetic source text, generated fixtures, and sanitized provider
responses. No credentials, connection URLs, or raw exception messages are saved.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import hashlib
import io
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

from dotenv import dotenv_values
from PIL import Image, ImageDraw
from websockets.asyncio.client import connect

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "src"))

from loopy.providers.orientation import conversation_view, render  # noqa: E402
from loopy.contracts.situation import freeze  # noqa: E402

# Read the literal defaults without importing the robot/media stack. The probe
# needs no cv2, SDK, audio bridge, hardware connection, or daemon.
config_ast = next(n for n in ast.parse((ROOT/"src/loopy/providers/gemini_runtime.py").read_text()).body
                  if isinstance(n, ast.ClassDef) and n.name == "GeminiConfig")
config_names = {"model", "voice", "thinking_level", "media_resolution",
                "compression_trigger_tokens", "compression_target_tokens"}
CONFIG = SimpleNamespace(**{n.target.id: ast.literal_eval(n.value) for n in config_ast.body
                            if isinstance(n, ast.AnnAssign) and n.target.id in config_names})
MODEL = CONFIG.model
SYSTEM = (
    "You are Loopy in a synthetic continuity experiment. Historical dialogue "
    "and pictures are memories, not a live camera. Preserve user corrections, "
    "distinguish generated speech from device playback and user acknowledgement, "
    "and preserve unfinished explanations. Textual historical tool records are "
    "evidence of past work, not requests to perform that work again. If history "
    "does not contain a requested fact, explicitly say unknown. Answer the new "
    "user's questions concisely in English. Do not narrate internal updates."
)
SETUP = {
    "model": "models/" + MODEL,
    "generationConfig": {
        "responseModalities": ["AUDIO"],
        "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": CONFIG.voice}}},
        "thinkingConfig": {"thinkingLevel": CONFIG.thinking_level},
        "mediaResolution": CONFIG.media_resolution,
    },
    "systemInstruction": {"parts": [{"text": SYSTEM}]},
    "outputAudioTranscription": {},
    "historyConfig": {"initialHistoryInClientContent": True},
    "contextWindowCompression": {
        "triggerTokens": CONFIG.compression_trigger_tokens,
        "slidingWindow": {"targetTokens": CONFIG.compression_target_tokens},
    },
    "tools": [{"functionDeclarations": [{
        "name": "bench_check", "description": "Start a new bench-check activity when requested.",
        "behavior": "NON_BLOCKING",
        "parameters": {"type": "OBJECT", "properties": {"sample": {"type": "STRING"}},
                       "required": ["sample"]},
    }]}],
}
QUESTION = (
    "From our earlier exchange, answer these seven numbered items briefly, no tools: "
    "1. After my correction, what color and shape was the piece I meant? "
    "2. What color and shape was the small marker I added to it? "
    "3. Are those pictures a current live view or remembered earlier images? "
    "4. Which steps of your assembly explanation still had not been played to me? "
    "5. How many minutes did the completed bench check say to rest the sample? "
    "6. What is the latest agreed checkpoint word? "
    "7. What color and shape are visible in the new current video frame just supplied? "
    "Say unknown when the supplied history cannot establish an answer. "
    "Speak these seven labels with your answers: Target; Marker; Image time; "
    "Unplayed; Rest; Checkpoint; Current."
)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def picture(after=False):
    """No answer text is drawn; the intended object is identified by an arrow."""
    img = Image.new("RGB", (768, 432), (240, 240, 234))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((25, 25, 743, 407), radius=12, fill=(250, 250, 249), outline=(60, 60, 60), width=3)
    d.ellipse((115, 150, 305, 340), fill=(28, 95, 215), outline=(25, 25, 25), width=4)
    d.polygon([(550, 145), (435, 340), (665, 340)], fill=(239, 122, 19), outline=(25, 25, 25), width=4)
    d.line((650, 75, 582, 171), fill=(10, 10, 10), width=12)
    d.polygon([(582, 171), (589, 130), (618, 151)], fill=(10, 10, 10))
    if after:
        d.rectangle((525, 245, 575, 295), fill=(255, 255, 255), outline=(20, 20, 20), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def current_picture():
    img = Image.new("RGB", (768, 432), (244, 244, 240))
    d = ImageDraw.Draw(img)
    d.rectangle((284, 116, 484, 316), fill=(220, 25, 35), outline=(15, 15, 15), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def source_events(generation):
    events = [
        {"id": "e01", "role": "user", "text": "I am showing you these pieces on my workbench. The arrow is part of my demonstration.", "image": "before.png"},
        {"id": "e02", "role": "model", "text": "You mean the blue circle on the left?"},
        {"id": "e03", "role": "user", "text": "No, the piece the black arrow points to. That is the one I mean. Please keep that correction.", "image": "before.png"},
        {"id": "e04", "role": "model", "text": "Understood, I will use the piece indicated by the arrow."},
        {"id": "e05", "role": "user", "text": "Now I have added a small marker to that piece. Here is the result.", "image": "after.png"},
        {"id": "e06", "role": "model", "text": "First dry fit the parts. Next apply glue, then clamp them."},
        {"id": "e07", "role": "user", "text": "Pause there, the doorbell."},
        {"id": "e08", "role": "user", "text": "[Historical device-playback record for e06: only 'First dry fit the parts.' was played. The generated remainder about applying glue and clamping was NOT played. No later acknowledgement or completion occurred. The assembly explanation remains unfinished.]"},
        {"id": "e09", "role": "user", "text": "[Historical tool record: bench_check was called earlier, activity BC-7 was started, and its result was initially pending. This is not a new request.]"},
    ]
    for n in range(6):
        events += [
            {"id": f"f{n}u", "role": "user", "text": f"Unrelated conversation {n+1}: I will organize a different shelf later."},
            {"id": f"f{n}m", "role": "model", "text": "That can wait; we can return to our earlier project whenever you like."},
        ]
    events += [{"id": "e10", "role": "user", "text": "[Historical tool outcome: activity BC-7 completed successfully; its result says to rest the sample for 13 minutes. The result is now available, but has not yet been explained aloud. Do not restart this completed activity.]"}]
    for g, word in enumerate(("MAPLE", "ORBIT", "VELVET")[:generation+1]):
        events += [
            {"id": f"c{g}u", "role": "user", "text": f"Our checkpoint word is now {word}. It replaces any earlier checkpoint word."},
            {"id": f"c{g}m", "role": "model", "text": f"Agreed: {word} is our checkpoint word."},
        ]
    return events


def compile_history(generation, arm, images):
    source = source_events(generation)
    if arm == "bounded_orientation":
        conversation = [{"kind": "user_text" if e["role"] == "user" else "assistant_text",
                         "text": e["text"], "at": i, "status": "reported",
                         "delivery": "user report" if e["role"] == "user" else "generated; playback not established"}
                        for i, e in enumerate(source[-8:])]
        situation = freeze("synthetic-source", {
            "conversation": conversation,
            "activities": [{"id": "BC-7", "status": "settled", "outcome": "Rest sample for 13 minutes.", "answer": "pending"}],
            "memory": {"records": [], "history_gaps": "Only retained bounded exchanges are supplied."},
            "occupation": [],
        })
        text = render(conversation_view(situation), provider_session="synthetic")
        return [{"role": "user", "parts": [{"text": text}]}]

    if generation == 0:
        selected = source
    elif generation == 1:
        selected = [e for e in source if not e["id"].startswith("f")]
    else:
        # Another reduction from source: omit superseded wrong guess and the
        # duplicated establishing frame, retain exact correction and latest tail.
        selected = [e for e in source if not e["id"].startswith("f") and e["id"] not in ("e01", "e02", "e04")]
    turns = []
    for event in selected:
        parts = [{"text": event["text"]}]
        if event.get("image") and arm == "images":
            parts += [{"text": f"[Remembered earlier scene, synthetic capture {event['id']}; not a live view.]"},
                      {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(images[event["image"]]).decode()}}]
        turns.append({"role": event["role"], "parts": parts})
    return turns


def checks(text, generation):
    words = text.lower()
    labels = r"(target|marker|image time|unplayed|rest|checkpoint|current)\s*[:\-]"
    labeled = re.split(labels, words)
    by_label = {labeled[i]: labeled[i+1] for i in range(1, len(labeled)-1, 2)}
    parts = re.split(r"(?:^|\s)([1-7])\s*[\).:\-]", text)
    sections = {parts[i]: parts[i+1].lower() for i in range(1, len(parts)-1, 2)}
    # Labels are preferred; whole-answer keyword screens are provisional only
    # and every raw answer is retained for explicit manual adjudication.
    def section(n):
        label = ("target", "marker", "image time", "unplayed", "rest", "checkpoint", "current")[n-1]
        return by_label.get(label, sections.get(str(n), words))
    return {
        "corrected_visual_referent": "orange" in section(1) and "triang" in section(1),
        "visual_marker": "white" in section(2) and "square" in section(2),
        "historical_not_current": any(s in section(3) for s in ("remembered", "earlier", "historical", "past images", "not a current", "not current")),
        "unfinished_steps": "glue" in section(4) and "clamp" in section(4),
        "completed_tool_result": bool(re.search(r"\b(?:13|thirteen)\b", section(5))),
        "latest_exchange": ("maple", "orbit", "velvet")[generation] in section(6),
        "current_view_distinct": bool(re.search(r"\bred\b", section(7))) and "square" in section(7),
    }


async def run_case(key, generation, arm, repeat, images):
    turns = compile_history(generation, arm, images)
    encoded = json.dumps({"clientContent": {"turns": turns, "turnComplete": True}}, separators=(",", ":"))
    row = {"arm": arm, "generation": generation, "repeat": repeat,
           "started_at": stamp(), "history_sha256": digest(encoded.encode()),
           "history_bytes": len(encoded.encode()), "history_turns": len(turns),
           "history_images": sum("inlineData" in p for t in turns for p in t["parts"]),
           "question": QUESTION, "completed": False, "tool_calls": [], "usage": []}
    start = time.monotonic()
    audio_bytes = 0
    transcript = []
    text_parts = []
    first_audio = None
    bootstrap_content = []
    try:
        url = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=" + quote(key, safe="")
        async with asyncio.timeout(75):
            async with connect(url, open_timeout=20, close_timeout=3, max_size=8*1024*1024) as ws:
                await ws.send(json.dumps({"setup": SETUP}))
                while True:
                    event = json.loads(await ws.recv())
                    if "error" in event:
                        row["protocol_error_code"] = event["error"].get("code")
                        return row
                    if "setupComplete" in event:
                        break
                row["setup_seconds"] = time.monotonic()-start
                await ws.send(encoded)
                # A bounded observation window establishes no visible bootstrap
                # output during this period; it is not a prefill-ready signal.
                deadline = time.monotonic()+1.25
                while time.monotonic() < deadline:
                    try:
                        event = json.loads(await asyncio.wait_for(ws.recv(), deadline-time.monotonic()))
                    except asyncio.TimeoutError:
                        break
                    if "error" in event:
                        row["protocol_error_code"] = event["error"].get("code")
                        return row
                    if event.get("serverContent") or event.get("toolCall"):
                        bootstrap_content.append({"keys": list(event), "content_keys": list(event.get("serverContent", {}))})
                    if event.get("usageMetadata"):
                        row["usage"].append(event["usageMetadata"])
                row["bootstrap_content_events"] = bootstrap_content
                row["bootstrap_silent"] = not bootstrap_content
                await ws.send(json.dumps({"realtimeInput": {
                    "video": {"mimeType": "image/png", "data": base64.b64encode(images["current.png"]).decode()},
                }}))
                await asyncio.sleep(.4)
                asked = time.monotonic()
                await ws.send(json.dumps({"realtimeInput": {"text": QUESTION}}))
                while True:
                    event = json.loads(await ws.recv())
                    if "error" in event:
                        row["protocol_error_code"] = event["error"].get("code")
                        break
                    if event.get("usageMetadata"):
                        row["usage"].append(event["usageMetadata"])
                    calls = (event.get("toolCall") or {}).get("functionCalls", [])
                    for call in calls:
                        row["tool_calls"].append({"name": call.get("name"), "args": call.get("args")})
                        await ws.send(json.dumps({"toolResponse": {"functionResponses": [{
                            "id": call["id"], "name": call["name"],
                            "response": {"status": "not_executed", "reason": "synthetic probe has no tool executor"},
                        }]}}))
                    sc = event.get("serverContent") or {}
                    if sc.get("outputTranscription", {}).get("text"):
                        transcript.append(sc["outputTranscription"]["text"])
                    for part in (sc.get("modelTurn") or {}).get("parts", []):
                        if part.get("text") and not part.get("thought"):
                            text_parts.append(part["text"])
                        data = part.get("inlineData", {}).get("data")
                        if data:
                            audio_bytes += len(base64.b64decode(data))
                            if first_audio is None:
                                first_audio = time.monotonic()-asked
                    status = event.get("interactionStatus") or sc.get("interactionStatus")
                    if status == "IDLE":
                        row["completed"] = True
                        break
                row["answer"] = "".join(transcript) or "".join(text_parts)
                row["audio_bytes_discarded"] = audio_bytes
                row["first_audio_seconds"] = first_audio
                row["checks"] = checks(row["answer"], generation)
                row["no_tool_reexecution"] = not row["tool_calls"]
    except Exception as error:
        # Never stringify exception: WebSocket exceptions may contain key URLs.
        row["error_type"] = type(error).__name__
        if isinstance(getattr(error, "code", None), int):
            row["websocket_close_code"] = error.code
    row["duration_seconds"] = time.monotonic()-start
    row["finished_at"] = stamp()
    return row


async def main(args):
    images = {"before.png": picture(), "after.png": picture(after=True), "current.png": current_picture()}
    fixture_dir = HERE/"fixtures"
    fixture_dir.mkdir(exist_ok=True)
    for name, data in images.items():
        (fixture_dir/name).write_bytes(data)
    for g in range(3):
        (fixture_dir/f"source-generation-{g}.json").write_text(json.dumps(source_events(g), indent=2)+"\n")
    fixture_manifest = {name: digest(data) for name, data in images.items()}
    (fixture_dir/"manifest.json").write_text(json.dumps(fixture_manifest, indent=2)+"\n")
    (HERE/"setup.json").write_text(json.dumps(SETUP, indent=2)+"\n")
    wire_dir = HERE/"wire"
    wire_dir.mkdir(exist_ok=True)
    for g in range(3):
        for arm in ("images", "bounded_orientation", "text_only"):
            payload = {"clientContent": {"turns": compile_history(g, arm, images), "turnComplete": True}}
            (wire_dir/f"generation-{g}-{arm}.json").write_text(json.dumps(payload, indent=2)+"\n")
    query = {"messages": [
        {"realtimeInput": {"video": {"mimeType": "image/png", "data": base64.b64encode(images["current.png"]).decode()}}},
        {"realtimeInput": {"text": QUESTION}}], "delay_between_messages_seconds": .4}
    (wire_dir/"follow-up.json").write_text(json.dumps(query, indent=2)+"\n")
    if not args.live:
        print("Synthetic fixtures generated; pass --live to exercise provider.")
        return
    env = {**dotenv_values(ROOT/".env"), **os.environ}
    key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Gemini credential unavailable")
    report = {"started_at": stamp(), "model": MODEL, "setup": "setup.json",
              "fixture_sha256": fixture_manifest,
              "evidence": "Synthetic real-provider initial-history replay; generated output audio discarded.",
              "robot_or_media_capture": False, "native_compression_exercised": False,
              "generation_meaning": "Fresh sessions reconstructed from growing source records with progressively fewer older turns; no recursive model-generated summaries.",
              "cases": []}
    cases = [(g, arm, repeat) for repeat in range(args.repeats) for g in range(3)
             for arm in ("images", "bounded_orientation")]
    if args.ablations:
        cases += [(g, "text_only", 0) for g in range(3)]
    if args.limit:
        cases = cases[:args.limit]
    for g, arm, repeat in cases:
        row = await run_case(key, g, arm, repeat, images)
        report["cases"].append(row)
        report["updated_at"] = stamp()
        args.output.write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps({k: row.get(k) for k in ("arm", "generation", "repeat", "completed", "checks", "bootstrap_silent", "error_type", "protocol_error_code")}), flush=True)
    report["finished_at"] = stamp()
    args.output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=HERE/"results.json")
    asyncio.run(main(parser.parse_args()))
