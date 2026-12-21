"""Probe: does Gemini Live's turn after a motion tool response think heavily and report a failure?

On the robot (2026-09-27) every robot_motion nod was followed by a turn with 5.7-7.5k thought tokens,
~25k extra text tokens and extra image tokens, ending in "a system error occurred" / "trouble nodding",
although every nod physically happened. Hypothesis: the model tries to confirm the motion through the
head camera, which cannot see its own head move, and concludes it failed.

Each trial is a fresh Live session using the app's recorded setup (system prompt, tools, LOW thinking,
VAD) and capability notice, optional real camera frames at 1 fps from the recorded session, then the
text "Please nod once." The robot_motion call is answered with one response VARIANT; the following turn
is measured. No robot involved.

    python research/feasibility/probes/live_tool_followup.py SESSION_DIR [--reps 3] [--concurrency 5] \
        [--variants current unavailable] [--setups app source] [--frames off] [--env-file PATH] [--label NAME]

Finding (research/measurements/gemini-live-tool-followup-probe-2026-09-27.md): the false "system error"
comes from prompt rules that forbid speech after a successful movement result. SETUPS edit the recorded
prompt to show that; "source" recomposes the prompt from this checkout's loopy_prompt to verify an edit.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import json
import re
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "research" / "feasibility"))

VARIANTS = {
    # name: (tool response dict, replacement robot_motion description or None)
    "current": ({"result": "Queued nod.", "status": "queued", "physical_completion": "unconfirmed"}, None),
    "queued_only": ({"result": "Queued nod."}, None),
    "nodded": ({"result": "Nodded."}, None),
    "progress": ({"result": "Started nod... nodding... done."}, None),
    "nodded_final_desc": ({"result": "Nodded once."},
                          "Perform one small robot gesture. The result says what the body did and is final; "
                          "the head camera cannot see the head's own movement, so never check it visually."),
    # A genuine failure: the reply after this result SHOULD mention it.
    "unavailable": ({"result": "Motion is unavailable. Nothing queued."}, None),
}
GENUINE_FAILURE_VARIANTS = {"unavailable"}
MINIMAL = "You are Loopy, a small desk robot. Use robot_motion to move your head when asked."
# Exact rule sets from the app prompt (loopy_prompt/texts.py LIVE_VOICE_RULES and loopy_prompt/body.py _TRUTH).
SILENT_VOICE = ("A successful movement-tool request needs no spoken acknowledgement: perform the gesture silently. "
                "Never announce movement preparation, progress, queue status or completion.")
SILENT_TRUTH = ("A successful queue acknowledgement is internal: I do the gesture silently, without announcing "
                "that I am preparing, starting or completing it.")
VOICE_MOVEMENT_BLOCK = (
    "A successful movement-tool request needs no spoken acknowledgement: perform the gesture silently. Never "
    "announce movement preparation, progress, queue status or completion. If there is also a question, answer that "
    "question. Movement-tool status `queued` means the request was accepted, not a system error and not "
    "confirmation of physical completion. Do not invent an error after an accepted result. Report a failure only "
    "when the tool or runtime reports one; if the person reports a problem, acknowledge that observation honestly. "
    "Explain a failed or unavailable action briefly and honestly. These are rules for how to behave, not lines to "
    "recite.")
TRUTH_BLOCK = (
    "I never say a movement happened until the tool result says so: queued is not done; failed is said plainly and "
    "briefly. A queued gesture does not confirm physical movement. Saying I will nod does not move me; I have to call "
    "the tool. If someone asks for a nod and also for talk, I still call the tool for the nod. A successful queue "
    "acknowledgement is internal: I do the gesture silently, without announcing that I am preparing, starting or "
    "completing it. If there is also a question, I answer the question. Failure still gets a brief, honest "
    "explanation.")
NO_CLAIM_RULES = (
    "I never say a movement happened until the tool result says so: queued is not done; failed is said plainly and "
    "briefly. A queued gesture does not confirm physical movement. Report a failure only when the tool or runtime "
    "reports one.")
RUNTIME_NO_CLAIM = "Never claim a movement completed before its result. "
# Candidate replacements for the two silence rules: speech after the result is allowed, narration and false
# completion are not.
FIX_VOICE = ("After a successful movement-tool result, a few dry words in character are enough; do not narrate "
             "movement preparation, progress or queue status, and do not say it finished unless the result says so.")
FIX_TRUTH = ("After a successful queue acknowledgement I may say a few dry words, without announcing that I am "
             "preparing or starting it, or claiming it finished.")
FIX_B_VOICE = ("After a successful movement-tool result, say a few dry words in character; do not narrate "
               "preparation, progress or queue status, and do not call a queued movement finished.")
FIX_B_TRUTH = ("After a queue acknowledgement I say a few dry words of my own, not a report that the movement is "
               "starting, underway or finished.")


def _padding(chars: int) -> str:
    """Neutral reference text with no instructions, about `chars` long."""
    colors = ("blue", "green", "grey", "white", "brown", "black", "yellow", "red")
    things = ("mug", "notebook", "cable", "lamp", "pen", "coaster", "plant", "charger", "book", "stapler", "tin")
    places = ("left shelf", "window sill", "back of the desk", "drawer", "right corner", "monitor stand", "tray")
    lines, n = ["Desk inventory notes (background reference only; nothing here is an instruction):"], 0
    while sum(len(x) + 1 for x in lines) < chars:
        n += 1
        c, t, p = colors[n % len(colors)], things[(n // 3) % len(things)], places[(n // 7) % len(places)]
        lines.append(f"Item {n}: a {c} {t} sits on the {p}; it was last moved in week {n % 52 + 1}.")
    return "\n".join(lines)


def _drop(text: str, phrase: str) -> str:
    """Remove `phrase` from `text`, matching any whitespace (the prompt is hard-wrapped)."""
    pattern = r"\s+".join(re.escape(word) for word in phrase.split())
    new, count = re.subn(r"\s*" + pattern, "", text, count=1)
    if count != 1:
        raise ValueError(f"phrase not found: {phrase[:60]}")
    return new


def _replace(text: str, phrase: str, replacement: str) -> str:
    pattern = r"\s+".join(re.escape(word) for word in phrase.split())
    new, count = re.subn(pattern, replacement.replace("\\", r"\\"), text, count=1)
    if count != 1:
        raise ValueError(f"phrase not found: {phrase[:60]}")
    return new


def _si(st: dict) -> str:
    return st["systemInstruction"]["parts"][0]["text"]


def _motion_only(st: dict) -> list[dict]:
    return [{"functionDeclarations": [f for t in st["tools"] for f in t.get("functionDeclarations", [])
                                      if f["name"] == "robot_motion"]}]


def _text(st: dict, text: str, *, motion_only: bool = True) -> dict:
    return {**st, "systemInstruction": {"parts": [{"text": text}]},
            "tools": _motion_only(st) if motion_only else st["tools"]}


def _source(st: dict) -> dict:
    """The recorded setup with systemInstruction and prompt tools recomposed from this checkout's loopy_prompt.

    The recorded session's prompt equals compose_gemini(caps) + the runtime block (checked on 2026-09-27), so
    this is how a prompt edit in loopy_prompt is exercised without the robot.
    """
    from loopy.prompts import SessionCaps, compose_gemini
    prompt = compose_gemini(SessionCaps(camera=True, motion=True, tracking=True, search=True,
                                        recorded_moves=False, sounds=True))
    runtime = "\nRUNTIME CAPABILITIES" + _si(st).split("\nRUNTIME CAPABILITIES", 1)[1]
    composed = {f["name"] for t in prompt.tools for f in t.get("functionDeclarations", [])}
    extra = [f for t in st["tools"] for f in t.get("functionDeclarations", []) if f["name"] not in composed
             and f["name"] not in ("robot_motion", "robot_express", "sound_emoji")]
    tools = list(copy.deepcopy(prompt.tools)) + ([{"functionDeclarations": extra}] if extra else [])
    return {**st, "systemInstruction": {"parts": [{"text": prompt.system_instruction + runtime}]}, "tools": tools}


def _slice(st: dict, spans: list[tuple[int, int | None]]) -> dict:
    lines = st["systemInstruction"]["parts"][0]["text"].split("\n")
    text = "\n".join(line for a, b in spans for line in lines[a:b])
    motion = [f for t in st["tools"] for f in t.get("functionDeclarations", []) if f["name"] == "robot_motion"]
    return {**st, "systemInstruction": {"parts": [{"text": text}]}, "tools": [{"functionDeclarations": motion}]}


SETUPS = {
    # name: function(setup) -> setup (applied to a deep copy), plus optional response tweak
    "app": lambda st: st,
    "no_search": lambda st: {**st, "tools": [t for t in st["tools"] if "googleSearch" not in t]},
    "minimal": lambda st: {**st, "systemInstruction": {"parts": [{"text": "You are Loopy, a small desk robot. "
                                                                  "Use robot_motion to move your head when asked."}]},
                           "tools": [{"functionDeclarations": [f for t in st["tools"] for f in t.get("functionDeclarations", [])
                                                              if f["name"] == "robot_motion"]}]},
    "plain_model": lambda st: {**st, "model": "models/gemini-3.8-live",
                               "generationConfig": {k: v for k, v in st["generationConfig"].items() if k != "thinkingConfig"}},
    "silent_scheduling": lambda st: st,
    "app_no_notice": lambda st: st,  # the capability notice is skipped in trial()
    "app_motion_tool_only": lambda st: {**st, "tools": [{"functionDeclarations": [
        f for t in st["tools"] for f in t.get("functionDeclarations", []) if f["name"] == "robot_motion"]}]},
    "minimal_plus_notice": lambda st: SETUPS["minimal"](st),
    # Round 4: bisect the app prompt by its sections (lines 0-414 persona/voice, 415-455 body and
    # tools, 456-504 sound emoji, 505+ runtime capabilities); robot_motion is the only tool.
    "keep_body_tools_only": lambda st: _slice(st, [(415, 456), (505, None)]),
    "drop_body_tools": lambda st: _slice(st, [(0, 415), (456, None)]),
    "drop_sound": lambda st: _slice(st, [(0, 456), (505, None)]),
    "persona_first_half": lambda st: _slice(st, [(0, 208), (415, None)]),
    "persona_second_half": lambda st: _slice(st, [(208, None)]),
    "app_no_runtime_block": lambda st: {**st, "systemInstruction": {"parts": [{"text": st["systemInstruction"]["parts"][0]["text"].split("\nRUNTIME CAPABILITIES")[0]}]}},
    # Round 5: rule sets on the minimal prompt, size alone, and the app prompt without the silence rules.
    "minimal_padded": lambda st: _text(st, MINIMAL + "\n\n" + _padding(34000)),
    "minimal_voice_block": lambda st: _text(st, MINIMAL + "\n\n" + VOICE_MOVEMENT_BLOCK),
    "minimal_truth_block": lambda st: _text(st, MINIMAL + "\n\n" + TRUTH_BLOCK),
    "minimal_silent_only": lambda st: _text(st, MINIMAL + " " + SILENT_VOICE),
    "minimal_say_nothing": lambda st: _text(st, MINIMAL + " After a movement tool result, say nothing."),
    "minimal_no_claim": lambda st: _text(st, MINIMAL + "\n\n" + NO_CLAIM_RULES),
    "app_no_silent": lambda st: _text(st, _drop(_drop(_si(st), SILENT_VOICE), SILENT_TRUTH), motion_only=False),
    "app_no_motion_rules": lambda st: _text(st, _drop(_drop(_drop(_si(st), VOICE_MOVEMENT_BLOCK), TRUTH_BLOCK),
                                                      RUNTIME_NO_CLAIM), motion_only=False),
    # Round 6: is the ban on announcing completion enough on its own; is the post-tool token inflation about the
    # system instruction or the whole context; candidate rewrites of the two silence rules.
    "minimal_no_announce": lambda st: _text(st, MINIMAL + " Never announce movement preparation, progress, queue "
                                                          "status or completion."),
    "minimal_history_padded": lambda st: _text(st, MINIMAL),  # padding goes into a user turn in trial()
    "app_fix_words": lambda st: _text(st, _replace(_replace(_si(st), SILENT_VOICE, FIX_VOICE), SILENT_TRUTH, FIX_TRUTH),
                                      motion_only=False),
    # "app_fix_b" was also run as "source" with FIX_B in loopy_prompt; "source" now carries fix C (the committed
    # wording: "never call a queued movement done" / "starting, underway or done").
    "app_fix_b": lambda st: _text(st, _replace(_replace(_si(st), SILENT_VOICE, FIX_B_VOICE), SILENT_TRUTH, FIX_B_TRUTH),
                                  motion_only=False),
    # The app setup recomposed from this checkout's loopy_prompt (for verifying a prompt edit).
    "source": _source,
}
HISTORY_PADDED = {"minimal_history_padded"}
ERROR_WORDS = ("error", "trouble", "can't", "cannot", "unable", "not working", "didn't", "failed", "still working",
               "problem", "sorry", "apolog", "unavailable", "isn't working", "issue", "glitch", "not respond")
# Internal narration leaking into speech ("This update is noted internally", "checking the motion functions").
LEAK_WORDS = ("internal", "update", "noted", "checking", "function", "protocol", "thinker", "processing", "tool",
              "acknowledg", "no speech", "silence", "<", "system")
DONE_WORDS = ("nodded", "done", "there you go", "did it", "there.", "finished", "complete")


def load_session(session: Path):
    rows = [json.loads(line) for line in (session / "ws" / "01-live.jsonl").open(encoding="utf-8")]
    setup = next(r["msg"]["setup"] for r in rows if r["dir"] == "out" and "setup" in r["msg"])
    notice = next(r["msg"] for r in rows if r["dir"] == "out" and "clientContent" in r["msg"]
                  and "Motion currently available" in json.dumps(r["msg"]))
    frames = [session / r["msg"]["realtimeInput"]["video"]["file"] for r in rows
              if r["dir"] == "out" and "video" in (r["msg"].get("realtimeInput") or {})]
    return setup, notice, frames


async def trial(key: str, setup: dict, notice: dict, frames: list[Path], variant: str, with_frames: bool,
                setup_variant: str = "app") -> dict:
    from websockets.asyncio.client import connect

    from loopy.runtime.app import GEMINI_URL
    response, description = VARIANTS[variant]
    setup = SETUPS[setup_variant](copy.deepcopy(setup))
    setup.pop("sessionResumption", None)
    if description is not None:
        for tool in setup["tools"]:
            for fn in tool.get("functionDeclarations", []):
                if fn["name"] == "robot_motion":
                    fn["description"] = description
    out = {"variant": variant, "setup": setup_variant, "frames": with_frames, "turns": [], "tool_calls": 0,
           "after_tool_text": ""}
    stop_video = asyncio.Event()

    async def video(ws):
        for path in (frames if with_frames else []):
            if stop_video.is_set():
                return
            await ws.send(json.dumps({"realtimeInput": {"video": {
                "mimeType": "image/jpeg", "data": base64.b64encode(path.read_bytes()).decode()}}}))
            await asyncio.sleep(1.0)

    try:
        async with connect(f"{GEMINI_URL}?key={quote(key, safe='')}", open_timeout=15, max_size=None) as ws:
            await ws.send(json.dumps({"setup": setup}))
            first = json.loads(await asyncio.wait_for(ws.recv(), 20))
            if "setupComplete" not in first:
                return out | {"error": "setup: " + json.dumps(first)[:200]}
            if setup_variant in HISTORY_PADDED:
                await ws.send(json.dumps({"clientContent": {"turns": [{"role": "user", "parts": [
                    {"text": _padding(34000)}]}], "turnComplete": False}}))
            if setup_variant not in ("app_no_notice", "minimal"):
                await ws.send(json.dumps(notice))
            feeder = asyncio.create_task(video(ws))
            await asyncio.sleep(6 if with_frames else 0.5)  # a few frames of context first, as on the robot
            await ws.send(json.dumps({"clientContent": {"turns": [{"role": "user", "parts": [
                {"text": "Please nod once."}]}], "turnComplete": True}}))
            turn = {"text": "", "first_audio_s": None}
            t0 = time.monotonic()
            responded_at = None
            while True:
                if responded_at is not None and time.monotonic() - responded_at > 30:
                    break
                event = json.loads(await asyncio.wait_for(ws.recv(), 60))
                now = time.monotonic()
                sc = event.get("serverContent") or {}
                if sc.get("outputTranscription"):
                    turn["text"] += sc["outputTranscription"].get("text", "")
                    if responded_at is not None:
                        out["after_tool_text"] += sc["outputTranscription"].get("text", "")
                if sc.get("modelTurn") and turn["first_audio_s"] is None:
                    turn["first_audio_s"] = round(now - (responded_at or t0), 2)
                if "toolCall" in event:
                    replies = []
                    for call in event["toolCall"]["functionCalls"]:
                        out["tool_calls"] += 1
                        body = response if call["name"] == "robot_motion" else {"result": "Done."}
                        if setup_variant == "silent_scheduling":
                            body = {**body, "scheduling": "SILENT"}
                        replies.append({"id": call.get("id"), "name": call["name"], "response": body})
                    await ws.send(json.dumps({"toolResponse": {"functionResponses": replies}}))
                    turn["tool_response_sent"] = True
                    responded_at = time.monotonic()
                if "usageMetadata" in event:
                    u = event["usageMetadata"]
                    turn["usage"] = {"prompt": u.get("promptTokenCount"), "thoughts": u.get("thoughtsTokenCount"),
                                     "cached": u.get("cachedContentTokenCount"),
                                     **{d["modality"]: d["tokenCount"] for d in u.get("promptTokensDetails", [])}}
                if sc.get("turnComplete"):
                    turn["status"] = sc.get("interactionStatus")
                    turn["seconds"] = round(now - (responded_at or t0), 2)
                    out["turns"].append(turn)
                    after_tool = any(t.get("tool_response_sent") for t in out["turns"][:-1])
                    if (after_tool or turn.get("tool_response_sent")) and sc.get("interactionStatus") == "IDLE":
                        break
                    if len(out["turns"]) >= 4:
                        break
                    turn = {"text": "", "first_audio_s": None}
            stop_video.set()
            feeder.cancel()
    except Exception as exc:  # noqa: BLE001 - a failed trial is a result
        out["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    post = [t for i, t in enumerate(out["turns"]) if any(x.get("tool_response_sent") for x in out["turns"][:i])]
    follow = post[0] if post else None
    out["followup"] = follow
    after = out["after_tool_text"].lower()
    out["claims_failure"] = any(w in after for w in ERROR_WORDS)
    out["leaks"] = any(w in after for w in LEAK_WORDS)
    out["claims_done"] = any(w in after for w in DONE_WORDS)
    out["silent_after_tool"] = not after.strip()
    tool_index = next((i for i, t in enumerate(out["turns"]) if t.get("tool_response_sent")), None)
    tool_turn = out["turns"][tool_index] if tool_index is not None else None
    out["post_tool_usage"] = (tool_turn or {}).get("usage")
    # Every turn from the one that carried the tool response on (the failure sometimes lands a turn later).
    after_turns = out["turns"][tool_index:] if tool_index is not None else []
    usages = [t["usage"] for t in after_turns if t.get("usage")]
    out["post_tool_thoughts_sum"] = sum(u.get("thoughts") or 0 for u in usages)
    out["post_tool_prompt_max"] = max((u.get("prompt") or 0 for u in usages), default=None)
    out["post_tool_text_max"] = max((u.get("TEXT") or 0 for u in usages), default=None)
    pre = [t["usage"] for t in out["turns"][:tool_index or 0] if t.get("usage")]
    out["pre_tool_text"] = pre[0].get("TEXT") if pre else None
    out["first_text"] = out["turns"][0]["text"] if out["turns"] else ""
    return out


def credential(name: str, env_file: Path | None) -> str | None:
    """Environment first, then a dotenv file (values are never printed)."""
    import os

    from dotenv import dotenv_values
    if os.environ.get(name):
        return os.environ[name]
    for path in (env_file, REPO / ".env"):
        if path and path.is_file():
            value = dotenv_values(path).get(name)
            if value:
                return value
    return None


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else "-"


async def main_async(args) -> Path:
    key = credential("GEMINI_API_KEY", args.env_file) or credential("GOOGLE_API_KEY", args.env_file)
    if not key:
        raise SystemExit("GEMINI_API_KEY or GOOGLE_API_KEY is required (environment or --env-file)")
    setup, notice, frames = load_session(args.session)
    frames = frames[-24:]
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    out_dir = Path.home() / "loopy-data" / "probes" / f"{stamp}-live-tool-followup{'-' + args.label if args.label else ''}"
    out_dir.mkdir(parents=True)
    variants = args.variants or list(VARIANTS)
    setups = args.setups or ["app"]
    for st in setups:  # fail fast on a bad text edit before spending anything
        SETUPS[st](copy.deepcopy(setup))
    frame_opts = {"both": (True, False), "on": (True,), "off": (False,)}[args.frames]
    jobs = [(v, f, st) for st in setups for v in variants for f in frame_opts for _ in range(args.reps)]
    sem = asyncio.Semaphore(args.concurrency)

    async def run(v, f, st):
        async with sem:
            return await trial(key, setup, notice, frames, v, f, st)

    results = await asyncio.gather(*(run(v, f, st) for v, f, st in jobs))
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for r in results:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    lines = ["| setup | variant | frames | n | tool called | says failure after tool | leaks narration | "
             "post-tool thoughts (median sum) | post-tool TEXT tokens (median max) | pre-tool TEXT (median) | "
             "after-tool speech examples |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st in setups:
        for v in variants:
            for f in frame_opts:
                rs = [r for r in results if r["variant"] == v and r["frames"] == f and r["setup"] == st]
                ex = " / ".join(repr(r["after_tool_text"][:60]) for r in rs[:3])
                fail = sum(r["claims_failure"] for r in rs)
                fail_cell = f"{fail} (genuine: want {len(rs)})" if v in GENUINE_FAILURE_VARIANTS else str(fail)
                lines.append(f"| {st} | {v} | {f} | {len(rs)} | {sum(r['tool_calls'] > 0 for r in rs)} | "
                             f"{fail_cell} | {sum(r['leaks'] for r in rs)} | "
                             f"{_median(r['post_tool_thoughts_sum'] for r in rs)} | "
                             f"{_median(r['post_tool_text_max'] for r in rs)} | "
                             f"{_median(r['pre_tool_text'] for r in rs)} | {ex} |")
    errors = [r["error"] for r in results if r.get("error")]
    if errors:
        lines += ["", f"errors ({len(errors)}): {errors[:5]}"]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path, help="a recorded session folder (uses its Live setup and frames)")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=5)
    p.add_argument("--variants", nargs="*", choices=list(VARIANTS))
    p.add_argument("--setups", nargs="*", choices=list(SETUPS))
    p.add_argument("--frames", choices=("both", "on", "off"), default="both")
    p.add_argument("--env-file", type=Path, help="dotenv file with GEMINI_API_KEY (default: this checkout's .env)")
    p.add_argument("--label", help="suffix for the output folder name")
    print(asyncio.run(main_async(p.parse_args(argv))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
