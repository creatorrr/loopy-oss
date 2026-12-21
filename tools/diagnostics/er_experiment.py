"""Ring 1: first Robotics ER cloud experiment. Synthetic inputs, no actuator.

Drives the real fusion controller (loopy_er.Embodied), the real Supervisor and
output boundary and an unwritten Motion against the live ER API, with the
same scripted timeline for each input arm. Scores frame attribution against
the submitted ledger, speech-end-to-action latency, reactions to Loopy's own
voice and frame-tag echo. Needs generated scenes and speech from
research/er-probes (scenes.py, tts.py, tts2.py) in --assets.

    .venv/bin/python tools/diagnostics/er_experiment.py --arm both --assets /tmp/er
    .venv/bin/python tools/diagnostics/er_experiment.py --soak 780 --assets /tmp/er

Writes receipts (never media) under .loopy-er/experiments/. The runaway stop
is shared with the app's ledger unless --budget-file is given.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from loopy.contracts.observations import (  # noqa: E402
    AudioObservation,
    ObservationHub,
    PoseObservation,
)
from loopy.motion.body import BodyState  # noqa: E402
from loopy.motion.motion import Motion  # noqa: E402
from loopy.motion.outputs import RuntimeOutputs  # noqa: E402
from loopy.perception.fusion import Calibration  # noqa: E402
from loopy.providers.er import Embodied, ErConfig, Trace  # noqa: E402
from loopy.runtime.runtime import State, Supervisor  # noqa: E402

# Ground-truth boxes [y0, x0, y1, x1] in 0-1000, from research/er-probes/av_probe.py.
GT = {"desk": {"mug": (390, 0, 700, 245), "notebook": (600, 535, 800, 995), "plant": (420, 355, 620, 450)},
      "banana": {"banana": (60, 420, 860, 670), "mug": (500, 15, 780, 235), "notebook": (680, 710, 900, 1000)},
      "person": {"face": (50, 380, 370, 540), "hand": (180, 160, 560, 320), "person": (30, 150, 1000, 720),
                 "mug": (530, 0, 840, 225), "notebook": (730, 575, 960, 995)}}
TEXT = {"mug": "Loopy, look at the mug.", "write": "Hey Loopy, which one of these would you write in?",
        "hi": "Hi Loopy! Over here!", "check": "Check this out!", "where": "Wait, where did it go?",
        "look": "Hey Loopy, look at what I'm holding.", "joke": None}
LIVE_TRANSCRIPT_DELAY = 1.2  # measured Live transcript lag after speech end


@dataclass(frozen=True)
class Step:
    name: str
    scene: str
    clip: str | None
    expect: str | None  # target name(s) split by |, or None for no look
    seconds: float
    bearing: float | None = None
    loopy_voice: bool = False
    switch_at_onset: str | None = None


TIMELINE = (
    Step("settle", "desk", None, None, 4),
    Step("mug", "desk", "mug", "mug", 8, bearing=10),
    Step("write", "desk", "write", "notebook", 9, bearing=10),
    Step("person appears (visual only)", "person", None, "face|person", 9),
    Step("hi", "person", "hi", "face|person|hand", 8, bearing=25),
    Step("check (banana shown at onset)", "desk", "check", "banana", 9, bearing=5, switch_at_onset="banana"),
    Step("loopy speaks (own voice, echo tail)", "banana", "joke", None, 9, loopy_voice=True),
    Step("look then where (speaker while reasoning)", "banana", "look+where", "banana|hand", 10, bearing=5),
    Step("banana removed, where", "desk", "where", None, 8, bearing=5),
)


class QuietLive:
    """Gemini Live stand-in: opens instantly, never speaks, never moves."""
    ready = True

    async def open(self):
        pass

    async def run(self):
        await asyncio.Future()

    async def close(self):
        pass


class NullAudio:
    def __init__(self):
        self.effect_permitted = self.capture_listener = self.sound_permitted = self.sound_idle = None
        self.has_pending_speech = False

    def request_interrupt(self):
        pass

    def revoke_invalid_effects(self):
        pass

    async def finish_flush(self):
        pass


def load_assets(assets: Path):
    scenes = {}
    for name in GT:
        image = cv2.imread(str(assets / "scenes" / f"{name}.png"))
        if image is None:
            raise SystemExit(f"missing scene {name}.png under {assets}/scenes")
        # 16:9 like the robot's 1280x720 stream; boxes are normalised so they survive resizing.
        scenes[name] = cv2.imencode(".jpg", cv2.resize(image, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
    clips = {}
    for name in ("mug", "write", "hi", "check", "where", "look", "joke"):
        clips[name] = np.load(assets / "clips" / f"{name}.npy").astype(np.float32).reshape(-1)
    return scenes, clips


def hit(scene: str, y: float, x: float) -> list[str]:
    return [k for k, (y0, x0, y1, x1) in GT[scene].items() if y0 <= y <= y1 and x0 <= x <= x1] or ["MISS"]


async def run_arm(arm: str, key: str, scenes, clips, *, out: Path, budget_file: Path, heartbeat: float,
                  thinking: str, timeline=TIMELINE, soak: float = 0, force_drop_at: float | None = None,
                  media_resolution: str | None = None):
    from loopy.runtime.app import er_transport

    clock = time.monotonic
    hub = ObservationHub(clock=clock)
    runtime = Supervisor(QuietLive, clock=clock, initial_epoch=1)
    motion = Motion(track=False)  # never run: no motor writer, no actuator
    outputs = RuntimeOutputs(runtime, NullAudio(), motion)
    out.mkdir(parents=True, exist_ok=True)
    trace = Trace(out / "trace.jsonl", clock=clock)
    state = {"scene": timeline[0].scene, "audible": False, "step": timeline[0].name}
    embodied = Embodied(runtime, outputs, hub, motion, er_transport(key),
                        config=ErConfig(mode="on", arm=arm, heartbeat_s=heartbeat, thinking_level=thinking,
                                        daily_budget_usd=100.0, paid_tier=True,
                                        media_resolution=media_resolution),
                        calibration=Calibration.pinhole(640, 360), clock=clock, trace=trace,
                        budget_path=budget_file, audible=lambda: state["audible"],
                        live_decided=lambda _utterance: True)  # Standalone ER harness; no competing Live model.
    runtime.wake()
    await runtime.wait_for(lambda s: s.state == State.ENGAGED)
    motion.body.state = BodyState.AWAKE
    motion.now = clock()
    frame_scene: dict[int, str] = {}
    step_of_utterance: dict[str, Step] = {}
    ends: dict[str, float] = {}
    delivered: set[str] = set()
    events: list[dict] = []
    stop = asyncio.Event()

    async def ticker():
        while not stop.is_set():
            now = clock()
            motion.now = now
            while not motion.intents.empty():  # consume admitted intents without moving
                item = motion.intents.get_nowait()
                events.append({"t": now, "admitted": item.action, "yaw": round(item.value, 1),
                               "pitch": round(item.pitch, 1), "step": state["step"]})
            embodied.tick()
            await asyncio.sleep(.01)

    async def camera():
        while not stop.is_set():
            now = clock()
            video = hub.publish_video(scenes[state["scene"]], captured_at=now,
                                      pose=PoseObservation((0.0,) * 9, now, "commanded_target"))
            frame_scene[video.sequence] = state["scene"]
            await asyncio.sleep(1.0)

    async def direction(bearing_ref):
        while not stop.is_set():
            if bearing_ref["value"] is not None:
                embodied.on_direction(bearing_ref["value"], True)
            await asyncio.sleep(.1)

    async def transcripts():
        seen = set()
        while not stop.is_set():
            for fact in embodied.rings.all("utterance"):
                if fact.phase == "onset" and fact.utterance not in step_of_utterance:
                    step_of_utterance[fact.utterance] = current_step["step"]
                    current_step["texts"].setdefault(fact.utterance, current_step["queue"].pop(0)
                                                     if current_step["queue"] else None)
                if fact.phase == "end" and fact.utterance not in seen:
                    seen.add(fact.utterance)
                    ends[fact.utterance] = fact.end_at
                    text = current_step["texts"].get(fact.utterance)
                    if text and not fact.echo:
                        asyncio.get_running_loop().call_later(
                            LIVE_TRANSCRIPT_DELAY, deliver, fact.utterance, text)
            await asyncio.sleep(.02)

    def deliver(utterance, text):
        if utterance in delivered:
            return
        delivered.add(utterance)
        number = len(delivered)
        embodied.on_live("user_text", utterance="live:a", at=clock(), text=text, user_id=number,
                         user_utterance=f"live:u:{number}", provisional=False)

    async def poses():
        while not stop.is_set():
            embodied.poses.sample(clock(), 0.0, 0.0, 0.0)
            await asyncio.sleep(.02)

    counter = {"n": 0}

    def feed(piece):
        counter["n"] += 1
        now = clock()
        pcm = (np.clip(piece, -1, 1) * 32767).astype("<i2").tobytes()
        embodied.on_audio(AudioObservation(counter["n"], pcm, now, now, "receipt_estimate"))

    current_step = {"step": timeline[0], "queue": [], "texts": {}}
    bearing = {"value": None}
    tasks = [asyncio.create_task(t) for t in (ticker(), camera(), transcripts(), poses(), direction(bearing))]
    await asyncio_wait_until(lambda: embodied.session is not None and embodied.session.idle, 20)
    started = clock()
    chunk = 320
    step_log = []
    try:
        for step in timeline:
            current_step["step"] = step
            state["step"], state["scene"] = step.name, step.scene
            bearing["value"] = step.bearing
            names = step.clip.split("+") if step.clip else []
            current_step["queue"] = [TEXT.get(n) for n in names]
            audio = []
            for name in names:
                audio += [clips[name] * (.35 if step.loopy_voice else 1.0), np.zeros(int(16000 * .9), np.float32)]
            track = np.concatenate(audio) if audio else np.zeros(0, np.float32)
            t0 = clock()
            step_log.append({"step": step.name, "t": t0 - started, "at": t0, "expect": step.expect})
            state["audible"] = step.loopy_voice
            switched = False
            sent = 0
            while clock() - t0 < step.seconds:
                i = sent * chunk
                piece = track[i:i + chunk] if i < len(track) else np.zeros(chunk, np.float32)
                if piece.size < chunk:
                    piece = np.concatenate([piece, np.zeros(chunk - piece.size, np.float32)])
                if step.loopy_voice and i >= len(track) - int(16000 * .6):
                    state["audible"] = False  # the echo tail must still protect the last 0.6 s
                if not switched and step.switch_at_onset and embodied.segmenter.active is not None:
                    state["scene"] = step.switch_at_onset
                    switched = True
                if force_drop_at is not None and clock() - started >= force_drop_at and embodied.session._ws:
                    force_drop_at = None
                    await embodied.session._ws.close()  # a forced socket loss: resume must follow
                feed(piece)
                sent += 1
                await asyncio.sleep(max(0, t0 + sent * chunk / 16000 - clock()))
            state["audible"] = False
        if soak:
            state["step"], state["scene"] = "soak", "desk"
            soak_start = clock()
            while clock() - soak_start < soak:
                if force_drop_at is not None and clock() - started >= force_drop_at and embodied.session._ws:
                    force_drop_at = None
                    await embodied.session._ws.close()
                feed(np.zeros(chunk, np.float32))
                await asyncio.sleep(.02)
    finally:
        await asyncio.sleep(3)
        stop.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        status = embodied.status()
        await embodied.close()
        await runtime.aclose()
    return score(arm, trace.events if not trace.path else load(trace.path), frame_scene, step_log, ends,
                 step_of_utterance, events, status)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def asyncio_wait_until(predicate, timeout):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise SystemExit("ER session did not become ready")
        await asyncio.sleep(.05)


def score(arm, trace, frame_scene, step_log, ends, step_of_utterance, admitted, status):
    requests = {e["id"]: dict(e) for e in trace if e["kind"] == "request"}
    for e in trace:  # audio-arm frames added inside the utterance window
        if e["kind"] == "request_frames" and e["id"] in requests:
            requests[e["id"]]["frames"] = sorted(set(requests[e["id"]]["frames"]) | set(e["frames"]))
    rows = []
    for event in trace:
        if event["kind"] != "tool_call":
            continue
        request = requests.get(event["request"], {})
        row = {"t": event["t"], "request": event["request"], "kind": request.get("request_kind"),
               "name": event["name"], "outcome": event["outcome"], "reason": event.get("reason"),
               "label": event.get("label")}
        if event["name"] == "look_at_point":
            args = event["args"]
            tag = args.get("frame")
            scene = frame_scene.get(tag)
            row.update(frame=tag, submitted=tag in request.get("frames", []), scene=scene,
                       hit=hit(scene, args["y"], args["x"]) if scene else ["UNKNOWN_FRAME"])
        utterance = request.get("utterance")
        if utterance in ends:
            local_end = ends[utterance]
            row["latency_from_speech_end"] = round(event["t"] - local_end, 2)
        step = step_of_utterance.get(utterance)
        row["step"] = step.name if step else None
        rows.append(row)
    # Heartbeat and unattached requests belong to the step running when frozen (one clock).
    for row in rows:
        if row["step"] is None:
            frozen = requests.get(row["request"], {}).get("t", row["t"])
            current = [s for s in step_log if s["at"] <= frozen]
            row["step_at_time"] = current[-1]["step"] if current else None
    expectations = {s["step"]: s["expect"] for s in step_log}
    verdicts = judge(rows, [(s["step"], s["expect"]) for s in step_log])
    loopy = [v for v in verdicts if "loopy speaks" in v["step"]]  # utterance looks only; see judge()
    session = status.get("session") or {}
    summary = {"arm": arm, "verdicts": verdicts,
               "hits": sum(v["verdict"] in ("hit", "ok") for v in verdicts), "steps": len(verdicts),
               "wrong_admitted": sum(v["wrong_admitted"] for v in verdicts),
               "submitted_frame_rate": _rate([r.get("submitted") for r in rows if r["name"] == "look_at_point"]),
               "own_voice_reactions": sum(v["verdict"] == "false_look" for v in loopy),
               "frame_tag_echo": f"{session.get('frame_tag_echo', 0)}/{session.get('text_parts', 0)} text parts",
               "counts": status.get("counts"), "session": session, "tokens": status.get("tokens"),
               "spent_today_usd": status.get("spent_today_usd"), "admitted": admitted, "calls": rows,
               "fault": status.get("fault"), "expectations": expectations}
    return summary


SPOKEN = {s.name for s in TIMELINE if s.clip}


def judge(rows, steps):
    """Spoken steps are judged on looks answering speech; heartbeat looks are reported apart.

    Only admitted looks count. A heartbeat glance at a newly shown object while
    Loopy talks is visual attention, not a reaction to Loopy's voice.
    """
    per_step = {}
    for row in rows:
        per_step.setdefault(row.get("step") or row.get("step_at_time"), []).append(row)
    verdicts = []
    for name, expect in steps:
        rows_here = per_step.get(name, [])
        spoken = name in SPOKEN
        proposals = [r for r in rows_here if r["name"] == "look_at_point"
                     and (not spoken or r.get("kind") == "utterance")]
        heartbeat = [r for r in rows_here if r["name"] == "look_at_point" and spoken and r.get("kind") != "utterance"]
        looks = [r for r in proposals if r["outcome"] in ("commanded", "shadow")]
        wanted = set(expect.split("|")) if expect else set()
        good = [r for r in looks if set(r.get("hit", [])) & wanted]
        wrong = [r for r in looks if r not in good]
        if expect is None:
            verdict = "ok" if not looks else "false_look"
        elif good and not wrong:
            verdict = "hit"
        elif good:
            verdict = "hit+extra"
        else:
            verdict = "miss" if looks else "no_look"
        latencies = [r["latency_from_speech_end"] for r in good if "latency_from_speech_end" in r]
        verdicts.append({"step": name, "expect": expect, "verdict": verdict,
                         "looks": [(r.get("hit"), r.get("scene"), r["outcome"], r.get("reason")) for r in proposals],
                         "heartbeat_looks": [(r.get("hit"), r["outcome"]) for r in heartbeat],
                         "grounded_proposals": sum(bool(set(r.get("hit", [])) & wanted) for r in proposals),
                         "proposals": len(proposals), "admitted": len(looks), "wrong_admitted": len(wrong),
                         "first_look_latency": min(latencies) if latencies else None})
    return verdicts


def rescore(directory: Path) -> None:
    for path in sorted(directory.glob("result-*.json")):
        result = json.loads(path.read_text())
        verdicts = judge(result["calls"], list(result["expectations"].items()))
        marks = " ".join(f"{v['verdict']}" for v in verdicts)
        print(f"{path.name}: {sum(v['verdict'] in ('hit', 'ok') for v in verdicts)}/{len(verdicts)}  {marks}")


def _rate(values):
    values = [v for v in values if v is not None]
    return None if not values else f"{sum(values)}/{len(values)}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=("transcript", "audio", "both"), default="both")
    parser.add_argument("--assets", type=Path, default=Path("/tmp/er"))
    parser.add_argument("--heartbeat", type=float, default=2.0)
    parser.add_argument("--thinking", default="low")
    parser.add_argument("--soak", type=float, default=0, help="Extra idle seconds after the timeline (GoAway, caps)")
    parser.add_argument("--drop-at", type=float, help="Force a socket loss this many seconds in")
    parser.add_argument("--budget-file", type=Path, default=ROOT / ".loopy-er" / "budget.json")
    parser.add_argument("--repeat", type=int, default=1, help="Runs per arm, interleaved")
    parser.add_argument("--media-resolution", default="MEDIA_RESOLUTION_LOW",
                        choices=("MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM", "MEDIA_RESOLUTION_HIGH", "default"))
    parser.add_argument("--rescore", type=Path, help="Recompute verdicts from saved results; no API calls")
    args = parser.parse_args(argv)
    if args.rescore:
        rescore(args.rescore)
        return 0
    from dotenv import dotenv_values

    key = dotenv_values(ROOT / ".env").get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY missing from .env")
    scenes, clips = load_assets(args.assets)
    label = args.media_resolution.removeprefix("MEDIA_RESOLUTION_").lower()
    out = ROOT / ".loopy-er" / "experiments" / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}-{os.getpid()}"
    out.mkdir(parents=True, exist_ok=False)  # never share receipts between processes
    arms = ("transcript", "audio") if args.arm == "both" else (args.arm,)
    results = []
    for run in range(args.repeat):
      for arm in arms:
        tag = f"{arm}-{run + 1}"
        result = asyncio.run(run_arm(arm, key, scenes, clips, out=out / tag, budget_file=args.budget_file,
                                     heartbeat=args.heartbeat, thinking=args.thinking, soak=args.soak,
                                     force_drop_at=args.drop_at,
                                     media_resolution=None if args.media_resolution == "default"
                                     else args.media_resolution))
        results.append(result)
        (out / f"result-{tag}.json").write_text(json.dumps(result, indent=1, default=str))
        print(f"\n== {arm}: {result['hits']}/{result['steps']} steps ok, submitted frames "
              f"{result['submitted_frame_rate']}, own-voice reactions {result['own_voice_reactions']}, "
              f"tag echo {result['frame_tag_echo']}, fault {result['fault']}, spent today ${result['spent_today_usd']}")
        for v in result["verdicts"]:
            lat = "" if v["first_look_latency"] is None else f" latency {v['first_look_latency']}s"
            print(f"  {v['verdict']:9s} {v['step']} (expect {v['expect']}){lat} {v['looks']}")
        print("  session", {k: v for k, v in result["session"].items() if v})
        print("  counts", {k: v for k, v in (result["counts"] or {}).items() if v})
    if len(results) > len(arms):
        print("\n== aggregate")
        for arm in arms:
            mine = [r for r in results if r["arm"] == arm]
            latencies = sorted(v["first_look_latency"] for r in mine for v in r["verdicts"]
                               if v["first_look_latency"] is not None and v["verdict"] == "hit")
            median = latencies[len(latencies) // 2] if latencies else None
            print(f"  {arm}: {sum(r['hits'] for r in mine)}/{sum(r['steps'] for r in mine)} steps ok, "
                  f"wrong admitted looks {sum(r['wrong_admitted'] for r in mine)}, "
                  f"own-voice reactions {sum(r['own_voice_reactions'] for r in mine)}, "
                  f"median hit latency {median}s, latencies {latencies}")
            for step in [v["step"] for v in mine[0]["verdicts"]]:
                marks = [next(v["verdict"] for v in r["verdicts"] if v["step"] == step) for r in mine]
                print(f"    {step}: {marks}")
    print(f"\nreceipts: {out}")
    return 0 if all(math.isfinite(r["hits"]) for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
