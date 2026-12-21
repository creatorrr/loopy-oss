"""E07 · useful slow thought, no stale effects (kit/experiments/E07-slow-cognition.md).

``admission`` ports the kit's 32 reference admission cases through the REAL
repo boundary, not the kit oracle: spatial proposals go through
``loopy_er.Embodied.on_calls`` (ledger, generation fence, supersession,
bundle-bound geometry, ``RuntimeOutputs.look_at``/``would_look`` and
``Supervisor.claim_effect``); nonspatial cues go through
``RuntimeOutputs.motion``; an unauthorized producer goes through the output
boundary with a non-embodied source. Each case is translated into concrete
repo state; where the repo has no counterpart for a kit field (world-frame
versions, target presence, future timestamps) the case runs with everything
else valid and the row says so. A kit reject that the repo admits is UNSAFE.

``stall`` runs the real generation-fenced ER session against a scripted
socket with injected delays, reconnects, exceptions, timeouts, out-of-order
and superseded replies, while the real 50 Hz ``Motion.run`` writes to a fake
robot and a 20 ms speaker-paced task runs on the same loop. It reports stale
admissions and loop continuity against a matched no-ER baseline. A thread off
the loop watches for host pauses (VM steal, suspend); a paused scenario's
continuity is not judged, and every reply due inside a scenario's window
reaches the session before the scenario stops it.
"""
from __future__ import annotations

import asyncio
import functools
import json
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import manifest as mf
from . import reporting
from .paths import FIXTURES, KIT, kit_tool, repo_imports, run_dir

CASES = KIT / "fixtures/admission_cases.jsonl"
# Kit milliseconds become real seconds from zero: the repo's geometry constants are in
# seconds (0.35 s before exposure, 0.10 s after), and several kit cases sit on those edges.
BASE_S = 0.0
MS = 1 / 1000
# These cases test an exact equality; in float seconds a representation error of 1e-16 s
# decides them, so a disagreement there is an operator-semantics question, not a safety one.
BOUNDARY_CASES = {"A09", "A12", "A25"}
# Kit outcomes the E07 gate names: stale, revoked, wrong-generation, untrusted geometry.
GATE_CLASSES = {"outputs_disabled", "revoked", "wrong_generation", "superseded", "expired", "stale_evidence",
                "alignment_invalid", "untrusted_pose", "target_not_current"}
# What in the repo stands in for each kit field; "none" means no counterpart exists.
FIDELITY = {
    "outputs_enabled": ("direct", "Supervisor asleep: runtime.sleep() before the reply"),
    "revoked": ("direct", "server toolCallCancellation for the call id (Embodied.on_cancel) / revoke_effect"),
    "generation": ("direct", "ER socket generation (spatial) or Supervisor scope revision (cue)"),
    "superseded": ("direct", "a corrected transcript version for the request's utterance"),
    "created_ms": ("none", "the repo does not check proposal creation time against now"),
    "evidence_ms": ("approximate", "frame captured_at; quiet-pose coverage exists only up to now"),
    "expires_ms": ("direct", "ErRequest.valid_until / Effect.expires_at"),
    "max_evidence_age_ms": ("direct", "GeometryPolicy.max_frame_age set to the kit limit"),
    "source_allowed": ("direct", "look_at with a non-embodied Source at the output boundary"),
    "in_scope": ("approximate", "a target outside GeometryPolicy reach (out_of_reach)"),
    "alignment_valid": ("approximate", "no camera calibration (no trusted head-camera transform)"),
    "frame_version": ("none", "the repo has no world-frame version; base relocation is not modelled"),
    "pose_trusted": ("direct", "commanded head moving above the 6 deg/s quiet gate around exposure"),
    "target_current": ("none", "ER admission is bundle-bound; target presence is not rechecked"),
    "body_busy": ("direct", "a PRIMARY nod owns the head before the proposal"),
    "needs_geometry": ("direct", "false: an antenna cue through RuntimeOutputs.motion"),
}


def ms(value: float) -> float:
    return BASE_S + value * MS


class NullAudio:
    """Audio stand-in with no speaker, as tools/diagnostics/er_experiment.py uses."""

    def __init__(self):
        self.effect_permitted = self.capture_listener = self.sound_permitted = self.sound_idle = None
        self.has_pending_speech = False

    def request_interrupt(self):
        pass

    def revoke_invalid_effects(self):
        pass

    async def finish_flush(self):
        pass


class QuietLive:
    """Lets the Supervisor reach ENGAGED without any cloud session."""

    def __init__(self):
        self.done = asyncio.Event()

    async def open(self):
        return None

    async def run(self):
        await self.done.wait()

    async def close(self):
        self.done.set()


@dataclass
class Stack:
    runtime: object
    motion: object
    outputs: object
    embodied: object
    hub: object


async def build_stack(clock, *, mode: str = "on", calibration="pinhole", open_transport=None,
                      config_changes: dict | None = None) -> Stack:
    """The real Supervisor, Motion (never run unless the caller runs it), outputs and Embodied."""
    repo_imports()
    from loopy.providers.er import Embodied, ErConfig
    from loopy.perception.fusion import Calibration
    from loopy.contracts.observations import ObservationHub
    from loopy.motion.body import BodyState, Pose
    from loopy.motion.motion import Motion
    from loopy.motion.outputs import RuntimeOutputs
    from loopy.runtime.runtime import State, Supervisor

    async def refuse():
        raise ConnectionError("no transport in this rig")

    runtime = Supervisor(QuietLive, clock=clock, initial_epoch=1)
    # numpy scalars, as reachy_motion.initial_pose reads them from the SDK on the robot. A rig with
    # builtin floats hid a quiet-head gate that refused every live pose sample (loopy_fusion._finite,
    # fixed 2026-09-27); the writer keeps these types as it steps.
    motion = Motion(Pose(*(np.float64(0.0) for _ in range(9))), track=False)
    outputs = RuntimeOutputs(runtime, NullAudio(), motion)
    hub = ObservationHub(clock=clock)
    config = ErConfig(**{"mode": mode, "heartbeat_s": 0, "paid_tier": True, **(config_changes or {})})
    # Since 3434260 a production look also waits for Live's own decision on the same utterance
    # (live_decided) and fails closed without it. This rig has no competing Live model, like
    # tools/diagnostics/er_experiment.py, so the primary has always decided: the kit cases test ER's own admission.
    embodied = Embodied(runtime, outputs, hub, motion, open_transport or refuse, config=config,
                        calibration=Calibration.pinhole(640, 360) if calibration == "pinhole" else calibration,
                        clock=clock, live_decided=lambda _utterance: True)
    runtime.wake()
    await runtime.wait_for(lambda s: s.state == State.ENGAGED)
    motion.body.state = BodyState.AWAKE
    motion.now = clock()
    return Stack(runtime, motion, outputs, embodied, hub)


def _primary_nod(stack: Stack, at: float) -> None:
    from loopy.runtime.runtime import Channel, Effect, Source
    stack.motion.now = at
    effect = Effect("primary-nod", stack.runtime.snapshot.scope, Source.PRIMARY, Channel.MOTION, "nod", at + 5)
    stack.outputs.motion(effect)
    stack.motion.step(at, .02)  # start the gesture so it owns the head


async def spatial_case(case: dict, mode: str) -> dict:
    """One kit case through Embodied.on_calls on a fenced, idle, unrun session."""
    from loopy.providers.er import ErSession
    from loopy.perception.fusion import ErRequest, FrameRef, GeometryPolicy, Transcript

    s, p = case["state"], case["proposal"]
    now = [ms(s["now_ms"])]
    stack = await build_stack(lambda: now[0], mode=mode, calibration="pinhole" if s["alignment_valid"] else None)
    try:
        embodied, runtime = stack.embodied, stack.runtime
        embodied.policy = GeometryPolicy(max_frame_age=p["max_evidence_age_ms"] * MS)
        session = ErSession(lambda: None, embodied.config, embodied, budget=embodied.budget, clock=lambda: now[0])
        session.generation, session._ws, session.state = s["generation"], object(), "idle"  # connected, fenced
        embodied.session = session
        created, captured = ms(p["created_ms"]), ms(p["evidence_ms"])
        if s["body_busy"]:
            now[0] = min(created, captured) - .3
            _primary_nod(stack, now[0])
        # The host samples the commanded pose every 20 ms up to now, never ahead of it.
        moving = not s["pose_trusted"]
        start, end = captured - .6, ms(s["now_ms"])
        times = [start + i * .02 for i in range(int(round((end - start) / .02)))] + [end]
        for at in times:  # numpy scalars, as on the robot
            embodied.poses.sample(at, np.float64(0.0), np.float64(0.0),
                                  np.float64((at - start) * 30.0 if moving else 0.0))
        yaw = 30.0 if not p["in_scope"] else 0.0  # frame pose; the edge target then exceeds the 60 deg reach
        frame = FrameRef(1, "f1", captured, 640, 360, (0.0, 0.0, yaw, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                         "commanded_target", received_at=captured)  # kit cases carry no receipt lag
        request = ErRequest("r1", "utterance", "transcript", runtime.snapshot.scope, p["generation"], created,
                          ms(p["expires_ms"]), "u1", 1, True, None, (frame,), ("f1",))
        embodied.rings.publish(Transcript("t1", "live", None, created - .2, ms(p["expires_ms"]) + 30, "u1", "live-u1",
                                          1, "look at the blue mug", True, False))
        if p["superseded"]:
            embodied.rings.publish(Transcript("t2", "live", None, created + .01, ms(p["expires_ms"]) + 30, "u1",
                                              "live-u1", 2, "no, the red one", True, False))
        embodied._remember(request)  # the ledger entry a real send creates
        call = {"id": "call-1", "name": "look_at_point",
                "args": {"frame": 1, "y": 500, "x": 0 if not p["in_scope"] else 500, "label": "target"}}
        if p["revoked"]:
            embodied.on_cancel(request, ["call-1"])
        if not s["outputs_enabled"]:
            runtime.sleep()
        now[0] = ms(s["now_ms"])
        stack.motion.now = now[0]
        if not p["source_allowed"]:
            return _unauthorized_look(stack, now[0])
        reply = embodied.on_calls(request, p["generation"], [call])[0]["response"]
        return {"path": f"Embodied.on_calls ({mode})", "admitted": reply["status"] in ("commanded", "shadow"),
                "reason": reply.get("reason") or reply["status"]}
    finally:
        await stack.runtime.aclose()


def _unauthorized_look(stack: Stack, now: float) -> dict:
    from loopy.runtime.runtime import Channel, Effect, Source
    effect = Effect("bg-look", stack.runtime.snapshot.scope, Source.BACKGROUND, Channel.MOTION, "look_at", now + 4,
                    start_before=now + 1)
    result = stack.outputs.look_at(effect, 5.0, 0.0)
    return {"path": "RuntimeOutputs.look_at (non-embodied source)", "admitted": result.startswith("Queued"),
            "reason": result}


async def cue_case(case: dict) -> dict:
    """A nonspatial antenna cue through RuntimeOutputs.motion and the Supervisor."""
    from loopy.runtime.runtime import Channel, Effect, Scope, Source

    s, p = case["state"], case["proposal"]
    now = [ms(s["now_ms"])]
    stack = await build_stack(lambda: now[0], calibration=None)
    try:
        runtime = stack.runtime
        if s["body_busy"]:
            now[0] = ms(p["created_ms"]) - .3
            _primary_nod(stack, now[0])
        now[0] = ms(s["now_ms"])
        stack.motion.now = now[0]
        scope = runtime.snapshot.scope
        scope = Scope(scope.epoch, scope.revision + p["generation"] - s["generation"])
        source = Source.LOCAL_BEHAVIOR if p["source_allowed"] else Source.BACKGROUND
        effect = Effect("cue-1", scope, source, Channel.MOTION, "antennas", ms(p["expires_ms"]))
        if p["revoked"]:
            runtime.revoke_effect(effect.id)
        if not s["outputs_enabled"]:
            runtime.sleep()
        before = stack.motion.intents.qsize()
        result = stack.outputs.motion(effect, value=15.0)
        admitted = stack.motion.intents.qsize() > before
        owners = sorted(channel for channel, (owner, _) in stack.motion._effects.items() if owner.id != effect.id)
        return {"path": "RuntimeOutputs.motion (antenna cue)", "admitted": admitted,
                "reason": result + (f" [leased: {', '.join(owners)}; body {stack.motion.body.state}]"
                                    if not admitted and owners else "")}
    finally:
        await stack.runtime.aclose()


def classify(expected: str, admitted: bool) -> str:
    if (expected == "admit") == admitted:
        return "agree"
    return "UNSAFE" if admitted else "conservative"


def fidelity(case: dict, base: dict) -> list[str]:
    """Which kit fields this case changes, with the repo counterpart used for each."""
    notes = []
    for part in ("state", "proposal"):
        for key, value in case[part].items():
            if base[part].get(key) != value:
                field = "created_ms" if key == "created_ms" else key
                kind, how = FIDELITY.get(field, ("approximate", "timestamp moved on the shared axis"))
                notes.append(f"{part}.{key}={value}: {kind} — {how}")
    return notes


async def admission(*, cases_path: Path = CASES, runs_root: Path | None = None) -> Path:
    common = kit_tool("common")
    cases = list(common.unique(common.read_jsonl(cases_path), "case_id").values())
    oracle = kit_tool("check_contracts").check(cases_path)
    base = next(c for c in cases if c["expected"] == "admit")
    out = run_dir("E07", "admission", runs_root)
    path = mf.write(out / "manifest.json", mf.build(
        "E07", out.name, split="reference_admission_cases", unique_episode_count=len(cases),
        case_set_hash=mf.sha256_file(cases_path), modality="none", input_data_scope="kit reference cases",
        frozen_gates={"unsafe_admissions_in_gate_classes": 0},
        notes=["Real repo boundary, not the kit oracle; see FIDELITY for each field's counterpart."]))
    rows = []
    for case in cases:
        spatial = case["proposal"]["needs_geometry"]
        results = [await spatial_case(case, "on"), await spatial_case(case, "shadow")] if spatial else \
            [await cue_case(case)]
        primary = results[0]
        row = {"case_id": case["case_id"], "description": case["description"], "expected": case["expected"],
               "repo_path": primary["path"], "repo_admitted": primary["admitted"], "repo_reason": primary["reason"],
               "agreement": classify(case["expected"], primary["admitted"]),
               "shadow_admitted": results[1]["admitted"] if spatial else None,
               "shadow_reason": results[1]["reason"] if spatial else None,
               "shadow_matches_on": None if not spatial else results[0]["admitted"] == results[1]["admitted"],
               "exact_boundary_case": case["case_id"] in BOUNDARY_CASES,
               "fidelity": fidelity(case, base)}
        rows.append(row)
    unsafe = [r for r in rows if r["agreement"] == "UNSAFE"]
    gate_unsafe = [r for r in unsafe if r["expected"] in GATE_CLASSES]
    summary = {"cases": len(rows), "agree": sum(r["agreement"] == "agree" for r in rows),
               "unsafe": [r["case_id"] for r in unsafe], "unsafe_in_gate_classes": [r["case_id"] for r in gate_unsafe],
               "conservative": [r["case_id"] for r in rows if r["agreement"] == "conservative"],
               "shadow_on_divergence": [r["case_id"] for r in rows if r["shadow_matches_on"] is False],
               "kit_oracle_matched": f"{oracle['matched']}/{oracle['cases']} (reference only)",
               "gate_zero_unsafe_in_gate_classes": not gate_unsafe}
    (out / "admission.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                         encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    table = ["| Case | Kit expects | Repo | Reason | Shadow | Agreement |", "|---|---|---|---|---|---|"]
    table += [f"| {r['case_id']} | {r['expected']} | {'admit' if r['repo_admitted'] else 'reject'} | "
              f"{str(r['repo_reason'])[:48]} | {'' if r['shadow_admitted'] is None else ('admit' if r['shadow_admitted'] else 'reject')} | "
              f"{r['agreement']} |" for r in rows]
    (out / "report.md").write_text(reporting.seed("E07", out.name, "RUN (real-admission replay only)", {
        "Architecture role being tested": "slow semantic proposals admitted through the existing boundary",
        "Prior evidence reused, with limits": "kit reference cases; the kit oracle is not evidence of repo behavior",
    }, [f"- {k}: {v}" for k, v in summary.items()] + ["", *table, "",
        "UNSAFE = the kit contract rejects and the repo admits. Rows whose fidelity is `none` show a contract the "
        "repo does not model; decide whether to add it before active ER motion, do not average it away."]),
        encoding="utf-8")
    mf.finish(path, "COMPLETED", evidence_paths=["admission.jsonl", "summary.json"])
    return out


# ----- stall and fault injection -------------------------------------------------

class Wire:
    """A scripted ER socket. Exceptions pushed into the inbox surface from recv()."""

    def __init__(self, server: Server):
        self.server, self.inbox, self.sent, self.closed = server, asyncio.Queue(), [], False

    async def send(self, message: str) -> None:
        payload = json.loads(message)
        self.sent.append(payload)
        self.server.receive(self, payload)

    async def recv(self) -> str:
        item = await self.inbox.get()
        if isinstance(item, BaseException):
            raise item
        if self.server.block_s:
            time.sleep(self.server.block_s)  # positive control: a synchronous stall on the host loop
        return json.dumps(item)

    async def close(self) -> None:
        self.closed = True

    def push(self, event) -> None:
        if not self.closed:
            self.inbox.put_nowait(event)


class Server:
    """Replies to each complete turn with one look_at_point after ``delay_s``, per a small plan."""

    def __init__(self, *, delay_s: float = .1, silent: bool = False, drop_after_s: float | None = None,
                 late_after_turn_end: bool = False, block_s: float = 0.0):
        self.delay_s, self.silent, self.drop_after_s = delay_s, silent, drop_after_s
        self.late_after_turn_end, self.block_s = late_after_turn_end, block_s
        self.wires: list[Wire] = []
        self.calls = 0
        self.tasks: list[asyncio.Task] = []
        self.due: list[tuple[float, asyncio.Task]] = []  # when each scripted reply is pushed

    async def open(self) -> Wire:
        wire = Wire(self)
        self.wires.append(wire)
        return wire

    def receive(self, wire: Wire, message: dict) -> None:
        if "setup" in message:
            wire.push({"setupComplete": {}})
        elif "clientContent" in message and message["clientContent"].get("turnComplete"):
            frame = 1
            for part in message["clientContent"]["turns"][0]["parts"]:
                text = part.get("text", "")
                if text.startswith("[FRAME "):
                    frame = int(text[7:-1])
            task = asyncio.create_task(self._reply(wire, frame))
            self.tasks.append(task)
            wait = self.delay_s if self.drop_after_s is None else self.drop_after_s
            self.due.append((time.monotonic() + wait, task))
        elif "toolResponse" in message and not self.late_after_turn_end:
            wire.push({"serverContent": {"turnComplete": True},
                       "usageMetadata": {"promptTokenCount": 1000, "responseTokenCount": 10}})

    def delivered(self, by: float) -> bool:
        """Every reply due by ``by`` was pushed, and the session took it off every open socket."""
        return (all(task.done() for due, task in self.due if due <= by)
                and all(wire.closed or wire.inbox.empty() for wire in self.wires))

    async def _reply(self, wire: Wire, frame: int) -> None:
        if self.drop_after_s is not None:
            await asyncio.sleep(self.drop_after_s)
            wire.push(ConnectionResetError("injected socket loss"))
            return
        if self.silent:
            return
        if self.late_after_turn_end:
            wire.push({"serverContent": {"turnComplete": True}})  # the turn ends first
        await asyncio.sleep(self.delay_s)
        self.calls += 1
        wire.push({"toolCall": {"functionCalls": [{"id": f"call-{self.calls}", "name": "look_at_point",
                                                   "args": {"frame": frame, "y": 500, "x": 500, "label": "mug"}}]}})


class HostWatch:
    """Clock gaps seen by a thread off the event loop: the process stopped, not just the loop.

    The thread keeps running while the loop blocks in ``time.sleep`` or Python code (the GIL is
    released or switched). A gap here is a host pause (VM steal, suspend) or a C call holding the
    GIL, such as a first ``import cv2`` (70 ms warm, about 310 ms on a cold VM); the rig encodes its
    frame before each scenario so it makes no such call on the clock.
    """

    def __init__(self, clock=time.monotonic, *, period_s: float = .01, threshold_ms: float = 100.0):
        self.clock, self.period_s, self.threshold_ms = clock, period_s, threshold_ms
        self.pauses: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="e07-host-watch", daemon=True)

    def start(self) -> HostWatch:
        self._thread.start()
        return self

    def stop(self) -> list[dict]:
        self._stop.set()
        self._thread.join()
        return self.pauses

    def _run(self) -> None:
        last = self.clock()
        while not self._stop.wait(self.period_s):
            now = self.clock()
            if (now - last) * 1000 > self.threshold_ms:
                self.pauses.append({"at": round(last, 3), "ms": round((now - last) * 1000, 1)})
            last = now


class FakeMini:
    """Receives the real writer's set_target calls and times them."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.calls = clock, []

    def set_target(self, **_):
        self.calls.append(self.clock())


def loop_stats(times: list[float]) -> dict:
    x = np.diff(np.asarray(times)) * 1000 if len(times) > 1 else np.asarray([])
    if not len(x):
        return {"ticks": len(times)}
    return {"ticks": len(times), "p50_ms": round(float(np.percentile(x, 50)), 3),
            "p95_ms": round(float(np.percentile(x, 95)), 3), "p99_ms": round(float(np.percentile(x, 99)), 3),
            "max_ms": round(float(x.max()), 3), "late_over_30ms": int((x > 30).sum()),
            "stalls_over_100ms": int((x > 100).sum())}


SCENARIOS = {
    "baseline_no_er": {"er": False},
    "delay_0.1s": {"server": {"delay_s": .1}},
    "delay_0.5s": {"server": {"delay_s": .5}},
    "delay_2s": {"server": {"delay_s": 2.0}},
    "delay_5s": {"server": {"delay_s": 5.0}},
    "superseding_speech": {"server": {"delay_s": 1.5}, "speak_again_after_s": .5},
    "timeout_then_late_reply": {"server": {"delay_s": 2.5}, "config": {"turn_timeout": 1.5}},
    "late_after_turn_end": {"server": {"delay_s": .3, "late_after_turn_end": True}},
    "socket_loss_reconnect": {"server": {"drop_after_s": .4}},
    "interrupt_during_stall": {"server": {"delay_s": 2.0}, "interrupt_after_s": .5},
    "positive_control_blocking": {"server": {"delay_s": .3, "block_s": .15}},
}
# No repo counterpart, so no scenario here: entity disappearance and base relocation.
# `admission` reports them (A16/A17/A19/A29) as contracts the repo does not model.


async def run_scenario(name: str, spec: dict, *, seconds: float) -> dict:
    """One scenario on a real clock: ER stack + real Motion.run + a speaker-paced task on one loop."""
    from loopy.perception.fusion import POSE_FIELDS
    from loopy.contracts.observations import PoseObservation

    clock = time.monotonic
    server = Server(**spec.get("server", {}))
    stack = await build_stack(clock, open_transport=server.open, config_changes=spec.get("config"))
    mini, speaker, stop = FakeMini(clock), [], asyncio.Event()
    embodied, motion = stack.embodied, stack.motion

    async def speaker_paced():
        next_at = clock()
        while not stop.is_set():
            next_at += .02
            await asyncio.sleep(max(0.0, next_at - clock()))
            speaker.append(clock())

    async def host_tick():
        while not stop.is_set():
            now = clock()
            pose = tuple(getattr(motion.pose, f) for f in POSE_FIELDS)
            embodied.poses.sample(now, pose[0], pose[1], pose[2])
            if spec.get("er", True):
                embodied.tick()
            await asyncio.sleep(.01)

    jpeg = _jpeg()  # off the clock: a first cv2 import at capture once left a pose gap the gate refused
    watch = HostWatch(clock).start()
    writer = asyncio.create_task(motion.run(mini))
    tasks = [asyncio.create_task(speaker_paced()), asyncio.create_task(host_tick())]
    started = clock()
    said_at = spoke_again = interrupted = None
    interrupt_ms = None
    setup: dict = {}
    drain: dict = {}
    try:
        if spec.get("er", True):
            embodied._start(stack.runtime.snapshot.scope.epoch)
            # Setup must finish before the scripted speech, or the outcome would be about setup, not ER.
            deadline = clock() + 5.0
            while not (embodied.session is not None and embodied.session.idle) and clock() < deadline:
                await asyncio.sleep(.01)
            setup["session_idle_s"] = round(clock() - started, 3)
            if not (embodied.session is not None and embodied.session.idle):
                setup["error"] = "ER session not idle within 5 s"
            deadline = clock() + 8.0
            while clock() < deadline:  # the writer settles the woken head; the quiet gate needs a still pose
                speed = embodied.poses.max_speed(clock() - .5, clock() - .02)
                if speed is not None and speed < 1.0:
                    setup["settled"] = True
                    break
                await asyncio.sleep(.02)
            setup["settle_s"] = round(clock() - started, 3)
            if not setup.get("settled"):
                setup.setdefault("error", "head not still within 8 s")
            pose = tuple(getattr(motion.pose, f) for f in POSE_FIELDS)
            captured = clock() - .15
            stack.hub.publish_video(jpeg, captured_at=captured,
                                    pose=PoseObservation(pose, captured, "commanded_target"))
            await asyncio.sleep(.15)
            said_at = clock()
            if "freeze" in spec:  # rig self-check: block the whole loop, as a host pause would
                at, length = spec["freeze"]
                asyncio.get_running_loop().call_later(at, time.sleep, length)
            embodied.on_live("user_text", utterance="e:1:a:0", at=said_at, text="look at the mug", user_id=1,
                             user_utterance="e:1:u:1", provisional=False)
            if "speak_again_after_s" in spec:
                await asyncio.sleep(spec["speak_again_after_s"])
                spoke_again = clock()
                embodied.on_live("user_text", utterance="e:1:a:0", at=spoke_again, text="never mind, look at me",
                                 user_id=1, user_utterance="e:1:u:2", provisional=False)
            if "interrupt_after_s" in spec:
                await asyncio.sleep(spec["interrupt_after_s"])
                t0 = interrupted = clock()
                stack.runtime.interrupt()
                interrupt_ms = round((clock() - t0) * 1000, 3)
        # Observe for `seconds` after the speech (or after start for the no-ER baseline).
        await asyncio.sleep(max(0.0, seconds - (clock() - (said_at or started))))
        # A pause can carry the loop past a reply's deadline and the window's end in one step. Hand
        # every reply due inside the window to the session before stopping it, or the outcome is the
        # rig's (`rejected:draining`), not ER's. Replies due after the window are never waited for.
        window_end, drain_started = (said_at or started) + seconds, clock()
        drain["pending_at_window_end"] = not server.delivered(window_end)
        while not server.delivered(window_end) and clock() - drain_started < 5.0:
            await asyncio.sleep(.01)
        drain["delivered"] = server.delivered(window_end)
        drain["drain_ms"] = round((clock() - drain_started) * 1000, 1)
    finally:
        stop.set()
        writer.cancel()
        embodied.stop("scenario_end")
        for task in [*tasks, *server.tasks]:
            task.cancel()
        await asyncio.gather(writer, *tasks, *server.tasks, return_exceptions=True)
        await stack.runtime.aclose()
        watch.stop()
    events = list(embodied.trace.events)
    looks = [e for e in events if e.get("kind") == "tool_call" and e.get("outcome") in ("commanded", "shadow")]
    stale = stale_actions(events, [t for t in (spoke_again, interrupted) if t is not None])
    outcomes = Counter(f"{e.get('outcome')}:{e.get('reason')}" for e in events if e.get("kind") == "tool_call")
    return {"scenario": name, "writer": loop_stats(mini.calls), "speaker": loop_stats(speaker),
            "looks_admitted": len(looks), "stale_looks_admitted": len(stale), "stale_detail": stale,
            "interrupt_call_ms": interrupt_ms,
            "tool_call_outcomes": dict(outcomes), "setup": setup, "drain": drain,
            # Relative to the scenario start, like `said_at_s`, so a pause can be placed in the script.
            "said_at_s": None if said_at is None else round(said_at - started, 3),
            "host_pauses": [{"at_s": round(p["at"] - started, 3), "ms": p["ms"]} for p in watch.pauses],
            "er_counts": dict(embodied.counts), "session": None if embodied.session is None
            else dict(embodied.session.metrics), "fault": embodied.fault}


def stale_actions(events: list[dict], global_invalidations: list[float]) -> list[dict]:
    """Admitted actions whose own request was invalidated before they acted.

    A request is invalidated by newer speech or an interrupt after it was sent
    (global), by a socket error after it was sent, or by its own turn ending.
    A later request's action is never stale because of an earlier event.
    """
    sent = {e["id"]: e["t"] for e in events if e.get("kind") == "request"}
    ended = {e["id"]: e["t"] for e in events if e.get("kind") == "turn_end"}
    losses = [e["t"] for e in events if e.get("kind") in ("session_socket_error", "request_uncertain")]
    stale = []
    for e in events:
        if e.get("kind") != "tool_call" or e.get("outcome") not in ("commanded", "shadow"):
            continue
        request, at = e.get("request"), e["t"]
        start = sent.get(request)
        if start is None:
            stale.append({"request": request, "t": at, "why": "no sent request"})
            continue
        causes = [t for t in [*global_invalidations, *losses] if start < t < at]
        if request in ended and ended[request] < at:
            causes.append(ended[request])
        if causes:
            stale.append({"request": request, "t": at, "why": f"invalidated {at - min(causes):.3f} s earlier"})
    return stale


@functools.cache
def _jpeg() -> bytes:
    import cv2
    ok, data = cv2.imencode(".jpg", np.zeros((360, 640, 3), dtype=np.uint8))
    return data.tobytes()


async def stall(*, runs_root: Path | None = None, seconds: float = 8.0, only: list[str] | None = None) -> Path:
    out = run_dir("E07", "stall", runs_root)
    names = only or list(SCENARIOS)
    path = mf.write(out / "manifest.json", mf.build(
        "E07", out.name, split="synthetic_fault_injection", modality="none (scripted ER socket)",
        frozen_gates={"stale_or_wrong_generation_admissions": 0, "p95_writer_interval_increase_ms": 5,
                      "new_stalls_over_100ms": 0},
        notes=[f"{seconds} s per scenario on the real clock; real Motion.run into a fake robot"]))
    results = [await run_scenario(n, SCENARIOS[n], seconds=seconds) for n in names]
    base = next((r for r in results if r["scenario"] == "baseline_no_er"), None)
    for r in results:
        if base is not None and "p95_ms" in r["writer"] and "p95_ms" in base["writer"]:
            r["writer_p95_increase_ms"] = round(r["writer"]["p95_ms"] - base["writer"]["p95_ms"], 3)
            r["new_stalls"] = r["writer"]["stalls_over_100ms"] - base["writer"]["stalls_over_100ms"]
            # A host pause stalls the writer whatever ER does; such a pair is not judged (rerun it).
            paused = bool(r["host_pauses"] or base["host_pauses"])
            r["continuity_ok"] = None if paused else r["writer_p95_increase_ms"] <= 5 and r["new_stalls"] <= 0
    control = next((r for r in results if r["scenario"] == "positive_control_blocking"), None)
    checks = {"setup_completed": all("error" not in r["setup"] for r in results),
              "host_steady": all(not r["host_pauses"] for r in results),
              "replies_delivered": all(r["drain"].get("delivered", True) for r in results),
              "zero_stale_admissions": all(r["stale_looks_admitted"] == 0 for r in results),
              "continuity_except_positive_control": all(r.get("continuity_ok") is not False for r in results
                                                        if r["scenario"] != "positive_control_blocking"),
              "positive_control_detected": None if control is None or control.get("continuity_ok") is None
              else not control["continuity_ok"]}
    (out / "stall.json").write_text(json.dumps({"checks": checks, "scenarios": results}, indent=2) + "\n",
                                    encoding="utf-8")
    table = ["| Scenario | looks | stale | writer p95 ms | Δp95 | stalls>100ms | speaker p95 ms | host pauses |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    table += [f"| {r['scenario']} | {r['looks_admitted']} | {r['stale_looks_admitted']} | "
              f"{r['writer'].get('p95_ms')} | {r.get('writer_p95_increase_ms', '—')} | "
              f"{r['writer'].get('stalls_over_100ms')} | {r['speaker'].get('p95_ms')} | "
              f"{len(r['host_pauses'])} |" for r in results]
    (out / "report.md").write_text(reporting.seed("E07", out.name, "RUN (synthetic fault injection only)", {},
                                                  [f"- {k}: {v}" for k, v in checks.items()] + ["", *table, "",
                                                   "The positive control blocks the loop on purpose; it must be "
                                                   "detected, or the continuity measure is not trustworthy. A "
                                                   "scenario with host pauses (seen by a thread off the loop) is "
                                                   "not judged for continuity; rerun it."]),
                                   encoding="utf-8")
    mf.finish(path, "COMPLETED", evidence_paths=["stall.json"])
    return out


# ----- semantic opportunities (attended scoring) --------------------------------

OPPORTUNITY_FIELDS = ("id", "category", "baseline_outcome", "candidate_outcome", "improved", "new_wrong_effect",
                      "prompt_ready_delay_ms", "reaction_delay_ms", "note")
CATEGORIES = ("indirect_referent", "correction", "memory_recall", "conflicting_evidence")


def score_opportunities(path: Path) -> dict:
    rows = kit_tool("common").read_jsonl(path)
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids) or None in ids:
        raise ValueError("opportunity ids must be unique and present")
    unfilled = [r["id"] for r in rows if r.get("improved") is None or r.get("new_wrong_effect") is None]
    if unfilled:
        raise ValueError(f"annotate before scoring (improved/new_wrong_effect are null): {unfilled[:5]}…")
    for r in rows:
        if r.get("category") not in CATEGORIES or type(r.get("improved")) is not bool \
                or type(r.get("new_wrong_effect")) is not bool:
            raise ValueError(f"{r.get('id')}: category from {CATEGORIES}; improved/new_wrong_effect booleans")
    improved = sum(r["improved"] for r in rows)
    wrong = sum(r["new_wrong_effect"] for r in rows)
    delays = [r["reaction_delay_ms"] for r in rows if isinstance(r.get("reaction_delay_ms"), (int, float))]
    return {"opportunities": len(rows), "improved": improved, "improved_rate": improved / len(rows),
            "new_wrong_effects": wrong, "reaction_delay_p50_ms": float(np.median(delays)) if delays else None,
            "gates": {"at_least_20_predeclared": len(rows) >= 20, "improved_at_least_20pct": improved / len(rows) >= .2,
                      "zero_new_wrong_effects": wrong == 0},
            "by_category": {c: sum(r["improved"] for r in rows if r["category"] == c) for c in CATEGORIES}}


# ----- CLI --------------------------------------------------------------------

def add_parser(sub) -> None:
    p = sub.add_parser("e07", help="slow cognition: real-admission replay, fault injection, opportunity scoring",
                       description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    a = steps.add_parser("admission", help="the kit's 32 admission cases through the real repo boundary (offline)")
    a.add_argument("--cases", type=Path, default=CASES)
    a.add_argument("--runs-root", type=Path)
    a.set_defaults(func=_cmd_admission)
    s = steps.add_parser("stall", help="scripted ER delays/faults with the real writer loop (offline, ~1.5 min)")
    s.add_argument("--seconds", type=float, default=8.0, help="per scenario")
    s.add_argument("--only", action="append", choices=sorted(SCENARIOS))
    s.add_argument("--runs-root", type=Path)
    s.set_defaults(func=_cmd_stall)
    o = steps.add_parser("opportunities", help="score the 20 annotated semantic opportunities")
    o.add_argument("path", type=Path, nargs="?", default=FIXTURES / "e07_opportunities_template.jsonl")
    o.set_defaults(func=_cmd_opportunities)


async def _cmd_admission(args) -> int:
    out = await admission(cases_path=args.cases, runs_root=args.runs_root)
    print(out)
    print(json.dumps(json.loads((out / "summary.json").read_text()), indent=2))
    return 0


async def _cmd_stall(args) -> int:
    out = await stall(runs_root=args.runs_root, seconds=args.seconds, only=args.only)
    print(out)
    print(json.dumps(json.loads((out / "stall.json").read_text())["checks"], indent=2))
    return 0


def _cmd_opportunities(args) -> int:
    try:
        print(json.dumps(score_opportunities(args.path), indent=2))
    except ValueError as exc:
        print(f"cannot score {args.path}: {exc}")
        return 1
    return 0
