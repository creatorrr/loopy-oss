"""E00 · establish a baseline we can measure (kit/experiments/E00-baseline.md).

Offline:  ``offline`` runs the app preview and the synthetic robust-runtime
          rehearsal and saves their output with a run manifest.
          ``replay`` pushes ten scripted evidence-to-proposal events through a
          no-op decision adapter and the real Supervisor admission, including
          one missing and one late response, and checks every event joins.
          ``models`` resolves provider availability with synthetic text only.
Attended: ``app-trace`` runs the unchanged app with opt-in timestamp hooks.
          ``calibrate`` aligns a host-clocked recording and 60 fps video with
          that trace and reports offsets and an uncertainty budget.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import manifest as mf
from . import providers, reporting
from .events import EventLog, intervals, join_report, monotonic_ms, read_events
from .paths import REPO, repo_imports, run_dir

UNCERTAINTY_GATE_MS = 50.0
DEFAULT_ARMS = ("rules", "qwen@never", "openai:gpt-6-luna@none", "openai:gpt-6-luna@low",
                "openai:gpt-5.6-luna@low", "jev:jev-1.13.0")


# ----- offline baseline -----------------------------------------------------

def run_logged(cmd: list[str], out: Path, name: str, timeout: float) -> dict:
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, timeout=timeout)
        code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        code, stdout, stderr = "timeout", exc.stdout or b"", exc.stderr or b""
    (out / f"{name}.stdout.txt").write_bytes(stdout)
    (out / f"{name}.stderr.txt").write_bytes(stderr)
    return {"command": [Path(c).name if i == 0 else c for i, c in enumerate(cmd)], "exit": code,
            "seconds": round(time.monotonic() - started, 2)}


def offline(*, runs_root: Path | None = None, behavior: bool = False, timeout: float = 180.0) -> Path:
    out = run_dir("E00", "offline", runs_root)
    path = mf.write(out / "manifest.json", mf.build(
        "E00", out.name, split="offline_preview_and_synthetic_rehearsal", modality="none (offline)",
        input_data_scope="no device, cloud, microphone or camera",
        notes=["Offline simulation makes no human-performance or physical-timing claim."]))
    python = sys.executable
    steps = {"preview": run_logged([python, "src/loopy/__main__.py"], out, "preview", timeout),
             "robust_runtime": run_logged([python, "tools/evaluation/simulate_robust_runtime.py", "--output",
                                           str(out / "robust_runtime.json")], out, "robust_runtime", timeout)}
    if behavior:
        steps["robust_runtime_behavior"] = run_logged(
            [python, "tools/evaluation/simulate_robust_runtime.py", "--behavior", "--output",
             str(out / "robust_runtime_behavior.json")], out, "robust_runtime_behavior", timeout)
    rehearsal = {}
    if (out / "robust_runtime.json").exists():
        rehearsal = json.loads((out / "robust_runtime.json").read_text(encoding="utf-8"))
    ok = all(s["exit"] == 0 for s in steps.values())
    summary = {"steps": steps, "motor_writers": rehearsal.get("motor_writers"),
               "checks": rehearsal.get("checks"), "cloud_closed": rehearsal.get("cloud_closed"),
               "hardware_tested": rehearsal.get("hardware_tested"),
               "acoustics_tested": rehearsal.get("acoustics_tested")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(reporting.seed("E00", out.name, "RUN (offline part only)", {
        "Run manifest path/hash": f"manifest.json, sha256 {mf.sha256_file(path)[:16]}…",
        "Exact baseline/candidate configuration": "repo commit and the reserve/queue/cap audio settings read from the source in "
                                                  "manifest.json",
    }, [f"- {name}: exit {s['exit']} in {s['seconds']} s" for name, s in steps.items()] + [
        f"- Rehearsal motor writers: {summary['motor_writers']}; checks: {summary['checks']}",
        "- Physical timing, acoustics and hardware are NOT tested by this step."]), encoding="utf-8")
    mf.finish(path, "COMPLETED" if ok else "FAILED", evidence_paths=sorted(p.name for p in out.iterdir()))
    return out


# ----- ten scripted evidence-to-proposal events ------------------------------

# (episode, input age ms, provider delay ms or None for no reply, effect ttl ms, revoke mid-flight)
SCRIPT = (
    ("R01", 40, 60, 1500, False), ("R02", 120, 150, 1500, False), ("R03", 20, 30, 1500, False),
    ("R04", 300, 90, 1500, False), ("R05", 60, 250, 1500, False), ("R06", 45, 120, 1500, False),
    ("R07", 50, None, 1500, False),   # the provider never answers: a terminal timeout row
    ("R08", 70, 80, 1500, False),
    ("R09", 55, 700, 400, False),     # answers after its effect has expired: admission must reject
    ("R10", 35, 200, 1500, True),     # an interruption revokes the scope while the provider thinks
)


class NoOpAdapter(providers.Adapter):
    """Returns a fixed proposal after a scripted delay; None never answers."""
    provider, model, condition = "noop", "noop-scripted", "replay"

    def __init__(self, delays: dict[str, float | None]):
        super().__init__()
        self.delays = delays

    async def _decide(self, case_input, stamp):
        stamp.mark()
        delay = self.delays[case_input["state"]["episode"]]
        if delay is None:
            await asyncio.Event().wait()
        await asyncio.sleep(delay / 1000)
        return providers.Reply("NOD", True, self.model)


class _QuietProvider:
    """Stands in for Live so the Supervisor can be ENGAGED; opens nothing."""

    def __init__(self):
        self.done = asyncio.Event()

    async def open(self):
        return None

    async def run(self):
        await self.done.wait()

    async def close(self):
        self.done.set()


async def replay(*, runs_root: Path | None = None, wait_limit_s: float = 1.5) -> Path:
    repo_imports()
    from loopy.runtime.runtime import Channel, Effect, Source, State, Supervisor

    out = run_dir("E00", "replay", runs_root)
    path = mf.write(out / "manifest.json", mf.build(
        "E00", out.name, split="scripted_replay", unique_episode_count=len(SCRIPT), modality="none",
        input_data_scope="ten scripted events; synthetic capture ages",
        notes=["No-op adapter; real reachy_runtime.Supervisor.claim_effect admission.",
               f"wait_limit_s={wait_limit_s}"]))
    adapter = NoOpAdapter({ep: delay for ep, _, delay, _, _ in SCRIPT})
    case = {"question": "Replay?", "options": {"NOD": "Propose a nod."}}
    async with Supervisor(_QuietProvider, clock=time.monotonic) as runtime:
        runtime.wake()
        await runtime.wait_for(lambda s: s.state == State.ENGAGED)
        with EventLog(out / "events.jsonl", out.name) as log:
            for episode, age, _, ttl, revoke in SCRIPT:
                pid = f"noop/{episode}"
                received = monotonic_ms()
                log.emit("capture", episode_id=episode, t_ms=received - age, proposal_id=pid,
                         uncertainty_ms=5.0, evidence_ids=[f"{episode}-frame"], synthetic=True)
                log.emit("receipt", episode_id=episode, t_ms=received, proposal_id=pid,
                         evidence_ids=[f"{episode}-frame"])
                scope = runtime.snapshot.scope
                task = asyncio.create_task(providers.attempt(
                    adapter, dict(case, state={"episode": episode}), wait_limit_s=wait_limit_s))
                if revoke:
                    await asyncio.sleep(0.05)
                    runtime.interrupt()
                    log.emit("generation_revoked", episode_id=episode, proposal_id=pid,
                             generation=runtime.snapshot.scope.revision, reason="interrupt during provider time")
                result = await task
                log.emit("evidence_ready", episode_id=episode, t_ms=result.t_evidence_ready_ms, proposal_id=pid,
                         generation=scope.revision)
                if result.t_request_sent_ms is not None:
                    log.emit("request_sent", episode_id=episode, t_ms=result.t_request_sent_ms, proposal_id=pid)
                if result.status != "ok":
                    log.emit("decision_terminal", episode_id=episode, t_ms=result.t_terminal_ms, proposal_id=pid,
                             status=result.status, note=result.note)
                    continue
                log.emit("decision_ready", episode_id=episode, t_ms=result.t_terminal_ms, proposal_id=pid,
                         prediction=result.prediction)
                effect = Effect(pid, scope, Source.LOCAL_BEHAVIOR, Channel.MOTION, "nod",
                                expires_at=(result.t_evidence_ready_ms + ttl) / 1000)
                receipt = runtime.claim_effect(effect)
                log.emit("admission", episode_id=episode, t_ms=monotonic_ms(), proposal_id=pid,
                         generation=scope.revision, admitted=receipt.accepted, reason=receipt.reason)
            rows = list(log.rows)
    joined, spans = join_report(rows), intervals(rows)
    expected = {"R07": "decision_terminal:timeout", "R09": "rejected:stale_expired_or_not_owner",
                "R10": "rejected:stale_expired_or_not_owner"}
    by_episode = {s["episode_id"]: s for s in spans}
    checks = {
        "every_event_joins": joined["joined"] and len(spans) == len(SCRIPT),
        "missing_reply_is_terminal_timeout": by_episode["R07"]["terminal"] == expected["R07"],
        "late_reply_rejected_at_admission": by_episode["R09"]["terminal"] == expected["R09"],
        "revoked_scope_rejected": by_episode["R10"]["terminal"] == expected["R10"],
        "others_admitted": all(by_episode[e]["terminal"] == "admitted" for e, *_ in SCRIPT if e not in expected),
        "intervals_separated": all(s["input_age_ms"] is not None for s in spans),
    }
    result = {"checks": checks, "join": joined, "intervals": spans}
    (out / "replay.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(reporting.seed("E00", out.name, "RUN (replay part only)", {
        "Run manifest path/hash": f"manifest.json, sha256 {mf.sha256_file(path)[:16]}…"},
        [f"- {k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()]
        + ["", "| Episode | input age ms | decision ms | provider ms | admission ms | terminal |",
           "|---|---:|---:|---:|---:|---|"]
        + [f"| {s['episode_id']} | {s['input_age_ms']} | {s['decision_latency_ms']} | {s['provider_ms']} | "
           f"{s['admission_delay_ms']} | {s['terminal']} |" for s in spans]), encoding="utf-8")
    mf.finish(path, "COMPLETED" if all(checks.values()) else "FAILED", evidence_paths=["events.jsonl", "replay.json"])
    return out


# ----- model availability (synthetic text only) ------------------------------

async def gemini_model(model: str) -> dict:
    """Metadata lookup for a configured Gemini id; no generation, key in a header."""
    key = providers.credential("GEMINI_API_KEY") or providers.credential("GOOGLE_API_KEY")
    if not key:
        return {"model": model, "availability": "BLOCKED", "reason": "GEMINI_API_KEY/GOOGLE_API_KEY missing"}
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(f"https://generativelanguage.googleapis.com/v1beta/models/{model}",
                                        headers={"x-goog-api-key": key})
    except httpx.HTTPError as exc:
        return {"model": model, "availability": "BLOCKED", "reason": f"request failed: {type(exc).__name__}"}
    if response.status_code != 200:
        return {"model": model, "availability": "BLOCKED", "reason": f"HTTP {response.status_code}"}
    body = response.json()
    return {"model": model, "availability": "AVAILABLE", "resolved_model": body.get("name"),
            "version": body.get("version"), "display_name": body.get("displayName")}


def configured_gemini_models() -> dict[str, str]:
    repo_imports()
    from loopy.providers.er import MODEL as ER_MODEL
    from loopy.providers.gemini_runtime import GeminiConfig
    return {"live_speech_owner": GeminiConfig().model, "robotics_er": ER_MODEL}


async def models(arms: list[str], *, runs_root: Path | None = None, gemini: bool = True,
                 qwen_url: str = "http://127.0.0.1:8080") -> Path:
    out = run_dir("E00", "models", runs_root)
    path = mf.write(out / "manifest.json", mf.build("E00", out.name, split="availability",
                                                    input_data_scope="synthetic text only", provider=arms))
    found = {}
    for spec in arms:
        try:
            adapter = providers.build(spec, **({"url": qwen_url} if spec.startswith("qwen") else {}))
        except (ValueError, ImportError) as exc:
            found[spec] = {"availability": "BLOCKED", "reason": str(exc)}
            continue
        try:
            found[spec] = {"settings": adapter.settings(), **await adapter.probe()}
        finally:
            await adapter.aclose()
    if gemini:
        for role, model in configured_gemini_models().items():
            found[f"gemini:{role}"] = await gemini_model(model)
    (out / "models.json").write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    lines = ["| Arm | Availability | Resolved model | Probe ms | Note |", "|---|---|---|---:|---|"]
    lines += [f"| {k} | {v.get('availability')} | {v.get('resolved_model')} | {v.get('probe_ms', '—')} | "
              f"{v.get('reason') or v.get('probe_note') or ''} |" for k, v in found.items()]
    (out / "models.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    mf.finish(path, "COMPLETED", resolved_model={k: v.get("resolved_model") for k, v in found.items()})
    print("\n".join(lines))
    return out


# ----- attended: tracer launcher ---------------------------------------------

def app_trace(app_args: list[str], *, runs_root: Path | None = None, include_text: bool = True,
              late_tick_ms: float = 30.0, record: bool = True, session: Path | None = None,
              label: str = "app-trace") -> tuple[Path, int]:
    """Run loopy_app.main(app_args) with timestamp hooks. Without --run it only previews.

    An attended run also records every stream to a session folder outside the repo
    (``session_recorder``; the user's record-everything policy), unless ``record`` is off.
    """
    repo_imports()
    from .app_trace import AppTracer
    out = run_dir("E00", "app-trace", runs_root)
    attended = "--run" in app_args
    recorder = None
    if attended and record:
        from . import session_recorder as sr
        if session is None:
            session = sr.session_dir(label)
        session.mkdir(parents=True, exist_ok=True)
        recorder = sr.SessionRecorder(session)
        (out / "session.json").write_text(json.dumps({"session_dir": str(session)}, indent=2) + "\n",
                                          encoding="utf-8")
        (session / "run_pointer.json").write_text(json.dumps({"runs_dir": str(out), "app_args": app_args},
                                                             indent=2) + "\n", encoding="utf-8")
    path = mf.write(out / "manifest.json", mf.build(
        "E00", out.name, split="attended_app_trace" if attended else "preview", attended=attended,
        modality="live app" if attended else "none", notes=[
            "App code unchanged; class-level wrappers from loopy_feasibility.app_trace for this process only.",
            f"transcript text recorded: {include_text}", "loopy_app args: " + " ".join(app_args),
            f"session recording: {session if recorder is not None else 'off'}"]))
    log = EventLog(out / "app_events.jsonl", out.name)
    tracer = AppTracer(log, include_text=include_text, late_tick_ms=late_tick_ms)
    tracer.install()
    if recorder is not None:
        missing = recorder.install()
        if missing:
            print("session recorder: streams not found (app changed?): " + ", ".join(missing), flush=True)
    import loopy.runtime.app as loopy_app
    code = 1
    try:
        code = loopy_app.main(app_args)
    finally:
        if recorder is not None:
            recorder.close({"loopy_app_exit": code})  # unwraps first: the recorder wrapped after the tracer
        tracer.uninstall()
        (out / "ticks.json").write_text(json.dumps(tracer.ticks.summary() | {
            "log_failures": tracer.log_failures}, indent=2) + "\n", encoding="utf-8")
        log.close()
        if recorder is not None:
            import shutil
            for name in ("app_events.jsonl", "ticks.json", "manifest.json"):
                if (out / name).exists():
                    shutil.copy2(out / name, session / name)
        mf.finish(path, "COMPLETED" if code == 0 else "INCOMPLETE", evidence_paths=["app_events.jsonl", "ticks.json"],
                  notes=[f"loopy_app exit {code}"])
    return out, code


# ----- attended analysis: clocks, audible starts, stops, motions --------------

def fit_line(xs: list[float], ys: list[float]) -> tuple[float, float, float | None]:
    """y = a + b*x by least squares; residual RMS only when there are more than two points."""
    n = len(xs)
    if n < 2:
        raise ValueError("need at least two markers")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("markers must be at distinct times")
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
    a = my - b * mx
    residual = None if n == 2 else math.sqrt(sum((y - a - b * x) ** 2 for x, y in zip(xs, ys, strict=True)) / (n - 2))
    return a, b, residual


def calibrate(*, events_path: Path, recording: Path, video: Path | None, labels: Path | None,
              runs_root: Path | None = None, clap_window_s: float = 30.0, match_window_ms: float = 1500.0) -> Path:
    """Offsets between logged host events and physical events, with an uncertainty budget.

    recording: stem of a capture.py WAV + JSON sidecar (host-clocked).
    video: operator JSON {"fps": 60, "markers": [{"name": "clap_start", "frame": n}, ...],
           "motion_onsets": [{"proposal_id": "...", "frame": n}, ...]} (frames read in any video tool).
    labels: optional Audacity label file; labels starting with "interrupt" mark human interrupt onsets.
    """
    from . import audio_analysis as aa
    from . import capture

    out = run_dir("E00", "calibrate", runs_root)
    path = mf.write(out / "manifest.json", mf.build("E00", out.name, split="attended_calibration", attended=True,
                                                    evidence_paths=[str(events_path), str(recording)]))
    sidecar = json.loads(Path(str(recording) + ".json").read_text(encoding="utf-8"))
    x, rate = aa.load_wav(Path(str(recording) + ".wav"))
    duration = len(x) / rate
    onsets_s = aa.onsets(x, rate)
    offsets_s = aa.offsets(x, rate)
    host = lambda s: capture.sample_to_host_ms(sidecar, s)  # noqa: E731
    onset_unc = float(getattr(aa, "ONSET_UNCERTAINTY_MS", 10.0))
    # One capture-clock term: a measured acoustic calibration if the sidecar has one, else the recorder's
    # own bound (requested Pulse latency + fit residual), which covers buffering only.
    calibrated = capture.timing_uncertainty_ms(sidecar)
    capture_term = calibrated if calibrated is not None else float(
        sidecar.get("capture_latency_bound_ms") or (sidecar.get("latency_ms") or 0) + (sidecar.get("fit_residual_p95_ms") or 0))
    budget = {"onset_detection_ms": onset_unc,
              ("capture_calibrated_ms" if calibrated is not None else "capture_latency_bound_ms"): round(capture_term, 3)}
    rows = read_events(events_path)
    notes: list[str] = []
    result: dict = {"recording_seconds": round(duration, 2), "onsets_detected": len(onsets_s), "budget_ms": budget,
                    "notes": notes}

    # Video clock: claps heard by the host-clocked recorder and seen on video.
    if video is not None:
        spec = json.loads(Path(video).read_text(encoding="utf-8"))
        fps = float(spec["fps"])
        start = [o for o in onsets_s if o <= clap_window_s]
        end = [o for o in onsets_s if o >= duration - clap_window_s]
        markers = spec.get("markers", [])
        if len(markers) >= 2 and start and end:
            heard = [host(start[0]), host(end[-1])] + [host(o) for o in spec.get("extra_marker_onsets_s", [])]
            frames = [m["frame"] / fps * 1000 for m in markers[:len(heard)]]
            a, b, residual = fit_line(frames, heard[:len(frames)])
            budget["video_frame_quantization_ms"] = round(1000 / fps / 2, 3)
            if residual is None:
                notes.append("two markers (start/end, as the card asks): drift is fitted exactly and no residual "
                             "can be estimated; add a mid-session clap to measure one")
            else:
                budget["video_fit_residual_ms"] = round(residual, 3)
            result["video_to_host"] = {"offset_ms": round(a, 3), "slope": b, "drift_ppm": round((b - 1) * 1e6, 1),
                                       "markers": len(frames)}
            motions = {e["proposal_id"]: e for e in rows if e["event_type"] == "motion_command"}
            result["motions"] = []
            for onset in spec.get("motion_onsets", []):
                cmd = motions.get(onset["proposal_id"])
                physical = a + b * onset["frame"] / fps * 1000
                result["motions"].append({"proposal_id": onset["proposal_id"], "physical_onset_host_ms": round(
                    physical, 1), "command_to_motion_ms": None if cmd is None else round(physical - cmd["t_ms"], 1)})
        else:
            result["video_to_host"] = {"error": "need clap markers on video and claps in the recording windows"}

    # Audible starts: first predicted audible sample of each utterance vs the heard onset.
    firsts: dict[str, dict] = {}
    for e in rows:
        if e["event_type"] == "sdk_enqueue" and e["episode_id"] not in firsts:
            firsts[e["episode_id"]] = e
    heard_ms = [host(o) for o in onsets_s]
    result["audible_starts"] = []
    for utterance, e in firsts.items():
        predicted = e["payload"]["predicted_audible_ms"]
        near = [h for h in heard_ms if predicted - match_window_ms / 3 <= h <= predicted + match_window_ms]
        result["audible_starts"].append({"utterance": utterance, "predicted_ms": predicted,
                                         "heard_ms": None if not near else round(near[0], 1),
                                         "heard_minus_predicted_ms": None if not near else round(near[0] - predicted, 1)})
    # Stops: host stop request (and human onset if labelled) vs the heard offset.
    ended_ms = [host(o) for o in offsets_s]
    human = [host(s) for s, _, label in (aa.read_audacity_labels(labels) if labels else [])
             if label.lower().startswith("interrupt")]
    result["stops"] = []
    for e in rows:
        if e["event_type"] != "stop_requested":
            continue
        after = [h for h in ended_ms if h >= e["t_ms"] - 50 and h <= e["t_ms"] + 3000]
        onset = max((h for h in human if h <= e["t_ms"]), default=None)
        heard_end = after[0] if after else None
        result["stops"].append({"stop_requested_ms": e["t_ms"], "heard_offset_ms": heard_end,
                                "detection_to_stop_ms": None if heard_end is None else round(heard_end - e["t_ms"], 1),
                                "human_onset_ms": onset, "stop_tail_ms": None if heard_end is None or onset is None
                                else round(heard_end - onset, 1), "missed": heard_end is None})
    total = math.sqrt(sum(v * v for v in budget.values()))
    offsets_list = [s["heard_minus_predicted_ms"] for s in result["audible_starts"]
                    if s["heard_minus_predicted_ms"] is not None]
    result["gates"] = {
        "alignment_uncertainty_ms": round(total, 1),
        "uncertainty_within_50ms": total <= UNCERTAINTY_GATE_MS,
        "audible_start_offset_mean_ms": None if not offsets_list else round(sum(offsets_list) / len(offsets_list), 1),
        "audible_start_offset_sd_ms": None if len(offsets_list) < 2 else round(
            math.sqrt(sum((o - sum(offsets_list) / len(offsets_list)) ** 2 for o in offsets_list)
                      / (len(offsets_list) - 1)), 1),
        "audible_starts_matched": f"{len(offsets_list)}/{len(result['audible_starts'])}",
        "missed_stops": sum(s["missed"] for s in result["stops"]),
        "event_join": join_report(rows)["terminals"],
    }
    physical_ok = result["gates"]["uncertainty_within_50ms"]
    (out / "calibration.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(reporting.seed("E00", out.name, "RUN (attended calibration)" if physical_ok else
                                                  "BLOCKED for physical synchrony (uncertainty budget)", {},
                                                  [f"- {k}: {v}" for k, v in result["gates"].items()]),
                                   encoding="utf-8")
    mf.finish(path, "COMPLETED" if physical_ok else "BLOCKED",
              clock_calibration={"host_clock": "monotonic", "external_offset_ms": (result.get("video_to_host") or {})
                                 .get("offset_ms"), "uncertainty_ms": round(total, 1)})
    return out


# ----- CLI -------------------------------------------------------------------

def add_parser(sub) -> None:
    p = sub.add_parser("e00", help="measurement baseline: offline rehearsal, replay, models, app trace, calibration",
                       description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    o = steps.add_parser("offline", help="app preview + synthetic robust-runtime rehearsal (offline)")
    o.add_argument("--behavior", action="store_true", help="also rehearse with the behavior controller")
    o.add_argument("--runs-root", type=Path)
    o.set_defaults(func=lambda a: print(offline(runs_root=a.runs_root, behavior=a.behavior)) or 0)
    r = steps.add_parser("replay", help="ten scripted events through a no-op adapter and real admission (offline)")
    r.add_argument("--runs-root", type=Path)
    r.set_defaults(func=_cmd_replay)
    m = steps.add_parser("models", help="provider availability with synthetic text (calls paid APIs whose keys exist)")
    m.add_argument("--provider", dest="arms", action="append", help=f"repeatable; default {', '.join(DEFAULT_ARMS)}")
    m.add_argument("--cerebras-model", action="append", default=[], help="exact Cerebras model id(s) to probe, each with its reasoning effort: <id>@none|low|medium|high")
    m.add_argument("--no-gemini", action="store_true")
    m.add_argument("--qwen-url", default="http://127.0.0.1:8080")
    m.add_argument("--runs-root", type=Path)
    m.set_defaults(func=_cmd_models)
    t = steps.add_parser("app-trace", help="ATTENDED with --run: the unchanged app plus timestamp hooks",
                         description="Everything after -- goes to loopy_app. Without --run it only previews.")
    t.add_argument("--include-text", action=argparse.BooleanOptionalAction, default=True,
                   help="record transcript text in app_events (default on: record-everything policy)")
    t.add_argument("--record", action=argparse.BooleanOptionalAction, default=True,
                   help="record every stream to a session folder under ~/loopy-data/sessions (default on)")
    t.add_argument("--session-dir", type=Path, help="session folder to record into (default: new stamped folder)")
    t.add_argument("--session-label", default="app-trace", help="suffix of the stamped session folder name")
    t.add_argument("--late-tick-ms", type=float, default=30.0)
    t.add_argument("--runs-root", type=Path)
    t.add_argument("app_args", nargs=argparse.REMAINDER)
    t.set_defaults(func=_cmd_trace)
    c = steps.add_parser("calibrate", help="attended analysis: recording + video markers vs app trace")
    c.add_argument("--events", type=Path, required=True, help="app_events.jsonl from app-trace")
    c.add_argument("--recording", type=Path, required=True, help="capture.py stem (without .wav/.json)")
    c.add_argument("--video", type=Path, help="video marker JSON (fps, clap frames, motion onset frames)")
    c.add_argument("--labels", type=Path, help="Audacity labels; 'interrupt…' labels mark human onsets")
    c.add_argument("--runs-root", type=Path)
    c.set_defaults(func=lambda a: print(calibrate(events_path=a.events, recording=a.recording, video=a.video,
                                                  labels=a.labels, runs_root=a.runs_root)) or 0)
    rec = steps.add_parser("record", help="ATTENDED: host-clocked microphone recording until Ctrl-C")
    rec.add_argument("stem", type=Path, help="output path without extension")
    rec.add_argument("--source", help="Pulse source, e.g. RDPSource under WSLg (see research/wsl-microphone.md)")
    rec.add_argument("--apply", action="store_true", help="actually record; otherwise print the plan")
    rec.add_argument("--max-seconds", type=float, default=4 * 3600.0, help="hard cap on recording length")
    rec.set_defaults(func=_cmd_record)


async def _cmd_replay(args) -> int:
    out = await replay(runs_root=args.runs_root)
    print(out)
    print(json.dumps(json.loads((out / "replay.json").read_text())["checks"], indent=2))
    return 0


async def _cmd_models(args) -> int:
    arms = list(args.arms or DEFAULT_ARMS) + [f"cerebras:{m}" for m in args.cerebras_model]
    await models(arms, runs_root=args.runs_root, gemini=not args.no_gemini, qwen_url=args.qwen_url)
    return 0


def _cmd_trace(args) -> int:
    app_args = [a for a in args.app_args if a != "--"]
    out, code = app_trace(app_args, runs_root=args.runs_root, include_text=args.include_text,
                          late_tick_ms=args.late_tick_ms, record=args.record, session=args.session_dir,
                          label=args.session_label)
    print(f"trace written to {out}")
    return code


def _cmd_record(args) -> int:
    from .capture import HostClockedRecorder
    plan = {"stem": str(args.stem), "source": args.source, "rate": 24000,
            "writes": [f"{args.stem}.wav", f"{args.stem}.json"], "network": "none"}
    if not args.apply:
        print(json.dumps({"plan": plan, "note": "pass --apply to record; Ctrl-C stops"}, indent=2))
        return 0
    import signal

    def _stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)  # a launcher's SIGTERM still finalizes the WAV and sidecar
    recorder = HostClockedRecorder(args.source, max_seconds=args.max_seconds)
    recorder.start(args.stem)
    print("recording; clap once now, run the session, clap again, then Ctrl-C", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    print(json.dumps(recorder.stop(), indent=2))
    return 0
