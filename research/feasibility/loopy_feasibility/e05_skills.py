"""E05 · can a small intelligent skill repertoire feel alive? (kit/experiments/E05-expressive-skills.md)

Arm A is the current tool path: each primitive fired as an isolated Live
robot_motion/robot_express call (Effect with Source.PRIMARY into
RuntimeOutputs.motion), with no purpose, feedback or cancellation. Arm B is
skills.Orchestrator: the same primitives chosen from an explicit purpose, the
current target and speaking/listening/interruption feedback, with start,
cancel and complete semantics. Both go through the same admission path into
the one Motion writer.

Steps: ``cards`` prints the skill cards. ``simulate`` drives the real Motion
(``step(now, dt)``; no robot, SDK connection, audio or network) with the real
Supervisor and RuntimeOutputs through the 12 paired scenes for both arms and
checks the commanded pose traces. ``blind`` writes counterbalanced rater
sheets for recorded scene pairs; ``score`` unblinds, runs the kit's paired-
rating scorer and the absolute gate. ``cue-sheet`` prints the attended
recording plan; the attended recording itself is manual (experiments/E05.md).
"""
from __future__ import annotations

import asyncio
import json
import math
from collections import Counter
from pathlib import Path

from . import manifest as mf
from . import ratings, reporting, skills
from .events import EventLog
from .paths import FIXTURES, repo_imports, run_dir

repo_imports()
from loopy.motion.body import BodyState  # noqa: E402
from loopy.motion.expression import SLEW  # noqa: E402
from loopy.motion.motion import Motion  # noqa: E402
from loopy.motion.outputs import RuntimeOutputs  # noqa: E402
from loopy.runtime.runtime import Channel, Effect, Source, State, Supervisor  # noqa: E402

SCENES = FIXTURES / "e05_scenes.json"
DT = 0.02                  # the writer's 50 Hz tick
SPEECH_LEAD_S = 1.6        # accepted playback reserve: speech is admitted this long before it is audible
WARMUP_AWAKE_S = 2.5       # after waking, let the composer's boot (rest) pose finish before t = 0
ANGLES = ("roll", "pitch", "yaw", "body")
GATES = {"paired_improvement": "METHODS.md: candidate preferred in >=70% of >=10 non-tied scenes, mean "
                               "naturalness gain >=0.5, no other mean drop >0.25",
         "candidate_median_appropriateness_min": 4, "candidate_median_coherence_min": 4,
         "path_ownership_conflicts": 0, "scenes_min": 12, "independent_raters_per_scene_min": 2}
# Proposed screening flags, not gates. They point raters at clips; they do not score them.
MOVING_DEG_S = 2.0          # head counts as moving above this commanded angular speed
EXCESS_MOVING_FRACTION = 0.6
EXCESS_STARTS_PER_10S = 3.0
REPEAT_WINDOW_S = 8.0       # loopy_behavior's repeat_after for local performances
SATURATION = 0.95           # commanded speed at the SLEW ceiling means the writer clipped the path
CANCEL_WINDOW_S = 2.5       # a cancellation is graceful if nothing abrupt happens this long after it
MOVING_KINDS = ("beat", "look", "pose", "special", "take", "paused")


def load_scenes(path: Path = SCENES) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    scenes = data["scenes"]
    for s in scenes:
        missing = {"id", "duration_s", "human_voiced", "robot_voiced", "interrupts", "target", "arm_a", "arm_b",
                   "forbidden"} - set(s)
        if missing:
            raise ValueError(f"{s.get('id')}: missing {sorted(missing)}")
        for call in s["arm_b"]:
            if call["purpose"] not in skills.CARDS:
                raise ValueError(f"{s['id']}: unknown purpose {call['purpose']}")
        for call in s["arm_a"]:
            if call["tool"] not in ("robot_motion", "robot_express"):
                raise ValueError(f"{s['id']}: unknown tool {call['tool']}")
    if len({s["id"] for s in scenes}) != len(scenes):
        raise ValueError("duplicate scene ids")
    return scenes


def target_at(scene: dict, t: float) -> tuple[float | None, bool]:
    yaw, fresh = None, False
    for at, y, f in scene["target"]:
        if at <= t + 1e-9:
            yaw, fresh = y, bool(f)
    return yaw, fresh


class _Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


class _SilentProvider:
    async def open(self):
        return None

    async def run(self):
        await asyncio.Future()

    async def close(self):
        return None


class _SilentSpeaker:
    """RuntimeOutputs' speaker consumer without PCM. Interruption clears the audible
    envelope the way AudioBridge.request_interrupt does; nothing else is modelled."""

    def __init__(self, motion):
        self.motion = motion
        self.effect_permitted = self.sound_permitted = self.sound_idle = None
        self.has_pending_speech = False

    def request_interrupt(self):
        self.motion.expression.interrupt()
        self.motion.expression.clear_playback()

    def revoke_invalid_effects(self):
        return None

    async def finish_flush(self):
        return None


class _Admissions:
    """Records every Effect offered to RuntimeOutputs.motion, then passes it through unchanged."""

    def __init__(self, outputs, supervisor, clock, t0):
        self.outputs, self.supervisor, self.clock, self.t0 = outputs, supervisor, clock, t0
        self.rows: list[dict] = []

    def motion(self, effect, *, value=15.0, intensity=1.0) -> str:
        current = effect.scope == self.supervisor.snapshot.scope
        result = self.outputs.motion(effect, value=value, intensity=intensity)
        self.rows.append({"t": round(self.clock() - self.t0, 3), "id": effect.id, "name": effect.value,
                          "source": str(effect.source), "scope_current": current, "result": result,
                          "accepted": result.startswith(skills.ACCEPTED)})
        return result


def driver(motion, t0: float) -> str:
    """What produced this tick's head command (read-only view of writer/composer state)."""
    if motion.body.state != BodyState.AWAKE:
        return "body"
    if motion._braking:
        return "brake"
    if motion.paused:
        return "paused"
    if motion.take is not None:
        return "take"
    owner = motion.expression._head_owner
    if owner is None:
        return "none"
    kind, ident = owner
    if kind == "beat":
        return f"beat:{ident.gesture.name}@{ident.start - t0:.2f}"
    if kind == "look":
        return f"look@{ident - t0:.2f}"
    if kind == "pose":
        return f"pose:{motion.expression.player.name}@{ident - t0:.2f}"
    if kind == "special":
        return f"special:{ident[0]}@{ident[1] - t0:.2f}"
    return kind


async def simulate_scene(scene: dict, arm: str, *, source: Source = Source.PRIMARY, dt: float = DT) -> dict:
    """One scene, one arm, fresh runtime. Commanded trajectories only; Motion.run/SDK never called."""
    if arm not in ("A", "B"):
        raise ValueError("arm must be A or B")
    motion = Motion(track=False, sway=False, clips_under_speech=False, libraries={})
    motion.expression.ease.note_known()   # a familiar person, as in the paired scenes
    clock = _Clock(motion.now)
    supervisor = Supervisor(_SilentProvider, clock=clock)
    outputs = RuntimeOutputs(supervisor, _SilentSpeaker(motion), motion)
    watcher = asyncio.create_task(outputs.watch())
    try:
        supervisor.wake()
        await supervisor.wait_for(lambda s: s.state == State.ENGAGED, timeout=5)
        for _ in range(20):
            await asyncio.sleep(0)
            if motion.body.state != BodyState.HELD:
                break
        awake_at = None
        for _ in range(int(20 / dt)):   # lift, unfurl, then the composer's boot pose, before the scene clock
            clock.t += dt
            motion.step(clock.t, dt)
            if motion.body.state == BodyState.AWAKE and awake_at is None:
                awake_at = clock.t
            if (awake_at is not None and clock.t - awake_at >= WARMUP_AWAKE_S
                    and motion.expression.player.settled(clock.t) and motion.expression.head_is_still):
                break
        else:
            raise RuntimeError("simulated body did not wake and settle")
        t0 = clock.t
        env = motion.expression.env
        admissions = _Admissions(outputs, supervisor, clock, t0)
        orchestrator = (skills.Orchestrator(admissions, supervisor, motion, source=source, prefix=f"{scene['id']}-B")
                        if arm == "B" else None)
        starts, revoked, rows, scopes = [], [], [], [(0.0, supervisor.snapshot.scope)]

        def on_start(effect, at):
            starts.append({"t": round(at - t0, 3), "id": effect.id, "name": effect.value,
                           "source": str(effect.source)})
            if orchestrator is not None:
                orchestrator.started(effect, at)
        motion.performance_listener = on_start
        speech = sorted(scene["robot_voiced"])
        admitted = [False] * len(speech)
        interrupts = sorted(scene["interrupts"])
        calls = sorted(scene["arm_a"] if arm == "A" else scene["arm_b"], key=lambda c: c["at"])
        done_interrupts, next_call, n = 0, 0, 0

        def scope_at(t):
            return [s for at, s in scopes if at <= t + 1e-9][-1]

        for i in range(int(round(scene["duration_s"] / dt)) + 1):
            t = round(i * dt, 6)
            clock.t = t0 + t
            for k, (start, end) in enumerate(speech):
                if not admitted[k] and t >= start - SPEECH_LEAD_S - 1e-9:
                    env.note_voiced(t0 + start, end - start)
                    admitted[k] = True
            if any(a <= t < b for a, b in scene["human_voiced"]):
                env.note_input_transcript(clock.t)
            while done_interrupts < len(interrupts) and t >= interrupts[done_interrupts] - 1e-9:
                receipt = supervisor.interrupt()
                revoked.append({"t": t, "accepted": receipt.accepted, "scope": str(supervisor.snapshot.scope)})
                done_interrupts += 1
            if supervisor.snapshot.scope != scopes[-1][1]:
                scopes.append((t, supervisor.snapshot.scope))
            while next_call < len(calls) and t >= calls[next_call]["at"] - 1e-9:
                call = calls[next_call]
                next_call += 1
                scope = scope_at(call.get("issued_at", t))
                if arm == "A":
                    n += 1
                    effect = Effect(f"{scene['id']}-A-{n}", scope, Source.PRIMARY, Channel.MOTION, call["name"],
                                    clock.t + 5)
                    if call["tool"] == "robot_motion":
                        admissions.motion(effect, value=float(call.get("value", 15.0)), intensity=1.0)
                    else:
                        admissions.motion(effect, value=15.0, intensity=float(call.get("intensity", 1.0)))
                else:
                    orchestrator.request(call["purpose"], clock.t, stance=call.get("stance"),
                                         scope=scope if "issued_at" in call else None)
            if orchestrator is not None:
                yaw, fresh = target_at(scene, t)
                orchestrator.tick(skills.Feedback(clock.t, env.is_speaking(clock.t), env.is_listening(clock.t),
                                                  yaw, fresh))
            pose = motion.step(clock.t, dt)
            row = {"t": t, **{f: round(getattr(pose, f), 4) for f in ("roll", "pitch", "yaw", "body", "right",
                                                                         "left")},
                   **{f: round(getattr(pose, f), 6) for f in ("x", "y", "z")},
                   "driver": driver(motion, t0), "speaking": env.is_speaking(clock.t),
                   "listening": env.is_listening(clock.t)}
            if orchestrator is not None:
                row["skill"] = orchestrator.active.skill if orchestrator.active else None
            rows.append(row)
        outcomes = []
        if orchestrator is not None:
            orchestrator.finish(clock.t)
            outcomes = [{**o, **{k: None if o[k] is None else round(o[k] - t0, 3)
                                 for k in ("requested_at", "started_at", "cancel_at", "ended_at")}}
                        for o in orchestrator.outcomes]
        return {"scene_id": scene["id"], "arm": arm, "source": str(source if arm == "B" else Source.PRIMARY),
                "rows": rows, "starts": starts, "admissions": admissions.rows, "outcomes": outcomes,
                "interrupts": revoked}
    finally:
        await supervisor.aclose()
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


def _kind(path: str) -> str:
    return path.split("@")[0].split(":")[0]


def analyze(scene: dict, sim: dict, dt: float = DT) -> dict:
    """Ownership, envelope and meaning checks on one simulated trace."""
    rows = sim["rows"]
    vel = [dict.fromkeys(ANGLES, 0.0)] + [{f: (b[f] - a[f]) / dt for f in ANGLES}
                                          for a, b in zip(rows, rows[1:], strict=False)]
    speed = [math.sqrt(v["roll"] ** 2 + v["pitch"] ** 2 + v["yaw"] ** 2) for v in vel]
    moving = [s > MOVING_DEG_S or abs(v["body"]) > MOVING_DEG_S for s, v in zip(speed, vel, strict=True)]
    conflicts, abrupt, paths, replans = [], [], [], 0
    saturated_before = over_before = False
    for i in range(1, len(rows)):
        prev, cur, t = rows[i - 1]["driver"], rows[i]["driver"], rows[i]["t"]
        if cur != prev and _kind(cur) in MOVING_KINDS:
            paths.append({"t": t, "path": cur})
            if _kind(prev) in MOVING_KINDS and speed[i - 1] > skills.STILL_DEG_S:
                if _kind(prev) == _kind(cur) == "look":
                    replans += 1   # LookAway's own velocity-continuous return replan
                else:
                    conflicts.append({"t": t, "from": prev, "to": cur, "speed_deg_s": round(speed[i - 1], 2)})
        saturated = [f for f in ANGLES if abs(vel[i][f]) >= SATURATION * SLEW[f]]
        if saturated and not saturated_before:
            abrupt.append({"t": t, "kind": "slew_ceiling", "fields": saturated, "driver": cur})
        saturated_before = bool(saturated)
        over = [f for f in ANGLES if cur == "brake" and i > 1
                and abs(vel[i][f] - vel[i - 1][f]) / dt > Motion.BRAKE[f] * 1.05 + 1e-6]
        if over and not over_before:
            abrupt.append({"t": t, "kind": "brake_envelope", "fields": over, "driver": cur})
        over_before = bool(over)
    starts = sim["starts"]
    by_name: dict[str, list[float]] = {}
    for s in starts:
        by_name.setdefault(s["name"], []).append(s["t"])
    repeated = [{"name": name, "t": b, "after_s": round(b - a, 2)} for name, ts in by_name.items()
                for a, b in zip(ts, ts[1:], strict=False) if b - a < REPEAT_WINDOW_S]
    wrong = [{"t": s["t"], "name": s["name"], "meaning": f["meaning"]} for f in scene["forbidden"] for s in starts
             if s["name"] in f["names"] and f["from"] <= s["t"] <= f["to"]]
    shared = 0
    for s in starts:
        yaw, fresh = target_at(scene, s["t"])
        if s["name"] in ("look_left", "look_right") and fresh and yaw is not None and (
                (yaw >= 0) == (s["name"] == "look_left")):
            shared += 1
    duration = rows[-1]["t"] or 1.0
    moving_fraction = sum(moving) / len(rows)
    starts_per_10s = 10 * len(paths) / duration
    accepted = [a for a in sim["admissions"] if a["accepted"]]
    cancelled = [o for o in sim["outcomes"] if o["status"] == "cancelled"]
    graceful = sum(not any(start <= a["t"] <= start + CANCEL_WINDOW_S for a in abrupt)
                   for start in ((o["cancel_at"] if o.get("cancel_at") is not None else o["ended_at"])
                                 for o in cancelled))
    return {
        "scene_id": scene["id"], "arm": sim["arm"], "source": sim["source"],
        "path_ownership_conflicts": len(conflicts), "conflicts": conflicts, "look_replans": replans,
        "abrupt_changes": len(abrupt), "abrupt": abrupt,
        "moving_fraction": round(moving_fraction, 3), "path_starts": len(paths),
        "path_deg": round(sum(sum(abs(v[f]) * dt for f in ANGLES) for v in vel), 2),
        "peak_speed_deg_s": round(max(speed), 2),
        "excessive_activity": moving_fraction > EXCESS_MOVING_FRACTION or starts_per_10s > EXCESS_STARTS_PER_10S,
        "repeated_gestures": repeated, "wrong_meaning": wrong, "shared_attention_looks": shared,
        "primitives_started": [s["name"] for s in starts],
        "admitted": len(accepted), "refused": len(sim["admissions"]) - len(accepted),
        "stale_admitted": sum(not a["scope_current"] for a in accepted),
        "stale_refused": sum(not a["scope_current"] and not a["accepted"] for a in sim["admissions"]),
        "skills": dict(Counter(o["status"] for o in sim["outcomes"])), "graceful_cancellations": graceful,
    }


def summarize(results: list[dict]) -> dict:
    totals = {}
    for arm in ("A", "B"):
        rs = [r for r in results if r["arm"] == arm]
        skill_counts = Counter()
        for r in rs:
            skill_counts.update(r["skills"])
        skill_counts["cancelled_gracefully"] = sum(r["graceful_cancellations"] for r in rs)
        totals[arm] = {"scenes": len(rs), "path_ownership_conflicts": sum(r["path_ownership_conflicts"] for r in rs),
                       "abrupt_changes": sum(r["abrupt_changes"] for r in rs),
                       "excessive_activity_scenes": sum(r["excessive_activity"] for r in rs),
                       "repeated_gestures": sum(len(r["repeated_gestures"]) for r in rs),
                       "wrong_meaning": sum(len(r["wrong_meaning"]) for r in rs),
                       "shared_attention_looks": sum(r["shared_attention_looks"] for r in rs),
                       "stale_admitted": sum(r["stale_admitted"] for r in rs),
                       "stale_refused": sum(r["stale_refused"] for r in rs),
                       "skills": dict(skill_counts)}
    b = totals["B"]
    return {"totals": totals, "gate_checks": {
        "arm_B_path_ownership_conflicts_zero": b["path_ownership_conflicts"] == 0 and b["scenes"] > 0,
        "no_stale_effect_admitted": all(totals[a]["stale_admitted"] == 0 for a in totals)},
        "flags_are_not_gates": {"moving_deg_s": MOVING_DEG_S, "excess_moving_fraction": EXCESS_MOVING_FRACTION,
                                "excess_path_starts_per_10s": EXCESS_STARTS_PER_10S,
                                "repeat_window_s": REPEAT_WINDOW_S, "slew_ceiling_fraction": SATURATION,
                                "brake_deg_s2": Motion.BRAKE["yaw"]},
        "scenes": results}


def _scene_table(results: list[dict]) -> list[str]:
    lines = ["| Scene | Arm | Conflicts | Abrupt | Moving % | Path starts | Wrong meaning | Repeated | Skills |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        skills_text = ", ".join(f"{k} {v}" for k, v in sorted(r["skills"].items())) or "—"
        wrong = "; ".join(f"{w['name']}@{w['t']}s" for w in r["wrong_meaning"]) or "—"
        lines.append(f"| {r['scene_id']} | {r['arm']} | {r['path_ownership_conflicts']} | {r['abrupt_changes']} | "
                     f"{100 * r['moving_fraction']:.0f} | {r['path_starts']} | {wrong} | "
                     f"{len(r['repeated_gestures'])} | {skills_text} |")
    return lines


async def simulate(scenes_path: Path = SCENES, *, runs_root: Path | None = None, label: str = "simulate",
                   source: str = "primary") -> Path:
    scenes = load_scenes(scenes_path)
    arm_b_source = {"primary": Source.PRIMARY, "local": Source.LOCAL_BEHAVIOR}[source]
    out = run_dir("E05", label, runs_root)
    run_id = out.name
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E05", run_id, split="synthetic screen (kit evidence level 3)", unique_episode_count=len(scenes),
        repetitions_per_episode=1, modality="scripted speech/target timing; commanded poses only",
        case_set_hash=mf.sha256_file(scenes_path), frozen_gates=GATES, provider=None,
        input_data_scope="fixtures/e05_scenes.json; no audio, video, robot, network or credentials",
        notes=[f"arm B Effect source: {arm_b_source}", "Motion.step driven offline at 50 Hz; Motion.run never "
               "called", "speech admitted 1.6 s before audible; queues/reserve untouched"]))
    results, outcomes = [], []
    (out / "traces").mkdir()
    with EventLog(out / "events.jsonl", run_id, clock_id="scene_clock_ms") as log:
        for arm in ("A", "B"):
            with (out / "traces" / f"{arm}.jsonl").open("w", encoding="utf-8") as trace:
                for scene in scenes:
                    sim = await simulate_scene(scene, arm, source=arm_b_source)
                    episode = f"{scene['id']}/{arm}"
                    trace.writelines(json.dumps({"scene_id": scene["id"], **r}) + "\n" for r in sim["rows"])
                    for a in sim["admissions"]:
                        log.emit("admission", episode_id=episode, t_ms=a["t"] * 1000, proposal_id=a["id"],
                                 admitted=a["accepted"], reason=a["result"], primitive=a["name"],
                                 scope_current=a["scope_current"], source=a["source"])
                    for s in sim["starts"]:
                        log.emit("motion_onset", episode_id=episode, t_ms=s["t"] * 1000, proposal_id=s["id"],
                                 primitive=s["name"], note="writer began the Effect (commanded, not measured)")
                    for r in sim["interrupts"]:
                        log.emit("generation_revoked", episode_id=episode, t_ms=r["t"] * 1000, **r)
                    for o in sim["outcomes"]:
                        log.emit("note", episode_id=episode, t_ms=(o["ended_at"] or 0) * 1000, skill_outcome=o)
                        outcomes.append({"scene_id": scene["id"], **o})
                    results.append(analyze(scene, sim))
    summary = summarize(results)
    (out / "score.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    table = _scene_table(results)
    totals = summary["totals"]
    lines = [f"- Offline simulation of {len(scenes)} scenes x 2 arms; commanded trajectories, not physical motion.",
             f"- Arm B Effect source: {arm_b_source}. Path-ownership conflicts: A {totals['A']['path_ownership_conflicts']}, "
             f"B {totals['B']['path_ownership_conflicts']} (gate for B: 0 -> "
             f"{'pass' if summary['gate_checks']['arm_B_path_ownership_conflicts_zero'] else 'FAIL'}).",
             f"- Stale effects admitted: A {totals['A']['stale_admitted']}, B {totals['B']['stale_admitted']}; "
             f"stale refused: A {totals['A']['stale_refused']}, B {totals['B']['stale_refused']}.",
             f"- Arm B skills: {totals['B']['skills']} (completion and graceful cancellation are separate outcomes).",
             f"- Flags (not gates): abrupt A {totals['A']['abrupt_changes']} / B {totals['B']['abrupt_changes']}; "
             f"wrong meaning A {totals['A']['wrong_meaning']} / B {totals['B']['wrong_meaning']}; excessive-activity "
             f"scenes A {totals['A']['excessive_activity_scenes']} / B {totals['B']['excessive_activity_scenes']}; "
             f"repeated A {totals['A']['repeated_gestures']} / B {totals['B']['repeated_gestures']}.",
             "- Arm A tool calls are fixture assumptions, not observed Live behaviour. No ratings exist yet; no verdict.",
             "", *table]
    report = reporting.seed("E05", run_id, "OFFLINE SCREEN (simulation) — attended ratings NOT RUN", {
        "Architecture role being tested": "closed-loop skill orchestration (arm B) vs isolated tool clips (arm A)",
        "What observation would disqualify it": "any arm B path-ownership conflict; B not preferred under the "
                                                "paired gate; candidate median appropriateness/coherence < 4",
        "Gate values frozen before confirmation": json.dumps(GATES),
        "Run manifest path/hash": f"manifest.json (scenes sha256 {mf.sha256_file(scenes_path)[:12]})",
        "Exact baseline/candidate configuration": f"A: PRIMARY tool Effects; B: skills.Orchestrator ({arm_b_source})",
        "Independent scene count; repetitions separately": f"{len(scenes)} scripted scenes; 1 simulation each",
        "Input modalities and evidence availability": "scripted timing only; no audio/video",
        "Randomization/counterbalance": "not applicable offline; see the blind step for rated clips",
        "Training/development/confirmation separation": "synthetic screen; fresh scenes needed for confirmation",
    }, lines)
    (out / "report.md").write_text(report, encoding="utf-8")
    (out / "skills.jsonl").write_text("".join(json.dumps(o) + "\n" for o in outcomes), encoding="utf-8")
    mf.finish(manifest_path, "COMPLETED", evidence_paths=sorted(p.name for p in out.iterdir()),
              notes=[*json.loads(manifest_path.read_text())["notes"],
                     f"path conflicts A={totals['A']['path_ownership_conflicts']} "
                     f"B={totals['B']['path_ownership_conflicts']}"])
    return out


def _spans(spans) -> str:
    return ", ".join(f"{a:g}-{b:g} s" for a, b in spans) or "none"


def cue_sheet(scenes: list[dict]) -> str:
    """Operator plan for recording each scene pair; printing it moves nothing."""
    lines = ["# E05 attended recording cue sheet (preview)", "",
             "Same pre-recorded speech per scene for both arms, played through the app's speaker path with the "
             "accepted playback reserve (--playback-reserve-ms), 3 s queues and 2.5 s cap. Record video (60 fps preferred) and the "
             "app's motion log for each arm. Arm A = current tool path; arm B = skill orchestrator. Name clips "
             "only after `e05 blind` assigns X/Y. See experiments/E05.md.", ""]
    for s in scenes:
        target = "; ".join(f"from {at:g} s " + ("none" if yaw is None else f"{yaw:+g} deg") + ("" if fresh else
                           " (stale)") for at, yaw, fresh in s["target"])
        arm_a = "; ".join(f"{c['at']:g} s {c['tool']} {c['name']} "
                          + (f"{c.get('value', 15):g}" if c["tool"] == "robot_motion" else f"{c.get('intensity', 1):g}")
                          + (f" (issued in the generation of {c['issued_at']:g} s)" if "issued_at" in c else "")
                          for c in s["arm_a"]) or "no call"
        arm_b = "; ".join(f"{c['at']:g} s {c['purpose']}" + (f" (stance {c['stance']})" if "stance" in c else "")
                          + (f" (issued at {c['issued_at']:g} s)" if "issued_at" in c else "") for c in s["arm_b"])
        lines += [f"## {s['id']} · {s['script']}", "",
                  f"- Desired interpretation (annotated before running): {s['interpretation']}",
                  f"- Person voices: {_spans(s['human_voiced'])}; Loopy audible: {_spans(s['robot_voiced'])}; "
                  f"barge-in: {', '.join(f'{t:g} s' for t in s['interrupts']) or 'none'}",
                  f"- Target: {target}", f"- Arm A: {arm_a}", f"- Arm B: {arm_b or 'no request'}",
                  f"- Must not: {'; '.join(f['meaning'] for f in s['forbidden']) or '—'}", ""]
    return "\n".join(lines)


SEED = 20260927


def add_parser(sub) -> None:
    p = sub.add_parser("e05", help="expressive skills: cards, offline Motion simulation, blinded paired ratings",
                       description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    c = steps.add_parser("cards", help="print the six skill cards (+ deliberate stillness) as markdown")
    c.add_argument("--out", type=Path, help="also write the markdown here")
    c.set_defaults(func=cmd_cards)
    s = steps.add_parser("simulate", help="offline: 12 scenes x arms A/B through the real Motion writer; no robot")
    s.add_argument("--scenes", type=Path, default=SCENES)
    s.add_argument("--arm-b-source", choices=("primary", "local"), default="primary",
                   help="Effect source for arm B; primary keeps its trajectories identical to arm A's tool "
                        "calls (local scales amplitude by familiarity and uses the 1.6 s nod)")
    s.add_argument("--label", default="simulate")
    s.add_argument("--runs-root", type=Path)
    s.set_defaults(func=cmd_simulate)
    b = steps.add_parser("blind", help="counterbalanced rater sheets + private key for the recorded scene pairs")
    b.add_argument("--scenes", type=Path, default=SCENES)
    b.add_argument("--raters", nargs="+", default=["rater_a", "rater_b"])
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--runs-root", type=Path)
    b.set_defaults(func=cmd_blind)
    r = steps.add_parser("score", help="unblind sheets; kit paired-rating gate; absolute gate; path conflicts")
    r.add_argument("--sheets", type=Path, nargs="+", required=True, help="filled sheet files or their directory")
    r.add_argument("--key", type=Path, required=True, help="counterbalance_key.json from the blind step")
    r.add_argument("--simulation", type=Path, help="simulate run directory (or its score.json)")
    r.add_argument("--path-conflicts", type=int, help="conflicts counted in the attended physical check")
    r.add_argument("--label", default="score")
    r.add_argument("--runs-root", type=Path)
    r.set_defaults(func=cmd_score)
    q = steps.add_parser("cue-sheet", help="print the attended recording plan (preview only; nothing moves)")
    q.add_argument("--scenes", type=Path, default=SCENES)
    q.add_argument("--out", type=Path)
    q.set_defaults(func=cmd_cue_sheet)


def cmd_cards(args) -> int:
    text = skills.cards_markdown()
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


async def cmd_simulate(args) -> int:
    out = await simulate(args.scenes, runs_root=args.runs_root, label=args.label, source=args.arm_b_source)
    summary = json.loads((out / "score.json").read_text(encoding="utf-8"))
    print(json.dumps({"run": str(out), "totals": summary["totals"], "gate_checks": summary["gate_checks"]},
                     indent=2))
    return 0 if summary["gate_checks"]["arm_B_path_ownership_conflicts_zero"] else 1


def cmd_blind(args) -> int:
    scene_ids = [s["id"] for s in load_scenes(args.scenes)]
    out = run_dir("E05", "blind", args.runs_root)
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E05", out.name, random_seed=args.seed, unique_episode_count=len(scene_ids),
        case_set_hash=mf.sha256_file(args.scenes), frozen_gates=GATES,
        notes=["baseline = arm A (current tools); candidate = arm B (skills)",
               f"raters: {', '.join(args.raters)}", "counterbalance_key.json is operator-only"]))
    written = ratings.write_plan(out, ratings.plan(scene_ids, args.raters, args.seed))
    mf.finish(manifest_path, "COMPLETED", evidence_paths=sorted(str(p.relative_to(out)) for p in written.values()))
    print(f"Key (operator only): {written['key']}\nRater sheets: {out / ratings.SHEETS_DIR}\n"
          "Candidate = arm B (skills), baseline = arm A (tools). Name each clip <scene>-<label> per the key.")
    return 0


def cmd_score(args) -> int:
    key = ratings.load_key(args.key)
    rows = ratings.unblind(ratings.load_sheets(args.sheets), key)
    out = run_dir("E05", args.label, args.runs_root)
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E05", out.name, random_seed=key.get("seed"), unique_episode_count=len(key["scenes"]),
        frozen_gates=GATES, hashes={"counterbalance_key": mf.sha256_file(args.key)},
        notes=["baseline = arm A (current tools); candidate = arm B (skills)"]))
    report = ratings.score(rows, out / "ratings.jsonl")
    (out / "rating_score.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    absolute = ratings.medians_at_least(report, ("appropriateness", "coherence"))
    conflicts = {}
    if args.simulation:
        path = args.simulation / "score.json" if args.simulation.is_dir() else args.simulation
        conflicts["offline_simulation_arm_B"] = json.loads(path.read_text())["totals"]["B"]["path_ownership_conflicts"]
    if args.path_conflicts is not None:
        conflicts["attended_physical_check"] = args.path_conflicts
    gates = {"paired_improvement_gate": report["provisional_improvement_gate"],
             "paired_improvement_checks": report["provisional_improvement_checks"],
             "median_appropriateness_ge_4": absolute["appropriateness"]["pass"],
             "median_coherence_ge_4": absolute["coherence"]["pass"],
             "path_ownership_conflicts_zero": all(v == 0 for v in conflicts.values()) if conflicts else None,
             "path_ownership_conflict_counts": conflicts or "NOT PROVIDED"}
    (out / "gates.json").write_text(json.dumps(gates, indent=2) + "\n", encoding="utf-8")
    medians = report["candidate_median_scene_scores"]
    summary = [
        "| Gate | Value | Pass |", "|---|---|---|",
        f"| Paired improvement (kit scorer, provisional) | preferred {report['candidate_preferred_scenes']}/"
        f"{report['non_tied_scenes']} non-tied; naturalness delta {report['mean_scene_deltas']['naturalness']:+.2f} | "
        f"{report['provisional_improvement_gate']} |",
        f"| Candidate median appropriateness >= 4 | {medians['appropriateness']} | {absolute['appropriateness']['pass']} |",
        f"| Candidate median coherence >= 4 | {medians['coherence']} | {absolute['coherence']['pass']} |",
        f"| Path-ownership conflicts = 0 | {conflicts or 'NOT PROVIDED'} | {gates['path_ownership_conflicts_zero']} |",
        "", "Residual-gap statement (operator): name the specific remaining deficit, e.g. timing with speech (E06), "
        "a weak primitive (arm C), or missing vocabulary / continuous prosodic nuance (E09 trigger).",
        "Verdict: left to the operator; the scorer is provisional and familiar-rater results are local judgment."]
    (out / "report.md").write_text(reporting.seed("E05", out.name, "RATINGS SCORED — verdict pending operator", {
        "Architecture role being tested": "closed-loop skill orchestration (arm B) vs isolated tool clips (arm A)",
        "Gate values frozen before confirmation": json.dumps(GATES),
        "Independent scene count; repetitions separately": f"{report['scene_count']} scenes, "
                                                           f"{report['rating_count']} ratings",
        "Randomization/counterbalance": f"X/Y per scene from key seed {key.get('seed')} (balanced); per-rater order "
                                        "shuffled",
    }, summary), encoding="utf-8")
    mf.finish(manifest_path, "COMPLETED", evidence_paths=sorted(p.name for p in out.iterdir()))
    print("\n".join(summary))
    return 0


def cmd_cue_sheet(args) -> int:
    text = cue_sheet(load_scenes(args.scenes))
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0
