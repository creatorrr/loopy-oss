"""E09 · conditional learned speech-motion spike (kit/experiments/E09-learned-motion.md).

Conditional: run it only when a specific expressive deficit survives E05/E06/E08
(the E05 residual-gap statement names continuous prosodic nuance or missing
vocabulary), or when usable weights make a direct comparison cheap. No
training is authorized here.

Steps: ``checklist`` writes the availability/license/action-space checklist
for DyaPlex, ProAct and MIRA with every fact UNVERIFIED until the operator
checks it (missing code or weights => BLOCKED, not a failed architecture).
``action-space`` prints Reachy's actual degrees of freedom, ranges and rates
from the repo constants and the gaps to a humanoid upper-body output.
``validate`` checks a generated trajectory file offline against the accepted
envelope, compares two generations of the same audio over their committed
prefix, and checks settling after an interruption time; it never sends
anything to motors. ``decide`` records proceed/defer/blocked with a bounded
follow-on estimate template.
"""
from __future__ import annotations

import csv
import dataclasses
import datetime
import json
import math
from pathlib import Path

import numpy as np

from . import manifest as mf
from . import reporting
from .paths import REPO, repo_imports, run_dir

repo_imports()
from loopy.motion.body import FIELDS, Pose  # noqa: E402
from loopy.motion.expression import CLAMP, GESTURES, SLEW  # noqa: E402
from loopy.motion.motion import Motion  # noqa: E402

ANGULAR = ("roll", "pitch", "yaw", "body")
LINEAR = ("x", "y", "z")
ANTENNAS = ("right", "left")
HEAD_BODY_DEG = 65.0       # Motion.step keeps body within head yaw +/- 65 deg (verified in source below)
WRITER_HZ = 50.0           # Motion.run sleeps to a 0.02 s period (verified in source below)
STILL_DEG_S = 1.0
UNVERIFIED = "UNVERIFIED"
MISSING = {"", "none", "unavailable", "not released", "missing", "tbd", "forthcoming"}
CANDIDATES = {
    "DyaPlex": {"source_id": "S02", "source_links": ["https://research.nvidia.com/labs/amri/projects/DyaPlex/",
                                                     "https://arxiv.org/abs/2606.03874"],
                "mechanism": "streaming full-duplex speech and motion; coupled towers, time-aligned representations",
                "kit_note": "action space and weight availability not established by the kit"},
    "ProAct": {"source_id": "S03", "source_links": ["https://proactrobot.github.io/", "https://arxiv.org/abs/2602.14048"],
               "mechanism": "fast streaming behaviour plus slower agentic reasoning with asynchronous steering",
               "kit_note": "code link marked forthcoming/TBD when the kit inspected it"},
    "MIRA": {"source_id": "S04", "source_links": ["https://arxiv.org/abs/2609.24547",
                                                  "https://arxiv.org/html/2609.24547v2"],
             "mechanism": "CORTEX conversation orchestration and ROSCO speech-conditioned motion on Astribot S1; "
                          "bounded commitment and discrete skills",
             "kit_note": "embodiment differs; direct compatibility with Reachy's DoF not established"},
}
CHECK_FIELDS = ("code_url", "code_commit", "checkpoint", "checkpoint_sha256", "license_use_terms",
                "training_data_access", "input_modalities", "output_action_space", "output_rate_hz",
                "target_embodiment", "required_hardware", "latency_claims")
RUNNABLE = ("code_url", "code_commit", "checkpoint", "license_use_terms")
HUMANOID_GAPS = (
    "No arms, hands or fingers: humanoid gesture channels (beats, deictic pointing, iconic hands) have no target.",
    "No torso pitch/roll or shoulders: only body yaw (+/-45 deg in software, within 65 deg of head yaw).",
    "Head is a small Stewart platform: roll +/-20, pitch +/-30, yaw +/-50 deg and +/-12 mm translation in "
    "software; a humanoid neck retarget must be scaled and clamped, not copied.",
    "No face, eyes or lips: gaze is the whole head; lip sync or eye saccades have no channel.",
    "Two antennas (+/-110 deg, 250 deg/s) are Loopy's expressive channel with no humanoid counterpart.",
    "One 50 Hz writer with slew limits; replacements brake at 60 deg/s^2. A generator must stream into that "
    "writer as bounded targets and accept cancellation, never drive motors directly.",
    "Conventions: degrees internally (SDK radians), +pitch down, +yaw left, +x forward, +z up.",
)


def _verified(needle: str) -> bool:
    try:
        return needle in (REPO / "src/loopy/motion/motion.py").read_text(encoding="utf-8")
    except OSError:
        return False


def action_space() -> dict:
    """Reachy's commanded action space as the repo defines it; hardware limits are cited, not read."""
    return {
        "pose_fields": list(FIELDS), "units": {f: "m" if f in LINEAR else "deg" for f in FIELDS},
        "software_clamp": dict(CLAMP), "slew_per_s": dict(SLEW), "brake_per_s2": dict(Motion.BRAKE),
        "head_body_coupling_deg": HEAD_BODY_DEG,
        "head_body_coupling_verified": _verified('values["yaw"] - 65') and _verified('values["yaw"] + 65'),
        "writer_hz": WRITER_HZ, "writer_period_verified": _verified("0.02 - (time.monotonic() - now)"),
        "authored_accel_deg_s2": authored_accel(),
        "hardware_documented": "pitch/roll +/-40, yaw +/-180, body +/-160, head-body 65 deg "
                               "(research/expressive-motion.md; not read from code)",
        "signs": "+pitch down, +yaw left, +x forward, +z up; antennas right=-up, left=+up",
        "humanoid_gaps": list(HUMANOID_GAPS),
    }


def authored_accel() -> float:
    """Peak angular acceleration of the accepted authored gestures (the 1.3 s tool nod and curiosity)."""
    peak = 0.0
    for gesture in (dataclasses.replace(GESTURES["nod"], duration=1.3), GESTURES["curiosity"]):
        dt = 0.001
        n = int(gesture.duration / dt)
        values = np.array([[getattr(gesture.curve(i / n, gesture.max_amp), f) for f in ANGULAR]
                           for i in range(n + 1)])
        peak = max(peak, float(np.abs(np.diff(values, 2, axis=0)).max() / dt / dt))
    return round(peak, 1)


def accel_limits(mode: str = "authored") -> dict[str, float]:
    """Angular: accepted authored peak (or the brake envelope in strict mode). Linear: brake envelope.
    Antennas are not acceleration-limited by the writer and are not checked."""
    if mode not in ("authored", "brake"):
        raise ValueError("accel mode is authored or brake")
    angular = max(authored_accel(), Motion.BRAKE["yaw"]) if mode == "authored" else Motion.BRAKE["yaw"]
    return {**dict.fromkeys(ANGULAR, angular), **{f: Motion.BRAKE[f] for f in LINEAR}}


def load_trajectory(path: Path) -> dict:
    """JSONL or CSV with ``t`` (seconds) and any subset of Pose fields (deg / m). Any rate."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
    else:
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw or "t" not in raw[0]:
        raise ValueError(f"{path}: needs rows with a t column")
    fields = [f for f in FIELDS if f in raw[0]]
    if not fields:
        raise ValueError(f"{path}: no Pose fields ({', '.join(FIELDS)})")

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return math.nan
    return {"t": np.array([num(r.get("t")) for r in raw]),
            **{f: np.array([num(r.get(f)) for r in raw]) for f in fields}, "fields": fields}


def check(traj: dict, *, accel: str = "authored", interrupt_at: float | None = None,
          settle_within: float | None = None, limit: int = 20) -> dict:
    """Envelope checks on a trajectory as it would be offered to the writer. Sends nothing anywhere."""
    t, fields = traj["t"], traj["fields"]
    violations: list[dict] = []

    def add(kind, field, i, value, bound):
        violations.append({"check": kind, "field": field, "t": None if not math.isfinite(t[i]) else round(float(t[i]), 4),
                           "value": round(float(value), 6) if math.isfinite(value) else str(value),
                           "limit": bound})
    for f in ("t", *fields):
        for i in np.flatnonzero(~np.isfinite(traj[f])):
            add("finite", f, i, traj[f][i], "finite")
    finite = all(np.isfinite(traj[f]).all() for f in ("t", *fields))
    steps = np.diff(t)
    for i in np.flatnonzero(~(steps > 0)):
        add("monotonic_time", "t", i + 1, t[i + 1], f"> {t[i]}")
    ok_time = finite and len(t) >= 2 and bool((steps > 0).all())
    for f in fields:
        for i in np.flatnonzero(np.abs(traj[f]) > CLAMP[f] * (1 + 1e-9)):
            add("clamp", f, i, traj[f][i], CLAMP[f])
    if "body" in fields:
        yaw = traj["yaw"] if "yaw" in fields else np.zeros_like(t)
        for i in np.flatnonzero(np.abs(traj["body"] - yaw) > HEAD_BODY_DEG + 1e-9):
            add("head_body_coupling", "body", i, traj["body"][i] - yaw[i], HEAD_BODY_DEG)
    limits = accel_limits(accel)
    velocity = {}
    if ok_time:
        for f in fields:
            v = np.diff(traj[f]) / steps
            velocity[f] = v
            for i in np.flatnonzero(np.abs(v) > SLEW[f] * (1 + 1e-3)):
                add("slew_speed", f, i + 1, v[i], SLEW[f])
            if f in limits and len(v) > 1:
                a = np.diff(v) / ((steps[1:] + steps[:-1]) / 2)
                for i in np.flatnonzero(np.abs(a) > limits[f] * 1.05):
                    add("acceleration", f, i + 1, a[i], limits[f])
    settle = None
    if interrupt_at is not None and ok_time:
        settle = settling(t, traj, velocity, interrupt_at, settle_within)
        violations += [{"check": "settle", **v} for v in settle.pop("violations")]
    counts: dict[str, int] = {}
    for v in violations:
        counts[v["check"]] = counts.get(v["check"], 0) + 1
    median_dt = float(np.median(steps)) if len(t) > 1 and finite else None
    return {"ok": not violations, "samples": int(len(t)), "fields": fields,
            "duration_s": round(float(t[-1] - t[0]), 4) if ok_time else None,
            "median_dt_s": median_dt, "accel_mode": accel, "accel_limits": limits,
            "warnings": (["median sample interval > 0.1 s: too coarse for a meaningful acceleration check"]
                         if median_dt and median_dt > 0.1 else []) + (
                ["fields not present were not checked: " + ", ".join(f for f in FIELDS if f not in fields)]
                if len(fields) < len(FIELDS) else []),
            "violation_counts": counts, "violations": violations[:limit], "settle": settle}


def settling(t, traj, velocity, interrupt_at: float, settle_within: float | None) -> dict:
    """After ``interrupt_at`` every angular speed must fall (no re-acceleration), decelerate within the
    brake envelope, and reach stillness within ``settle_within`` (default: brake time from the speed at the
    interruption plus 0.25 s), then stay still."""
    fields = [f for f in ANGULAR if f in velocity]
    tv = t[1:]
    after = np.flatnonzero(tv >= interrupt_at)
    out = {"interrupt_at": interrupt_at, "violations": []}
    if not len(after) or not fields:
        out["violations"].append({"field": None, "t": interrupt_at, "value": "no samples after interruption",
                                  "limit": "samples"})
        return out
    start = after[0]
    speeds = {f: np.abs(velocity[f][start:]) for f in fields}
    initial = max(float(s[0]) for s in speeds.values())
    budget = settle_within if settle_within is not None else initial / Motion.BRAKE["yaw"] + 0.25
    moving = np.max(np.vstack([speeds[f] for f in fields]), axis=0) >= STILL_DEG_S
    still_at = None
    if not moving.any():
        still_at = float(tv[start])
    else:
        last_moving = int(np.flatnonzero(moving)[-1])
        if last_moving + 1 < len(moving):
            still_at = float(tv[start + last_moving + 1])
    out.update({"initial_speed_deg_s": round(initial, 3), "budget_s": round(budget, 3),
                "still_at": still_at, "settle_s": None if still_at is None else round(still_at - interrupt_at, 4)})
    if still_at is None or still_at - interrupt_at > budget + 1e-9:
        out["violations"].append({"field": None, "t": interrupt_at, "value": out["settle_s"] or "never still",
                                  "limit": round(budget, 3)})
    for f in fields:
        s = speeds[f]
        for i in np.flatnonzero(np.diff(s) > 1e-6 + Motion.BRAKE[f] * 1e-3):
            out["violations"].append({"field": f, "t": round(float(tv[start + i + 1]), 4),
                                      "value": "speed increased after interruption", "limit": "non-increasing"})
            break
        if len(s) > 1:
            a = np.diff(velocity[f][start:]) / np.diff(tv[start:])
            bad = np.flatnonzero(np.abs(a) > Motion.BRAKE[f] * 1.05)
            if len(bad):
                out["violations"].append({"field": f, "t": round(float(tv[start + bad[0] + 1]), 4),
                                          "value": round(float(a[bad[0]]), 3), "limit": Motion.BRAKE[f]})
    return out


def prefix_deviation(a: dict, b: dict, *, until: float | None = None, rate_hz: float = WRITER_HZ) -> dict:
    """Max absolute difference between two generations of the same audio over their shared committed
    prefix, both resampled (linear) onto the writer's 50 Hz grid."""
    start = max(float(a["t"][0]), float(b["t"][0]))
    end = min(float(a["t"][-1]), float(b["t"][-1]), math.inf if until is None else until)
    fields = [f for f in a["fields"] if f in b["fields"]]
    if end <= start or not fields:
        raise ValueError("no shared committed prefix")
    grid = np.arange(start, end + 1e-9, 1 / rate_hz)
    dev = {f: float(np.max(np.abs(np.interp(grid, a["t"], a[f]) - np.interp(grid, b["t"], b[f])))) for f in fields}
    angular = [dev[f] for f in fields if f not in LINEAR]
    linear = [dev[f] for f in fields if f in LINEAR]
    return {"window_s": [round(start, 4), round(end, 4)], "samples": int(len(grid)),
            "max_deviation": {f: round(v, 6) for f, v in dev.items()},
            "max_angular_deg": round(max(angular), 6) if angular else None,
            "max_linear_m": round(max(linear), 6) if linear else None}


def checklist() -> dict:
    return {"schema": "loopy.e09.checklist/1", "checked_utc": None, "checked_by": None,
            "rule": "Fill every field from the project's current public artifacts. Write NONE when something is "
                    "absent. Missing code or weights => BLOCKED, not a failed architecture.",
            "candidates": {name: {**info, **dict.fromkeys(CHECK_FIELDS, UNVERIFIED)}
                           for name, info in CANDIDATES.items()}}


def availability(entry: dict) -> str:
    values = {f: str(entry.get(f, UNVERIFIED)).strip() for f in RUNNABLE}
    if any(values[f].lower() in MISSING for f in ("code_url", "checkpoint")):
        return "BLOCKED"
    if any(v == UNVERIFIED or v.lower() in MISSING for v in values.values()):
        return UNVERIFIED
    return "AVAILABLE"


def pose_fields_note() -> str:
    return ", ".join(f"{f} ({'m' if f in LINEAR else 'deg'})" for f in Pose.__dataclass_fields__)


def add_parser(sub) -> None:
    p = sub.add_parser("e09", help="conditional learned-motion spike: checklist, action space, offline "
                                   "trajectory validation, decision", description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    c = steps.add_parser("checklist", help="write the DyaPlex/ProAct/MIRA availability checklist (all UNVERIFIED)")
    c.add_argument("--runs-root", type=Path)
    c.set_defaults(func=cmd_checklist)
    a = steps.add_parser("action-space", help="print Reachy's DoF, ranges and rates from the repo constants")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_action_space)
    v = steps.add_parser("validate", help="offline envelope/prefix/settling check of a generated trajectory "
                                          "(never sent to motors)")
    v.add_argument("trajectory", type=Path, help=f"JSONL or CSV: t (s) plus any of {pose_fields_note()}")
    v.add_argument("--compare", type=Path, help="a second generation of the same audio (prefix stability)")
    v.add_argument("--committed-until", type=float, help="end of the committed prefix, seconds")
    v.add_argument("--interrupt-at", type=float, help="interruption time; the trajectory must settle after it")
    v.add_argument("--settle-within", type=float, help="settling budget, seconds (default: brake time + 0.25 s)")
    v.add_argument("--accel", choices=("authored", "brake"), default="authored",
                   help="angular acceleration limit: accepted authored peak (default) or the 60 deg/s^2 brake")
    v.add_argument("--runs-root", type=Path)
    v.set_defaults(func=cmd_validate)
    d = steps.add_parser("decide", help="record proceed/defer/blocked with a bounded follow-on estimate template")
    d.add_argument("--decision", choices=("proceed", "defer", "blocked"), required=True)
    d.add_argument("--reason", required=True)
    d.add_argument("--trigger", help="the specific deficit from E05/E06/E08 that triggered E09")
    d.add_argument("--checklist", type=Path, help="filled checklist.json")
    d.add_argument("--runs-root", type=Path)
    d.set_defaults(func=cmd_decide)


def cmd_checklist(args) -> int:
    out = run_dir("E09", "checklist", args.runs_root)
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E09", out.name, input_data_scope="public project pages only; nothing downloaded or run",
        notes=["availability screen; every fact UNVERIFIED until the operator checks it"]))
    (out / "checklist.json").write_text(json.dumps(checklist(), indent=2) + "\n", encoding="utf-8")
    (out / "action_space.json").write_text(json.dumps(action_space(), indent=2) + "\n", encoding="utf-8")
    mf.finish(manifest_path, "COMPLETED", evidence_paths=sorted(p.name for p in out.iterdir()))
    print(f"Checklist: {out / 'checklist.json'} (fill, then `e09 decide --checklist ...`)")
    return 0


def cmd_action_space(args) -> int:
    space = action_space()
    if args.json:
        print(json.dumps(space, indent=2))
        return 0
    print("Reachy Mini commanded action space (repo constants)\n")
    print("| Field | Unit | Software clamp | Slew /s | Brake /s^2 |\n|---|---|---|---|---|")
    for f in FIELDS:
        print(f"| {f} | {space['units'][f]} | +/-{CLAMP[f]:g} | {SLEW[f]:g} | {Motion.BRAKE.get(f, '—')} |")
    print(f"\nBody within head yaw +/-{HEAD_BODY_DEG:g} deg (verified in reachy_motion.py: "
          f"{space['head_body_coupling_verified']}); writer {WRITER_HZ:g} Hz (verified: "
          f"{space['writer_period_verified']}); accepted authored peak angular accel "
          f"{space['authored_accel_deg_s2']} deg/s^2.\nHardware (documented): {space['hardware_documented']}.\n"
          f"Signs: {space['signs']}.\n\nGaps vs a humanoid upper-body output:")
    print("\n".join(f"- {g}" for g in HUMANOID_GAPS))
    return 0


def cmd_validate(args) -> int:
    traj = load_trajectory(args.trajectory)
    result = {"trajectory": str(args.trajectory),
              "envelope": check(traj, accel=args.accel, interrupt_at=args.interrupt_at,
                                settle_within=args.settle_within)}
    if args.compare:
        result["prefix"] = prefix_deviation(traj, load_trajectory(args.compare), until=args.committed_until)
    out = run_dir("E09", "validate", args.runs_root)
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E09", out.name, hashes={"trajectory": mf.sha256_file(args.trajectory),
                                 **({"compare": mf.sha256_file(args.compare)} if args.compare else {})},
        notes=["offline validation only; nothing was sent to motors"]))
    (out / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    env = result["envelope"]
    lines = [f"- Envelope ok: {env['ok']} ({env['samples']} samples, fields {', '.join(env['fields'])}, "
             f"accel mode {env['accel_mode']}); violations {env['violation_counts'] or 'none'}"]
    if env["settle"]:
        lines.append(f"- Settling after {env['settle']['interrupt_at']} s: {env['settle'].get('settle_s')} s "
                     f"(budget {env['settle'].get('budget_s')} s)")
    if "prefix" in result:
        lines.append(f"- Prefix stability over {result['prefix']['window_s']} s: max angular deviation "
                     f"{result['prefix']['max_angular_deg']} deg, linear {result['prefix']['max_linear_m']} m")
    (out / "report.md").write_text(reporting.seed("E09", out.name, "OFFLINE TRAJECTORY CHECK", {
        "Architecture role being tested": "learned speech-motion output as bounded writer targets",
    }, lines), encoding="utf-8")
    mf.finish(manifest_path, "COMPLETED" if env["ok"] else "FAILED",
              evidence_paths=sorted(p.name for p in out.iterdir()))
    print(json.dumps(result, indent=2))
    return 0 if env["ok"] else 1


def cmd_decide(args) -> int:
    status = {}
    if args.checklist:
        filled = json.loads(args.checklist.read_text(encoding="utf-8"))
        status = {name: availability(entry) for name, entry in filled["candidates"].items()}
    if args.decision == "proceed" and "AVAILABLE" not in status.values():
        print("refused: proceed needs a filled checklist with at least one AVAILABLE candidate")
        return 2
    if args.decision == "proceed" and not args.trigger:
        print("refused: proceed needs --trigger naming the deficit that survived E05/E06/E08")
        return 2
    out = run_dir("E09", "decide", args.runs_root)
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E09", out.name, hashes={"checklist": mf.sha256_file(args.checklist)} if args.checklist else {},
        notes=[f"decision {args.decision}", "no training run is authorized by this kit"]))
    decision = {
        "decision": args.decision, "reason": args.reason, "trigger": args.trigger,
        "decided_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "availability": status or "no checklist supplied",
        "follow_on_estimate": {k: "FILL" for k in (
            "narrow_question", "candidate_and_checkpoint", "demonstrations_needed", "annotation_effort_hours",
            "compute", "retargeting_engineering", "validation_plan", "expected_improvement", "timebox")},
        "follow_on_rules": "Earns follow-on only with the same paired-rating gain and no-regression rules vs the "
                           "best skill system, no added speech delay, and the output/cancellation contract kept.",
    }
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    hint = {"blocked": "--status BLOCKED", "defer": "--status NOT RUN (or INCONCLUSIVE)",
            "proceed": "(status after the follow-on's own evidence)"}[args.decision]
    lines = [f"- Decision: {args.decision} — {args.reason}", f"- Availability: {decision['availability']}",
             f"- Register: `run.py register set E09 {hint} --evidence {out} --next \"...\"`"]
    (out / "report.md").write_text(reporting.seed("E09", out.name, f"DECISION RECORDED: {args.decision.upper()}", {
        "Architecture role being tested": "learned speech-motion generation/retargeting",
    }, lines), encoding="utf-8")
    mf.finish(manifest_path, "COMPLETED", evidence_paths=sorted(p.name for p in out.iterdir()))
    print("\n".join(lines))
    return 0
