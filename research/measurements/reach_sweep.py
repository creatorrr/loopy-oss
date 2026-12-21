"""Attended, slow sweep of the head's reach limits (reachy_reach) on Loopy, and its offline analysis.

    python research/measurements/reach_sweep.py sim [--interior]        # the same steps through the real writer, no robot
    python research/measurements/reach_sweep.py run [--interior]        # preview: prints the steps, touches nothing
    python research/measurements/reach_sweep.py run --interior --apply  # attended, first: a few steps well inside the limits
    python research/measurements/reach_sweep.py run --apply             # attended: app STOPPED, motors enabled, user present
    python research/measurements/reach_sweep.py analyze ~/loopy-data/sessions/<id>-reach-sweep   # offline

Round 2. The first sweep (2026-09-27) found the limits were derived from measured head poses
but applied to commands, and the head touched the shell at every yaw extreme. The limits are now
in commanded units, full-pose (reachy_reach). This round checks them with the user watching:

- pitch down to the 17 deg cap at yaw 0 (a request of 25 must stop at 17);
- looking up to the limit (2026-09-28: the head sits up to 14 deg higher than commanded, so a request
  of 25 up stops near 14), back to level from there (the head may stay a few degrees high), and up
  and turned 30 each way (the writer gives up a little pitch to keep the turn); ``analyze`` checks
  every sample's rise against the worst case (``rise_check``);
- yaw out to the reach both ways at pitch 0, 5, 10, 15 and 17, and one request beyond it
  (60 at pitch 10: the writer keeps what yaw it can and looks level);
- centre-and-down-17 from turned out (the writer must bring the yaw in before the head drops);
- two corners the audition hit, a roll with the head lowered and a lowered, turned duck,
  which the writer must shrink;
- the servo error: yaw 0 approached from both sides and from 10-30 deg away, at pitch 0 and 10,
  and pitch 10 approached from above and below.

``--interior`` runs a short first pass instead: a few steps well inside the limits (yaw at most
half the reach, pitch down where there is room, up half the looking-up limit). Run it first and review its telemetry before
the full pass. The user should say whether the head touched the shell at any step (none is expected).

``--reach-model refined`` runs every step under the refined model (reachy_reach, reachy_servo):
the edges move out to its reach, and the full pass adds the steps that check its servo model
(``refined_steps``): centring from each side and then looking down (the head may still sit out
toward the side it came from, so the writer must hold the pitch up), holds at the level edge
approached from above and from below, and the same edge approached fast. ``analyze
--reach-model refined`` replays the recorded commands through the servo model and reports
every measured yaw outside its box. Same plan: the interior pass first, then the full pass.

Stopping. There is no voice stop. The operator stops the sweep with Ctrl-C in the pane, and a
watchdog stops it on its own. Either way the writer holds the current command (the body goes
to HELD at the pose it was commanding); nothing re-centres or tucks by itself. The operator
looks, then presses Enter in the pane for a separate, slow recovery at half speed (the head
clears the shell and re-centres, the body comes home, then it tucks), or presses Ctrl-C again
to exit with the robot holding its last target.

The watchdog runs at 10 Hz from the moment the writer starts, through the wake, every transition
and every hold, the closing tuck and any recovery. It stops the sweep when
- telemetry is missing (no sample within 1.5 s of the start) or stale (the newest sample is
  more than 0.5 s old);
- the writer task has ended;
- the measured head is more than 10 deg from its command in yaw or pitch for 1 s. Each sample
  is judged against the commands of the 0.4 s before it, so telemetry lag in a slow move does
  not count. This check is off during a recovery, where the head may rest on the shell.

Every target goes through the one ``Motion.run`` writer (clamp, shell envelope, slew; no goto_target,
play_move or second writer), with expressiveness 0 so idle behaviour cannot move the head. Each step
is spoken on the host speaker first. The writer's ``set_target`` calls are recorded by a background
thread through a bounded queue, so the writer's event loop never waits on the disk; rows dropped
when the queue is full are counted and reported at the end.
Logged under ~/loopy-data/sessions/<UTC stamp>-reach-sweep/: steps.jsonl (steps, holds, aborts,
recovery and the target log's counts), targets.jsonl, robot_state.jsonl. Telemetry records
head_joints and target_head_joints (the daemon's IK goal) as well, so ``analyze`` reads the servo
error per motor directly.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import queue
import signal
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "motion-library"))

SESSIONS = Path.home() / "loopy-data" / "sessions"
EXPECTED_ID = "configure-your-reachy"
MOVE_S = 2.5          # every move is a slow 2.5 s pose transition
HOLD_S = 2.5
SETTLE_S = 0.8        # writer slew plus telemetry lag before a hold is judged
WARN_DEG, ABORT_DEG, ABORT_AFTER_S = 6.0, 10.0, 1.0
STATE_QUERY = ("with_head_joints=true&with_target_head_joints=true&with_target_head_pose=true"
               "&with_target_body_yaw=true")
STALE_S = 0.5         # newest telemetry older than this stops the sweep
STARTUP_GRACE_S = 1.5  # the first sample must arrive within this of the writer starting
LAG_WINDOW_S = 0.4    # a sample is judged against the commands this long before it
WATCH_S = 0.1         # watchdog period
TARGET_QUEUE = 2000   # set_target rows buffered for the recorder thread (40 s at 50 Hz)
MIN_EDGE_DEG = 1.0    # a reach edge this close to centre gets no separate turned step
RECOVERY_SPEED = 0.5  # recovery runs the lifecycle at this fraction of SLEW
STOP_HINT = ("STOP: Ctrl-C in this pane (there is no voice stop); a watchdog also stops it. After any stop "
             "the robot holds its current command; press Enter here to recover slowly, or Ctrl-C again to exit.")


def recovery_rates() -> dict:
    """Lifecycle rates for the recovery after a stop: half the writer's slew limits."""
    from loopy.motion.expression import SLEW

    return {field: rate * RECOVERY_SPEED for field, rate in SLEW.items()}


@dataclass(frozen=True)
class Step:
    label: str
    spoken: str
    yaw: float        # requested; the writer clamps
    pitch: float      # positive looks down
    roll: float = 0.0
    z: float = 0.0    # metres
    move_s: float | None = None  # this step's transition (default MOVE_S)
    # Refined only: the writer may hold the pitch up while the modelled head still sits out to the
    # side, so the hold is expected at or above the static pitch, not at it.
    dynamic: bool = False


def steps() -> list[Step]:
    from loopy.motion.reach import pitch_up_reach, reach_yaw

    out = [Step("centre", "Centre.", 0, 0)]
    for p in (5, 10, 15, 17):
        out.append(Step(f"down{p}", f"Looking down {p} degrees.", 0, p))
    out.append(Step("down25-capped", "Asking for 25 down. The cap should stop it at 17.", 0, 25))
    out.append(Step("centre", "Centre.", 0, 0))
    out += up_steps(pitch_up_reach())
    for p in (0, 5, 10, 15, 17):  # out to the reach at that pitch, both ways
        edge = round(reach_yaw(p), 1)
        out.append(Step(f"p{p}", f"Down {p}, centred.", 0, p))
        if edge < MIN_EDGE_DEG:
            continue  # no room to turn at this pitch: the centred hold is the edge
        out.append(Step(f"p{p}-yaw+", f"Down {p}. Turning one way, {edge:.0f} degrees, the limit.", edge, p))
        out.append(Step(f"p{p}", "Back to centre.", 0, p))
        out.append(Step(f"p{p}-yaw-", f"Down {p}. Now the other way, to the limit.", -edge, p))
        out.append(Step(f"p{p}", "Back to centre.", 0, p))
    # Beyond the reach the writer keeps the yaw it can and gives up the pitch: 60 at 10 holds level.
    out.append(Step("p10-yaw60", "Asking for 60 degrees at 10 down. It should hold level, at the limit.", 60, 10))
    edge = round(reach_yaw(5), 1)
    if edge >= MIN_EDGE_DEG:
        out.append(Step("p5-yaw+", "Down 5, turned out to the limit.", edge, 5))
    out.append(Step("p17-from-out", "Now centre and down 17 at once. Yaw should come in before the head drops.", 0, 17))
    out.append(Step("centre", "Centre.", 0, 0))
    # Corners the audition hit (no_shake, shy_duck): the writer must shrink them to a clear pose.
    out.append(Step("roll-lowered", "Rolling 18 degrees with the head lowered. It should come out smaller.",
                    12, -2, roll=18, z=-0.005))
    out.append(Step("centre", "Centre.", 0, 0))
    out.append(Step("duck-turned", "Ducking down while turned. It should come out smaller.", -23, 27, roll=1, z=-0.005))
    out.append(Step("centre", "Centre.", 0, 0))
    # Servo error: yaw 0 from both sides and from further away; pitch 10 from above and from below.
    for p, amplitudes in ((0, (10, 20, 30)), (10, (10, 15))):
        for a in amplitudes:
            for side in (1, -1):
                out.append(Step(f"c{p}-to{side * a:+d}", f"Yaw {side * a}.", side * a, p))
                out.append(Step(f"c{p}-zero-from{side * a:+d}", "Back to zero.", 0, p))
    out.append(Step("p5", "Down 5.", 0, 5))
    out.append(Step("p10-from-above", "Down 10, from above.", 0, 10))
    out.append(Step("p15", "Down 15.", 0, 15))
    out.append(Step("p10-from-below", "Down 10, from below.", 0, 10))
    out.append(Step("centre", "Centre. Done.", 0, 0))
    return out


UP_REQUEST = -25.0   # looking up: requested past the limit, so the writer holds the limit itself
UP_TURN = 30.0       # and turned: the reach closes within a degree of the limit, so it gives up a little pitch


def up_steps(limit: float) -> list[Step]:
    """Looking up to the limit (the worst case lets the head sit up to 14 deg higher than commanded, the
    refined model to its most-up measured pitch): straight ahead, back to level from there (the head may
    stay a few degrees high), then up and turned each way."""
    near = abs(round(limit))
    return [Step("up25-capped", f"Asking for 25 up. The shell should stop it near {near}.", 0, UP_REQUEST),
            Step("up-to-level", "Back to level, from above. The head may stay a few degrees high.", 0, 0),
            Step("up25-yaw+", f"Up and turned {UP_TURN:.0f} one way. It gives up a little pitch to keep the turn.",
                 UP_TURN, UP_REQUEST),
            Step("up25-yaw-", f"Up and turned {UP_TURN:.0f} the other way.", -UP_TURN, UP_REQUEST),
            Step("centre", "Centre.", 0, 0)]


def refined_steps() -> list[Step]:
    """Steps that check the refined model's servo model on the robot (added to the full pass under it)."""
    from loopy.motion.reach import pitch_reach, reach_yaw

    out = []
    level, cap = round(reach_yaw(0), 1), round(pitch_reach(), 1)
    for side, word in ((1, "one way"), (-1, "the other way")):
        # Centring from the edge, then looking down: the head may still sit out toward the edge.
        out += [Step(f"r-edge{side:+d}", f"Level, turned {word} to the limit.", side * level, 0),
                Step(f"r-centre-from{side:+d}", "Back to centre, level.", 0, 0),
                Step(f"r-down-from{side:+d}", "Now look down as far as allowed.", 0, cap, dynamic=True),
                Step("centre", "Centre.", 0, 0)]
    for side in (1, -1):
        # The level edge approached in pitch from above and from below, yaw held at the edge.
        low = round(reach_yaw(5), 1)
        out += [Step(f"r-edge{side:+d}-up5", "Turned to the limit, looking up a little.", side * level, -5),
                Step(f"r-edge{side:+d}-from-above", "Level, at the limit, from above.", side * level, 0),
                Step(f"r-edge{side:+d}-down5", "Down five, inside the limit.", side * low, 5),
                Step(f"r-edge{side:+d}-from-below", "Level, at the limit, from below.", side * level, 0),
                Step("centre", "Centre.", 0, 0)]
    # The level edge approached fast (0.6 s): the writer may stop it short of the edge; no touch.
    out += [Step("r-edge+fast", "Quickly to the limit.", level, 0, move_s=0.6, dynamic=True),
            Step("centre", "Centre.", 0, 0),
            Step("r-edge-fast", "Quickly to the other limit.", -level, 0, move_s=0.6, dynamic=True),
            Step("centre", "Centre.", 0, 0)]
    return out


def plan(interior: bool = False) -> list[Step]:
    """The steps for this pass under the active reach model."""
    from loopy.motion.reach import active_model

    if interior:
        return interior_steps()
    chosen = steps()
    if active_model() == "refined":
        chosen = chosen[:-1] + refined_steps() + chosen[-1:]  # before the closing centre
    return chosen


INTERIOR_FRACTION = 0.5  # the interior pass turns at most this fraction of the reach
INTERIOR_ROOM_DEG = 4.0  # a pitch is interior when the head could still turn this far there


def interior_steps() -> list[Step]:
    """A short first pass well inside the limits: pitch down only where there is room to turn,
    up half the looking-up limit, yaw at most half the reach, level and at 5 down."""
    from loopy.motion.reach import pitch_up_reach, reach_yaw

    out = [Step("centre", "Centre.", 0, 0)]
    for p in (5, 10):
        if reach_yaw(p) >= INTERIOR_ROOM_DEG:
            out.append(Step(f"down{p}", f"Looking down {p} degrees.", 0, p))
    up = math.floor(INTERIOR_FRACTION * abs(max(pitch_up_reach(), -30.0)))  # whole degrees, never past half
    if up >= 2:
        out.append(Step("i-up", f"Looking up {up} degrees, half the limit.", 0, -up))
    out.append(Step("centre", "Centre.", 0, 0))
    for p in (0, 5):
        yaw = math.floor(INTERIOR_FRACTION * reach_yaw(p))  # whole degrees, never past half the reach
        if yaw < 2:
            continue
        out += [Step(f"i{p}", f"Down {p}, centred.", 0, p),
                Step(f"i{p}-yaw+", f"Down {p}. {yaw} degrees one way, half the limit.", yaw, p),
                Step(f"i{p}", "Back to centre.", 0, p),
                Step(f"i{p}-yaw-", f"Down {p}. {yaw} degrees the other way.", -yaw, p),
                Step(f"i{p}", "Back to centre.", 0, p)]
    out.append(Step("centre", "Centre. Done.", 0, 0))
    return out


def expected(step: Step) -> tuple[float, float, float, float]:
    """(yaw, pitch, roll, z) the writer should hold for a step, body at 0."""
    from loopy.motion.expression import CLAMP
    from loopy.motion.reach import pose_clamp

    def clamp(field: str, value: float) -> float:
        return max(-CLAMP[field], min(CLAMP[field], value))

    roll, pitch, yaw, _x, _y, z = pose_clamp(clamp("roll", step.roll), clamp("pitch", step.pitch),
                                             clamp("yaw", step.yaw), 0.0, 0.0, 0.0, clamp("z", step.z))
    return yaw, pitch, roll, z


def go(motion, step: Step, now: float, move_s: float = MOVE_S) -> None:
    from loopy.motion.expression import Offsets, PoseSpec

    motion.expression.player.goto(
        PoseSpec(f"sweep-{step.label}", Offsets(yaw=step.yaw, pitch=step.pitch, roll=step.roll, z=step.z),
                 step.move_s or move_s, True), now)


def absolute(motion, now: float) -> None:
    """Put the pose player in absolute mode at the current command (what hold_offsets does after a take)."""
    from loopy.motion.expression import FIELDS, Offsets

    motion.expression.hold_offsets(Offsets(*(getattr(motion.pose, f) for f in FIELDS)), now)


# ----- offline --------------------------------------------------------------------------------------

def simulate(interior: bool = False) -> int:
    from loopy.motion.motion import Motion
    from loopy.motion.reach import (
        CLEARANCE_MM,
        PITCH_DOWN_MAX,
        active_model,
        head_clearance,
        pose_clear,
    )

    dt = 0.02
    motion = Motion(track=False, sway=False, expressiveness=0.0)
    refined = active_model() == "refined"

    def reading(p) -> tuple[float, bool]:
        """The writer's own reading of the command it sent: the table, or the refined model's box."""
        if refined:
            gap = motion.reach.table.box_gap(motion.reach.last_box)
            return gap, p.pitch <= PITCH_DOWN_MAX + 1e-6 and gap >= CLEARANCE_MM - 1e-6
        return (head_clearance(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z),
                pose_clear(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z))
    motion.step(10.0, dt)
    for _ in range(100):
        motion.step(motion.now + dt, dt)
    absolute(motion, motion.now)
    bad = short = 0
    print(f"{'interior' if interior else 'full'} pass, reach model {active_model()}")
    print(f"{'step':18} {'request y/p/r/z':>22} {'expected y/p/r/z':>24} {'held y/p/r/z':>24}  closest gap")
    for s in plan(interior):
        go(motion, s, motion.now)
        closest = math.inf
        for _ in range(int(((s.move_s or MOVE_S) + SETTLE_S + HOLD_S) / dt)):
            motion.step(motion.now + dt, dt)
            gap, clear = reading(motion.pose)
            closest = min(closest, gap)
            bad += not clear
        ey, ep, er, ez = expected(s)
        p = motion.pose
        exact = abs(p.yaw - ey) < 0.5 and abs(p.pitch - ep) < 0.5 and abs(p.roll - er) < 0.5 and abs(p.z - ez) < 5e-4
        # Never further out than the static expectation, nor more rolled or lower. Under the refined model the
        # writer may hold a step short of it, by design, while the modelled head (its history, the delay hull,
        # re-seating from the other axes' motion) still reaches further than the static reach assumes; a move
        # that needs the pitch to come up at the edge can then hold the pitch too (every command still reads
        # clear: ``bad`` above).
        within = (abs(p.yaw) <= abs(ey) + 0.5 and p.yaw * ey >= -0.25 and abs(p.roll) <= abs(er) + 0.5
                  and p.z >= ez - 5e-4 and (refined or p.pitch <= ep + 0.5))
        ok = within if (refined or s.dynamic) else exact
        short += ok and not exact
        bad += not ok
        print(f"{s.label:18} {s.yaw:5.1f}/{s.pitch:5.1f}/{s.roll:4.1f}/{s.z * 1000:4.1f} "
              f"{ey:6.1f}/{ep:5.1f}/{er:4.1f}/{ez * 1000:5.1f} {p.yaw:6.1f}/{p.pitch:5.1f}/{p.roll:4.1f}/{p.z * 1000:5.1f}"
              f"  {closest:5.1f} mm  {'OK' if exact else 'SHORT' if ok else 'MISMATCH'}")
    if short:
        print(f"\n{short} steps held short of the static expectation (never past it)")
    print("\nsim:", "every command clear of the shell and as expected" if not bad else f"{bad} problems")
    return 1 if bad else 0


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def _euler(matrix) -> tuple[float, float, float]:
    from scipy.spatial.transform import Rotation

    return tuple(Rotation.from_matrix(np.asarray(matrix)[:3, :3]).as_euler("xyz", degrees=True))


def analyze(session: Path, min_mm: float | None = None) -> int:
    """PASS / FAIL / INCONCLUSIVE from the measured head poses, then the servo error per hold.

    The verdict is head_reach.analyze_session's: the mesh gap of every *measured* pose over each
    step's transition and hold, the wake, any abort's hold and recovery, and the tuck, with
    coverage, the largest telemetry gap and every excluded sample reported; lifecycle phases
    apart. Exit 0 PASS, 1 FAIL, 2 INCONCLUSIVE. The per-hold table adds command vs measured,
    the servo error per motor and the sag at the pitch cap, by approach direction.
    """
    from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics

    from loopy.motion.reach import head_clearance, pitch_reach

    cap_pitch = pitch_reach()  # the active model's straight-down limit

    sys.path.insert(0, str(HERE))
    import head_reach  # the raw-mesh model needs coal, which the app's .venv has

    model = head_reach.MeshClearance()
    report = head_reach.analyze_session(session, model, head_reach.MIN_MM if min_mm is None else min_mm)
    head_reach.print_report(report)
    verdict = report["verdict"]
    steps_log = _rows(session / "steps.jsonl")
    targets = _rows(session / "targets.jsonl")
    states = [r for r in _rows(session / "robot_state.jsonl") if (r.get("value") or {}).get("head_pose")]
    t_targets = np.array([r["t"] for r in targets])
    kin = AnalyticalKinematics(automatic_body_yaw=False)
    begun = {r["n"]: r for r in steps_log if r["kind"] == "step"}
    move_s = MOVE_S + SETTLE_S
    print(f"\n{'hold':22} {'cmd y/p/r':>17} {'meas - cmd y/p/r':>18} {'x/z mm':>11} {'servo error per motor, deg':>44}"
          f" {'gap cmd':>7} {'min gap meas':>12}")
    rows, missing = [], []
    for hold in (r for r in steps_log if r["kind"] == "hold"):
        t0, t1 = begun[hold["n"]]["t"] + move_s, hold["t"]
        cmds = [targets[i] for i in range(np.searchsorted(t_targets, t0), np.searchsorted(t_targets, t1))]
        window = [r["value"] for r in states if t0 <= r["t"] <= t1]
        if not cmds or not window:
            missing.append(f"#{hold['n']} {hold['label']}: {len(cmds)} commands, {len(window)} telemetry samples")
            continue
        head = np.asarray(cmds[-1]["head"])
        body = float(cmds[-1]["body_yaw"] or 0.0)
        c = np.array(_euler(head))
        m = np.mean([np.degrees([v["head_pose"]["roll"], v["head_pose"]["pitch"], v["head_pose"]["yaw"]])
                     for v in window], axis=0)
        mx = np.mean([v["head_pose"]["x"] for v in window]) * 1000
        mz = np.mean([v["head_pose"]["z"] for v in window]) * 1000
        if all(v.get("head_joints") and v.get("target_head_joints") for v in window):
            dq = np.degrees(np.mean([np.subtract(v["head_joints"], v["target_head_joints"]) for v in window], axis=0))
        else:  # older sessions: invert the measured pose with the daemon's own (analytical) model
            q_cmd = kin.ik(head, body_yaw=body)
            q_meas = np.mean([kin.ik(_pose(v["head_pose"]), body_yaw=float(v.get("body_yaw") or 0.0))
                              for v in window], axis=0)
            dq = np.degrees(q_meas - q_cmd)
        gap_cmd = head_clearance(c[0], c[1], c[2], math.degrees(body), head[0, 3], head[1, 3], head[2, 3])
        gap_meas = min(model(_pose(v["head_pose"]), float(v.get("body_yaw") or 0.0)) * 1000 for v in window)
        rows.append((hold["label"], c, m - c))
        print(f"{hold['label']:22} {c[2]:5.1f}/{c[1]:5.1f}/{c[0]:4.1f} {m[2] - c[2]:+6.1f}/{m[1] - c[1]:+5.1f}/"
              f"{m[0] - c[0]:+4.1f} {mx:5.1f}/{mz:5.1f} {' '.join(f'{d:+5.1f}' for d in dq[1:])}   "
              f"{gap_cmd:6.1f} {gap_meas:12.1f}")
    for line in missing:
        print(f"  no hold data: {line}")
    level = [e[1] for label, c, e in rows if abs(c[2]) < 1 and c[1] >= 5]
    if level:
        print(f"\npitch sag at yaw 0, commanded 5-{max(c[1] for _l, c, _e in rows):.0f}: "
              f"{min(level):+.1f}..{max(level):+.1f} deg (median {np.median(level):+.1f})")
    # The sag at the cap, by approach: from above (the previous hold was higher, pitch rising) or below.
    cap, previous = {"from above": [], "from below": []}, None
    for _label, c, e in rows:
        if previous is not None and abs(c[2]) < 1 and c[1] >= cap_pitch - 1.0 and abs(c[1] - previous) > 1:
            cap["from above" if c[1] > previous else "from below"].append(c[1] + e[1])
        previous = c[1]
    for way, measured in cap.items():
        print(f"measured pitch at the cap ({cap_pitch:.1f} commanded), {way}: "
              + (", ".join(f"{v:.1f}" for v in measured) if measured else "no hold"))
    # Looking up the head sits higher than commanded: each hold looking up, and the level hold after it.
    up = [(label, c[1], -e[1]) for label, c, e in rows if c[1] < -1 or label.startswith("up")]
    if up:
        print(f"rise (holds; degrees higher than commanded; the worst case allows {head_reach.RISE_UP_DEG:g} looking "
              f"up, {head_reach.RISE_LEVEL_DEG:g} level): " + ", ".join(f"{label} at {p:.1f}: {r:+.1f}" for label, p, r in up))
    if missing and verdict == head_reach.PASS:
        verdict = head_reach.INCONCLUSIVE
        print("\nholds without telemetry: INCONCLUSIVE")
    print(f"\nverdict: {verdict}")
    return head_reach.EXIT[verdict]


def servo_check(session: Path) -> int:
    """Refined sweeps: the recorded commands through the servo model, every measured yaw against its box.

    Exit 0 when no measured yaw (outside contact and its aftermath) leaves the modelled box, 1 when
    one does. Reported per step and per regime (hold, transition, reversal), with the largest miss.
    """
    s = _recorded_session(session)
    if s is None:
        print("\nservo model: no usable commands and telemetry")
        return head_reach_exit("INCONCLUSIVE")
    import servo_data as sd

    from loopy.motion.reach import refined

    boxes = sd.replay_boxes(s, refined().params)
    r = sd.yaw_residuals(s, boxes)
    reg = sd.regimes(s)
    print(f"\nservo model ({refined().params}):")
    for name, sel in (("hold", reg["hold"] & ~reg["reversal"]), ("transition", reg["transition"] & ~reg["reversal"]),
                      ("reversal", reg["reversal"]), ("all", np.ones(len(s.use), bool))):
        v = r["outward"][s.use & sel]
        print(f"  measured yaw past the box, {name:10}: n {len(v):5d}, outside {int((v > 0).sum())}, "
              f"max {v.max() if len(v) else 0:.2f} deg")
    worst = r["outward"][s.use]
    return 1 if len(worst) and worst.max() > 0 else 0


def _recorded_session(session: Path):
    """A sweep's commands and telemetry as a servo_data.Session (re-timed, scored by the mesh), or None."""
    sys.path.insert(0, str(HERE))
    import head_reach
    import servo_data as sd

    loaded = sd.load_raw(session)
    if loaded is None:
        return None
    cmd, meas = loaded
    model = head_reach.MeshClearance()
    gaps = np.array([model(_pose({"roll": math.radians(r[1]), "pitch": math.radians(r[2]), "yaw": math.radians(r[3]),
                                  "x": r[5] / 1000, "y": r[6] / 1000, "z": r[7] / 1000}), math.radians(r[4])) * 1000
                     for r in meas])
    return sd.Session(session.name, cmd, meas, gaps)


def rise_check(session: Path) -> int:
    """Worst case: every usable measured sample against the rise (head_reach.rise), how far above the lowest
    command it may reflect (0.10-0.35 s before) the head sat. Exit 1 when one sat higher than the table allows."""
    s = _recorded_session(session)
    if s is None:
        print("\nrise: no usable commands and telemetry")
        return head_reach_exit("INCONCLUSIVE")
    import head_reach

    d = head_reach.rise_samples([s])
    if not len(d["u"]):
        print("\nrise: no usable samples")
        return head_reach_exit("INCONCLUSIVE")
    rise = d["u"] - d["pitch"]
    over = rise - np.array([head_reach.rise(u) for u in d["u"]])
    print("\nrise, every usable sample (degrees higher than the lowest command it may reflect):")
    for label, sel in (("looking up (command < 0)", d["u"] < 0), ("level or down", d["u"] >= 0)):
        if sel.any():
            i = int(np.argmax(rise[sel]))
            print(f"  {label:26} n {int(sel.sum()):5d}  most {rise[sel][i]:+5.1f} at {d['u'][sel][i]:5.1f} commanded "
                  f"(allowed {head_reach.rise(d['u'][sel][i]):g}); past the worst case: {int((over[sel] > 0).sum())}")
    return 1 if over.max() > 0 else 0


def head_reach_exit(verdict: str) -> int:
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[verdict]


def worse_exit(a: int, b: int) -> int:
    """The more severe of two exits: FAIL (1) over INCONCLUSIVE (2) over PASS (0)."""
    return max(a, b, key=(0, 2, 1).index)


def _pose(h: dict) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [h["roll"], h["pitch"], h["yaw"]]).as_matrix()
    T[:3, 3] = [h["x"], h["y"], h["z"]]
    return T


# ----- attended -------------------------------------------------------------------------------------

class Telemetry(threading.Thread):
    """10 Hz /api/state/full to robot_state.jsonl; keeps the latest head yaw/pitch/body in degrees."""

    def __init__(self, host: str, out: Path, hz: float = 10.0):
        super().__init__(daemon=True)
        self.host, self.out, self.period = host, out, 1 / hz
        self.stop = threading.Event()
        self.latest: tuple[float, float, float, float] | None = None  # t, yaw, pitch, body

    def run(self):
        with self.out.open("a", encoding="utf-8") as handle:
            while not self.stop.is_set():
                t = time.monotonic()
                row = {"t": t}
                try:
                    with urllib.request.urlopen(f"http://{self.host}:8000/api/state/full?{STATE_QUERY}",
                                                timeout=2) as r:
                        value = json.loads(r.read())
                    row["value"] = value
                    hp = value.get("head_pose")
                    if isinstance(hp, dict):
                        self.latest = (t, math.degrees(hp["yaw"]), math.degrees(hp["pitch"]),
                                       math.degrees(value.get("body_yaw") or 0.0))
                except Exception as exc:  # noqa: BLE001 - a failed read is data
                    row["error"] = type(exc).__name__
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                self.stop.wait(max(0.0, self.period - (time.monotonic() - t)))


class TargetLog:
    """Records the writer's ``set_target`` calls from a background thread, through a bounded queue.

    On the writer's tick a call costs one ``put_nowait``: serialising and writing happen on the
    recorder thread, off the event loop. When the queue is full the row is dropped and counted,
    never waited for; ``stats()`` reports the drops.
    """

    _STOP = object()

    def __init__(self, path: Path, maxsize: int = TARGET_QUEUE, clock=time.monotonic):
        self.path, self.clock = path, clock
        self.queue: queue.Queue = queue.Queue(maxsize)
        self.queued = self.dropped = self.written = 0
        self.failed: str | None = None
        self.closed = False
        self._thread = threading.Thread(target=self._drain, name="reach-sweep-targets", daemon=True)

    def start(self) -> TargetLog:
        self._thread.start()
        return self

    def wrap(self, set_target):
        def logged(**kw):
            set_target(**kw)
            self.record(kw)
        return logged

    def record(self, kw: dict) -> None:
        if self.closed:
            self.dropped += 1
            return
        try:
            self.queue.put_nowait((self.clock(), kw))
            self.queued += 1
        except queue.Full:
            self.dropped += 1

    @staticmethod
    def row(t: float, kw: dict) -> str:
        return json.dumps({"t": t, **{k: np.asarray(v).tolist() if v is not None and not isinstance(v, float) else v
                                      for k, v in kw.items()}})

    def _drain(self) -> None:
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                while True:
                    item = self.queue.get()
                    if item is self._STOP:
                        break
                    handle.write(self.row(*item) + "\n")
                    self.written += 1
                    if self.queue.empty():
                        handle.flush()
        except Exception as exc:  # noqa: BLE001 - reported in stats(); the queue then fills and drops
            self.failed = type(exc).__name__

    def close(self, timeout: float = 5.0) -> None:
        if self.closed:
            return
        self.closed = True
        if self._thread.is_alive():
            try:
                self.queue.put(self._STOP, timeout=timeout)
            except queue.Full:
                self.failed = self.failed or "close_timed_out"
            self._thread.join(timeout)

    def stats(self) -> dict:
        return {"queued": self.queued, "written": self.written, "dropped": self.dropped, "failed": self.failed}


class EventLog:
    """steps.jsonl: one row per step, hold, abort and recovery event (rare; written on the loop)."""

    def __init__(self, path: Path):
        self.handle = path.open("a", encoding="utf-8")

    def __call__(self, kind: str, **values) -> None:
        self.handle.write(json.dumps({"t": time.monotonic(), "wall": time.time(), "kind": kind, **values}) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


@dataclass(frozen=True)
class Timing:
    move_s: float = MOVE_S
    settle_s: float = SETTLE_S
    hold_s: float = HOLD_S
    wake_settle_s: float = 1.0
    wake_timeout_s: float = 15.0
    sleep_timeout_s: float = 60.0
    poll_s: float = 0.1
    watch_s: float = WATCH_S
    stale_s: float = STALE_S
    grace_s: float = STARTUP_GRACE_S
    lag_s: float = LAG_WINDOW_S
    abort_deg: float = ABORT_DEG
    abort_after_s: float = ABORT_AFTER_S


DEFAULT_TIMING = Timing()


class Watchdog:
    """Stops the sweep on missing or stale telemetry, a dead writer, or a head far from its command.

    It runs from the moment the writer starts, through wake, transitions, holds, the closing tuck
    and any recovery. Tripping holds the current command at once (``Motion.hold_body``: the body
    goes to HELD at the commanded pose and the writer keeps sending it) and sets ``tripped``.
    """

    def __init__(self, motion, telemetry, writer: asyncio.Task, timing: Timing = DEFAULT_TIMING,
                 clock=time.monotonic):
        self.motion, self.telemetry, self.writer, self.timing, self.clock = motion, telemetry, writer, timing, clock
        self.started = clock()
        self.history: deque[tuple[float, float, float]] = deque()  # (t, commanded yaw, commanded pitch)
        self.deviation = True  # judge the head against its command (off during a recovery)
        self.reason: str | None = None
        self.tripped = asyncio.Event()
        self.over_since: float | None = None
        self.last_deviation: float | None = None

    def rearm(self, *, deviation: bool) -> None:
        self.reason, self.over_since, self.deviation = None, None, deviation
        self.tripped.clear()

    def _remember(self, now: float) -> None:
        pose = self.motion.pose
        self.history.append((now, pose.yaw, pose.pitch))
        while self.history and self.history[0][0] < now - self.timing.lag_s - 2.0:
            self.history.popleft()

    def check(self) -> str | None:
        """The reason to stop now, if any."""
        t = self.timing
        now = self.clock()
        self._remember(now)
        if self.writer.done():
            error = None if self.writer.cancelled() else self.writer.exception()
            return f"writer stopped ({type(error).__name__ if error is not None else 'no error'})"
        latest = self.telemetry.latest
        if latest is None:
            return f"no telemetry within {t.grace_s:g} s of the start" if now - self.started > t.grace_s else None
        age = now - latest[0]
        if age > t.stale_s:
            return f"telemetry stale ({age:.2f} s old)"
        if not self.deviation:
            self.over_since = None
            return None
        sample_t, yaw, pitch = latest[0], latest[1], latest[2]
        window = [(y, p) for tc, y, p in self.history if sample_t - t.lag_s <= tc <= sample_t + t.watch_s]
        if not window:
            window = [min(self.history, key=lambda h: abs(h[0] - sample_t))[1:]]
        dev = min(max(abs(yaw - y), abs(pitch - p)) for y, p in window)
        self.last_deviation = dev
        if dev <= t.abort_deg:
            self.over_since = None
            return None
        self.over_since = now if self.over_since is None else self.over_since
        if now - self.over_since > t.abort_after_s:
            return f"head {dev:.1f} deg from its command for {now - self.over_since:.1f} s"
        return None

    def trip(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason
            self.motion.hold_body()  # hold the current command; nothing re-centres or tucks by itself
            self.tripped.set()

    async def run(self) -> None:
        while True:
            if self.reason is None:
                reason = self.check()
                if reason is not None:
                    self.trip(reason)
            else:
                self._remember(self.clock())
            await asyncio.sleep(self.timing.watch_s)


class Sweep:
    """The attended sweep through the one writer (``Motion.run``), with its watchdog and recovery.

    ``mini`` only needs ``set_target`` (the writer's); ``telemetry.latest`` is (t, yaw, pitch, body)
    in monotonic seconds and degrees or None; ``say`` is an async speaker; ``operator_ready`` waits
    for Enter and returns False when it cannot (stdin closed); ``interrupt`` is set by Ctrl-C.
    """

    def __init__(self, motion, mini, telemetry, step_list: list[Step], *, say, operator_ready, event,
                 interrupt: asyncio.Event | None = None, targets: TargetLog | None = None,
                 timing: Timing = DEFAULT_TIMING, clock=time.monotonic, out=print):
        self.motion, self.mini, self.telemetry, self.steps = motion, mini, telemetry, step_list
        self.say, self.operator_ready, self.event = say, operator_ready, event
        self.interrupt = interrupt if interrupt is not None else asyncio.Event()
        self.targets, self.timing, self.clock, self.out = targets, timing, clock, out
        self.rows: list[dict] = []
        self.aborts: list[str] = []
        self.outcome: str | None = None  # done, recovered, exited, writer_dead
        self.writer: asyncio.Task | None = None
        self.watchdog: Watchdog | None = None

    async def run(self) -> str:
        self.out(STOP_HINT, flush=True)
        self.writer = asyncio.create_task(self.motion.run(self.mini), name="reach-sweep-writer")
        self.watchdog = Watchdog(self.motion, self.telemetry, self.writer, self.timing, self.clock)
        watch = asyncio.create_task(self.watchdog.run(), name="reach-sweep-watchdog")
        try:
            reason = await self._watched(self._sequence())
            if reason is None:
                reason = await self._watched(self._finish())
            if reason is None:
                self.outcome = "done"
            while reason is not None:
                reason = await self._stop_and_recover(reason)
        finally:
            watch.cancel()
            self.writer.cancel()
            await asyncio.gather(watch, self.writer, return_exceptions=True)
            self._report_targets()
        return self.outcome

    async def _watched(self, coro) -> str | None:
        """Run ``coro`` until it ends (its result: None or a reason) or the watchdog or Ctrl-C stops it."""
        task = asyncio.ensure_future(coro)
        tripped = asyncio.ensure_future(self.watchdog.tripped.wait())
        stop = asyncio.ensure_future(self.interrupt.wait())
        try:
            await asyncio.wait({task, tripped, stop}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in (tripped, stop):
                waiter.cancel()
        if self.watchdog.reason is None and self.interrupt.is_set():
            self.watchdog.trip("operator stop (Ctrl-C)")
        if self.watchdog.reason is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return self.watchdog.reason
        return task.result()

    async def _operator(self) -> bool:
        """Enter: True. Ctrl-C, or no way to read Enter: False."""
        ready = asyncio.ensure_future(self.operator_ready())
        stop = asyncio.ensure_future(self.interrupt.wait())
        try:
            done, _ = await asyncio.wait({ready, stop}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in (ready, stop):
                waiter.cancel()
        return ready in done and not self.interrupt.is_set() and ready.result() is not False

    async def _stop_and_recover(self, reason: str) -> str | None:
        """Hold (the watchdog already did), wait for the operator, then recover slowly. The next reason, if any."""
        motion = self.motion
        self.aborts.append(reason)
        self.interrupt.clear()  # the Ctrl-C that stopped the sweep is consumed; the next one exits
        p = motion.pose
        self.event("abort", reason=reason, state=str(motion.body.state),
                   command=[round(p.yaw, 1), round(p.pitch, 1), round(p.roll, 1), round(p.body, 1), round(p.z * 1000, 1)])
        self.out(f"ABORT: {reason}. Holding the current command; nothing re-centres or tucks by itself.", flush=True)
        if self.writer.done():
            self.outcome = "writer_dead"
            self.event("no_recovery", reason="writer stopped")
            self.out("The writer has stopped, so no recovery can run from here. The robot holds its last target; "
                     "recover it from the Reachy dashboard.", flush=True)
            await self.say("Stopped. The writer is down.")
            return None
        await self.say("Stopped, holding. Press Enter at the pane to recover.")
        self.out("Press Enter to recover slowly (the head clears the shell and re-centres, the body comes home, "
                 "then it tucks), or Ctrl-C to exit with the robot holding.", flush=True)
        if not await self._operator():
            self.outcome = "exited"
            self.event("exit_without_recovery")
            self.out("Exiting without recovery; the robot keeps holding its last target.", flush=True)
            return None
        self.watchdog.rearm(deviation=False)  # the head may rest on the shell; staleness and the writer still count
        changed = motion.wind_down(rates=recovery_rates())
        self.event("recover", changed=changed, state=str(motion.body.state))
        self.out("Recovering at half speed.", flush=True)
        reason = await self._watched(self._until_asleep("recovery"))
        if reason is None:
            self.outcome = "recovered"
            self.event("asleep", state=str(motion.body.state))
            await self.say("Recovered and tucked in.")
        return reason

    async def _until_asleep(self, label: str) -> str | None:
        from loopy.motion.body import BodyState

        t = self.timing
        deadline = self.clock() + t.sleep_timeout_s
        while self.motion.body.state != BodyState.ASLEEP:
            if self.clock() > deadline:
                return f"{label}: not asleep after {t.sleep_timeout_s:g} s ({self.motion.body.state})"
            await asyncio.sleep(t.poll_s)
        return None

    async def _sequence(self) -> str | None:
        from loopy.motion.body import BodyState

        motion, t = self.motion, self.timing
        # The planned steps, so the analyzer can tell a step that never ran from one never planned.
        self.event("plan", steps=[st.label for st in self.steps])
        self.event("wake_body", changed=motion.wake_body())
        deadline = self.clock() + t.wake_timeout_s
        while motion.body.state != BodyState.AWAKE:
            if self.clock() > deadline:
                return f"did not wake within {t.wake_timeout_s:g} s ({motion.body.state})"
            await asyncio.sleep(t.poll_s)
        self.event("awake", state=str(motion.body.state))
        await asyncio.sleep(t.wake_settle_s)
        absolute(motion, motion.now)
        await self.say("Reach sweep. Slow moves.")
        for n, s in enumerate(self.steps, 1):
            if motion.body.state != BodyState.AWAKE:
                return f"body left awake ({motion.body.state}) before step {n}"
            ey, ep, er, ez = expected(s)
            self.out(f"[{n}] {s.label}: request yaw {s.yaw} pitch {s.pitch} roll {s.roll} z {s.z * 1000:.0f} mm"
                     f" -> expect {ey:.1f}/{ep:.1f}/{er:.1f}/{ez * 1000:.1f}", flush=True)
            await self.say(s.spoken)
            go(motion, s, motion.now, t.move_s)
            self.event("step", n=n, label=s.label, request=[s.yaw, s.pitch, s.roll, s.z], expect=[ey, ep, er, ez],
                       dynamic=s.dynamic)
            await asyncio.sleep((s.move_s or t.move_s) + t.settle_s)
            t_end, devs, meas = self.clock() + t.hold_s, [], []
            while self.clock() < t_end:
                latest = self.telemetry.latest
                if latest and self.clock() - latest[0] < t.stale_s:
                    _, my, mp, mb = latest
                    devs.append(max(abs(my - motion.pose.yaw), abs(mp - motion.pose.pitch)))
                    meas.append((my, mp, mb))
                await asyncio.sleep(t.poll_s)
            m = np.mean(meas, axis=0).round(1).tolist() if meas else None
            row = {"n": n, "label": s.label,
                   "command": [round(motion.pose.yaw, 1), round(motion.pose.pitch, 1), round(motion.pose.body, 1)],
                   "command_roll_z": [round(motion.pose.roll, 1), round(motion.pose.z * 1000, 1)],
                   "measured": m, "max_dev": round(max(devs), 1) if devs else None}
            self.rows.append(row)
            self.event("hold", **row)
            flag = "" if not devs or max(devs) <= WARN_DEG else "  <-- measured lags command"
            self.out(f"     command y/p/body {row['command']}  measured {m}  max dev {row['max_dev']}{flag}", flush=True)
        return None

    async def _finish(self) -> str | None:
        from loopy.motion.expression import Offsets, PoseSpec

        motion, t = self.motion, self.timing
        motion.expression.player.goto(PoseSpec("sweep-centre", Offsets(), t.move_s, True), motion.now)
        await asyncio.sleep(t.move_s + 0.5)
        self.event("wind_down", changed=motion.wind_down())
        reason = await self._until_asleep("tuck")
        if reason is None:
            self.event("asleep", state=str(motion.body.state))
            await self.say("Tucked in.")
        return reason

    def _report_targets(self) -> None:
        if self.targets is None:
            return
        self.targets.close()
        stats = self.targets.stats()
        self.event("target_log", **stats)
        if stats["dropped"] or stats["failed"]:
            self.out(f"WARNING: the target log dropped {stats['dropped']} set_target rows"
                     f"{' and failed (' + stats['failed'] + ')' if stats['failed'] else ''}: "
                     "targets.jsonl is incomplete.", flush=True)
        else:
            self.out(f"target log: {stats['written']} set_target rows, none dropped", flush=True)


async def wait_for_enter() -> bool:
    """Enter in the pane: True; stdin closed: False. Reads on a daemon thread so exit never waits on it."""
    try:  # ignore anything typed before the stop
        import termios
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (ImportError, OSError, ValueError):
        pass
    loop = asyncio.get_running_loop()
    done = loop.create_future()

    def read() -> None:
        try:
            line = sys.stdin.readline()
        except (OSError, ValueError):
            line = ""
        loop.call_soon_threadsafe(lambda: done.done() or done.set_result(line != ""))

    threading.Thread(target=read, name="reach-sweep-enter", daemon=True).start()
    return await done


async def attended(args) -> Path:
    from audition import Announcer
    from reachy_mini import ReachyMini

    from loopy.runtime.app import health_snapshot
    from loopy.devices.devices import owner_lock_path, robot_owner
    from loopy.devices.health import RobotHealth
    from loopy.motion.motion import Motion, initial_pose

    if not sys.stdin.isatty():
        raise SystemExit("run --apply from an interactive terminal: recovery after a stop waits for Enter")
    out = SESSIONS / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-reach-sweep"
    out.mkdir(parents=True)
    event = EventLog(out / "steps.jsonl")
    interrupt = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, interrupt.set)

    class HeldPolicyMini(ReachyMini):
        def set_automatic_body_yaw(self, enabled):
            return None  # never change the daemon's body-yaw policy

    telemetry = Telemetry(args.host, out / "robot_state.jsonl")
    targets = TargetLog(out / "targets.jsonl")
    announcer = Announcer()
    say = lambda text: asyncio.to_thread(announcer.say, text)  # noqa: E731 - never block the writer's loop
    outcome = None
    try:
        with robot_owner(owner_lock_path(ROOT, EXPECTED_ID)), RobotHealth(args.host) as health:
            state = await asyncio.to_thread(health_snapshot, health, EXPECTED_ID)
            if state.get("control_mode") != "enabled":
                raise SystemExit("motors are not enabled; enable them (with the user's confirmation) first")
            with HeldPolicyMini(host=args.host, connection_mode="network", spawn_daemon=False,
                                media_backend="no_media", log_level="WARNING") as mini:
                state = await asyncio.to_thread(health_snapshot, health, EXPECTED_ID)
                targets.start()
                mini.set_target = targets.wrap(mini.set_target)
                motion = Motion(initial_pose(mini, state), enabled=True, track=False, sway=False, expressiveness=0.0,
                                reach_model=args.reach_model)
                telemetry.start()
                event("reach_model", model=args.reach_model)
                sweep = Sweep(motion, mini, telemetry, plan(args.interior), say=say,
                              operator_ready=wait_for_enter, event=event, interrupt=interrupt, targets=targets,
                              timing=Timing(stale_s=args.stale_s))
                outcome = await sweep.run()
    finally:
        telemetry.stop.set()
        targets.close()
        announcer.close()
        event.close()
    print(f"\n{outcome}; logged to {out}")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--reach-model", choices=("worst", "refined"), default="worst",
                       help="the head-shell envelope the writer uses (reachy_reach.use_model)")
    s = sub.add_parser("sim", parents=[model])
    s.add_argument("--interior", action="store_true", help="the short first pass, well inside the limits")
    r = sub.add_parser("run", parents=[model])
    r.add_argument("--apply", action="store_true")
    r.add_argument("--interior", action="store_true", help="the short first pass, well inside the limits")
    r.add_argument("--host", default="reachy-mini.local")
    r.add_argument("--stale-s", type=float, default=STALE_S, help="stop when the newest telemetry is older")
    a = sub.add_parser("analyze", parents=[model])
    a.add_argument("session", type=Path)
    a.add_argument("--min-mm", type=float, default=None, help="measured-pose clearance that passes (default 1 mm)")
    args = p.parse_args(argv)
    from loopy.motion.reach import use_model

    use_model(args.reach_model)
    if args.cmd == "sim":
        return simulate(args.interior)
    if args.cmd == "analyze":
        verdict = analyze(args.session.expanduser(), args.min_mm)
        if args.reach_model == "refined":
            verdict = max(verdict, servo_check(args.session.expanduser()))
        else:
            verdict = worse_exit(verdict, rise_check(args.session.expanduser()))
        return verdict
    chosen = plan(args.interior)
    print(f"{'interior' if args.interior else 'full'} pass, reach model {args.reach_model}, {len(chosen)} steps")
    for n, s in enumerate(chosen, 1):
        ey, ep, er, ez = expected(s)
        print(f"[{n:2}] {s.label:20} request yaw {s.yaw:5.1f} pitch {s.pitch:5.1f} roll {s.roll:4.1f} z {s.z * 1000:4.1f}"
              f" -> writer holds {ey:5.1f}/{ep:5.1f}/{er:4.1f}/{ez * 1000:4.1f}")
    print(f"\n{STOP_HINT}")
    if not args.apply:
        print("\npreview only: nothing touched. Stop the Loopy app first, then add --apply with the user present.")
        return 0
    asyncio.run(attended(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
