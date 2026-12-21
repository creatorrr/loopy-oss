"""The attended reach sweep's stop handling, offline: fakes for the robot, telemetry, speech and Enter."""
from __future__ import annotations

import asyncio
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "measurements"))

import reach_sweep  # noqa: E402
from reach_sweep import Step, Sweep, TargetLog, Timing  # noqa: E402

from loopy.motion.body import BodyState, Pose  # noqa: E402
from loopy.motion.expression import SLEW  # noqa: E402
from loopy.motion.motion import Motion  # noqa: E402

FAST = Timing(move_s=0.4, settle_s=0.1, hold_s=0.2, wake_settle_s=0.05, poll_s=0.02, watch_s=0.02,
              stale_s=0.5, grace_s=0.4, lag_s=0.4, abort_after_s=0.3, sleep_timeout_s=40.0)
STEPS = [Step("centre", "Centre.", 0, 0), Step("turn", "Yaw 10.", 10, 0), Step("back", "Back to zero.", 0, 0)]


class FakeMini:
    """Records the writer's set_target calls; can fail like a lost SDK link."""

    def __init__(self, fail_after: int | None = None):
        self.calls: list[tuple[float, dict]] = []
        self.fail_after = fail_after

    def set_target(self, **kw):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise ConnectionError("link lost")
        self.calls.append((time.monotonic(), kw))


class FakeTelemetry:
    """Publishes the command as the robot would: ``lag`` late, stamped now, with an optional yaw error."""

    def __init__(self, motion, *, lag=0.15, period=0.05, silent=False):
        self.motion, self.lag, self.period = motion, lag, period
        self.latest = None
        self.paused = silent
        self.offset = 0.0
        self.history: deque = deque()
        self.naive_max = 0.0  # largest |measured - current command|: what a lag-blind check would see

    async def run(self):
        while True:
            now = time.monotonic()
            p = self.motion.pose
            self.history.append((now, p.yaw, p.pitch, p.body))
            while len(self.history) > 1 and self.history[1][0] <= now - self.lag:
                self.history.popleft()
            if not self.paused:
                _, yaw, pitch, body = self.history[0]
                self.latest = (now, yaw + self.offset, pitch, body)
                self.naive_max = max(self.naive_max, abs(yaw + self.offset - p.yaw), abs(pitch - p.pitch))
            await asyncio.sleep(self.period)


class Rig:
    """One sweep with fakes; ``hooks`` run when a line is spoken."""

    def __init__(self, *, steps=STEPS, timing=FAST, mini=None, telemetry=None, operator=True, targets=None):
        self.motion = Motion(Pose(), enabled=True, track=False, sway=False, expressiveness=0.0)
        self.mini = mini or FakeMini()
        self.telemetry = telemetry or FakeTelemetry(self.motion)
        self.telemetry.motion = self.motion
        self.spoken: list[str] = []
        self.printed: list[str] = []
        self.events: list[tuple[float, str, dict]] = []
        self.hooks: dict[str, object] = {}
        self.enter = asyncio.Event()
        self.operator = operator  # True: wait for self.enter; False: stdin closed
        self.operator_calls = 0
        self.wind_downs: list[dict | None] = []
        original = self.motion.wind_down

        def wind_down(rates=None):
            self.wind_downs.append(rates)
            return original(rates=rates)

        self.motion.wind_down = wind_down
        self.interrupt = asyncio.Event()
        self.sweep = Sweep(self.motion, self.mini, self.telemetry, steps, say=self.say,
                           operator_ready=self.ready, event=self.event, interrupt=self.interrupt,
                           targets=targets, timing=timing, out=self.out)

    async def say(self, text):
        self.spoken.append(text)
        hook = self.hooks.pop(text, None)
        if hook is not None:
            hook()

    async def ready(self):
        self.operator_calls += 1
        if not self.operator:
            return False
        await self.enter.wait()
        self.enter.clear()
        return True

    def event(self, kind, **values):
        self.events.append((time.monotonic(), kind, values))

    def out(self, *parts, **_):
        self.printed.append(" ".join(map(str, parts)))

    def kinds(self):
        return [kind for _, kind, _ in self.events]

    def first(self, kind, **match):
        return next(e for e in self.events if e[1] == kind and all(e[2].get(k) == v for k, v in match.items()))

    async def start(self):
        self.feed = asyncio.create_task(self.telemetry.run())
        self.task = asyncio.create_task(self.sweep.run())

    async def until(self, condition, timeout=20.0):
        deadline = time.monotonic() + timeout
        while not condition():
            assert not self.task.done() or condition(), "sweep ended early"
            assert time.monotonic() < deadline, "timed out"
            await asyncio.sleep(0.02)

    async def finish(self, timeout=60.0):
        try:
            return await asyncio.wait_for(self.task, timeout)
        finally:
            self.feed.cancel()
            await asyncio.gather(self.feed, return_exceptions=True)


def heads_between(mini, t0, t1):
    return [np.asarray(kw["head"]) for t, kw in mini.calls if t0 <= t <= t1]


def test_no_line_promises_a_voice_stop():
    lines = [s.spoken for s in reach_sweep.steps() + reach_sweep.interior_steps()]
    lines += [reach_sweep.__doc__, reach_sweep.STOP_HINT]
    assert not any("say stop" in line.lower() for line in lines)
    assert "Ctrl-C" in reach_sweep.STOP_HINT and "Enter" in reach_sweep.STOP_HINT


async def test_completed_sweep_speaks_no_stop_promise_and_tucks():
    rig = Rig()
    await rig.start()
    assert await rig.finish() == "done"
    assert rig.motion.body.state == BodyState.ASLEEP
    assert rig.wind_downs == [None]  # the normal tuck, at full rates
    assert not any("stop" in line.lower() for line in rig.spoken)
    assert any("Ctrl-C" in line for line in rig.printed)
    assert [e[2]["label"] for e in rig.events if e[1] == "hold"] == ["centre", "turn", "back"]
    assert "abort" not in rig.kinds() and rig.operator_calls == 0


async def test_stale_telemetry_mid_transition_stops_holds_and_waits_for_enter():
    timing = Timing(**{**FAST.__dict__, "move_s": 1.2})
    rig = Rig(timing=timing)
    rig.hooks["Yaw 10."] = lambda: asyncio.get_running_loop().call_later(0.1, setattr, rig.telemetry, "paused", True)
    await rig.start()
    await rig.until(lambda: "abort" in rig.kinds())
    step_t = rig.first("step", label="turn")[0]
    abort_t, _, abort = rig.first("abort")
    assert abort["reason"].startswith("telemetry stale")
    assert abort_t - step_t < timing.move_s  # stopped during the transition, not at the hold
    assert rig.motion.body.state == BodyState.HELD
    held = rig.motion.pose
    assert 0 < held.yaw < 10  # caught part-way through the move
    # Held: the command does not change and nothing winds down until the operator presses Enter.
    t0 = time.monotonic()
    await asyncio.sleep(0.4)
    heads = heads_between(rig.mini, t0, time.monotonic())
    assert len(heads) > 10 and all(np.allclose(h, heads[0]) for h in heads)
    assert rig.wind_downs == [] and rig.operator_calls == 1 and rig.motion.body.state == BodyState.HELD
    rig.telemetry.paused = False
    await asyncio.sleep(0.1)
    rig.enter.set()
    assert await rig.finish() == "recovered"
    assert rig.wind_downs == [reach_sweep.recovery_rates()]
    assert reach_sweep.recovery_rates() == pytest.approx({field: rate / 2 for field, rate in SLEW.items()})
    assert rig.motion.body.state == BodyState.ASLEEP
    assert rig.kinds().count("abort") == 1 and "recover" in rig.kinds()
    assert any("holding" in line.lower() and "enter" in line.lower() for line in rig.spoken)


async def test_missing_telemetry_at_start_stops_and_closed_stdin_exits_holding():
    rig = Rig(telemetry=FakeTelemetry(None, silent=True), operator=False)
    await rig.start()
    assert await rig.finish() == "exited"
    assert rig.first("abort")[2]["reason"].startswith("no telemetry within")
    assert rig.motion.body.state == BodyState.HELD and rig.wind_downs == []
    assert "exit_without_recovery" in rig.kinds() and "hold" not in rig.kinds()  # stopped before the first hold


async def test_dead_writer_stops_without_recovery():
    rig = Rig(mini=FakeMini(fail_after=40))
    await rig.start()
    assert await rig.finish() == "writer_dead"
    assert rig.first("abort")[2]["reason"] == "writer stopped (ConnectionError)"
    assert rig.operator_calls == 0 and rig.wind_downs == []
    assert "no_recovery" in rig.kinds()


async def test_transition_lag_is_not_a_fault_but_a_sustained_error_is():
    fast = Timing(**{**FAST.__dict__, "move_s": 0.5})
    lagging = Rig(steps=[Step("centre", "Centre.", 0, 0), Step("turn", "Yaw 20.", 20, 0),
                         Step("back", "Back to zero.", 0, 0)], timing=fast)
    lagging.telemetry.lag = 0.25
    await lagging.start()
    assert await lagging.finish() == "done"
    assert lagging.telemetry.naive_max > fast.abort_deg  # a lag-blind check would have seen > 10 deg
    assert "abort" not in lagging.kinds()

    # Inject the known offset on a steady heading. During the turn the
    # watchdog compares a lagged sample to *every* recent command, so a
    # genuine 15° fault can read just above 10° when the timer fires.
    off = Rig(steps=[*STEPS[:2], Step("hold", "Hold yaw.", 10, 0)])
    off.hooks["Hold yaw."] = lambda: setattr(off.telemetry, "offset", 15.0)
    await off.start()
    await off.until(lambda: "abort" in off.kinds())
    reason = off.first("abort")[2]["reason"]
    assert reason.startswith("head ") and "deg from its command" in reason
    assert 13 < float(reason.split()[1]) < 17
    assert off.motion.body.state == BodyState.HELD
    off.interrupt.set()  # Ctrl-C while waiting: exit, robot holding
    assert await off.finish() == "exited"
    assert off.wind_downs == []


async def test_ctrl_c_stops_like_the_watchdog_and_a_second_exits():
    rig = Rig()
    rig.hooks["Yaw 10."] = lambda: rig.interrupt.set()
    await rig.start()
    await rig.until(lambda: rig.operator_calls == 1)
    assert rig.first("abort")[2]["reason"] == "operator stop (Ctrl-C)"
    assert rig.motion.body.state == BodyState.HELD and rig.wind_downs == []
    rig.interrupt.set()
    assert await rig.finish() == "exited"
    assert rig.wind_downs == [] and rig.motion.body.state == BodyState.HELD


async def test_a_stop_during_recovery_holds_again_and_waits_for_enter_again():
    rig = Rig()
    rig.hooks["Yaw 10."] = lambda: rig.interrupt.set()
    await rig.start()
    await rig.until(lambda: rig.operator_calls == 1)
    rig.enter.set()
    await rig.until(lambda: "recover" in rig.kinds())
    await asyncio.sleep(0.2)
    rig.telemetry.paused = True  # a Wi-Fi stall mid-recovery
    await rig.until(lambda: rig.operator_calls == 2)
    assert rig.kinds().count("abort") == 2
    assert rig.sweep.aborts[-1].startswith("telemetry stale") and rig.motion.body.state == BodyState.HELD
    rig.telemetry.paused = False
    await asyncio.sleep(0.1)
    rig.enter.set()
    assert await rig.finish() == "recovered"
    assert rig.motion.body.state == BodyState.ASLEEP
    assert rig.wind_downs == [reach_sweep.recovery_rates()] * 2


def test_target_log_is_bounded_never_blocks_and_counts_drops(tmp_path):
    stalled = TargetLog(tmp_path / "stalled.jsonl", maxsize=3)  # never started: nothing drains
    t0 = time.monotonic()
    for _ in range(10):
        stalled.record({"head": np.eye(4), "body_yaw": 0.0})
    assert time.monotonic() - t0 < 0.05
    assert stalled.stats() == {"queued": 3, "written": 0, "dropped": 7, "failed": None}

    log = TargetLog(tmp_path / "targets.jsonl").start()
    mini = FakeMini()
    logged = log.wrap(mini.set_target)
    for i in range(100):
        logged(head=np.eye(4), body_yaw=float(i), antennas=np.zeros(2))
    log.close()
    assert len(mini.calls) == 100
    assert log.stats() == {"queued": 100, "written": 100, "dropped": 0, "failed": None}
    rows = (tmp_path / "targets.jsonl").read_text().splitlines()
    assert len(rows) == 100 and '"body_yaw": 99.0' in rows[-1]


async def test_the_sweep_reports_target_log_drops(tmp_path):
    log = TargetLog(tmp_path / "targets.jsonl", maxsize=5)  # not started: fills at once
    rig = Rig(telemetry=FakeTelemetry(None, silent=True), operator=False, targets=log)
    rig.mini.set_target = log.wrap(rig.mini.set_target)
    await rig.start()
    assert await rig.finish() == "exited"
    stats = rig.first("target_log")[2]
    assert stats["queued"] == 5 and stats["dropped"] > 0
    assert any(line.startswith("WARNING: the target log dropped") for line in rig.printed)


def test_interior_steps_stay_within_half_the_reach():
    from loopy.motion.reach import PITCH_DOWN_MAX, pitch_up_reach, reach_yaw

    chosen = reach_sweep.interior_steps()
    assert chosen[0].label == "centre" and chosen[-1].label == "centre" and len(chosen) >= 5
    assert any(s.yaw for s in chosen) and any(s.pitch for s in chosen)
    assert any(s.pitch < 0 for s in chosen)  # a look up, half the looking-up limit
    for s in chosen:
        assert pitch_up_reach() / 2 <= s.pitch <= PITCH_DOWN_MAX and s.roll == 0 and s.z == 0
        assert abs(s.yaw) <= 0.5 * reach_yaw(s.pitch) + 1e-9
        ey, ep, er, ez = reach_sweep.expected(s)
        assert (ey, ep, er, ez) == pytest.approx((s.yaw, s.pitch, 0.0, 0.0), abs=1e-9)  # clear as requested


def test_the_full_pass_looks_up_to_the_limit_straight_and_turned():
    """Looking up the head sits up to 14 deg higher than commanded: the writer holds a request of 25 up
    at the looking-up limit, and turned 30 it gives up a little pitch to keep the turn."""
    from loopy.motion.reach import UP_EASE_DEG, pitch_up_reach, reachable

    chosen = {s.label: s for s in reach_sweep.steps()}
    assert {"up25-capped", "up-to-level", "up25-yaw+", "up25-yaw-"} <= set(chosen)
    assert reach_sweep.expected(chosen["up25-capped"])[:2] == (0, pytest.approx(pitch_up_reach()))
    assert reach_sweep.expected(chosen["up-to-level"])[:2] == (0, 0)
    for label, side in (("up25-yaw+", 1), ("up25-yaw-", -1)):
        yaw, pitch, *_ = reach_sweep.expected(chosen[label])
        assert yaw == side * reach_sweep.UP_TURN and pitch_up_reach() < pitch < pitch_up_reach() + UP_EASE_DEG
        assert reachable(yaw, pitch)


def test_small_edges_drop_the_turned_steps(monkeypatch):
    import loopy.motion.reach as reachy_reach

    real = reachy_reach.reach_yaw
    monkeypatch.setattr(reachy_reach, "reach_yaw", lambda p: 0.4 if p >= 15 else real(p))
    labels = [s.label for s in reach_sweep.steps()]
    assert "p15" in labels and "p17" in labels
    assert not any(label.startswith(("p15-yaw", "p17-yaw")) for label in labels)
    assert "p10-yaw+" in labels


@pytest.mark.parametrize("interior", [False, True])
def test_simulate_is_clean_with_the_current_limits(interior, capsys):
    assert reach_sweep.simulate(interior) == 0
    assert "every command clear of the shell" in capsys.readouterr().out
