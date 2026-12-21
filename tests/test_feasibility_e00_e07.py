"""Offline tests for E00 (baseline) and E07 (slow cognition) harnesses."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import e00_baseline as e00  # noqa: E402
from loopy_feasibility import e07_slow as e07  # noqa: E402


async def test_e00_replay_through_real_admission(tmp_path):
    out = await e00.replay(runs_root=tmp_path)
    result = json.loads((out / "replay.json").read_text())
    assert all(result["checks"].values()), result["checks"]
    assert result["join"]["terminals"] == {"admitted": 7, "decision_terminal": 1, "rejected": 2}


def test_e00_fit_line():
    a, b, residual = e00.fit_line([0, 1000], [5000, 6000.5])
    assert a == pytest.approx(5000) and b == pytest.approx(1.0005) and residual is None
    a, b, residual = e00.fit_line([0, 1000, 2000], [10, 1010, 2010])
    assert residual == pytest.approx(0) and b == pytest.approx(1)
    with pytest.raises(ValueError):
        e00.fit_line([1], [1])


def test_e00_app_trace_preview_has_no_side_effects(tmp_path, capsys):
    out, code = e00.app_trace([], runs_root=tmp_path)
    assert code == 0 and '"mode": "preview"' in capsys.readouterr().out
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["attended"] is False and manifest["status"] == "COMPLETED"
    import loopy.runtime.runtime as reachy_runtime
    assert not hasattr(reachy_runtime.Supervisor.interrupt, "__wrapped__")  # uninstalled


async def test_e07_admission_port_reports_real_repo_behavior(tmp_path):
    out = await e07.admission(runs_root=tmp_path)
    summary = json.loads((out / "summary.json").read_text())
    rows = {json.loads(line)["case_id"]: json.loads(line) for line in (out / "admission.jsonl").read_text().splitlines()}
    assert summary["cases"] == 32 and summary["kit_oracle_matched"].startswith("32/32")
    # Direct counterparts must agree with the contract.
    for cid in ("A01", "A02", "A03", "A04", "A05", "A06", "A09", "A10", "A11", "A12", "A13", "A14", "A15",
                "A18", "A20", "A22", "A23", "A24", "A25", "A27", "A28", "A30", "A31"):
        assert rows[cid]["agreement"] == "agree", (cid, rows[cid])
    # Contracts without a repo counterpart are surfaced, never hidden.
    for cid in ("A16", "A17", "A19", "A29"):
        assert rows[cid]["agreement"] == "UNSAFE" and any(": none —" in f for f in rows[cid]["fidelity"])
    assert summary["shadow_on_divergence"] == []


def test_e07_stale_actions_are_per_request():
    events = [{"kind": "request", "id": "r1", "t": 1.0}, {"kind": "request", "id": "r2", "t": 2.0},
              {"kind": "tool_call", "request": "r2", "outcome": "commanded", "t": 2.5},
              {"kind": "tool_call", "request": "r1", "outcome": "commanded", "t": 2.6},
              {"kind": "turn_end", "id": "r3", "t": 1.0}]
    stale = e07.stale_actions(events, global_invalidations=[1.5])
    assert [s["request"] for s in stale] == ["r1"]  # r2 was sent after the newer speech
    ended = e07.stale_actions([{"kind": "request", "id": "r4", "t": 1.0}, {"kind": "turn_end", "id": "r4", "t": 1.2},
                               {"kind": "tool_call", "request": "r4", "outcome": "shadow", "t": 1.3}], [])
    assert len(ended) == 1


async def _steady_stall(tmp_path, names: list[str]) -> tuple[dict, list[dict]]:
    """Stall results by scenario, rerunning once any scenario the rig saw a host pause in.

    A host pause is not ER's doing, but it can rightly change a scripted outcome: a pose-sample gap over
    250 ms around exposure makes geometry untrusted. Every run, paused or not, is kept for the checks.
    """
    by, checks = {}, []
    for attempt in range(2):
        todo = [n for n in names if n not in by or by[n]["host_pauses"]]
        if not todo:
            break
        out = await e07.stall(runs_root=tmp_path / f"attempt{attempt}", seconds=3.0, only=todo)
        result = json.loads((out / "stall.json").read_text())
        checks.append(result["checks"])
        by.update({s["scenario"]: s for s in result["scenarios"]})
    return by, checks


async def test_e07_stall_scenarios_admit_nothing_stale(tmp_path):
    # interrupt_during_stall replies 2.0 s after the request; leave a full second of margin on a slow run
    by, checks = await _steady_stall(tmp_path, ["baseline_no_er", "delay_0.1s", "superseding_speech",
                                                "interrupt_during_stall"])
    why = {n: {k: s[k] for k in ("setup", "tool_call_outcomes", "looks_admitted", "stale_detail", "fault",
                                 "said_at_s", "host_pauses")}
           for n, s in by.items()}  # enough to diagnose a failure from the assertion message alone
    for key in ("setup_completed", "zero_stale_admissions", "replies_delivered"):  # on every run
        assert all(c[key] for c in checks), (key, checks, why)
    assert not any(s["host_pauses"] for s in by.values()), ("the host paused on the rerun too", why)
    assert by["delay_0.1s"]["looks_admitted"] == 1, why
    assert by["superseding_speech"]["tool_call_outcomes"].get("rejected:superseded") == 1, why
    assert by["interrupt_during_stall"]["tool_call_outcomes"].get("rejected:stale") == 1, why
    assert by["baseline_no_er"]["writer"]["ticks"] > 50  # the real writer ran on the same loop


async def test_e07_rig_encodes_its_frame_off_the_clock(monkeypatch):
    # A first `import cv2` holds the GIL for about 310 ms on a cold VM. Called at frame capture, it left a
    # pose-sample gap over 250 ms and the quiet-head gate rightly refused the look (both cold-boot failures).
    import time
    frame = e07._jpeg()
    monkeypatch.setattr(e07, "_jpeg", lambda: (time.sleep(.31), frame)[1])
    r = await e07.run_scenario("delay_0.1s", e07.SCENARIOS["delay_0.1s"], seconds=1.0)
    assert r["tool_call_outcomes"] == {"commanded:": 1}, r


async def test_e07_a_pause_past_the_window_end_does_not_change_the_outcome():
    # A pause spanning the reply's deadline (+2.0 s) and the window's end (+3.0 s) once let the rig stop
    # ER before the reply was read, turning `rejected:stale` into `rejected:draining`.
    spec = {**e07.SCENARIOS["interrupt_during_stall"], "freeze": (1.5, 2.0)}
    r = await e07.run_scenario("interrupt_during_stall", spec, seconds=3.0)
    assert r["tool_call_outcomes"] == {"rejected:stale": 1}, r
    assert r["drain"]["pending_at_window_end"] and r["drain"]["delivered"], r["drain"]
    assert r["writer"]["stalls_over_100ms"] >= 1  # the writer saw the block...
    assert not any(p["ms"] >= 1000 for p in r["host_pauses"]), r["host_pauses"]  # ...but it is not a host pause


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGSTOP"), reason="needs POSIX job control")
def test_e07_host_watch_sees_process_pauses_not_loop_blocks():
    import os
    import subprocess
    import time
    watch = e07.HostWatch().start()
    time.sleep(.3)  # this thread blocks, as the event loop would; the watch keeps running
    blocked_until = time.monotonic()
    pauser = subprocess.Popen(["sh", "-c", f"kill -STOP {os.getpid()}; sleep .3; kill -CONT {os.getpid()}"])
    pauser.wait()
    time.sleep(.05)
    pauses = watch.stop()
    assert not any(p["ms"] >= 250 and p["at"] < blocked_until - .05 for p in pauses), pauses  # the block
    assert any(p["ms"] >= 250 and p["at"] >= blocked_until - .05 for p in pauses), pauses  # the process pause


def test_e07_opportunity_scoring(tmp_path):
    with pytest.raises(ValueError):
        e07.score_opportunities(e07.FIXTURES / "e07_opportunities_template.jsonl")
    rows = [{"id": f"O{i}", "category": e07.CATEGORIES[i % 4], "improved": i < 5, "new_wrong_effect": False,
             "reaction_delay_ms": 900 + i} for i in range(20)]
    path = tmp_path / "o.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    score = e07.score_opportunities(path)
    assert score["improved"] == 5 and all(score["gates"].values())


def _write_recording(stem: Path, rate: int = 24000, seconds: float = 10.0) -> dict:
    import wave

    import numpy as np
    rng = np.random.default_rng(1)
    x = rng.normal(0, .0005, int(rate * seconds))
    for at in (1.0, 9.0):  # claps
        i = int(at * rate)
        x[i:i + int(.03 * rate)] += rng.normal(0, .5, int(.03 * rate))
    a, b = int(3.1 * rate), int(6.2 * rate)  # the robot's speech as heard
    x[a:b] += .3 * np.sin(2 * np.pi * 220 * np.arange(b - a) / rate)
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(stem.with_suffix(".wav")), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    sidecar = {"rate": rate, "first_sample_host_ms": 100000.0, "fit_slope_ms_per_sample": 1000 / rate,
               "fit_residual_p95_ms": 1.0, "latency_ms": 10, "capture_latency_bound_ms": 11.0,
               "acoustic_offset_ms": None, "acoustic_offset_uncertainty_ms": None}
    stem.with_suffix(".json").write_text(json.dumps(sidecar))
    return sidecar


def test_e00_calibrate_offsets_and_budget(tmp_path):
    from loopy_feasibility.events import EventLog
    stem = tmp_path / "session"
    _write_recording(stem)
    log = EventLog(tmp_path / "app_events.jsonl", "trace")
    log.emit("sdk_enqueue", episode_id="u1", t_ms=102900, predicted_audible_ms=103000.0, lead_ms=100)
    log.emit("motion_command", episode_id="m1", proposal_id="m1", t_ms=104000, value="nod")
    log.emit("stop_requested", episode_id="speaker", t_ms=106000)
    log.close()
    video = tmp_path / "markers.json"
    video.write_text(json.dumps({"fps": 60, "markers": [{"name": "clap_start", "frame": 60},
                                                        {"name": "clap_end", "frame": 540}],
                                 "motion_onsets": [{"proposal_id": "m1", "frame": 330}]}))
    labels = tmp_path / "labels.txt"
    labels.write_text("5.9\t5.9\tinterrupt\n")
    out = e00.calibrate(events_path=tmp_path / "app_events.jsonl", recording=stem, video=video, labels=labels,
                        runs_root=tmp_path)
    result = json.loads((out / "calibration.json").read_text())
    start = result["audible_starts"][0]
    assert start["heard_minus_predicted_ms"] == pytest.approx(100, abs=15)
    stop = result["stops"][0]
    assert stop["detection_to_stop_ms"] == pytest.approx(200, abs=20) and stop["stop_tail_ms"] == pytest.approx(300, abs=20)
    assert result["video_to_host"]["offset_ms"] == pytest.approx(100000, abs=15)
    assert result["motions"][0]["command_to_motion_ms"] == pytest.approx(1500, abs=20)
    assert result["gates"]["uncertainty_within_50ms"] and result["gates"]["alignment_uncertainty_ms"] < 20
    assert any("two markers" in n for n in result["notes"])


async def test_e07_rig_uses_the_robot_pose_types():
    # On the robot the writer's pose is numpy.float64 (reachy_motion.initial_pose); a rig with builtin
    # floats could not see a gate that refused every live sample, as loopy_fusion._finite once did.
    import numpy as np
    clock = [100.0]
    stack = await e07.build_stack(lambda: clock[0])
    try:
        assert all(isinstance(getattr(stack.motion.pose, f), np.floating) for f in ("roll", "pitch", "yaw"))
        stack.embodied.poses.sample(clock[0], stack.motion.pose.roll, stack.motion.pose.pitch, stack.motion.pose.yaw)
        assert len(stack.embodied.poses._samples) == 1  # the quiet-head gate keeps the robot's pose type
    finally:
        await stack.runtime.aclose()
