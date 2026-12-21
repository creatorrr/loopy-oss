"""Offline tests for E06 (voice/body timing): playback clock, accent scheduler, replay sweep, attended analysis."""
import argparse
import inspect
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import e06_timing as e06  # noqa: E402
from loopy_feasibility import events, manifest  # noqa: E402

MS = e06.RATE // 1000  # samples per millisecond
SIDECAR = {"rate": 24000, "first_sample_host_ms": 10_000.0, "fit_slope_ms_per_sample": 1000 / 24000,
           "fit_residual_p95_ms": 0.5, "acoustic_offset_ms": None, "acoustic_offset_uncertainty_ms": None}


def parse(*argv):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="experiment", required=True)
    e06.add_parser(sub)
    return p.parse_args(list(argv))


async def run(args):
    result = args.func(args)
    return await result if inspect.isawaitable(result) else result


def test_parser_and_fixed_audio_settings():
    for step in ("replay", "accents", "shadow", "stop-tail", "record"):
        assert parse("e06", step, *(("--labels", "x") if step == "accents" else ("--events", "x")
                                    if step == "shadow" else ())).step == step
    base = manifest.baseline_configuration()  # read back from loopy_app.py / reachy_media.py source
    assert (base["audio_reserve_ms"], base["sdk_queue_ms"], base["admission_cap_ms"]) == \
        (e06.LEAD_MS, e06.QUEUE_MS, e06.CAP_MS)
    assert not any("lead" in a or "cap" in a or "queue" in a for a in vars(parse("e06", "replay")))


def test_primitive_leads_come_from_the_app_gesture_curves():
    assert e06.peak_ms("nod") == pytest.approx(650, abs=1)  # tool nod 1.3 s, raised-cosine peak at half
    assert e06.peak_ms("beat_nod") == pytest.approx(175, abs=1)
    assert e06.brake_ms("nod", 325) > e06.brake_ms("nod", 640)  # fastest mid-rise, slowest near the peak


def test_playback_clock_mirrors_buffered_playback_rules():
    c = e06.PlaybackClock(output_latency_ms=0)
    assert c.enqueue(1000, 100 * MS, utterance="u", generation=1, start_sample=0) == 1000 + e06.LEAD_MS
    assert c.enqueue(1050, 100 * MS, utterance="u", generation=1, start_sample=100 * MS) == 1000 + e06.LEAD_MS + 100
    assert c.audible_ms("u", 1, 150 * MS) == pytest.approx(1000 + e06.LEAD_MS + 150)
    assert c.audible_ms("u", 1, 250 * MS) is None  # not admitted yet
    # the queue ran dry: a new cue re-anchors at now + reserve
    assert c.enqueue(5000, 40 * MS, utterance="v", generation=1, start_sample=0) == 5000 + e06.LEAD_MS
    # admitted silence >= 200 ms with a depleted reserve refills it; less silence does not
    # (times are relative to the reserve, so the rules hold for any --playback-reserve-ms)
    lead = e06.LEAD_MS
    c = e06.PlaybackClock(output_latency_ms=0)
    c.enqueue(0, 100 * MS, utterance="s", generation=1, start_sample=0, silent=True)
    t = c.enqueue(lead - 100, 60 * MS, utterance="s", generation=1, start_sample=100 * MS, silent=True)
    assert t == pytest.approx(lead + 100)  # 160 ms of silence: no refill
    t = c.enqueue(lead + 100, 60 * MS, utterance="s", generation=1, start_sample=160 * MS, silent=True)
    assert t == pytest.approx(lead + 100 + lead)  # 220 ms of silence, 60 ms of reserve left: refill
    # the 2.5 s cap: a push that would exceed it waits for capacity
    c = e06.PlaybackClock(output_latency_ms=0)
    c.enqueue(0, round(e06.CAP_MS - 100 - lead) * MS, utterance="w", generation=1, start_sample=0)
    assert c.admission_ms(0, 200 * MS) == pytest.approx(100)  # lead + queued + 200 ms is 100 ms over the cap
    # interrupt: flushed samples are never audible and the next push is a new cue
    c.revoke(1, lead / 2)  # before the first sample was due
    assert c.audible_ms("w", 1, 10) is None
    assert c.enqueue(lead / 2 + 100, 40 * MS, utterance="x", generation=2, start_sample=0) == lead / 2 + 100 + lead


def test_progress_samples_correct_a_drifting_media_clock():
    rate = 1.06  # media clock vs a slewing host monotonic clock
    truth = e06.PlaybackClock(output_latency_ms=0, media_rate=rate)
    model = e06.PlaybackClock(output_latency_ms=0)
    corrected = e06.PlaybackClock(output_latency_ms=0)
    t = 0.0
    for k in range(20):
        for clock in (truth, model, corrected):
            clock.enqueue(t, 100 * MS, utterance="u", generation=1, start_sample=k * 100 * MS)
        t += 50
    for h in range(100, 1100, 100):
        corrected.progress(h, truth.next_pts - rate * h)
    sample = 1900 * MS
    err_model = abs(model.audible_ms("u", 1, sample) - truth.audible_ms("u", 1, sample))
    err_corrected = abs(corrected.audible_ms("u", 1, sample) - truth.audible_ms("u", 1, sample))
    assert err_model > 100 and err_corrected < 10


def admitted_clock(audible_in_ms, now=0.0):
    """A clock whose sample 0 of utterance u (generation 1) is audible ``audible_in_ms`` from ``now``."""
    c = e06.PlaybackClock(output_latency_ms=audible_in_ms - e06.LEAD_MS)
    c.enqueue(now, 500 * MS, utterance="u", generation=1, start_sample=0)
    return c


def test_scheduler_shortens_or_omits_instead_of_holding_audio():
    for audible_in, expect in ((1500, "nod"), (300, "beat_nod")):
        s = e06.AccentScheduler(admitted_clock(audible_in), horizon_ms=250)
        s.propose(e06.Accent("a", "u", 1, 0), 0)
        for t in range(0, 1600, 20):
            s.tick(t)
        assert [c.primitive for c in s.commits] == [expect]
        c = s.commits[0]
        assert c.start_ms == pytest.approx(audible_in - e06.lead_ms(expect)) and c.shortened == (expect != "nod")
    s = e06.AccentScheduler(admitted_clock(100), horizon_ms=250)
    s.propose(e06.Accent("a", "u", 1, 0), 0)
    s.tick(0)
    assert not s.commits and s.omitted[0]["reason"].startswith("no primitive")
    assert e06.AccentScheduler.audio_hold_ms == 0
    assert not {"audio", "bridge", "playback"} & set(inspect.signature(e06.AccentScheduler).parameters)


def test_scheduler_never_emits_for_a_cancelled_generation():
    s = e06.AccentScheduler(admitted_clock(1500), horizon_ms=500)
    s.propose(e06.Accent("pending", "u", 1, 0), 0)
    s.propose(e06.Accent("committed", "u", 1, 0), 0)
    s.tick(400)  # nod onset 1500-710 = 790 is within 500 ms of 400: both commit, neither has started
    assert len(s.commits) == 2
    s.propose(e06.Accent("late", "u", 1, 0), 450)
    audit = s.revoke(1, 500)
    assert audit["dropped_committed"] == 2 and audit["cancelled_pending"] == 1
    assert audit["stale_pending_after"] == 0 and audit["stale_committed_after"] == 0
    s.propose(e06.Accent("after", "u", 1, 0), 600)
    for t in range(500, 2000, 20):
        s.tick(t)
    assert not s.commits and s.cancelled[-1]["reason"] == "revoked generation"


class LeakyScheduler(e06.AccentScheduler):
    """Forgets to cancel anything: the replay's audits must catch it."""

    def revoke(self, generation, now_ms):
        self.revoked[generation] = now_ms
        row = {"generation": generation, "at_ms": now_ms, "cancelled_pending": 0, "dropped_committed": 0,
               "stale_pending_after": sum(a.generation == generation for a in self.pending.values()),
               "stale_committed_after": sum(c.generation == generation and c.start_ms > now_ms for c in self.commits)}
        self.audit.append(row)
        return row


class HoldingScheduler(e06.AccentScheduler):
    audio_hold_ms = 120.0


def cancel_scenarios():
    return [s for s in e06.scenarios() if s.kind != "accent"][:10] + e06.scenarios()[:3]


def test_replay_audits_catch_stale_and_cancelled_generation_accents():
    good = e06.metrics(e06.simulate(cancel_scenarios(), horizons=(500,)))["B@500"]
    bad = e06.metrics(e06.simulate(cancel_scenarios(), horizons=(500,), scheduler_cls=LeakyScheduler))["B@500"]
    for gate in ("stale_pending_accents_zero", "cancelled_generation_accents_zero", "restarted_old_gestures_zero"):
        assert good["gates"][gate]["pass"] is True
    assert bad["cancellation"]["stale_pending_after_cancellation"] > 0
    assert bad["gates"]["stale_pending_accents_zero"]["pass"] is False
    assert not bad["gates"]["cancelled_generation_accents_zero"]["pass"] or \
        not bad["gates"]["restarted_old_gestures_zero"]["pass"]


def test_b_adds_no_audio_hold_and_a_hold_would_be_measured():
    scs = e06.scenarios()[:6]
    m = e06.metrics(e06.simulate(scs, horizons=(250,)))
    assert m["B@250"]["added_median_audible_onset_delay_ms"] == 0
    held = e06.metrics(e06.simulate(scs, horizons=(250,), scheduler_cls=HoldingScheduler, ablate_progress=None))
    assert held["B@250"]["added_median_audible_onset_delay_ms"] == pytest.approx(120)
    assert held["B@250"]["gates"]["added_median_onset_delay_le_50ms"]["pass"] is False


def test_horizon_sweep_is_deterministic_and_gates_are_computed():
    a = e06.simulate(e06.scenarios(7), horizons=(100, 500))
    b = e06.simulate(e06.scenarios(7), horizons=(100, 500))
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    assert [s.chunks for s in e06.scenarios(7)] != [s.chunks for s in e06.scenarios(8)]
    m = e06.metrics(a)
    assert set(m) == {"A", "B@100", "B@500", "B@250/no-progress"}
    for arm in m.values():
        assert set(arm["gates"]) == {"accent_abs_error_p95_le_150ms", "anchor_match_ge_0_90",
                                     "added_median_onset_delay_le_50ms", "stale_pending_accents_zero",
                                     "cancelled_generation_accents_zero", "restarted_old_gestures_zero"}
        assert arm["accents_planned"] == 20
    assert m["A"]["gates"]["accent_abs_error_p95_le_150ms"]["pass"] is False  # arrival is not audibility


async def test_replay_cli_writes_evidence(tmp_path):
    assert await run(parse("e06", "replay", "--horizons", "100,250", "--runs-root", str(tmp_path))) == 0
    (out,) = tmp_path.iterdir()
    sweep = json.loads((out / "sweep.json").read_text())
    assert sweep["parameters"]["lead_ms"] == e06.LEAD_MS and sweep["parameters"]["cap_ms"] == 2500
    assert json.loads((out / "manifest.json").read_text())["status"] == "COMPLETED"
    assert (out / "accents.jsonl").stat().st_size and (out / "cancellations.jsonl").stat().st_size
    assert (out / "report.md").read_text().startswith("# E06 · Run report")


def test_shadow_plans_from_logged_events_without_effects(tmp_path):
    with events.EventLog(tmp_path / "ev.jsonl", "run") as log:
        log.emit("sdk_enqueue", episode_id="s", t_ms=1000.0, generation=3, utterance="u", start_sample=0,
                 samples=2000 * MS)
        log.emit("note", episode_id="s", t_ms=1010.0, generation=3, kind="accent_proposal", utterance="u",
                 sample=1000 * MS, accent_id="k1")
        log.emit("note", episode_id="s", t_ms=1020.0, generation=3, kind="accent_proposal", utterance="u",
                 sample=1900 * MS, accent_id="k2")
        log.emit("note", episode_id="s", t_ms=1100.0, kind="playback_progress", current_lead_ms=3500.0)
        log.emit("generation_revoked", episode_id="s", t_ms=3000.0, generation=3)
    plan = e06.shadow(events.read_events(tmp_path / "ev.jsonl"), horizon_ms=250, output_latency_ms=0)
    assert [c["accent_id"] for c in plan["commits"]] == ["k1"]
    assert plan["cancelled"][0]["accent_id"] == "k2" and not plan["still_pending"]
    assert plan["commits"][0]["start_ms"] == pytest.approx(1000 + 1600 + 1000 - e06.lead_ms("nod"))
    (tmp_path / "empty.jsonl").write_text("")
    args = parse("e06", "shadow", "--events", str(tmp_path / "empty.jsonl"), "--runs-root", str(tmp_path / "r"))
    assert args.func(args) == 2


def test_shadow_reads_app_trace_enqueue_rows(tmp_path):
    with events.EventLog(tmp_path / "ev.jsonl", "run") as log:  # the shape loopy_feasibility.app_trace writes
        log.emit("sdk_enqueue", episode_id="utt1", t_ms=100.0, generation=0, lead_ms=1600.0, duration_ms=500.0)
        log.emit("sdk_enqueue", episode_id="utt1", t_ms=300.0, generation=0, lead_ms=1900.0, duration_ms=500.0)
        log.emit("note", episode_id="utt1", t_ms=310.0, generation=0, kind="accent_proposal", utterance="utt1",
                 sample=700 * MS, accent_id="n1")
    plan = e06.shadow(events.read_events(tmp_path / "ev.jsonl"), horizon_ms=250, output_latency_ms=0)
    (c,) = plan["commits"]
    assert c["predicted_audible_ms"] == pytest.approx(300 + 1900 + 200)
    assert c["start_ms"] == pytest.approx(2400 - e06.lead_ms("nod")) and plan["reconstructed_indices"] == 2


def write_labels(path, rows):
    path.write_text("".join(f"{a:.6f}\t{b:.6f}\t{t}\n" for a, b, t in rows), encoding="utf-8")


def test_accents_blocked_without_calibration_or_above_50ms(tmp_path):
    write_labels(tmp_path / "a.txt", [(1.0, 1.0, "accent A1")])
    (tmp_path / "cap.json").write_text(json.dumps(SIDECAR))
    (tmp_path / "trace.jsonl").write_text("")
    runs = tmp_path / "runs"
    common = ("--labels", str(tmp_path / "a.txt"), "--sidecar", str(tmp_path / "cap.json"), "--runs-root", str(runs))
    # host-clock motion trace but an uncalibrated recording: the capture offset is unknown
    args = parse("e06", "accents", *common, "--motion-trace", str(tmp_path / "trace.jsonl"))
    assert args.func(args) == 2
    # video aligned to this recording, but a loose offset and 30 fps: RSS > 50 ms
    args = parse("e06", "accents", *common, "--video-labels", str(tmp_path / "a.txt"), "--video-fps", "30",
                 "--offset-uncertainty-ms", "48")
    assert args.func(args) == 2
    statuses = sorted(json.loads((d / "manifest.json").read_text())["status"] for d in runs.iterdir())
    assert statuses == ["BLOCKED", "BLOCKED"]
    terms, total, reason = e06.uncertainty_budget({**SIDECAR, "acoustic_offset_uncertainty_ms": 5.0}, reference="host",
                                                  label_ms=10, offset_ms=5, quantization_ms=10)
    assert reason is None and total == pytest.approx((10**2 + 0.5**2 + 5**2 + 10**2 + 5**2) ** 0.5)


def test_accents_per_accent_errors_and_missing_physical(tmp_path):
    write_labels(tmp_path / "a.txt", [(1.0, 1.0, "accent A1"), (0.9, 1.3, "word A1"), (2.0, 2.0, "accent A2"),
                                      (3.0, 3.0, "accent A3")])
    # video timeline: host ms = 9000 + video ms; A1 peaks 60 ms after its acoustic accent, A2 250 ms early
    write_labels(tmp_path / "v.txt", [(2.06, 2.06, "accent A1"), (2.75, 2.75, "accent A2")])
    (tmp_path / "cap.json").write_text(json.dumps(SIDECAR))
    runs = tmp_path / "runs"
    args = parse("e06", "accents", "--labels", str(tmp_path / "a.txt"), "--sidecar", str(tmp_path / "cap.json"),
                 "--video-labels", str(tmp_path / "v.txt"), "--video-offset-ms", "9000", "--video-fps", "60",
                 "--offset-uncertainty-ms", "5", "--label-uncertainty-ms", "5", "--runs-root", str(runs))
    assert args.func(args) == 0
    (out,) = runs.iterdir()
    rows = {r["accent_id"]: r for r in map(json.loads, (out / "accent_timing.jsonl").read_text().splitlines())}
    assert rows["A1"]["error_ms"] == pytest.approx(60) and rows["A1"]["anchor_match"]
    assert rows["A2"]["error_ms"] == pytest.approx(-250) and not rows["A2"]["anchor_match"]
    assert rows["A3"]["status"] == "missing_physical_accent" and not rows["A3"]["anchor_match"]
    score = json.loads((out / "score.json").read_text())
    assert score["missing_physical_accent"] == 1 and score["anchor_match_rate"] == pytest.approx(1 / 3)
    assert score["gates"]["anchor_match_ge_0_90"]["pass"] is False and score["physical_clock_reference"] == "recording"


def test_motion_trace_peak_is_the_physical_accent():
    import math
    rows = [{"t": i / 50, "kind": "pose", "actual": {"pitch": math.radians(10) * max(0, 1 - abs(i / 50 - 1.2) / 0.3)}}
            for i in range(150)]
    assert e06.physical_from_trace(rows, 11_000, offset_ms=10_000) == pytest.approx(11_200, abs=20)


async def test_e06_stop_tail_counts_missed_stops_as_failures(tmp_path):
    write_labels(tmp_path / "l.txt", [(1.0, 1.0, "interrupt_onset T1"), (1.2, 1.2, "robot_last_audible T1"),
                                      (4.0, 4.0, "interrupt_onset T2")])
    runs = tmp_path / "runs"
    assert await run(parse("e06", "stop-tail", "--labels", str(tmp_path / "l.txt"), "--runs-root", str(runs))) == 0
    (out,) = runs.iterdir()
    assert out.name.split("-")[2] == "E06"
    score = json.loads((out / "score.json").read_text())
    assert score["missed_stops"] == 1 and score["stop_tail_ms"]["p95_is_a_missed_stop"]
    assert score["gate"]["acoustic_stop_tail_p95_le_300ms"]["pass"] is False
