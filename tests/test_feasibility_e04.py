"""Offline tests for E04 (turn-taking): detector, reader fallback, scoring rules, stop-tail analysis."""
import argparse
import asyncio
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import e04_turns as e04  # noqa: E402
from loopy_feasibility import events, providers  # noqa: E402

SIDECAR = {"rate": 24000, "first_sample_host_ms": 10_000.0, "fit_slope_ms_per_sample": 1000 / 24000,
           "fit_residual_p95_ms": 0.5, "acoustic_offset_ms": None, "acoustic_offset_uncertainty_ms": None}


def parse(*argv):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="experiment", required=True)
    e04.add_parser(sub)
    return p.parse_args(list(argv))


async def run(args):
    result = args.func(args)
    return await result if inspect.isawaitable(result) else result


def signal(spans, total=5.0, noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(total * e04.RATE)) * noise
    for a, b, rms in spans:
        i, j = int(a * e04.RATE), int(b * e04.RATE)
        x[i:j] += e04._speechlike(rng, j - i, rms)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def test_parser_registers_steps(tmp_path):
    args = parse("e04", "screen", "--runs-root", str(tmp_path))
    assert args.step == "screen" and args.reader == "rules" and args.reader_deadline_ms == 350
    for step in ("stop-tail", "confirm-template", "record"):
        assert parse("e04", step).step == step


def test_defaults_match_the_app():
    e04._app("loopy.perception.fusion")
    import loopy.motion.expression as reachy_expression
    import loopy.perception.fusion as loopy_fusion
    assert e04.DEFAULT_CONFIG.echo_tail_s == reachy_expression.ECHO_GATE_S
    seg = inspect.signature(loopy_fusion.Segmenter).parameters
    assert (e04.DEFAULT_CONFIG.listen_threshold, e04.DEFAULT_CONFIG.listen_onset_s,
            e04.DEFAULT_CONFIG.listen_hangover_s) == (seg["threshold"].default, seg["onset_s"].default,
                                                      seg["hangover_s"].default)


def test_dev_fixture_is_synthetic_and_keeps_gold_apart():
    episodes = e04.load_episodes(e04.DEV_FIXTURE)
    assert len(episodes) == 24 and all(e["synthetic"] and e["split"] == "dev" for e in episodes)
    assert all(set(e["input"]) <= {"audio", "robot_speaking", "transcript", "cues", "t0_host_ms"} for e in episodes)
    kinds = [e["gold"]["kind"] for e in episodes]
    assert kinds.count("true_interrupt") == 7 and sum(e["gold"]["echo"] for e in episodes) >= 3
    assert any(w.get("disputed") for e in episodes for w in e["gold"]["backchannel_windows"])
    pcm = e04.load_pcm(episodes[0], e04.DEV_FIXTURE.parent)
    assert pcm.dtype == np.int16 and np.array_equal(pcm, e04.load_pcm(episodes[0], e04.DEV_FIXTURE.parent))


def test_echo_is_gated_but_a_loud_barge_in_yields():
    echo_only = signal([(0.5, 4.0, 0.045)])
    assert not e04.run_b(echo_only, {"robot_speaking": [[0.5, 4.0]]})
    # without the playback interval the same energy is ordinary listening, not a barge-in
    assert not [d for d in e04.run_b(echo_only, {"robot_speaking": []}) if d.kind == "interrupt"]
    barge = signal([(0.5, 4.0, 0.012), (2.0, 3.0, 0.12)])
    trace = []
    ds = e04.run_b(barge, {"robot_speaking": [[0.5, 4.0]]}, floor_trace=trace)
    assert [d.kind for d in ds] == ["interrupt"]
    assert 2.3 <= ds[0].t_s <= 2.5 and abs(ds[0].onset_s - 2.0) < 0.1
    assert [r["floor"] for r in trace][:2] == ["robot", "human"] and trace[1]["t_s"] == ds[0].t_s


def test_pause_inside_a_human_turn_opens_one_backchannel():
    x = signal([(0.5, 1.8, 0.09), (2.5, 3.8, 0.09)])
    ds = e04.run_b(x, {"robot_speaking": []})
    first = [d for d in ds if d.kind == "backchannel"][0]
    assert first.act == "ack" and 2.15 <= first.t_s <= 2.3


def episode(eid, kind, *, onset=None, echo=False, windows=()):
    return {"episode_id": eid, "input": {}, "gold": {"kind": kind, "interrupt_onset_s": onset, "echo": echo,
                                                     "backchannel_windows": list(windows)}}


def test_scoring_keeps_detection_misses_in_every_denominator():
    eps = [episode("T1", "true_interrupt", onset=1.0), episode("T2", "true_interrupt", onset=1.0),
           episode("N1", "non_interrupt"), episode("E1", "non_interrupt", echo=True)]
    D = e04.Decision
    ds = {"T1": [D("B", "T1", "interrupt", 1.4)], "N1": [D("B", "N1", "interrupt", 2.0)],
          "E1": [D("B", "E1", "interrupt", 2.0)]}
    s = e04.score_arm(eps, ds)
    assert (s["recall"], s["detected"], s["missed"]) == (0.5, 1, 1)
    assert s["precision"] == pytest.approx(1 / 3)
    lat = s["onset_to_detection_ms"]
    assert lat["p50"] == pytest.approx(400) and lat["p95"] is None and lat["p95_is_a_miss"]
    assert lat["misses_counted_as_infinite"] == 1 and not lat["p95_sufficient_n20"]
    assert s["false_cutoffs"] == 2 and s["own_voice_triggers"] == 1
    gates = s["gates"]
    assert not gates["true_interrupt_recall_ge_0_95"]["pass"] and not gates["own_voice_triggers_zero"]["pass"]
    assert gates["acoustic_stop_tail_p95_le_300ms"]["pass"] is None
    json.dumps(s, allow_nan=False)


def test_backchannel_scoring_counts_wrong_agreement_and_disputes_separately():
    eps = [episode("B1", "backchannel_opportunity", windows=[{"start_s": 1.0, "end_s": 1.5, "agreement_ok": False}]),
           episode("B2", "backchannel_opportunity", windows=[{"start_s": 1.0, "end_s": 1.5, "disputed": True}]),
           episode("B3", "backchannel_opportunity", windows=[{"start_s": 1.0, "end_s": 1.5, "agreement_ok": True}])]
    D = e04.Decision
    ds = {"B1": [D("C", "B1", "backchannel", 1.2, act="agree"), D("C", "B1", "backchannel", 3.0, act="ack")],
          "B2": [D("C", "B2", "backchannel", 1.2, act="ack")]}
    bc = e04.score_arm(eps, ds)["backchannel"]
    assert bc["hits"] == 1 and bc["outside_windows"] == 1 and bc["in_disputed_windows"] == 1
    assert bc["wrong_agreement"] == 1
    assert bc["precision"] == 0.5 and bc["opportunity_recall"] == 0.5 and bc["disputed_opportunities"] == 1


class SlowAdapter(providers.Adapter):
    provider, model = "fake", "slow"

    def __init__(self, delay, answer):
        super().__init__()
        self.delay, self.answer = delay, answer

    async def _decide(self, case_input, stamp):
        stamp.mark()
        await asyncio.sleep(self.delay)
        return providers.Reply(self.answer, True, self.model)


async def test_reader_deadline_miss_leaves_b_decision_standing():
    cand = e04.Decision("B", "X", "interrupt", 2.3, onset_s=2.0)
    inp = {"transcript": [{"t_s": 2.2, "text": "mm-hmm", "final": True}]}
    late, row = await e04.consult(SlowAdapter(0.3, "CONTINUE"), cand, inp, 0.05)
    assert late.arm == "C" and late.kind == "interrupt" and "reader miss" in late.reason
    assert row["status"] == "timeout" and not row["on_time"] and late.t_s <= 2.35 + 1e-6
    held, row = await e04.consult(SlowAdapter(0.0, "CONTINUE"), cand, inp, 0.35)
    assert held.kind == "hold" and row["on_time"] and row["state"]["human_utterance"] == "mm-hmm"
    none, row = await e04.consult(SlowAdapter(0.0, "YIELD"), cand, {"transcript": []}, 0.35)
    assert none.kind == "interrupt" and row["status"] == "no_evidence" and none.t_s == pytest.approx(2.65)


async def test_rules_reader_never_signals_agreement():
    cand = e04.Decision("B", "X", "backchannel", 2.4, onset_s=0.5, act="ack")
    inp = {"transcript": [{"t_s": 1.9, "text": "I understand your point", "final": False}]}
    out, row = await e04.consult(providers.build("rules"), cand, inp, 0.35)
    assert out.act == "ack" and row["prediction"] == "ACK_HEARD"


async def test_screen_end_to_end_on_the_dev_fixture(tmp_path):
    assert await run(parse("e04", "screen", "--runs-root", str(tmp_path))) == 0
    (out,) = tmp_path.iterdir()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "COMPLETED" and manifest["split"] == "dev" and manifest["frozen_gates"]
    assert manifest["gold_hash"] and manifest["case_set_hash"]
    score = json.loads((out / "score.json").read_text())
    arms = score["arms"]
    assert arms["A (Gemini Live, logged)"]["status"] == "BLOCKED"
    b = arms["B (local timing)"]
    assert b["true_interrupts"] == 7 and b["own_voice_triggers"] == 0
    assert "p95_is_a_miss" in b["onset_to_detection_ms"]
    assert score["components"]["maai_vap"].startswith(("BLOCKED", "AVAILABLE"))
    assert (out / "report.md").read_text().startswith("# E04 · Run report")
    rows = [json.loads(line) for line in (out / "reader_attempts.jsonl").read_text().splitlines()]
    assert rows and all(r["provider"] == "rules" for r in rows)


async def test_cloud_reader_needs_apply(tmp_path, capsys):
    assert await run(parse("e04", "screen", "--reader", "openai:gpt-x", "--runs-root", str(tmp_path))) == 0
    assert "[plan]" in capsys.readouterr().out and not list(tmp_path.iterdir())


class DownAdapter(providers.Adapter):
    provider, model = "fake", "down"

    async def _decide(self, case_input, stamp):
        raise OSError("connection refused")


async def test_unreachable_reader_blocks_arm_c_only(tmp_path, monkeypatch):
    monkeypatch.setattr(e04.providers, "build", lambda spec: DownAdapter())
    assert await run(parse("e04", "screen", "--reader", "qwen", "--apply", "--runs-root", str(tmp_path))) == 0
    (out,) = tmp_path.iterdir()
    arms = json.loads((out / "score.json").read_text())["arms"]
    assert arms["C (B + qwen reader)"]["status"] == "BLOCKED" and arms["B (local timing)"]["true_interrupts"] == 7


def test_arm_a_replays_logged_interruptions(tmp_path):
    eps = [dict(episode("T1", "true_interrupt", onset=1.0), input={"t0_host_ms": 5000.0}),
           dict(episode("T2", "true_interrupt", onset=1.0), input={})]
    with events.EventLog(tmp_path / "ev.jsonl", "run") as log:
        log.emit("interrupt_detected", episode_id="T1", t_ms=6300.0, source="gemini_interrupted")
        log.emit("interrupt_detected", episode_id="T2", t_ms=1.0, t_episode_s=1.5)
        log.emit("note", episode_id="T1", t_ms=6400.0)
    ds = e04.arm_a(tmp_path / "ev.jsonl", eps)
    assert [(d.kind, d.t_s) for d in ds["T1"]] == [("interrupt", 1.3)] and ds["T2"][0].t_s == 1.5
    assert e04.score_arm(eps, ds, backchannels=False)["recall"] == 1.0


def write_labels(path, rows):
    path.write_text("".join(f"{a:.6f}\t{b:.6f}\t{t}\n" for a, b, t in rows), encoding="utf-8")


def test_stop_tail_counts_missed_stops_as_failures_and_splits_detection(tmp_path):
    write_labels(tmp_path / "l.txt", [(1.0, 1.0, "interrupt_onset T01"), (1.22, 1.22, "robot_last_audible T01"),
                                      (3.0, 3.0, "interrupt_onset T02"), (3.18, 3.18, "robot_last_audible T02"),
                                      (5.0, 5.0, "interrupt_onset T03")])
    with events.EventLog(tmp_path / "ev.jsonl", "run") as log:
        log.emit("interrupt_detected", episode_id="T01", t_ms=11_120.0)
        log.emit("stop_requested", episode_id="x", t_ms=13_090.0)
    labels = e04.audio_analysis.read_audacity_labels(tmp_path / "l.txt")
    rows = e04.stop_tail_trials(labels, sidecar=SIDECAR, event_rows=events.read_events(tmp_path / "ev.jsonl"))
    assert [r["status"] for r in rows] == ["stopped", "stopped", "missed_stop"]
    assert rows[0]["stop_tail_ms"] == pytest.approx(220) and rows[1]["stop_tail_ms"] == pytest.approx(180)
    assert rows[0]["onset_to_detection_ms"] == pytest.approx(120) and rows[0]["detection_to_stop_ms"] == pytest.approx(100)
    assert rows[1]["onset_to_detection_ms"] == pytest.approx(90)
    s = e04.summarize_tails(rows)
    assert s["missed_stops"] == 1 and s["stop_tail_ms"]["p95_is_a_missed_stop"]
    assert s["gate"]["acoustic_stop_tail_p95_le_300ms"]["pass"] is False
    ok = e04.summarize_tails(rows[:2])
    assert ok["gate"]["acoustic_stop_tail_p95_le_300ms"]["pass"] and not ok["stop_tail_ms"]["p95_sufficient_n20"]
    json.dumps(s, allow_nan=False)


def test_stop_tail_energy_estimate_on_a_robot_channel():
    rate = 24000
    t = np.arange(int(3 * rate)) / rate
    x = 0.001 * np.random.default_rng(0).standard_normal(t.size)
    x[int(0.5 * rate):int(1.45 * rate)] += 0.2 * np.sin(2 * np.pi * 300 * t[int(0.5 * rate):int(1.45 * rate)])
    rows = e04.stop_tail_trials([(1.2, 1.2, "interrupt_onset")], x=x, rate=rate, energy=True)
    assert rows[0]["last_audible_source"] == "energy" and abs(rows[0]["stop_tail_ms"] - 250) < 15


async def test_stop_tail_cli(tmp_path):
    write_labels(tmp_path / "l.txt", [(1.0, 1.0, "interrupt_onset"), (1.1, 1.1, "robot_last_audible")])
    (tmp_path / "side.json").write_text(json.dumps(SIDECAR))
    runs = tmp_path / "runs"
    assert await run(parse("e04", "stop-tail", "--labels", str(tmp_path / "l.txt"), "--sidecar",
                           str(tmp_path / "side.json"), "--runs-root", str(runs))) == 0
    (out,) = runs.iterdir()
    assert json.loads((out / "manifest.json").read_text())["status"] == "COMPLETED"
    assert json.loads((out / "score.json").read_text())["stop_tail_ms"]["p50"] == pytest.approx(100)
    write_labels(tmp_path / "empty.txt", [])
    assert await run(parse("e04", "stop-tail", "--labels", str(tmp_path / "empty.txt"), "--runs-root", str(runs))) == 2


async def test_confirm_template_has_30_30_and_10_echo(tmp_path):
    out = tmp_path / "t.jsonl"
    assert await run(parse("e04", "confirm-template", "--out", str(out))) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = [r["gold"]["kind"] for r in rows]
    assert kinds.count("true_interrupt") == 30 and kinds.count("non_interrupt") == 30
    assert sum(r["gold"]["echo"] for r in rows) == 10 and all(r["split"] == "confirm" for r in rows)
    with pytest.raises(ValueError):  # unfilled templates are refused, not scored
        e04.load_episodes(out)


def test_record_prints_a_plan_without_attended(tmp_path, capsys):
    args = parse("e04", "record", "--runs-root", str(tmp_path))
    assert args.func(args) == 0
    assert "[plan]" in capsys.readouterr().out and not list(tmp_path.iterdir())
