"""E08 session plan and gates, the decision register, and E09's offline trajectory validator. Offline."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import e08_session as e08  # noqa: E402
from loopy_feasibility import e09_learned as e09  # noqa: E402
from loopy_feasibility import ratings, register  # noqa: E402
from loopy_feasibility.paths import FEASIBILITY, REPO  # noqa: E402

EVIDENCE = "research/feasibility/kit/README.md"
QUALIFIED = register.QUALIFIED


def _parser(*modules):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="experiment", required=True)
    for m in modules:
        m.add_parser(sub)
    return p


# E08 ------------------------------------------------------------------------------------------

def test_plan_counterbalances_sessions_and_reverses_the_fresh_set():
    orders = set()
    for seed in range(20):
        planned = e08.plan(seed)
        first, second = planned["sets"]
        assert second["order"] == first["order"][::-1]
        orders.add(first["order"])
        assert [s["arm"] for s in planned["sessions"]] == [*first["order"], *second["order"]]
        assert all(s["minutes"] == 10 for s in planned["sessions"])
        keys = [k for k, _ in e08.SCENARIO]
        for s in planned["sets"]:
            assert s["items"][0] == "greeting" and sorted(s["items"]) == sorted(keys)
        assert "relocation" not in json.dumps(planned["sessions"]).lower()
        assert "separate supervised segment" in planned["relocation"]
    assert orders == {"AB", "BA"}
    assert e08.plan(3) == e08.plan(3)


def test_event_log_counts_and_validation(tmp_path):
    path = e08.write_log_template(tmp_path)
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set1-1", "A", "30", "greeting", "missing_reaction", "", ""])
        w.writerow(["set1-2", "B", "40", "greeting", "sustained_success", "3", ""])
    counts = e08.event_counts(e08.read_event_log(path))
    assert counts["A"]["missing_reaction"] == 1 and counts["B"]["sustained_success"] == 3
    with path.open("a", newline="") as f:
        csv.writer(f).writerow(["set1-2", "B", "50", "greeting", "made_up_event", "1", ""])
    with pytest.raises(ValueError, match="event_type"):
        e08.read_event_log(path)


def _sheets_for(key, cand, base):
    out = []
    for scene in key["scenes"]:
        for rater in key["raters"]:
            c = "X" if key["scenes"][scene]["X"] == "candidate" else "Y"
            b = "Y" if c == "X" else "X"
            out.append({"scene_id": scene, "rater_id": rater, f"clip_{c}": dict.fromkeys(ratings.DIMENSIONS, cand),
                        f"clip_{b}": dict.fromkeys(ratings.DIMENSIONS, base), "preference": c, "note": ""})
    return out


def test_score_gate_table_needs_every_gate(tmp_path):
    p = _parser(e08)
    args = p.parse_args(["e08", "blind", "--runs-root", str(tmp_path)])
    assert args.func(args) == 0
    blind = next(tmp_path.glob("*-E08-blind"))
    key = ratings.load_key(blind / ratings.KEY_FILE)
    sheets = tmp_path / "filled.jsonl"
    sheets.write_text("".join(json.dumps(r) + "\n" for r in _sheets_for(key, 5, 3)))
    log = e08.write_log_template(tmp_path)
    with log.open("a", newline="") as f:
        csv.writer(f).writerow(["set1-1", "B", "60", "greeting", "sustained_success", "1", ""])
    base = ["e08", "score", "--sheets", str(sheets), "--key", str(blind / ratings.KEY_FILE), "--event-log", str(log),
            "--runs-root", str(tmp_path)]
    args = p.parse_args([*base, "--e04-gate", "pass"])
    assert args.func(args) == 0
    gates = json.loads(sorted(tmp_path.glob("*-E08-score*"))[-1].joinpath("gates.json").read_text())
    assert gates["paired_improvement_gate"] and gates["median_all_dimensions_ge_4"]
    assert gates["stale_or_conflicting_effects_zero"] is True
    assert gates["e06_timing_gate_preserved"] is None and gates["all_gates_pass"] is False
    with log.open("a", newline="") as f:
        csv.writer(f).writerow(["set2-1", "B", "90", "interrupt_resume", "stale_or_conflicting_effect", "1", ""])
    args = p.parse_args([*base, "--e04-gate", "pass", "--e06-gate", "pass"])
    assert args.func(args) == 0
    gates = json.loads(sorted(tmp_path.glob("*-E08-score*"))[-1].joinpath("gates.json").read_text())
    assert gates["stale_or_conflicting_effects_B"] == 1 and gates["all_gates_pass"] is False


# register -------------------------------------------------------------------------------------

def test_working_register_is_valid():
    """The checked-in working copy starts as the kit template; operators may change statuses later."""
    reg = json.loads((FEASIBILITY / "decision_register.json").read_text())
    assert [d["experiment_id"] for d in reg["decisions"]] == [d["experiment_id"] for d in register.template()["decisions"]]
    assert register.validate(reg, check_files=False) == []


def test_register_validation(tmp_path):
    path = tmp_path / "register.json"
    reg = register.load(path)
    assert path.exists() and reg == register.template()
    with pytest.raises(ValueError, match="evidence"):
        register.update(reg, "E05", status=QUALIFIED, selected="skills")
    with pytest.raises(ValueError, match="does not exist"):
        register.update(reg, "E05", status=QUALIFIED, selected="skills", evidence=["no/such/file.json"])
    with pytest.raises(ValueError, match="status"):
        register.update(reg, "E05", status="PASSED")
    with pytest.raises(ValueError, match="selected"):
        register.update(reg, "E05", status=QUALIFIED, evidence=[EVIDENCE])
    with pytest.raises(ValueError, match="unknown experiment"):
        register.update(reg, "E42", status="BLOCKED")
    changed = register.update(reg, "E05", status=QUALIFIED, selected="skill orchestration", evidence=[EVIDENCE])
    assert changed["all_experiments_not_run"] is False and reg["all_experiments_not_run"] is True
    assert changed["decisions"][5]["evidence_paths"] == [EVIDENCE]
    absolute = register.update(changed, "E05", evidence=[str(REPO / EVIDENCE)])
    assert absolute["decisions"][5]["evidence_paths"] == [EVIDENCE]   # stored repo-relative, no duplicate
    register.save(changed, path)
    assert register.load(path)["all_experiments_not_run"] is False
    back = register.update(changed, "E05", status="NOT RUN")
    assert back["all_experiments_not_run"] is True
    bad = dict(changed, all_experiments_not_run=True)
    assert any("all_experiments_not_run" in p for p in register.validate(bad))


def test_register_cli_and_handoff(tmp_path, capsys):
    path = tmp_path / "register.json"
    p = _parser(register)
    run = lambda *a: (lambda args: args.func(args))(p.parse_args(["register", "--register", str(path), *a]))  # noqa: E731
    assert run("set", "E05", "--status", QUALIFIED) == 2   # refused: no evidence
    assert run("set", "E05", "--status", QUALIFIED, "--selected", "skill orchestration (arm B)",
               "--evidence", EVIDENCE, "--rejected", "isolated tool clips: lost 9/11 scenes") == 0
    assert run("set", "E09", "--status", "BLOCKED", "--uncertainty", "no public weights") == 0
    assert run("set", "E03", "--status", "INCONCLUSIVE") == 0
    assert run("validate") == 0
    out = tmp_path / "handoff"
    assert run("handoff", "--out-dir", str(out)) == 0
    text = (out / "FINAL_DESIGN_HANDOFF.md").read_text()
    assert "| Expressive skill selection/execution | skill orchestration (arm B) | E05 QUALIFIED FOR PROTOTYPE" in text
    assert "| Orientation and hot memory | — | not selected (E02: NOT RUN) | — |" in text
    deferred = text.split("## Deferred questions", 1)[1]
    assert "E09 · Optional learned motion — BLOCKED; uncertainty: no public weights" in deferred
    assert "E03 · Per-task input fidelity — INCONCLUSIVE" in deferred
    assert "E05" not in deferred.split("### Not run")[0]
    assert text.startswith("# Final implementation design input") and "NOT READY" in text
    assert json.loads((out / "manifest.json").read_text())["status"] == "COMPLETED"


# E09 ------------------------------------------------------------------------------------------

def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _nod(rate=100, amp=10.0, duration=1.3, offset=0.0):
    t = np.arange(0, duration + 1e-9, 1 / rate)
    return [{"t": float(x), "pitch": amp * (0.5 - 0.5 * math.cos(2 * math.pi * x / duration)) + offset,
             "yaw": 0.0, "body": 0.0} for x in t]


def test_validator_passes_an_in_envelope_trajectory(tmp_path):
    result = e09.check(e09.load_trajectory(_write(tmp_path / "nod.jsonl", _nod())))
    assert result["ok"], result["violations"]
    assert result["accel_limits"]["pitch"] >= 270   # accepted authored peak (curiosity), not the brake
    strict = e09.check(e09.load_trajectory(_write(tmp_path / "nod2.jsonl", _nod())), accel="brake")
    assert strict["violation_counts"].get("acceleration")


@pytest.mark.parametrize("edit, check", [
    (lambda rows: rows[50].update(yaw=5.0), "slew_speed"),                   # 5 deg in 10 ms
    (lambda rows: rows[60].update(pitch=float("nan")), "finite"),
    (lambda rows: rows[70].update(pitch=31.0), "clamp"),
    (lambda rows: rows[80].update(t=rows[79]["t"]), "monotonic_time"),
    (lambda rows: [r.update(yaw=40.0, body=-30.0) for r in rows], "head_body_coupling"),
])
def test_validator_catches_violations(tmp_path, edit, check):
    rows = _nod()
    edit(rows)
    result = e09.check(e09.load_trajectory(_write(tmp_path / "bad.jsonl", rows)))
    assert not result["ok"] and result["violation_counts"].get(check), result["violation_counts"]


def test_validator_catches_over_acceleration_within_slew(tmp_path):
    rows = [{"t": i * 0.02, "yaw": 0.0} for i in range(20)]
    for i, r in enumerate(rows):       # 0 -> 60 deg/s in one 20 ms step: 3000 deg/s^2, speed still < 80
        r["yaw"] = max(0.0, (i - 10) * 1.2)
    result = e09.check(e09.load_trajectory(_write(tmp_path / "jerk.jsonl", rows)))
    assert result["violation_counts"] == {"acceleration": 1}


def test_validator_csv_and_settling_after_interruption(tmp_path):
    def trajectory(decel):
        rows, yaw, v, t = [], 0.0, 30.0, 0.0
        while t <= 2.0 + 1e-9:
            rows.append({"t": round(t, 4), "yaw": yaw})
            if t >= 1.0:
                v = max(0.0, v - decel * 0.01)
            yaw += v * 0.01
            t += 0.01
        return rows
    good = tmp_path / "good.csv"
    with good.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "yaw"])
        w.writeheader()
        w.writerows(trajectory(55.0))
    result = e09.check(e09.load_trajectory(good), interrupt_at=1.0)
    assert result["ok"], result["violations"]
    assert 0.5 <= result["settle"]["settle_s"] <= result["settle"]["budget_s"]
    late = e09.check(e09.load_trajectory(_write(tmp_path / "late.jsonl", trajectory(20.0))), interrupt_at=1.0)
    assert late["violation_counts"].get("settle")
    hard = e09.check(e09.load_trajectory(_write(tmp_path / "hard.jsonl", trajectory(300.0))), interrupt_at=1.0)
    assert hard["violation_counts"].get("settle")   # stopped faster than the 60 deg/s^2 brake


def test_prefix_stability_metric(tmp_path):
    a = e09.load_trajectory(_write(tmp_path / "a.jsonl", _nod(rate=100)))
    b_rows = _nod(rate=30)
    for r in b_rows:
        if r["t"] > 0.8:
            r["pitch"] += 2.0          # the second generation corrects late, after the committed prefix
    b = e09.load_trajectory(_write(tmp_path / "b.jsonl", b_rows))
    committed = e09.prefix_deviation(a, b, until=0.8)
    assert committed["max_angular_deg"] < 0.2 and committed["window_s"] == [0.0, 0.8]
    whole = e09.prefix_deviation(a, b)
    assert whole["max_angular_deg"] > 1.5
    shifted = e09.load_trajectory(_write(tmp_path / "c.jsonl", _nod(offset=0.5)))
    assert e09.prefix_deviation(a, shifted)["max_deviation"]["pitch"] == pytest.approx(0.5)


def test_checklist_availability_and_decide(tmp_path, capsys):
    sheet = e09.checklist()
    assert set(sheet["candidates"]) == {"DyaPlex", "ProAct", "MIRA"}
    assert all(v == e09.UNVERIFIED for c in sheet["candidates"].values() for k, v in c.items()
               if k in e09.CHECK_FIELDS)
    assert {e09.availability(c) for c in sheet["candidates"].values()} == {e09.UNVERIFIED}
    sheet["candidates"]["ProAct"]["checkpoint"] = "NONE"
    assert e09.availability(sheet["candidates"]["ProAct"]) == "BLOCKED"
    sheet["candidates"]["MIRA"].update(code_url="https://example.invalid/mira", code_commit="abc123",
                                       checkpoint="mira.ckpt", license_use_terms="research only")
    assert e09.availability(sheet["candidates"]["MIRA"]) == "AVAILABLE"
    filled = tmp_path / "checklist.json"
    filled.write_text(json.dumps(e09.checklist()))
    p = _parser(e09)
    args = p.parse_args(["e09", "decide", "--decision", "proceed", "--reason", "x", "--trigger", "y",
                         "--checklist", str(filled), "--runs-root", str(tmp_path)])
    assert args.func(args) == 2   # nothing AVAILABLE
    args = p.parse_args(["e09", "decide", "--decision", "blocked", "--reason", "no weights", "--checklist",
                         str(filled), "--runs-root", str(tmp_path)])
    assert args.func(args) == 0
    decision = json.loads(next(tmp_path.glob("*-E09-decide")).joinpath("decision.json").read_text())
    assert decision["decision"] == "blocked" and decision["follow_on_estimate"]["demonstrations_needed"] == "FILL"


def test_action_space_reads_repo_constants(capsys):
    space = e09.action_space()
    assert space["pose_fields"] == ["roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z"]
    assert space["head_body_coupling_verified"] and space["writer_period_verified"]
    assert space["software_clamp"]["yaw"] == 50.0 and space["brake_per_s2"]["pitch"] == 60.0
    args = _parser(e09).parse_args(["e09", "action-space"])
    assert args.func(args) == 0 and "Gaps vs a humanoid" in capsys.readouterr().out


def test_validate_cli_writes_a_run_and_never_needs_a_robot(tmp_path):
    traj = _write(tmp_path / "gen1.jsonl", _nod())
    args = _parser(e09).parse_args(["e09", "validate", str(traj), "--compare", str(traj), "--runs-root",
                                    str(tmp_path)])
    assert args.func(args) == 0
    run = next(tmp_path.glob("*-E09-validate"))
    result = json.loads((run / "validation.json").read_text())
    assert result["envelope"]["ok"] and result["prefix"]["max_angular_deg"] == 0.0
