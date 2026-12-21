"""E05 skill cards, orchestrator and offline Motion simulation. No robot, SDK connection, audio or network."""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import e05_skills as e05  # noqa: E402
from loopy_feasibility import ratings, skills  # noqa: E402

from loopy.motion.expression import GESTURES, POSES  # noqa: E402
from loopy.motion.motion import ACTIONS  # noqa: E402

SCENES = {s["id"]: s for s in e05.load_scenes()}


def test_every_card_maps_to_real_primitives_only():
    assert skills.check_primitives() == []
    assert set(skills.SIX) | {"still"} == set(skills.CARDS)
    for card in skills.CARDS.values():
        assert card.primitives and card.preconditions and card.cancellation and card.completion
        for p in card.primitives:
            assert (p.kind == "action" and p.name in ACTIONS) or (
                p.kind == "express" and (p.name in GESTURES or p.name in POSES)) or p.kind == "hold"
    assert skills.CARDS["agree"].primitives == (skills.NOD,)
    assert {p.name for p in skills.CARDS["investigate"].primitives} >= {"curiosity", "look_left", "look_right"}
    assert "stop" not in {p.name for c in skills.CARDS.values() for p in c.primitives}


def test_an_invented_primitive_is_reported():
    card = dataclasses.replace(skills.CARDS["acknowledge"],
                               primitives=(skills.Primitive("express", "wiggle_dance", 1.0),))
    assert skills.check_primitives({"acknowledge": card}) == ["acknowledge:express:wiggle_dance"]


def test_cards_markdown_lists_each_card():
    text = skills.cards_markdown()
    assert all(f"## {name}" in text for name in skills.CARDS)


def test_choose_uses_purpose_target_and_feedback():
    quiet = skills.Feedback(0.0, speaking=False, listening=False, target_yaw=30.0, target_fresh=True)
    busy = dataclasses.replace(quiet, listening=True)
    assert skills.choose("acknowledge", quiet)[1] == (skills.CHECK_IN,)
    assert skills.choose("acknowledge", busy)[1] == (skills.ANTENNAS,)
    skill, plan, note = skills.choose("agree", quiet, stance="disagree")
    assert skill == "acknowledge" and skills.NOD not in plan and "not warranted" in note
    assert skills.choose("agree", quiet, stance="agree")[1] == (skills.NOD,)
    stale = dataclasses.replace(quiet, target_fresh=False)
    assert skills.choose("shared_attention", stale)[1] == ()
    assert skills.choose("investigate", stale)[1] == (skills.CURIOSITY,)
    assert skills.look_toward(35.0) == skills.Primitive("action", "look_left", skills.LOOK_MAX_DEG)
    assert skills.look_toward(-10.0, current=2.0).name == "look_right"


async def test_simulated_arm_b_has_no_ownership_conflicts_and_arm_a_trips_the_meaning_check():
    results = {}
    for arm in ("A", "B"):
        for scene in SCENES.values():
            sim = await e05.simulate_scene(scene, arm)
            results[scene["id"], arm] = (sim, e05.analyze(scene, sim))
    for sid in SCENES:
        sim, r = results[sid, "B"]
        assert r["path_ownership_conflicts"] == 0, (sid, r["conflicts"])
        assert r["stale_admitted"] == 0 and r["wrong_meaning"] == []
        assert all(a["source"] == "primary" for a in sim["admissions"])
    s09 = results["S09", "B"][1]
    assert "nod" not in s09["primitives_started"] and "antennas" in s09["primitives_started"]
    assert [w["name"] for w in results["S09", "A"][1]["wrong_meaning"]] == ["nod"]
    s12_a = results["S12", "A"][1]
    assert s12_a["stale_refused"] == 1 and s12_a["stale_admitted"] == 0
    outcomes = results["S12", "B"][0]["outcomes"]
    assert [o["status"] for o in outcomes if o["purpose"] == "agree"] == ["cancelled"]
    assert any(o["skill"] == "settle" and o["status"] == "completed" for o in outcomes)
    assert any(o["status"] == "dropped" and "revoked generation" in o["reason"] for o in outcomes)
    assert any(o["status"] == "declined" for o in results["S11", "B"][0]["outcomes"])
    summary = e05.summarize([r for _, r in results.values()])
    assert summary["gate_checks"]["arm_B_path_ownership_conflicts_zero"] is True


def _sim(scene_id, rows, starts=(), arm="A"):
    return {"arm": arm, "source": "primary", "rows": rows, "starts": list(starts), "admissions": [],
            "outcomes": [], "interrupts": []}


def _row(t, pitch=0.0, yaw=0.0, driver="hold"):
    return {"t": t, "roll": 0.0, "pitch": pitch, "yaw": yaw, "body": 0.0, "right": 0.0, "left": 0.0,
            "x": 0.0, "y": 0.0, "z": 0.0, "driver": driver}


def test_agreement_on_disagreement_is_flagged_as_wrong_meaning():
    scene = SCENES["S09"]
    rows = [_row(round(i * 0.02, 2)) for i in range(300)]
    flagged = e05.analyze(scene, _sim("S09", rows, [{"t": 4.6, "id": "x", "name": "agree", "source": "primary"}]))
    assert flagged["wrong_meaning"][0]["meaning"] == "agreement nod on a stated disagreement"
    fine = e05.analyze(scene, _sim("S09", rows, [{"t": 4.6, "id": "x", "name": "check_in", "source": "primary"}]))
    assert fine["wrong_meaning"] == []


def test_bent_path_brake_violation_and_repeats_are_detected():
    scene = SCENES["S01"]
    rows = [_row(0.0), _row(0.02, 1.0, driver="beat:nod@0.00"), _row(0.04, 2.0, driver="beat:nod@0.00"),
            _row(0.06, 3.0, driver="beat:agree@0.06"), _row(0.08, 3.0, driver="hold")]
    r = e05.analyze(scene, _sim("S01", rows))
    assert r["path_ownership_conflicts"] == 1 and r["conflicts"][0]["to"] == "beat:agree@0.06"
    look = [_row(0.0), _row(0.02, yaw=1.0, driver="look@0.00"), _row(0.04, yaw=2.0, driver="look@0.04")]
    assert e05.analyze(scene, _sim("S01", look))["path_ownership_conflicts"] == 0   # LookAway return replan
    brake = [_row(0.0), _row(0.02, yaw=0.8, driver="beat:nod@0.00"), _row(0.04, yaw=1.6, driver="beat:nod@0.00"),
             _row(0.06, yaw=1.6, driver="brake")]
    kinds = [a["kind"] for a in e05.analyze(scene, _sim("S01", brake))["abrupt"]]
    assert kinds == ["brake_envelope"]
    jump = [_row(0.0), _row(0.02, yaw=1.7, driver="look@0.00")]
    assert [a["kind"] for a in e05.analyze(scene, _sim("S01", jump))["abrupt"]] == ["slew_ceiling"]
    starts = [{"t": 1.0, "id": "a", "name": "nod", "source": "primary"},
              {"t": 5.0, "id": "b", "name": "nod", "source": "primary"}]
    assert len(e05.analyze(scene, _sim("S01", rows, starts))["repeated_gestures"]) == 1


def _parser():
    p = argparse.ArgumentParser()
    e05.add_parser(p.add_subparsers(dest="experiment", required=True))
    return p


async def test_cli_simulate_blind_and_score(tmp_path, capsys):
    p = _parser()
    args = p.parse_args(["e05", "simulate", "--runs-root", str(tmp_path)])
    assert await args.func(args) == 0
    sim_dir = next(tmp_path.glob("*-E05-simulate"))
    for name in ("manifest.json", "report.md", "score.json", "skills.jsonl", "events.jsonl", "traces/A.jsonl",
                 "traces/B.jsonl"):
        assert (sim_dir / name).exists(), name
    manifest = json.loads((sim_dir / "manifest.json").read_text())
    assert manifest["status"] == "COMPLETED" and manifest["frozen_gates"]["path_ownership_conflicts"] == 0
    assert "Verdict: NOT RUN / QUALIFIED" in (sim_dir / "report.md").read_text()   # never filled automatically

    args = p.parse_args(["e05", "blind", "--runs-root", str(tmp_path)])
    assert args.func(args) == 0
    blind = next(tmp_path.glob("*-E05-blind"))
    key = ratings.load_key(blind / ratings.KEY_FILE)
    filled = tmp_path / "filled"
    filled.mkdir()
    for sheet in (blind / "sheets").glob("*.jsonl"):
        rows = ratings.read_jsonl(sheet)
        for row in rows:
            cand = "X" if key["scenes"][row["scene_id"]]["X"] == "candidate" else "Y"
            base = "Y" if cand == "X" else "X"
            row[f"clip_{cand}"] = dict.fromkeys(ratings.DIMENSIONS, 5)
            row[f"clip_{base}"] = dict.fromkeys(ratings.DIMENSIONS, 3)
            row["preference"] = cand
        (filled / sheet.name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = p.parse_args(["e05", "score", "--sheets", str(filled), "--key", str(blind / ratings.KEY_FILE),
                         "--simulation", str(sim_dir), "--runs-root", str(tmp_path)])
    assert args.func(args) == 0
    gates = json.loads(next(tmp_path.glob("*-E05-score")).joinpath("gates.json").read_text())
    assert gates["paired_improvement_gate"] and gates["median_appropriateness_ge_4"]
    assert gates["path_ownership_conflicts_zero"] is True
    assert gates["path_ownership_conflict_counts"] == {"offline_simulation_arm_B": 0}


def test_cli_cards_and_cue_sheet_print_only(tmp_path, capsys):
    p = _parser()
    args = p.parse_args(["e05", "cue-sheet"])
    assert args.func(args) == 0
    out = capsys.readouterr().out
    assert "## S09" in out and "agreement nod on a stated disagreement" in out
    args = p.parse_args(["e05", "cards", "--out", str(tmp_path / "cards.md")])
    assert args.func(args) == 0
    assert (tmp_path / "cards.md").read_text().startswith("# E05 skill cards")
    assert list(tmp_path.iterdir()) == [tmp_path / "cards.md"]


def test_scene_fixture_is_validated(tmp_path):
    bad = json.loads(e05.SCENES.read_text())
    bad["scenes"][0]["arm_b"][0]["purpose"] = "moonwalk"
    path = tmp_path / "scenes.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="unknown purpose"):
        e05.load_scenes(path)
