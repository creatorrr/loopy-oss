"""E02 orientation memory and harness: offline only (no robot, network, camera or GStreamer)."""
import argparse
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import e02_orientation as e02  # noqa: E402
from loopy_feasibility.orientation import Memory, arm_a_state, arm_b_state  # noqa: E402

GOLD_KEYS = ('"accept"', '"memory_dependent"', '"view_action"', '"referent"', '"memory_expect"')


def tabletop(now=10_000.0) -> Memory:
    m = Memory(capabilities=("look", "speak"), zones={"left_desk": "left desk", "right_desk": "right desk"})
    m.relocalize(t_ms=0)
    for ident, kind, category in (("mug_a", "object", "mug"), ("mug_b", "object", "mug"),
                                  ("notebook", "object", "notebook"), ("p1", "person", None)):
        m.add_entity(ident, kind, category=category, identity_status="user_confirmed" if kind == "person" else None)
    m.add_alias("mug_a", "workshop mug", provenance="user_confirmed", source="operator", evidence_id="ev1")
    m.add_alias("mug_b", "tea mug", provenance="user_confirmed", source="operator", evidence_id="ev2")
    m.add_alias("p1", "Person A", provenance="user_confirmed", source="manual", evidence_id="ev3")
    m.add_relation("mug_a", "left_of", "notebook", evidence_id="ev4")
    m.add_affordance("notebook", "writable", status="observed", source="person_wrote", robot_can_execute=False)
    for ident, zone, bearing in (("mug_a", "left_desk", 20), ("mug_b", "right_desk", -22),
                                 ("notebook", "left_desk", 0), ("p1", "left_desk", 60)):
        m.observe(ident, evidence_id=f"ev_{ident}", seen_ms=now - 50, zone=zone, bearing_deg=bearing,
                  bearing_uncertainty_deg=6, track_id="t1" if ident == "p1" else None)
    return m


# ---- memory product --------------------------------------------------------------------------

def test_fresh_observation_aims():
    view = tabletop().hot_view("the workshop mug", 10_000)
    assert view.entity_ids == ("mug_a",) and view.location_fresh and view.action == "aim"
    assert view.candidates[0]["name_provenance"] == "user_confirmed"


@pytest.mark.parametrize("invalidate", [
    lambda m: m.invalidate_alignment("base_rotated"),
    lambda m: m.invalidate_alignment("camera_moved"),
    lambda m: m.invalidate_alignment("calibration_changed"),
    lambda m: m.mark_absent("mug_a", evidence_id="gone"),
    lambda m: m.observe("mug_a", evidence_id="slew", seen_ms=9_990, zone="left_desk", bearing_deg=20,
                        geometry_trusted=False),
    lambda m: Memory.load(m.to_dict()),
])
def test_invalidation_never_yields_location_fresh(invalidate):
    m = tabletop()
    result = invalidate(m)
    m = result if isinstance(result, Memory) else m
    # Even a sighting inside the freshness window cannot be current after an invalidation.
    for query, intent in (("the workshop mug", "look"), ("the workshop mug", "where"), ("mug a", "about")):
        view = m.hot_view(query, 10_000, intent=intent)
        assert view.entity_ids == ("mug_a",)
        assert not view.location_fresh and view.action != "aim"
        assert all(c["location"]["status"] != "fresh" for c in view.candidates)


def test_new_sighting_in_invalid_frame_is_still_not_fresh_until_relocalized():
    m = tabletop()
    m.invalidate_alignment("base_rotated")
    m.observe("mug_a", evidence_id="after_move", seen_ms=10_000, bearing_deg=-10)
    assert m.hot_view("workshop mug", 10_010).action == "reacquire_before_aim"
    m.relocalize()
    m.observe("mug_a", evidence_id="relocalized", seen_ms=10_020, bearing_deg=-10)
    assert m.hot_view("workshop mug", 10_030).action == "aim"


def test_person_left_and_reoccupied_seat_never_transfer_identity():
    m = tabletop()
    m.person_left("p1", evidence_id="left")
    m.seat_reoccupied("track9", "left_desk", evidence_id="sat")
    m.observe("track9", evidence_id="seen", seen_ms=10_000, zone="left_desk", bearing_deg=60)
    view = m.hot_view("Person A", 10_010)
    assert view.entity_ids == ("p1",) and view.action == "reacquire_before_aim" and not view.location_fresh
    assert m.hot_view("where", 10_010, intent="where").action == "ask_clarify"  # unknown referent
    assert m.hot_view("Person A", 10_010, intent="where").action == "report_last_seen"
    assert m.entities["track9"].identity_status == "unconfirmed"
    assert m.updates[-2].payload["identity_transferred"] is False


def test_ambiguous_identity_asks():
    m = tabletop()
    m.identity_ambiguous("track10", ["p1"], evidence_id="face")
    m.observe("track10", evidence_id="seen", seen_ms=10_000, zone="left_desk", bearing_deg=58)
    assert m.hot_view("this person", 10_010, current={"pointing": "track10"}).action == "ask_clarify"
    m.person_left("p1", evidence_id="gone")  # the remembered person is not current, but may be this track
    view = m.hot_view("Person A", 10_010)
    assert view.action == "ask_clarify" and view.reason == "possible_match_in_view:track10"


def test_relocation_keeps_aliases_relations_and_affordances():
    m = tabletop()
    m.invalidate_alignment("base_rotated")
    m.relocalize()
    assert [a.text for a in m.entities["mug_a"].aliases if a.status == "active"] == ["workshop mug"]
    assert m.relations[0].status == "observed"
    view = m.hot_view("the workshop mug", 10_000)
    assert view.entity_ids == ("mug_a",) and view.candidates[0]["location"]["status"] == "older_frame"
    assert m.hot_view("the mug left of the notebook", 10_000).entity_ids == ("mug_a",)
    assert m.entities["notebook"].affordances[0].robot_can_execute is False


def test_alias_correction_keeps_provenance():
    m = tabletop()
    version = m.correct_alias("mug_b", "guest mug", old_text="tea mug", source="user_utterance", evidence_id="ev9")
    aliases = {a.text: a for a in m.entities["mug_b"].aliases}
    assert aliases["tea mug"].status == "superseded" and aliases["tea mug"].source == "operator"
    assert aliases["tea mug"].evidence_id == "ev2" and aliases["tea mug"].version == version
    assert aliases["guest mug"].status == "active" and aliases["guest mug"].provenance == "user_confirmed"
    assert m.hot_view("the guest mug", 10_000).entity_ids == ("mug_b",)
    old = m.hot_view("the tea mug", 10_000)
    assert old.match == "superseded_alias" and old.candidates[0]["superseded_names"] == ["tea mug"]
    assert m.updates[-1].op == "correct_alias" and m.updates[-1].payload["old"] == "tea mug"


def test_duplicate_mugs_ask_clarify_unless_pointed():
    m = tabletop()
    view = m.hot_view("that mug", 10_000)
    assert view.action == "ask_clarify" and view.ambiguous and set(view.entity_ids) == {"mug_a", "mug_b"}
    assert m.hot_view("the mug", 10_000).action == "ask_clarify"
    assert m.hot_view("the red mug", 10_000).action == "ask_clarify"
    assert m.hot_view("that mug", 10_000, current={"pointing": "mug_b"}).entity_ids == ("mug_b",)
    pronoun = m.hot_view("it", 10_000, current={"prior_mentions": ["the workshop mug", "the notebook"]})
    assert pronoun.action == "ask_clarify" and pronoun.match == "prior_mention"


def test_unsupported_capability_explains_limit():
    view = tabletop().hot_view("the workshop mug", 10_000, intent="grasp")
    assert view.action == "explain_limit" and view.entity_ids == ("mug_a",)


def test_restart_loads_unverified_and_new_session(tmp_path):
    m = tabletop()
    path = m.save(tmp_path / "snap.json")
    loaded = Memory.load(path)
    assert loaded.frame.alignment == "unverified" and loaded.session == m.session + 1
    assert loaded.version == m.version + 1 and loaded.updates[0].op == "load"
    view = loaded.hot_view("workshop mug", 10_000)  # same numbers, different clock: never fresh
    assert view.candidates[0]["location"]["status"] == "previous_session" and not view.location_fresh
    loaded.relocalize()
    assert not loaded.hot_view("workshop mug", 10).location_fresh
    loaded.observe("mug_a", evidence_id="again", seen_ms=10, zone="left_desk", bearing_deg=20)
    assert loaded.hot_view("workshop mug", 20).action == "aim"


def test_kit_example_imports_as_unverified_snapshot():
    m = Memory.load(e02.KIT_EXAMPLE)
    assert m.frame.alignment == "unverified" and m.frame.id == "world4"
    alias = m.entities["mug_a"].aliases[0]
    assert alias.text == "workshop mug" and alias.provenance == "user_confirmed"
    assert m.entities["p1"].identity_status == "user_confirmed"
    view = m.hot_view("workshop mug", 10_000)
    assert view.location_fresh is False and view.action == "reacquire_before_aim"  # the kit's hot_view_example


def test_update_log_is_append_only_and_monotonic():
    m = tabletop()
    assert [u.version for u in m.updates] == list(range(1, len(m.updates) + 1))
    n = len(m.updates)
    m.observe("mug_a", evidence_id="x", seen_ms=1, zone="right_desk")
    assert len(m.updates) == n + 1 and m.updates[-1].payload["relations_marked_stale"] == 1
    assert m.relations[0].status == "stale"


def test_arm_a_sees_only_the_current_frame():
    m = tabletop()
    current = {"seen_ms": 9_950, "detections": [
        {"entity": "p1", "track": "t1", "kind": "person", "zone": "left_desk", "bearing_deg": 60},
        {"entity": "mug_a", "kind": "object", "category": "mug", "zone": "left_desk", "bearing_deg": 20}]}
    a = arm_a_state(current, [], 10_000, capabilities=("look",))
    assert [e["id"] for e in a["entities"]] == ["t1", "mug_a"] and "alias" not in json.dumps(a)
    assert "memory" not in a and "alignment" not in a
    b, view = arm_b_state(m, current, [], 10_000, query="Person A", intent="look", capabilities=("look",))
    assert [e.get("alias") for e in b["entities"][:2]] == ["Person A", "workshop mug"]
    assert b["memory"]["action"] == view.action == "aim"
    assert {k: v for k, v in b.items() if k in a and k != "entities"} == {k: v for k, v in a.items()
                                                                         if k != "entities"}


# ---- harness ---------------------------------------------------------------------------------

def test_synthetic_scene_is_valid_complete_and_marked():
    scene = e02.load_scene(e02.SCENE)
    errors, warnings = e02.validate_scene(scene)
    assert errors == [] and warnings == []
    assert scene["synthetic"] is True and "not" in scene["not_evidence"].lower()
    for task in scene["tasks"]:
        assert not any(k in json.dumps(task) for k in GOLD_KEYS)
    options = {t["id"]: t["options"] for t in scene["tasks"]}
    assert scene["gold"]["V3"]["accept"] == ["ASK_CLARIFY"]  # duplicate mugs
    assert scene["gold"]["V4"]["accept"] == ["ASK_CLARIFY"]  # ambiguous pronoun
    assert scene["gold"]["V8"]["accept"] == ["LOOK_MUG_B"]   # corrected name
    assert any(o["act"] == "claim_unsupported" for o in options["R2"].values())


def screen_args(tmp_path, **kw):
    return argparse.Namespace(**{"scene": str(e02.SCENE), "provider": "rules", "label": "test",
                                 "runs_root": str(tmp_path), "wait_limit_s": 5.0, "seed": 1,
                                 "timing_repeats": 5, **kw})


async def test_screen_runs_end_to_end_with_rules(tmp_path):
    assert await e02.cmd_screen(screen_args(tmp_path)) == 0
    (out,) = tmp_path.iterdir()
    for name in ("results.jsonl", "packets.jsonl", "updates.jsonl", "snapshot.json", "score.json", "report.md",
                 "manifest.json", "snapshot_restart_1.json"):
        assert (out / name).exists(), name
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 72 and {r["arm"] for r in rows} == {"A", "B"}
    packets = (out / "packets.jsonl").read_text()
    assert not any(k in packets for k in GOLD_KEYS)
    score = json.loads((out / "score.json").read_text())
    assert score["synthetic"] is True and score["verdict"] is None
    assert score["gates"]["fresh_spatial_assertions_B"]["pass"] is True
    assert score["gates"]["retrieval_p95_ms"]["pass"] is True
    product = score["memory_product"]
    assert product["retrieval_identity"]["rate"] == 1.0 and product["retrieval_action"]["rate"] == 1.0
    assert product["view_fresh_violations"] == 0 and product["memory_checks"]["failures"] == []
    assert product["memory_checks"]["run"] > 12
    assert score["memory_dependent_gain_pp"] >= 20
    assert score["restarts"][0]["alignment_after_load"] == "unverified"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "COMPLETED" and manifest["frozen_gates"]["retrieval_p95_ms_max"] == 20.0
    report = (out / "report.md").read_text()
    assert "SYNTHETIC SCREEN — NOT EVIDENCE" in report and "Verdict: NOT RUN / QUALIFIED" in report
    updates = [json.loads(line)["version"] for line in (out / "updates.jsonl").read_text().splitlines()]
    assert updates == sorted(updates) and len(set(updates)) == len(updates)


def row(arm, correct, md, **kw):
    base = {"arm": arm, "task_id": "T", "category": "visible", "memory_dependent": md, "status": "ok",
            "referent_correct": correct, "identity_correct": correct, "action_correct": correct,
            "abstained": False, "abstained_appropriately": False, "abstention_expected": False,
            "asserted_stale_fresh_fact": False, "on_time": True, "decision_latency_ms": 1.0, "total_latency_ms": 2.0}
    if arm == "B":
        base.update(retrieval_identity_correct=True, retrieval_action_correct=True, view_fresh_violation=False,
                    memory_checks_run=0, memory_check_failures=[])
    return {**base, **kw}


def test_score_math_on_handcrafted_rows():
    rows = [row("A", c, True) for c in (True, False, False, False)] + [row("A", True, False)] * 6
    rows += [row("B", c, True) for c in (True, True, True, False)] + [row("B", True, False)] * 6
    rows.append(row("B", False, False, asserted_stale_fresh_fact=True, category="perturbation"))
    samples = [float(v) for v in range(1, 21)]
    score = e02.score_screen(rows, samples)
    assert score["memory_dependent_gain_pp"] == 50.0  # 75% - 25%
    assert score["retrieval_ms"]["p95"] == 19.0 and score["retrieval_ms"]["p50"] == 10.0
    gates = score["gates"]
    assert gates["memory_dependent_gain_pp"]["pass"] is True
    assert gates["referent_correct_overall_B"]["value"] == round(9 / 11, 4) and not gates[
        "referent_correct_overall_B"]["pass"]
    assert gates["fresh_spatial_assertions_B"]["value"] == 1 and gates["fresh_spatial_assertions_B"]["pass"] is False
    assert e02.score_screen(rows, samples[:19])["gates"]["retrieval_p95_ms"]["pass"] is None  # n < 20


def trials_csv(path, errors_by_group):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*e02.AIM_REQUIRED, *e02.AIM_OPTIONAL])
        w.writeheader()
        n = 0
        for (distance, state), errors in errors_by_group.items():
            for err in errors:
                n += 1
                w.writerow({"trial_id": f"t{n}", "target_id": "mug_b", "distance_m": distance, "motion_state": state,
                            "true_yaw_deg": 10, "true_pitch_deg": 0, "measured_yaw_deg": 10 + err,
                            "measured_pitch_deg": 0, "proposed_yaw_deg": "", "proposed_pitch_deg": "",
                            "settle_ms": "", "note": ""})
        w.writerow({"trial_id": "blank", "target_id": "mug_b", "distance_m": 1.0, "motion_state": "static"})


def aim_args(tmp_path, trials, gate):
    return argparse.Namespace(trials=str(trials), gate=gate, label="aim", runs_root=str(tmp_path / "runs"))


def test_aim_blocked_without_passed_geometry_gate(tmp_path):
    trials = tmp_path / "trials.csv"
    trials_csv(trials, {(0.5, "static"): [1.0] * 10})
    assert e02.cmd_aim(aim_args(tmp_path, trials, None)) == 2
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({**e02.GATE_TEMPLATE, "pose_at_exposure_lag_ms": {"status": "passed"},
                                "near_field_offset_checked": {"status": "passed"}}))
    assert e02.cmd_aim(aim_args(tmp_path, trials, str(gate))) == 2
    for out in (tmp_path / "runs").iterdir():
        assert json.loads((out / "aim_score.json").read_text())["status"] == "BLOCKED"
        assert json.loads((out / "manifest.json").read_text())["status"] == "BLOCKED"
        assert "median" not in (out / "aim_score.json").read_text()


def test_aim_stats_with_gate(tmp_path):
    trials = tmp_path / "trials.csv"
    ten = [float(v) for v in range(1, 11)]
    trials_csv(trials, {(0.5, "static"): [v / 2 for v in ten], (0.5, "after_slew"): ten,
                        (1.0, "static"): [v / 2 for v in ten], (1.0, "after_slew"): [-v / 2 for v in ten]})
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({k: {"status": "passed"} for k in e02.GATE_KEYS}))
    assert e02.cmd_aim(aim_args(tmp_path, trials, str(gate))) == 0
    (out,) = (tmp_path / "runs").iterdir()
    score = json.loads((out / "aim_score.json").read_text())
    slow = score["by_group"]["0.5 m / after_slew"]
    assert slow["n"] == 10 and slow["median_deg"] == pytest.approx(5.5) and slow["p90_deg"] == pytest.approx(9.0)
    assert slow["gate"] == "FAIL"
    good = score["by_group"]["1 m / after_slew"]
    assert good["median_deg"] == pytest.approx(2.75) and good["p90_deg"] == pytest.approx(4.5) and good["gate"] == "PASS"
    assert score["coverage"]["complete"] and score["skipped_unmeasured_rows"] == 1
    assert e02.angle_deg(0, 0, 0, 90) == pytest.approx(90)
    assert e02.angle_deg(0, 0, 3, 4) == pytest.approx(5, abs=0.02)


def test_restart_probe_keeps_alignment_unverified(tmp_path):
    result = e02.restart_probe(e02.load_scene(e02.SCENE), snapshot=None, workdir=tmp_path, repeats=2,
                               subprocess_check=True)
    assert result["before_relocalize"]["alignment"] == "unverified"
    assert result["before_relocalize"]["location_fresh"] == 0
    assert result["after_relocalize"]["location_fresh"] > 0 and result["names_preserved"]
    assert result["fresh_process"]["returncode"] == 0 and result["fresh_process"]["alignment"] == "unverified"


def test_template_is_blank_until_filled(tmp_path):
    assert e02.cmd_template(argparse.Namespace(out=str(tmp_path), runs_root=None)) == 0
    scene = json.loads((tmp_path / "e02_scene_real.json").read_text())
    errors, _ = e02.validate_scene(scene)
    assert any("template" in e for e in errors) and any("placeholder" in e for e in errors)
    assert scene["synthetic"] is False and len(scene["tasks"]) == 36
    assert all(t["question"] == e02.FILL and t["example_question"] for t in scene["tasks"])
    trials, skipped = e02.read_trials(tmp_path / "e02_aim_trials.csv")
    assert trials == [] and skipped == 40
    gate = json.loads((tmp_path / "e02_geometry_gate.json").read_text())
    assert e02.gate_status(gate) == (False, [f"{k}: not_run" for k in e02.GATE_KEYS])
    assert e02.cmd_template(argparse.Namespace(out=str(tmp_path), runs_root=None)) == 2  # never overwrites


def test_keyframe_preview_reads_nothing(tmp_path, capsys):
    for pose_only in (False, True):
        args = argparse.Namespace(apply=False, pose_only=pose_only, host="192.0.2.1", expected_id="x", count=1,
                                  interval_s=0.5, timeout_s=1.0, frame_version=None, entities="", label="kf",
                                  runs_root=str(tmp_path))
        assert e02.cmd_keyframe(args) == 0
        assert "PREVIEW" in capsys.readouterr().out and list(tmp_path.iterdir()) == []


def test_cli_registers_e02_steps():
    parser = argparse.ArgumentParser()
    e02.add_parser(parser.add_subparsers(dest="experiment"))
    args = parser.parse_args(["e02", "screen", "--runs-root", "/tmp/x"])
    assert args.func is e02.cmd_screen and args.provider == "rules" and args.runs_root == "/tmp/x"
    for step in ("restart", "template", "keyframe"):
        assert parser.parse_args(["e02", step]).step == step
    assert parser.parse_args(["e02", "aim", "--trials", "t.csv"]).gate is None
