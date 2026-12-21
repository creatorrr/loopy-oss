"""Blinded paired ratings: counterbalance, round trip to kit rows, kit scoring, invalid sheets. Offline."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import ratings  # noqa: E402
from loopy_feasibility.paths import KIT, kit_tool  # noqa: E402

EXAMPLE = KIT / "examples/synthetic_ratings.jsonl"
SCENES = [f"S{i:02d}" for i in range(1, 13)]


def kit_rows():
    return ratings.read_jsonl(EXAMPLE)


def blinded_sheets(rows, key):
    """What the raters would have written for the kit example, seeing only X/Y."""
    sheets = []
    for row in rows:
        arms = key["scenes"][row["scene_id"]]
        label_of = {arm: label for label, arm in arms.items()}
        sheets.append({"scene_id": row["scene_id"], "rater_id": row["rater_id"],
                       "clip_X": row[arms["X"]], "clip_Y": row[arms["Y"]],
                       "preference": "tie" if row["preference"] == "tie" else label_of[row["preference"]],
                       "note": row["note"]})
    return sheets


def test_plan_counterbalances_and_keeps_arms_out_of_sheets():
    planned = ratings.plan(SCENES, ["rater_a", "rater_b"], seed=7)
    firsts = [labels["X"] for labels in planned["key"]["scenes"].values()]
    assert firsts.count("candidate") == firsts.count("baseline") == 6
    assert set(planned["sheets"]) == {"rater_a", "rater_b"}
    orders = [[r["scene_id"] for r in rows] for rows in planned["sheets"].values()]
    assert all(sorted(o) == SCENES for o in orders)
    text = json.dumps(planned["sheets"])
    assert "baseline" not in text and "candidate" not in text
    assert ratings.plan(SCENES, ["rater_a", "rater_b"], seed=7) == planned
    odd = ratings.plan(SCENES[:11], ["a", "b"], seed=3)["key"]["scenes"].values()
    assert abs(sum(v["X"] == "candidate" for v in odd) - 5.5) == 0.5
    with pytest.raises(ValueError):
        ratings.plan(SCENES, ["only_one"], seed=1)
    with pytest.raises(ValueError):
        ratings.plan(["S01", "S01"], ["a", "b"], seed=1)


def test_blinding_round_trip_reproduces_kit_rows(tmp_path):
    planned = ratings.plan(SCENES, ["rater_a", "rater_b"], seed=20260927)
    written = ratings.write_plan(tmp_path, planned)
    key = ratings.load_key(written["key"])
    assert written["key"].parent == tmp_path and all(p.parent.name == "sheets" for k, p in written.items()
                                                      if k != "key")
    sheet_file = tmp_path / "filled.jsonl"
    sheet_file.write_text("".join(json.dumps(s) + "\n" for s in blinded_sheets(kit_rows(), key)))
    rows = ratings.unblind(ratings.load_sheets([sheet_file]), key)
    expected = sorted(kit_rows(), key=lambda r: (r["scene_id"], r["rater_id"]))
    assert rows == expected
    ours = ratings.score(rows, tmp_path / "ratings.jsonl")
    theirs = kit_tool("score_ratings").score_ratings(EXAMPLE)
    assert ours == theirs
    assert ours["provisional_improvement_gate"] is True and ours["non_tied_scenes"] == 11
    gate = ratings.medians_at_least(ours, ("appropriateness", "coherence"))
    assert gate == {"appropriateness": {"median": 4.0, "pass": True}, "coherence": {"median": 4.0, "pass": True}}


def test_unblind_and_score_synthetic_set_where_candidate_loses(tmp_path):
    key = ratings.plan(SCENES, ["r1", "r2"], seed=11)["key"]
    rows = []
    for scene in SCENES:
        for rater in ("r1", "r2"):
            rows.append({"scene_id": scene, "rater_id": rater,
                         "baseline": dict.fromkeys(ratings.DIMENSIONS, 4),
                         "candidate": dict.fromkeys(ratings.DIMENSIONS, 3), "preference": "baseline", "note": ""})
    report = ratings.score(ratings.unblind(blinded_sheets(rows, key), key), tmp_path / "r.jsonl")
    assert report["baseline_preferred_scenes"] == 12 and report["provisional_improvement_gate"] is False
    assert report["e08_absolute_rating_gate"] is False


@pytest.mark.parametrize("mutate, message", [
    (lambda s: s[0]["clip_X"].update(appropriateness=6), "1 to 5"),
    (lambda s: s[0]["clip_Y"].update(naturalness=0), "1 to 5"),
    (lambda s: s[0]["clip_X"].update(coherence=None), "1 to 5"),
    (lambda s: s[0]["clip_X"].update(coherence=True), "1 to 5"),
    (lambda s: s[0]["clip_X"].pop("responsiveness"), "exactly"),
    (lambda s: s[0].update(preference=None), "preference"),
    (lambda s: s[0].update(preference="baseline"), "preference"),
    (lambda s: s.append(copy.deepcopy(s[0])), "duplicate"),
    (lambda s: s.pop(1), "fewer than 2"),
    (lambda s: s[0].update(scene_id="S99"), "not in the counterbalance key"),
    (lambda s: s[0].update(rater_id="stranger"), "rater not in"),
])
def test_invalid_sheets_are_rejected(mutate, message):
    key = ratings.plan(SCENES, ["rater_a", "rater_b"], seed=5)["key"]
    sheets = blinded_sheets(kit_rows(), key)
    mutate(sheets)
    with pytest.raises(ValueError, match=message):
        ratings.unblind(sheets, key)


def test_blank_sheets_from_plan_cannot_be_scored_until_filled(tmp_path):
    planned = ratings.plan(SCENES, ["rater_a", "rater_b"], seed=1)
    written = ratings.write_plan(tmp_path, planned)
    with pytest.raises(ValueError):
        ratings.unblind(ratings.load_sheets([tmp_path / "sheets"]), ratings.load_key(written["key"]))


def test_key_must_map_both_arms(tmp_path):
    bad = {"schema": ratings.KEY_SCHEMA, "scenes": {"S01": {"X": "candidate", "Y": "candidate"}}}
    path = tmp_path / "key.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        ratings.load_key(path)
