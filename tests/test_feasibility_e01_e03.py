"""Offline tests for E01 (decision services) and E03 (input fidelity) harnesses."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/feasibility"))
from loopy_feasibility import e01_decisions as e01  # noqa: E402
from loopy_feasibility import e03_fidelity as e03  # noqa: E402
from loopy_feasibility import providers  # noqa: E402
from loopy_feasibility.events import join_report, read_events  # noqa: E402


async def test_e01_rules_run_writes_complete_scored_groups(tmp_path):
    out = await e01.run(["rules"], runs_root=tmp_path)
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 24 and {r["status"] for r in rows} == {"ok"}
    score = json.loads((out / "score.json").read_text())
    assert score["groups"][0]["metrics"]["planned_cases"] == 24
    assert json.loads((out / "manifest.json").read_text())["status"] == "COMPLETED"
    assert join_report(read_events(out / "events.jsonl"), decision_is_terminal=True)["joined"]
    assert "| rules / rules-" in (out / "roles.md").read_text()


def test_e01_schedule_interleaves_every_arm_per_case():
    plan = e01.schedule(["a", "b", "c"], ["x", "y"], seed=1)
    assert len(plan) == 6 and [c for c, _ in plan[::2]] == [c for c, _ in plan[1::2]]
    assert plan == e01.schedule(["a", "b", "c"], ["x", "y"], seed=1)


async def test_e01_blocked_arm_has_no_rows_and_is_reported(tmp_path, monkeypatch):
    real = providers.build

    class Missing(providers.Adapter):
        provider, model, condition = "openai", "gpt-6-luna", "text_reasoning_none"

        async def probe(self):
            return {"availability": "BLOCKED", "reason": "OPENAI_API_KEY missing"}

    monkeypatch.setattr(providers, "build", lambda spec, **o: Missing() if spec.startswith("openai") else real(spec))
    out = await e01.run(["rules", "openai:gpt-6-luna@none"], runs_root=tmp_path)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["blocked_arms"] == ["openai:gpt-6-luna@none"]
    assert {json.loads(r)["arm"] for r in (out / "results.jsonl").read_text().splitlines()} == {"rules"}
    assert "BLOCKED arms" in (out / "report.md").read_text()


def test_e01_input_loader_refuses_leaked_fields(tmp_path):
    bad = tmp_path / "cases.jsonl"
    bad.write_text(json.dumps({"case_id": "X", "input": {"question": "q", "options": {}, "state": {},
                                                          "acceptable_choices": ["A"]}}) + "\n")
    with pytest.raises(ValueError):
        e01.load_inputs(bad)


def test_e01_fresh_validation_and_freeze(tmp_path):
    fixtures = Path(__file__).resolve().parents[1] / "research/feasibility/fixtures"
    cases, gold = fixtures / "e01_fresh_cases.template.jsonl", fixtures / "e01_fresh_gold.template.jsonl"
    problems = e01.validate_fresh(cases, gold)
    assert any("need ≥60" in p for p in problems) and any("≥10" in p for p in problems)
    with pytest.raises(SystemExit):
        e01.freeze(cases, gold, tmp_path / "frozen.json")
    with pytest.raises(SystemExit):
        e01.check_frozen(None, cases, gold)


def test_e01_confirmation_refuses_changed_files(tmp_path):
    cases, gold = e01.CASES, e01.GOLD
    record = tmp_path / "frozen.json"
    record.write_text(json.dumps({"case_set_hash": "0", "gold_hash": "0"}))
    with pytest.raises(SystemExit):
        e01.check_frozen(record, cases, gold)


class CueReader(providers.Adapter):
    """Answers correctly only when the decisive cue is in the packet: a stand-in for a model that uses cues."""
    provider, model, condition = "fake", "cue-reader", "text"

    def __init__(self, gold):
        super().__init__()
        self.gold = gold

    async def _decide(self, case_input, stamp):
        stamp.mark()
        state = case_input["state"]
        text = (state.get("transcript_final") or state.get("transcript_partial") or "").lower()
        present = {(f["kind"], f["name"], json.dumps(f["value"])) for f in state.get("features", [])}
        for acceptable, cue, words, decisive in self.gold.values():
            if words == text and (cue == "words" or decisive <= present):
                return providers.Reply(acceptable[0], True)
        return providers.Reply(next(iter(case_input["options"])), True)


async def test_e03_features_help_only_where_the_cue_is_present(tmp_path):
    episodes, gold = e03.synthetic_episodes()
    ep = tmp_path / "ep.jsonl"
    gp = tmp_path / "gold.jsonl"
    ep.write_text("".join(json.dumps(e) + "\n" for e in episodes))
    gp.write_text("".join(json.dumps(g) + "\n" for g in gold))
    words = {e["episode_id"]: " ".join(i["text"] for i in e["stream"] if i["kind"] == "transcript").lower()
             for e in episodes}
    by_id = {e["episode_id"]: e for e in episodes}
    table = {g["episode_id"]: (g["acceptable_choices"], g["decisive_cue"], words[g["episode_id"]],
                               {(i["kind"], i["name"], json.dumps(i["value"])) for i in by_id[g["episode_id"]]["stream"]
                                if i["kind"] == g["decisive_cue"]}) for g in gold}
    out = await e03.screen("fake", reps=["T", "F"], ablate=True, episodes_path=ep, gold_path=gp, runs_root=tmp_path,
                           adapter=CueReader(table))
    summary = json.loads((out / "summary.json").read_text())
    assert summary["gates"]["F_minus_T_hard_pp"] > 15 and summary["gates"]["F_minus_T_easy_pp"] >= -5
    ablation = summary["ablation_hard_subset"]
    assert int(ablation["F-visual"].split("/")[0]) < int(ablation["F"].split("/")[0])


def test_e03_packets_only_contain_available_evidence():
    episodes, _ = e03.synthetic_episodes()
    ep = dict(episodes[0])
    ep["decision_at_ms"] = 100  # before the transcript existed
    t = e03.packet(ep, "T")
    assert t["state"]["transcript_final"] is None and t["state"]["transcript_partial"] is None
    f = e03.packet(ep, "F")
    assert all(item["at_ms"] <= 0 for item in f["state"]["features"])
    assert "features" not in e03.packet(episodes[0], "T")["state"]
    with pytest.raises(LookupError):
        e03.packet(episodes[0], "M")


def test_e03_loader_refuses_gold_in_episodes(tmp_path):
    episodes, gold = e03.synthetic_episodes()
    episodes[0]["decisive_cue"] = "acoustic"
    ep, gp = tmp_path / "e.jsonl", tmp_path / "g.jsonl"
    ep.write_text("".join(json.dumps(e) + "\n" for e in episodes))
    gp.write_text("".join(json.dumps(g) + "\n" for g in gold))
    with pytest.raises(ValueError):
        e03.load(ep, gp)


def test_e03_committed_fixture_matches_generator():
    episodes, gold = e03.synthetic_episodes()
    assert [json.loads(line) for line in e03.EPISODES.read_text().splitlines()] == json.loads(json.dumps(episodes))
    assert [json.loads(line) for line in e03.GOLD.read_text().splitlines()] == json.loads(json.dumps(gold))
