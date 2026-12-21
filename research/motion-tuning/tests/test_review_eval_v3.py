import copy
import json
import re

import pytest
from review_eval_v3 import (
    FIELDS,
    blind_order,
    build_review,
    canonical,
    comparison_candidates,
    record_traces,
    sha256,
)


def selection():
    candidates = [dict(name=name, model=f"models/{name}", dev_directory=f"evaluations/dev-{name}",
                       policy_sha256=sha256(name.encode()), metrics=dict(reward=987654321))
                  for name in ("linear-0", "linear-1", "linear-0.5")]
    return dict(candidates=candidates, selected=copy.deepcopy(candidates[-1]))


def task(family, number=0):
    return dict(id=f"private-{family}-{number}-natural-a", group_id=f"private-group-{family}-{number}",
                split="dev", family=family, state="a", track="natural", state_required=False,
                instruction=f"Please do a clear {family}.", origin=dict.fromkeys(FIELDS, 0.),
                generator_seeds=[7, 19, 41, 59])


def record(t, pitch=2.):
    values = [[0.] * len(FIELDS) for _ in range(4)]
    values[1][FIELDS.index("pitch")] = pitch
    trace = dict(fields=list(FIELDS), raw=copy.deepcopy(values), played=values, dt=.1, clip_ticks=3,
                 recipe="DO_NOT_LEAK_TRACE_RECIPE")
    return dict(task_id=t["id"], **{key: t[key] for key in ("group_id", "family", "track", "state", "state_required")},
                prompt_origin=t["origin"], scoring_origin=t["origin"], terminated_with_eos=True,
                completion="DO_NOT_LEAK_COMPLETION", result=dict(valid=True, error=None,
                    recipe="DO_NOT_LEAK_RECIPE", reward=987654321, expected_seeds=t["generator_seeds"],
                    rows=[dict(seed=seed, trajectory=copy.deepcopy(trace)) for seed in t["generator_seeds"]]))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def run(tmp_path):
    path = tmp_path / "run"
    plan = selection()
    write_json(path / "selection.json", plan)
    tasks = [task("nod"), task("look_left")]
    tasks[0]["instruction"] = "Please nod <gently> & clearly."
    tasks_path = path / "suite/tasks-dev.jsonl"
    tasks_path.parent.mkdir()
    tasks_path.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    for candidate in plan["candidates"]:
        directory = path / candidate["dev_directory"]
        manifest = dict(policy_sha256=candidate["policy_sha256"], tasks_sha256=sha256(tasks_path.read_bytes()),
                        split="dev", task_scope="all", prompt_state="actual", generator_draws=4, rank=0, world_size=1,
                        source_sha256={"eval.py": "frozen"}, prepared_sha256="frozen-base", eos_token_id=[1, 2],
                        max_new_tokens=512, do_sample=False, replay_workers=2)
        write_json(directory / "manifest-rank0.json", manifest)
        rows = [record(t, pitch=2. if candidate["name"] == "linear-0" else 4.) for t in tasks]
        (directory / "eval-rank0.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_comparison_falls_back_to_endpoints_only_when_selected_is_sft():
    plan = selection()
    pair, _ = comparison_candidates(plan)
    assert [c["name"] for c in pair] == ["linear-0.5", "linear-0"]
    plan["selected"] = plan["candidates"][0]
    pair, reason = comparison_candidates(plan)
    assert [c["name"] for c in pair] == ["linear-0", "linear-1"]
    assert "equals SFT" in reason
    plan["candidates"][1]["policy_sha256"] = plan["candidates"][0]["policy_sha256"]
    with pytest.raises(ValueError, match="identical"):
        comparison_candidates(plan)


def test_blind_assignment_is_stable_balanced_and_preserves_tasks():
    tasks = [task(f"family-{n}") for n in range(10)]
    before = copy.deepcopy(tasks)
    pair, _ = comparison_candidates(selection())
    ordered = blind_order(tasks, pair)
    assert ordered == blind_order(list(reversed(tasks)), pair)
    assert sum(order[0] == 0 for _, order in ordered) == 5
    assert sum(order[0] == 1 for _, order in ordered) == 5
    assert {t["id"] for t, _ in ordered} == {t["id"] for t in tasks}
    assert tasks == before


def test_standalone_page_blinds_every_draw_and_binds_private_mapping(run, tmp_path):
    before = {str(p): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    out = tmp_path / "review"
    result = build_review(run, out)
    page = (out / "review.html").read_text()
    mapping = json.loads((out / "private/mapping.json").read_text())
    assert result["comparisons"] == 2 and result["drawings"] == 16
    assert page.count('src="data:image/png;base64,') == 16
    assert "Please nod &lt;gently&gt; &amp; clearly." in page
    for forbidden in ("linear-", "models/", "evaluations/", "DO_NOT_LEAK", "987654321", "private-group", "private-nod"):
        assert forbidden not in page
    for candidate in selection()["candidates"]:
        assert candidate["policy_sha256"] not in page
    assert "connect-src 'none'" in page
    assert not re.search(r'(?:src|href)="https?://', page)
    assert 'value="unscorable"' in page and 'value="tie"' in page
    assert 'join("\\n") + "\\n"' in page
    assert "preference: picked ? picked.value : null" in page
    assert "application/x-ndjson" in page
    assert "not physical footage" in page
    assert mapping["review_html_sha256"] == sha256(page.encode())
    assert mapping["review_id"] == result["review_id"]
    assert {side["candidate"] for packet in mapping["packets"] for side in packet["sides"].values()} == {
        "linear-0", "linear-0.5"}
    assert (out / "private/mapping.json").stat().st_mode & 0o777 == 0o600
    assert {str(p): p.read_bytes() for p in run.rglob("*") if p.is_file()} == before
    repeated = build_review(run, tmp_path / "repeat")
    assert repeated["review_id"] == result["review_id"]
    assert (tmp_path / "repeat/review.html").read_bytes() == (out / "review.html").read_bytes()
    assert not list(out.glob("*.jsonl")), "Preparing a packet must not fabricate human ratings"
    with pytest.raises(FileExistsError):
        build_review(run, out)


def test_invalid_output_keeps_unavailable_slots_and_missing_capture_is_an_error():
    t = task("nod")
    row = record(t)
    row["result"].update(valid=False, rows=[])
    assert record_traces(row, t) == [None, None, None, None]
    row = record(t)
    del row["result"]["rows"][0]["trajectory"]
    with pytest.raises(ValueError, match="trace missing"):
        record_traces(row, t)
    row = record(t)
    row["terminated_with_eos"] = False
    with pytest.raises(ValueError, match="terminate"):
        record_traces(row, t)


@pytest.mark.parametrize("field,value", [("policy_sha256", "wrong"), ("prompt_state", "permuted"),
                                         ("generator_draws", 2)])
def test_packet_rejects_wrong_policy_or_nonmatching_evaluation(run, tmp_path, field, value):
    manifest_path = run / "evaluations/dev-linear-0/manifest-rank0.json"
    manifest = json.loads(manifest_path.read_text())
    manifest[field] = value
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="matching complete"):
        build_review(run, tmp_path / "review")
    assert not (tmp_path / "review").exists()


def test_canonical_rejects_nonfinite_values():
    with pytest.raises(ValueError):
        canonical(dict(value=float("nan")))
