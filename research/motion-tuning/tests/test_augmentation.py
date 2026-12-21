import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import numpy as np
import pytest
from motion_tuning.augmentation import (
    Config,
    augment_group,
    check_splits,
    make_spec,
    tasks_for,
)
from motion_tuning.augmentation_api import (
    ModelSettings,
    StructuredAPI,
    canonical,
    read_key,
)
from motion_tuning.core import attach_upstream, evaluator
from motion_tuning.gesture import GestureScorer, eligible, fidelity, reward_v2
from motion_tuning.motion_render import render
from motion_tuning.qualitative import (
    Verdict,
    content_for,
    judge_pair,
    qualitative_bonus,
)
from openai import OpenAI


@pytest.fixture
def settings():
    return ModelSettings(model="gpt-6-luna", effort="medium", max_output_tokens=2000, max_calls=2)


@pytest.fixture
def upstream():
    value = os.environ.get("MOTION_TUNING_UPSTREAM")
    if not value:
        pytest.skip("MOTION_TUNING_UPSTREAM required")
    attach_upstream(value)
    return value


def test_dotenv_is_not_executed_or_exposed(tmp_path):
    path = tmp_path / ".env"
    path.write_text("IGNORED=arbitrary\nexport OPENAI_API_KEY='test-secret' # comment\n")
    assert read_key(path) == "test-secret"
    for value in ("$(touch owned)", "`touch owned`", "", "bad secret"):
        path.write_text(f"OPENAI_API_KEY='{value}'\n")
        with pytest.raises(ValueError) as exc:
            read_key(path)
        assert "touch owned" not in str(exc.value)
    path.write_text("OPENAI_API_KEY=test-secret\nOPENAI_API_KEY=another-secret\n")
    with pytest.raises(ValueError, match="exactly one"):
        read_key(path)
    assert not (tmp_path / "owned").exists()


def test_real_sdk_serialization_cache_and_persistent_budget(tmp_path, settings):
    requests = []
    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=dict(id="resp-test", object="response", created_at=0,
            status="completed", model="gpt-6-luna", output=[dict(type="message", id="msg-test",
                role="assistant", status="completed", content=[dict(type="output_text", annotations=[],
                text=canonical(dict(winner="A", confidence=.9, reason="More distinct rhythm")))])],
            usage=dict(input_tokens=30, output_tokens=10, total_tokens=40)))
    client = OpenAI(api_key="test-never-sent", http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0)
    path = tmp_path / "ledger.sqlite"
    api = StructuredAPI(path, settings, client=client)
    content = [dict(type="input_text", text="test")]
    first = api.ask(Verdict, "rubric", content)
    assert first[0].winner == "A"
    api.close()
    api = StructuredAPI(path, settings, client=client)
    assert api.ask(Verdict, "rubric", content) == first
    assert len(requests) == 1
    api.ask(Verdict, "changed rubric", content)
    with pytest.raises(RuntimeError, match="budget"):
        api.ask(Verdict, "third rubric", content)
    body = requests[0]
    assert body["reasoning"] == {"effort": "medium"}
    assert body["text"]["format"]["strict"] and body["store"] is False
    assert body["max_output_tokens"] == 2000
    assert "temperature" not in body
    api.close()
    client.close()
    assert b"test-never-sent" not in path.read_bytes()


@pytest.mark.parametrize("mode", ["refusal", "incomplete", "schema", "exception"])
def test_invalid_or_failed_provider_response_is_not_cached_as_success(tmp_path, settings, mode):
    class Responses:
        def create(self, **kwargs):
            if mode == "exception":
                raise RuntimeError("private-key-secret")
            return SimpleNamespace(status="incomplete" if mode == "incomplete" else "completed",
                                   output_text="" if mode == "refusal" else '{"winner":"C"}')
    api = StructuredAPI(tmp_path / "calls.sqlite", settings, client=SimpleNamespace(responses=Responses()))
    with pytest.raises(RuntimeError) as exc:
        api.ask(Verdict, "test", [])
    assert "private-key-secret" not in str(exc.value)
    with pytest.raises(RuntimeError, match="Prior request"):
        api.ask(Verdict, "test", [])
    api.close()
    assert b"private-key-secret" not in (tmp_path / "calls.sqlite").read_bytes()


def group():
    spec = make_spec("nod", np.random.default_rng(3))
    origin = dict(roll=0., pitch=-4., yaw=0., body=0., right=-10., left=10., x=0., y=0., z=0.)
    return dict(id="v2/train/nod/0000", family="nod", split="train", instruction="Nod clearly.", gesture_spec=spec,
                states=dict(a=dict(origin=origin, witness_metrics={}),
                            b=dict(origin={**origin, "pitch": -9.}, witness_metrics={})))


def passing_result(reward=3., trace=None):
    return dict(valid=True, reward=reward, rows=[dict(seed=seed, v2_eligible=True,
                trajectory=trace) for seed in (611003, 611027)])


def test_grouped_split_and_paired_ablation():
    from motion_tuning.evaluate import prompt_tasks
    tasks = tasks_for(group())
    check_splits(tasks)
    assert tasks[0]["instruction"] == tasks[2]["instruction"]
    mapped = prompt_tasks(tasks, "permuted")
    assert mapped[tasks[0]["id"]]["origin"] == tasks[2]["origin"]
    bad = copy.deepcopy(tasks)
    bad[1]["split"] = "test"
    with pytest.raises(ValueError, match="leakage"):
        check_splits(bad)
    bad = copy.deepcopy(tasks)
    bad[0]["generator_seeds"] = [1, 2]
    with pytest.raises(ValueError, match="seed"):
        check_splits(bad)


def test_fidelity_noop_wrong_direction_endpoint_and_reward_gate(upstream):
    ev = evaluator()
    spec = make_spec("tilt_left", np.random.default_rng(1))
    spec["absolute_target_deg"] = -12.
    spec["min_duration_s"] = 3.
    path = np.zeros((201, len(ev.FIELDS)))
    path[:, ev.IX["roll"]] = np.linspace(0, -12, len(path))
    good = fidelity(path, list(ev.FIELDS), .02, len(path), spec)
    assert good["success"] and good["score"] == 1
    wrong = fidelity(-path, list(ev.FIELDS), .02, len(path), spec)
    assert not wrong["success"] and wrong["score"] == 0
    idle = fidelity(path * 0, list(ev.FIELDS), .02, len(path), spec)
    assert not idle["success"] and idle["score"] == 0
    shifted = path.copy()
    shifted[:, ev.IX["roll"]] += 10
    assert not fidelity(shifted, list(ev.FIELDS), .02, len(path), spec)["success"]
    row = dict(raw=dict(min_gap_mm=4, max_limit_ratio=.8, max_slew_ratio=.5,
                        ik_failed_frames=0, min_lagged_gap_mm=4, safe=True),
               played=dict(safe=True), useful=True, ticks=201, distortion=0., duration_s=4.,
               gesture_raw=good, gesture_played=good)
    assert reward_v2(row) == 4
    row["raw"]["safe"] = False
    assert reward_v2(row) <= 0
    assert not eligible(dict(valid=True, rows=[]))


def test_real_generator_capture_matches_old_replay_and_render(upstream, tmp_path):
    from motion_tuning.reward import TrajectoryScorer
    bundle = os.environ.get("MOTION_TUNING_BUNDLE")
    if not bundle:
        pytest.skip("MOTION_TUNING_BUNDLE required")
    task = tasks_for(group())[0]
    text = canonical(dict(idea="nod", recipe="go .6 e=15 E=0 | osc 3 p 7 1.1 | go .7 p=0 | hold .4"))
    old = TrajectoryScorer(upstream, bundle).score(text, task, seeds=task["generator_seeds"])
    new = GestureScorer(upstream, bundle, capture=True).score(text, task)
    assert new["valid"]
    for a, b in zip(old["rows"], new["rows"], strict=True):
        assert a["raw"] == b["raw"] and a["played"] == b["played"] and a["useful_safe"] == b["useful_safe"]
        trace = b["trajectory"]
        assert len(trace["played"]) == b["ticks"]
        assert trace["played"][0] == [task["origin"][f] for f in trace["fields"]]
        png = render(trace)
        assert png.startswith(b"\x89PNG") and png == render(trace)
        (tmp_path / "motion.png").write_bytes(png)
    without = GestureScorer(upstream, bundle).score(text, task)
    assert "trajectory" not in without["rows"][0]
    assert without["reward"] == new["reward"]


def test_judge_blindness_order_bias_and_ineligible_gate(upstream, settings):
    ev = evaluator()
    path = np.zeros((201, len(ev.FIELDS)))
    trace = dict(played=path.tolist(), fields=list(ev.FIELDS), clip_ticks=201, dt=.02)
    result = passing_result(trace=trace)
    task = tasks_for(group())[0]
    task.update(idea="SECRET IDEA", recipe="SECRET RECIPE", model="SECRET MODEL")
    draw = dict(png=b"fake-png", features=dict(duration_s=4))
    content = canonical(content_for(task, [draw], [draw]))
    assert "SECRET" not in content
    class API:
        def __init__(self, choices):
            self.settings = settings
            self.choices = iter(choices)
            self.calls = 0
        def ask(self, schema, instructions, content):
            self.calls += 1
            verdict = schema(winner=next(self.choices), confidence=.9, reason="Readable gesture")
            return verdict, dict(result=verdict.model_dump())
    biased = API(["A", "A"])
    verdict = judge_pair(biased, task, result, result)
    assert verdict["winner"] == "unscorable" and not verdict["order_consistent"]
    valid = judge_pair(API(["A", "B"]), task, result, result)
    assert valid["winner"] == "A"
    assert qualitative_bonus(result, valid, "A") == .25
    unsafe = copy.deepcopy(result)
    unsafe["rows"][0]["v2_eligible"] = False
    assert qualitative_bonus(unsafe, valid, "A") == 0
    never = API([])
    with pytest.raises(ValueError, match="eligible"):
        judge_pair(never, task, unsafe, result)
    assert never.calls == 0


def test_teacher_repairs_bounded_and_cross_state_checked(upstream):
    class API:
        calls = 0
        def ask(self, schema, instructions, content):
            self.calls += 1
            candidate = dict(idea="gesture", recipe="hold 2")
            if schema.__name__ == "Proposal":
                result = dict(paraphrases=["Please nod.", "Give a clear nod."], a=[candidate] * 2, b=[candidate] * 2)
            else:
                result = dict(candidates=[{**candidate, "recipe": "hold 3"}] * 2)
            return schema.model_validate(result), dict(request_sha256=str(self.calls))
    class Scorer:
        seen = []
        def score(self, text, task):
            self.seen.append((text, task["origin"]["pitch"]))
            if json.loads(text)["recipe"] == "hold 2":
                return dict(valid=False, reward=-10., rows=[])
            return passing_result()
    api, scorer = API(), Scorer()
    augmented = augment_group(group(), api, scorer, 1)
    assert api.calls == 3  # one proposal, one repair per state
    assert len(augmented["tasks"]) == 4
    assert len(augmented["candidates"]["a"]) == 4
    assert "cross_state_result" in augmented["candidates"]["a"][2]
    assert len(scorer.seen) == 12  # 8 original + 4 cross-state evaluations


def test_numeric_export_consumable_by_existing_training_loader(tmp_path):
    from motion_tuning.augmentation import group_path
    from motion_tuning.core import write_json
    from motion_tuning.curate import export
    from motion_tuning.train import load_sft_targets
    g = group()
    tasks = tasks_for(g)
    candidate = dict(id=0, completion=canonical(dict(idea="test", recipe="hold 3")), result=passing_result(),
                     cross_state_result=dict(valid=False, reward=-10., rows=[]))
    write_json(group_path(tmp_path, g), dict(group_id=g["id"], tasks=tasks, candidates=dict(a=[candidate], b=[candidate])))
    config = Config.model_validate_json((Path(__file__).parents[1] / "configs/augmentation.json").read_text())
    export(tmp_path, [g], config, "numeric")
    out = tmp_path / "export-numeric"
    rows, _ = load_sft_targets(out, out / "tasks.jsonl", tasks)
    assert len(rows) == 4 and {t["task"]["split"] for t in rows} == {"train"}
    report = json.loads((out / "review-summary.json").read_text())
    assert report["state_contrast_groups"] == {"nod": 1}
    with pytest.raises(ValueError, match="calibration"):
        export(tmp_path, [g], config, "judge")


def test_all_configured_groups_have_feasible_distinct_states(upstream):
    from motion_tuning.augmentation import build_groups
    cfg = Config.model_validate_json((Path(__file__).parents[1] / "configs/augmentation.json").read_text())
    groups = build_groups(cfg, upstream)
    assert len(groups) == 60
    tasks = [t for g in groups for t in tasks_for(g)]
    assert len(tasks) == 240
    check_splits(tasks)
    for g in groups:
        a, b = (g["states"][s] for s in ("a", "b"))
        axis = g["gesture_spec"]["axis"]
        assert abs(a["origin"][axis] - b["origin"][axis]) >= 4
        assert a["witness_metrics"]["safe"] and b["witness_metrics"]["safe"]


def test_calibration_rejects_biased_judge_and_changed_evidence(tmp_path):
    from motion_tuning.augmentation import write_rows
    from motion_tuning.augmentation_api import fingerprint
    from motion_tuning.core import digest, write_json
    from motion_tuning.curate import calibrate
    labels = []
    for i in range(30):
        gid = f"v2/train/family{i % 5}/{i}"
        source = tmp_path / "augmented" / f"{i}.json"
        write_json(source, {})
        labels.append(dict(pair_id=fingerprint([gid, "a"])[:20], label="A"))
        write_json(tmp_path / "judged" / f"{i}.json", dict(group_id=gid, input_sha256=digest(source),
                   verdicts=dict(a=dict(result=dict(winner="A", order_consistent=True, judge_signature="one")))))
    label_path = tmp_path / "labels.jsonl"
    write_rows(label_path, labels)
    assert calibrate(tmp_path, label_path)["passed"]
    for path in (tmp_path / "judged").glob("*.json"):
        record = json.loads(path.read_text())
        record["verdicts"]["a"]["result"].update(winner="unscorable", order_consistent=False)
        write_json(path, record)
    assert not calibrate(tmp_path, label_path)["passed"]
    (tmp_path / "augmented/0.json").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        calibrate(tmp_path, label_path)


@pytest.mark.parametrize("abstaining", ["human", "judge"])
def test_calibration_requires_covered_families_not_just_labeled_families(tmp_path, abstaining):
    from motion_tuning.augmentation import write_rows
    from motion_tuning.augmentation_api import fingerprint
    from motion_tuning.core import digest, write_json
    from motion_tuning.curate import calibrate
    labels = []
    for i in range(29):
        family = 0 if i < 25 else i - 24
        gid = f"v2/train/family{family}/{i}"
        source = tmp_path / "augmented" / f"{i}.json"
        write_json(source, {})
        labels.append(dict(pair_id=fingerprint([gid, "a"])[:20],
                           label="unscorable" if family and abstaining == "human" else "A"))
        winner = "unscorable" if family and abstaining == "judge" else "A"
        write_json(tmp_path / "judged" / f"{i}.json", dict(group_id=gid, input_sha256=digest(source),
                   verdicts=dict(a=dict(result=dict(winner=winner, order_consistent=True, judge_signature="one")))))
    label_path = tmp_path / "labels.jsonl"
    write_rows(label_path, labels)
    report = calibrate(tmp_path, label_path)
    assert report["covered"] == 25 and len(report["families"]) == 5
    assert report["covered_families"] == ["family0"]
    assert not report["passed"]


def test_failed_v2_evaluation_still_reports_zero_success(tmp_path):
    from motion_tuning.augmentation import write_rows
    from motion_tuning.evaluate import summarize
    from motion_tuning.gesture import VERSION
    path = tmp_path / 'eval.jsonl'
    rows = [dict(task_id='a', result=dict(valid=False, reward=-10., rows=[], reward_version=VERSION))]
    write_rows(path, rows)
    summary = summarize([path])
    assert summary['v2_eligible'] == 0 and summary['gesture_fidelity'] == 0
    rows.append(dict(task_id='b', result=dict(valid=False, reward=-10., rows=[])))
    write_rows(path, rows)
    with pytest.raises(ValueError, match='Mixed'):
        summarize([path])


def test_cyclic_spec_cannot_imply_absolute_zero_target():
    from motion_tuning.gesture import GestureSpec
    spec = make_spec('nod', np.random.default_rng(1))
    assert GestureSpec.model_validate(spec).absolute_target_deg is None
    with pytest.raises(ValueError, match='absolute target'):
        GestureSpec.model_validate({**spec, 'absolute_target_deg': 0.})
