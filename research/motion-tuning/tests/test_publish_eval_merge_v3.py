import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import publish_eval_merge_v3 as publication
import pytest
import torch
from datasets import Dataset
from motion_tuning import core
from motion_tuning.core import write_json
from motion_tuning.eval_v3 import model_identity, summarize
from safetensors.torch import save_file


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def record(task, peer, permuted=False):
    valid = task["track"] == "natural" or task["state"] == "a"
    safety = dict(safe=True, min_gap_mm=4., min_lagged_gap_mm=3.5, severity=0.)
    draws = [dict(seed=seed, joint_success=True, robust_success=True, raw=safety, played=safety,
        eval_raw=dict(success=True), eval_played=dict(success=True), useful_safe=True,
        semantic_played=True, correction_fraction_proxy=0., head_distortion_deg=0., pitch_excess_deg=0.,
        trajectory={"raw": [[1., 2.]], "played": [[1., 2.]]})
        for seed in task["generator_seeds"]] if valid else []
    return dict(task_id=task["id"], **{key: task[key] for key in ("group_id", "family", "track", "state", "state_required")},
        scoring_origin=task["origin"], prompt_origin=peer["origin"] if permuted else task["origin"],
        completion='{"idea":"fixture","recipe":"hold 1"}' if valid else "invalid",
        generated_tokens=5, terminated_with_eos=valid,
        result=dict(valid=valid, expected_seeds=task["generator_seeds"], rows=draws,
                    recipe="hold 1" if valid else None, rubric_version="independent-motion-eval-v3"))


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    run, base, source = (tmp_path / name for name in ("run", "base", "source"))
    run.mkdir()
    (base / "upstream").mkdir(parents=True)
    (base / "bundle").mkdir()
    (base / "upstream/LICENSE").write_text("Apache License 2.0\n")
    (base / "upstream/planner").mkdir()
    (base / "upstream/planner/prompt.py").write_text('SYSTEM_PROMPT = "Use current_pose."\n')
    subprocess.run(["git", "init", "--quiet", str(base / "upstream")], check=True)
    subprocess.run(["git", "-C", str(base / "upstream"), "add", "."], check=True)
    subprocess.run(["git", "-C", str(base / "upstream"), "-c", "user.name=Fixture",
                    "-c", "user.email=fixture@example.invalid", "commit", "--quiet", "-m", "Pinned fixture"], check=True)
    revision = subprocess.check_output(["git", "-C", str(base / "upstream"), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(core, "UPSTREAM", revision)
    monkeypatch.setattr(publication, "UPSTREAM", revision)
    (base / "bundle/generator.pt").write_bytes(b"fixture-frozen-generator")
    generator_stat = (base / "bundle/generator.pt").stat()
    write_json(base / "prepared.json", dict(revision=publication.REVISION, upstream=publication.UPSTREAM,
        weights={"generator.pt": publication.sha(base / "bundle/generator.pt")},
        file_stats={"generator.pt": [generator_stat.st_size, generator_stat.st_mtime_ns]}))
    monkeypatch.setattr(publication, "attach_upstream", lambda path: None)
    monkeypatch.setattr(publication, "messages", lambda task: [{"role": "system", "content": "Use current_pose."}])
    scripts = Path(publication.__file__).parent
    sources = {}
    for name in publication.SOURCE_FILES:
        relative = "research/motion-tuning/" + name
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(scripts / name, destination)
        sources[relative] = publication.sha(destination)
    tasks = {}
    for split, seeds in (("dev", [1, 2, 3, 4]), ("test", [5, 6, 7, 8])):
        tasks[split] = []
        for state, yaw in (("a", -10.), ("b", 0.)):
            for track in ("natural", "explicit"):
                tasks[split].append(dict(id=f"v3/{split}/look_left/0000/{state}/{track}",
                    group_id=f"v3/{split}/look_left/0000", family="look_left", split=split,
                    track=track, state=state, state_required=track == "explicit", generator_seeds=seeds,
                    origin=dict(roll=0., pitch=-4., yaw=yaw, body=yaw, right=-10., left=10., x=0., y=0., z=0.),
                    instruction="Look left and hold.", eval_spec=dict(axis="yaw", endpoint_mode="direction_hold")))
        write_rows(run / f"suite/tasks-{split}.jsonl", tasks[split])
    suite = dict(files={f"tasks-{split}.jsonl": publication.sha(run / f"suite/tasks-{split}.jsonl") for split in tasks})
    write_json(run / "suite/manifest.json", suite)
    write_json(run / "config.json", {"fixture": True})
    write_json(run / "sweep-plan.json", {"fixture": True})
    write_json(run / "merge-analysis/merge-analysis.json", {"summary": {"fixture": True}})
    candidates, summaries = [], {}
    for weight in (0, 1):
        name = f"linear-{weight}"
        model = run / "models" / name
        model.mkdir(parents=True)
        save_file({"weight": torch.tensor([float(weight)])}, str(model / "model.safetensors"))
        write_json(model / "config.json", {"model_type": "fixture"})
        write_json(model / "tokenizer.json", {"model": {"vocab": {"/usr/local": 1}}})
        write_json(model / "tokenizer_config.json", {"chat_template": "fixture"})
        identity_path = run / "identities" / f"{name}.json"
        identity = model_identity(model, identity_path)
        candidate = dict(name=name, method="linear", weight=weight, model=f"models/{name}",
            identity=f"identities/{name}.json", policy_sha256=identity["policy_sha256"], dev_directory=f"evaluations/dev-{name}")
        for split, permuted in (("dev", False), ("test", False), ("test", True)):
            stage = split + "-" + name + ("-permuted" if permuted else "")
            directory = run / "evaluations" / stage
            chosen_tasks = [t for t in tasks[split] if not permuted or t["state_required"]]
            rows = []
            for task in chosen_tasks:
                peer = next(t for t in chosen_tasks if t["track"] == task["track"] and t["state"] != task["state"])
                rows.append(record(task, peer, permuted))
            write_rows(directory / "eval-rank0.jsonl", rows)
            task_path = run / f"suite/tasks-{split}.jsonl"
            write_json(directory / "manifest-rank0.json", dict(rank=0, world_size=1,
                policy_sha256=identity["policy_sha256"], identity_sha256=publication.sha(identity_path),
                tasks_sha256=publication.sha(task_path), prepared_sha256=publication.sha(base / "prepared.json"),
                source_sha256=sources, split=split, task_scope="state-required" if permuted else "all",
                prompt_state="permuted" if permuted else "actual", generator_draws=4, do_sample=False,
                eos_token_id=[1, 2], max_new_tokens=512))
            summaries[stage] = summarize(directory, tasks[split], split,
                scope="state-required" if permuted else "all", prompt_state="permuted" if permuted else "actual", task_file=task_path)
        candidate["metrics"] = summaries["dev-" + name]
        candidates.append(candidate)
    selection = dict(selected=candidates[0], candidates=candidates,
        config_sha256=publication.sha(run / "config.json"), test_tasks_sha256=publication.sha(run / "suite/tasks-test.jsonl"),
        suite_manifest_sha256=publication.sha(run / "suite/manifest.json"))
    write_json(run / "selection.json", selection)
    write_json(run / "test-plan.json", dict(roles=dict(selected="linear-0", sft="linear-0", rl="linear-1"), policies=candidates))
    write_json(run / "analysis.json", dict(audit_passed=True, selection_split="dev", selected="linear-0",
        selected_policy_sha256=candidates[0]["policy_sha256"], chronology=dict(test_used_for_selection=False),
        roles=dict(selected="linear-0", sft="linear-0", rl="linear-1"), source_sha256=sources,
        prepared_sha256=publication.sha(base / "prepared.json"), evaluations=summaries,
        local_notes={"nested": ["/home/private/run/file", {"file": "C:\\private\\artifact"}],
                     "address": "10.20.30.40", "url": "https://huggingface.co/diwank/public"}))
    return run, base, source


def test_prepare_keeps_sft_identity_and_audited_denominators(pilot):
    run, base, source = pilot
    private = run / "blind-review/private"
    private.mkdir(parents=True)
    (private / "mapping.json").write_text('{"secret_mapping":true}')
    review = run / "blind-review/review.html"
    review.write_text("<html>Blind A / B review</html>")
    plan = publication.prepare(run, base, source, review_html=review)
    out = run / "publication-v3"
    assert set(plan["repos"]) == {"dataset", "model"}
    assert plan["counts"]["tasks"] == {"validation": 4, "test": 4}
    assert plan["counts"]["evaluations"] == {"validation": 8, "test": 12}
    original = json.loads((run / "identities/linear-0.json").read_text())
    published = json.loads((out / "model/selected-model-manifest.json").read_text())
    assert published["files"] == original["files"]
    assert published["policy_sha256"] == original["policy_sha256"]
    assert all((out / "model" / name).read_bytes() == (run / "models/linear-0" / name).read_bytes() for name in original["files"])
    assert "unchanged augmented SFT endpoint" in (out / "model/README.md").read_text()
    for kind in ("model", "dataset"):
        card = (out / kind / "README.md").read_text()
        blocks = {
            "Pooled test: natural + explicit": "75.00%",
            "Natural instruction test": "100.00%",
            "Explicit specification test": "50.00%",
        }
        for heading, rate in blocks.items():
            block = card.split(f"**{heading}**\n\n", 1)[1].split("\n\n", 1)[0]
            for metric in ("Joint task and safety success", "Raw safety", "Fixed-lag robust success"):
                assert f"| {metric} | {rate} | {rate} | {rate} |" in block
    report = json.loads((out / "dataset/reports/analysis.json").read_text())
    assert report["local_notes"]["nested"] == ["[PATH_REDACTED]", {"file": "[PATH_REDACTED]"}]
    assert report["local_notes"]["address"] == "[IP_REDACTED]"
    assert report["local_notes"]["url"] == "https://huggingface.co/diwank/public"
    assert (out / "dataset/review.html").is_file()
    assert not any("mapping" in name or "private" in name for files in plan["files"].values() for name in files)
    rows = Dataset.from_parquet(str(out / "dataset/data/evaluations/test.parquet")).to_list()
    assert any(row["valid"] == 0 and row["joint_success"] == 0 for row in rows)
    assert any(row["valid"] == 1 and row["joint_success"] == 1 for row in rows)
    assert all("trajectory" not in row["replay_metrics_json"] for row in rows)
    with pytest.raises(FileExistsError):
        publication.prepare(run, base, source)


def test_modified_upstream_prompt_rejected_before_contract_generation(pilot, monkeypatch):
    run, base, source = pilot
    (base / "upstream/planner/prompt.py").write_text('SYSTEM_PROMPT = "Changed after evaluation."\n')
    called = []
    monkeypatch.setattr(publication, "messages", lambda task: called.append(task))
    with pytest.raises(ValueError, match="Upstream source modified"):
        publication.prepare(run, base, source)
    assert not called
    assert not (run / "publication-v3").exists()


def test_unaudited_or_changed_model_is_rejected(pilot):
    run, base, source = pilot
    analysis = json.loads((run / "analysis.json").read_text())
    write_json(run / "analysis.json", {**analysis, "audit_passed": False})
    with pytest.raises(ValueError, match="audited"):
        publication.prepare(run, base, source)
    write_json(run / "analysis.json", analysis)
    weights = run / "models/linear-0/model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"x")
    identity_path = run / "identities/linear-0.json"
    identity = json.loads(identity_path.read_text())
    identity["file_stats"][weights.name] = [weights.stat().st_size, weights.stat().st_mtime_ns]
    write_json(identity_path, identity)
    with pytest.raises(ValueError, match="content changed"):
        publication.prepare(run, base, source)


def test_private_loader_paths_and_credentials_are_rejected(pilot):
    run, _, _ = pilot
    model = run / "models/linear-0"
    write_json(model / "config.json", {"_name_or_path": "/tmp/private-model"})
    identity = model_identity(model, run / "private-identity.json")
    with pytest.raises(ValueError, match="private machine"):
        publication.exact_model(model, run / "private-identity.json", identity["policy_sha256"])
    for value in ("hf_" + "a" * 20, "sk-proj-" + "b" * 24):
        with pytest.raises(ValueError, match="Credential"):
            publication.safe_text({"nested": [value]})
    with pytest.raises(ValueError, match="relative"):
        publication.inside(run, "../secret")


def fake_hub(monkeypatch, run, corrupt=False, lfs_mode=None):
    remote = {}

    class Api:
        def __init__(self, token):
            self.token = token

        def whoami(self):
            return {"name": "diwank"}

        def repo_exists(self, repo, **kwargs):
            return repo in remote

        def create_repo(self, repo, **kwargs):
            assert kwargs["private"] is False
            remote[repo] = {}

        def upload_folder(self, repo_id, folder_path, **kwargs):
            remote[repo_id] = {str(p.relative_to(folder_path)): p.read_bytes()
                               for p in Path(folder_path).rglob("*") if p.is_file()}
            return SimpleNamespace(oid="fixed-commit")

        def repo_info(self, repo, **kwargs):
            assert self.token is False and kwargs["revision"] == "fixed-commit"
            siblings = []
            for name, content in remote[repo].items():
                lfs = None
                if lfs_mode and name.endswith(".safetensors"):
                    value = hashlib.sha256(content).hexdigest()
                    lfs = {"sha256": value} if lfs_mode == "dict" else SimpleNamespace(sha256=value)
                siblings.append(SimpleNamespace(rfilename=name, lfs=lfs))
            return SimpleNamespace(private=False, siblings=siblings)

    def download(repo, name, **kwargs):
        assert kwargs["token"] is False and kwargs["revision"] == "fixed-commit" and kwargs["force_download"]
        target = run / "download-cache" / repo.split("/")[1] / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"corrupt" if corrupt and name.endswith("test.parquet") else remote[repo][name])
        return str(target)

    monkeypatch.setattr(publication, "HfApi", Api)
    monkeypatch.setattr(publication, "hf_hub_download", download)
    return remote


@pytest.mark.parametrize("lfs_mode", [None, "dict", "object"])
def test_upload_verifies_public_parquets_and_selected_manifest(pilot, monkeypatch, lfs_mode):
    run, base, source = pilot
    plan = publication.prepare(run, base, source)
    env = run / "credentials.env"
    env.write_text("HF_TOKEN=hf_" + "a" * 20 + "\n")
    remote = fake_hub(monkeypatch, run, lfs_mode=lfs_mode)
    receipt = publication.upload(run, env)
    assert set(remote) == set(plan["repos"].values())
    assert all(item["public_files_verified"] for item in receipt["repositories"].values())
    for name in ("data/tasks/validation.parquet", "data/tasks/test.parquet",
                 "data/evaluations/validation.parquet", "data/evaluations/test.parquet"):
        assert receipt["repositories"]["dataset"]["verified"][name]["method"] == "public_download_sha256"
    assert "selected-model-manifest.json" in receipt["repositories"]["model"]["verified"]
    assert receipt["repositories"]["model"]["verified"]["model.safetensors"]["method"] == (
        "public_lfs_sha256" if lfs_mode else "public_download_sha256")
    assert len(publication.upload(run, env)["repositories"]) == 2  # Resume is idempotent.


def test_upload_stops_on_staging_or_remote_corruption(pilot, monkeypatch):
    run, base, source = pilot
    publication.prepare(run, base, source)
    env = run / "credentials.env"
    env.write_text("HF_TOKEN=hf_" + "a" * 20 + "\n")
    fake_hub(monkeypatch, run, corrupt=True)
    with pytest.raises(ValueError, match="Downloaded"):
        publication.upload(run, env)
    staged = run / "publication-v3/model/README.md"
    staged.write_text(staged.read_text() + "changed")
    with pytest.raises(ValueError, match="Staged publication changed"):
        publication.upload(run, env)


def test_real_400_task_parquet_roundtrip_keeps_every_nested_field(tmp_path):
    upstream = os.environ.get("MOTION_TUNING_UPSTREAM")
    if not upstream:
        pytest.skip("MOTION_TUNING_UPSTREAM required for complete numerical suite fixture")
    from motion_tuning.eval_suite_v3 import build_suite
    tasks, groups = build_suite(upstream)
    assert len(tasks) == 400 and len(groups) == 100
    for split in ("dev", "test"):
        expected = [task for task in tasks if task["split"] == split]
        path = tmp_path / (split + ".parquet")
        publication.save_parquet(path, expected)
        restored = Dataset.from_parquet(str(path)).to_list()
        assert len(restored) == 200
        for before, after in zip(expected, restored, strict=True):
            for key, value in before.items():
                assert after[key] == value, (before["id"], key)
            if before["state_required"]:
                assert after["acceptable_offset_interval_deg"] == before["acceptable_offset_interval_deg"]
        assert {task["track"] for task in restored} == {"natural", "explicit"}
        assert len({task["family"] for task in restored}) == 10
