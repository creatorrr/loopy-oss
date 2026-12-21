"""Bounded, resumable v3 interpolation sweep; seal dev selection before test."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from motion_tuning.core import digest, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def choose(candidates, config):
    """Select using dev outcomes only, preserving raw safety and family floors."""
    rules = config["selection"]
    baseline = next(c for c in candidates if c["name"] == rules["baseline"])
    base = baseline["metrics"]
    eligible, gates = [], {}
    for candidate in candidates:
        metrics = candidate["metrics"]
        if metrics["by_family"].keys() != base["by_family"].keys():
            raise ValueError("Candidate family coverage differs")
        checks = dict(
            joint_success=metrics["joint_success"] + 1e-12 >= base["joint_success"],
            raw_safe=metrics["raw_safe"] + 1e-12 >= base["raw_safe"],
            family_floors=all(metrics["by_family"][f]["joint_success"] + 1e-12 >=
                value["joint_success"] - rules["max_family_joint_success_regression"]
                for f, value in base["by_family"].items()))
        gates[candidate["name"]] = checks
        if all(checks.values()):
            eligible.append(candidate)
    eligible.sort(key=lambda c: (-c["metrics"]["joint_success"], -c["metrics"]["robust_success"],
                                 -c["metrics"]["raw_safe"], c["weight"], c["name"]))
    return (eligible[0] if eligible else baseline), gates


class Runner:
    def __init__(self, args):
        self.args = args
        self.root = args.source / "research/motion-tuning"
        self.config = json.loads((args.run / "config.json").read_text())
        self.env = {**os.environ, "PYTHONPATH": str(self.root), "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_TELEMETRY": "1", "WANDB_DISABLED": "true"}
        args.control.mkdir(parents=True, exist_ok=True)
        (args.control / "completed").mkdir(exist_ok=True)

    def event(self, stage, status, **extra):
        row = dict(time=now(), stage=stage, status=status, **extra)
        with (self.args.control / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        write_json(self.args.control / "status.json", row)
        print(json.dumps(row), flush=True)

    def stage(self, name, command, timeout=None):
        command = [str(v) for v in command]
        receipt = self.args.control / "completed" / (name + ".json")
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            if previous["command"] != command:
                raise ValueError("Completed stage command changed: " + name)
            return
        log = self.args.control / (name + ".log")
        if log.exists():
            raise FileExistsError("Inspect and archive the previous failed stage before resuming: " + str(log))
        started = time.monotonic()
        with log.open("w") as stream:
            process = subprocess.Popen(command, cwd=self.args.source, env=self.env,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            self.event(name, "running", pid=process.pid, command=command)
            try:
                code = process.wait(timeout=timeout or self.config["limits"]["evaluation_stage_seconds"])
                if code:
                    raise RuntimeError(f"Stage {name} failed with exit {code}; see {log}")
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                self.event(name, "failed", seconds=time.monotonic() - started)
                raise
        write_json(receipt, dict(command=command, completed_at=now(), seconds=time.monotonic() - started))
        self.event(name, "complete", seconds=time.monotonic() - started)

    def module(self, name, *args):
        return [sys.executable, "-m", "motion_tuning." + name, *args]

    def distributed(self, module, *args):
        return [sys.executable, "-m", "torch.distributed.run", "--standalone",
                f"--nproc_per_node={self.config['world_size']}", "-m", "motion_tuning." + module, *args]

    def evaluate(self, candidate, split, *, permuted=False):
        args, config = self.args, self.config
        name = f"{split}-{candidate['name']}" + ("-permuted" if permuted else "")
        out = args.run / "evaluations" / name
        common = ["--upstream", args.base / "upstream", "--bundle", args.base / "bundle",
                  "--tasks", args.run / f"suite/tasks-{split}.jsonl", "--split", split,
                  "--text-model", args.run / candidate["model"], "--identity", args.run / candidate["identity"],
                  "--out", out, "--replay-workers", config["replay_workers_per_rank"],
                  "--max-new-tokens", config["max_new_tokens"]]
        if permuted:
            common += ["--prompt-state", "permuted", "--task-scope", "state-required"]
        elif split == "dev":
            common += ["--capture-natural"]
        self.stage(name, self.distributed("eval_v3", *common))
        self.stage("summarize-" + name, self.module("eval_v3", *common, "--summarize"), timeout=180)
        return str(out.relative_to(args.run)), json.loads((out / "summary.json").read_text())

    def run(self):
        args, config = self.args, self.config
        suite = args.run / "suite"
        self.stage("suite", self.module("eval_suite_v3", "--out", suite,
            "--upstream", args.base / "upstream", "--seed", config["suite_seed"],
            "--groups-per-family", config["groups_per_family_per_split"],
            "--exclude-tasks", args.base / "tasks.jsonl",
            "--exclude-tasks", args.v2 / "export-numeric/tasks.jsonl"), timeout=300)
        merge_args = ["--bundle", args.base / "bundle", "--sft-adapter", args.v2 / "sft-numeric/final",
                      "--rl-adapter", args.v2 / "grpo-numeric/checkpoint-30"]
        self.stage("merge-analysis", self.module("merge_weights", *merge_args,
            "--out", args.run / "merge-analysis", "--analyze-only"), config["limits"]["merge_stage_seconds"])
        analysis_path = args.run / "merge-analysis/merge-analysis.json"
        geometry = json.loads(analysis_path.read_text())
        if geometry["merge_source_sha256"] != digest(self.root / "motion_tuning/merge_weights.py"):
            raise ValueError("Merge geometry came from different source")
        all_linear = (geometry["summary"]["nonlinear_slerp_tensors"] == 0
            and geometry["summary"]["linear_fallback_tensors"] == geometry["summary"]["adapted_tensors"])
        planned = [dict(name=f"linear-{w:g}", weight=w, method="linear") for w in config["linear_weights"]]
        skipped = []
        for w in config["slerp_weights"]:
            point = dict(name=f"slerp-{w:g}", weight=w, method="slerp")
            if all_linear and config["skip_identical_slerp"]:
                skipped.append({**point, "reason": "all_adapted_tensors_use_linear_fallback", "equivalent_to": f"linear-{w:g}"})
            else:
                planned.append(point)
        write_json(args.run / "sweep-plan.json", dict(candidates=planned, skipped=skipped,
                                                     merge_analysis_sha256=digest(analysis_path)))
        candidates, canonical = [], {}
        for point in planned:
            name = point["name"]
            model, identity = f"models/{name}", f"identities/{name}.json"
            self.stage("merge-" + name, self.module("merge_weights", *merge_args,
                "--out", args.run / model, "--method", point["method"], "--weight", point["weight"],
                "--dtype", config["export_dtype"]), config["limits"]["merge_stage_seconds"])
            self.stage("identity-" + name, self.module("eval_v3", "--fingerprint-only",
                "--text-model", args.run / model, "--out", args.run / identity), timeout=300)
            policy = json.loads((args.run / identity).read_text())["policy_sha256"]
            candidate = dict(**point, model=model, identity=identity, policy_sha256=policy)
            # The first complete dev evaluation is also an actual 4B reload/generation check.
            if policy in canonical:
                candidate.update(model=canonical[policy]["model"], identity=canonical[policy]["identity"],
                    dev_directory=canonical[policy]["dev_directory"], metrics=canonical[policy]["metrics"])
            else:
                directory, metrics = self.evaluate(candidate, "dev")
                candidate.update(dev_directory=directory, metrics=metrics)
                canonical[policy] = candidate
            candidates.append(candidate)
            write_json(args.run / "dev-progress.json", dict(candidates=candidates))
        selected, gates = choose(candidates, config)
        selection_path = args.run / "selection.json"
        if selection_path.exists():
            selection = json.loads(selection_path.read_text())
            if selection["selected"] != selected or selection["candidates"] != candidates:
                raise ValueError("Sealed selection changed during resume")
            for key, path in (("config_sha256", args.run / "config.json"),
                              ("test_tasks_sha256", suite / "tasks-test.jsonl"),
                              ("suite_manifest_sha256", suite / "manifest.json")):
                if selection[key] != digest(path):
                    raise ValueError("Sealed selection input changed: " + key)
        else:
            selection = dict(selected=selected, candidates=candidates, selected_at=now(), gates=gates,
                config_sha256=digest(args.run / "config.json"),
                test_tasks_sha256=digest(suite / "tasks-test.jsonl"), suite_manifest_sha256=digest(suite / "manifest.json"))
            write_json(selection_path, selection)
        indexed = {c["name"]: c for c in candidates}
        roles = dict(selected=selected["name"], sft="linear-0", rl="linear-1")
        policies, seen = [], set()
        for name in dict.fromkeys(roles.values()):
            candidate = indexed[name]
            if candidate["policy_sha256"] not in seen:
                policies.append(candidate)
                seen.add(candidate["policy_sha256"])
        write_json(args.run / "test-plan.json", dict(policies=policies, roles=roles))
        for candidate in policies:
            self.evaluate(candidate, "test")
            self.evaluate(candidate, "test", permuted=True)
            name = "v2-" + candidate["name"]
            common = ["--upstream", args.base / "upstream", "--bundle", args.base / "bundle",
                "--tasks", args.v2 / "export-numeric/tasks.jsonl", "--split", "test",
                "--text-model", args.run / candidate["model"], "--out", args.run / "evaluations" / name,
                "--gesture-metrics"]
            self.stage(name, self.distributed("evaluate", *common))
            self.stage("summarize-" + name, self.module("evaluate", *common, "--summarize"), timeout=180)
        self.stage("analysis", [sys.executable, self.root / "analyze_eval_merge_v3.py",
            "--run", args.run, "--control", args.control], timeout=300)
        self.stage("blind-review", [sys.executable, self.root / "review_eval_v3.py",
            "--run", args.run, "--out", args.run / "blind-review"], timeout=600)
        self.event("experiment", "complete", selected=selected["name"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "control", "base", "v2", "source"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    # Verify the source archive before launching any policy evaluation.
    manifest = json.loads((args.source / "portable-manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        if digest(args.source / relative) != expected:
            raise ValueError("Frozen source checksum mismatch: " + relative)
    args.control.mkdir(parents=True, exist_ok=True)
    with (args.control / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Runner(args).run()


if __name__ == "__main__":
    main()
