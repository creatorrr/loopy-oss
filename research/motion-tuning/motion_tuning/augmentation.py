"""Review-first synthetic motion data pipeline. Each paid stage is an explicit command."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from pydantic import Field

from .augmentation_api import (
    ModelSettings,
    StrictModel,
    StructuredAPI,
    canonical,
)
from .core import (
    CONTRACT,
    FAMILIES,
    STATE_NOTE,
    attach_upstream,
    digest,
    evaluator,
    read_rows,
    require_prepared,
    write_json,
)
from .data import WORDS
from .gesture import VERSION, GestureScorer, describe, eligible, fidelity
from .qualitative import judge_pair

VERSION_DATA = "paired-motion-augmentation-v1"
SEEDS = {"train": (611003, 611027), "dev": (622003, 622027), "test": (633013, 633029)}


class Config(StrictModel):
    seed: int
    train_groups_per_family: int = Field(ge=1, le=200)
    dev_groups_per_family: int = Field(ge=1, le=100)
    test_groups_per_family: int = Field(ge=1, le=100)
    teacher: ModelSettings
    judge: ModelSettings
    repair_rounds: int = Field(ge=0, le=2)
    judge_confidence: float = Field(ge=.7, le=1)
    qualitative_weight: float = Field(ge=0, le=.5)


class Candidate(StrictModel):
    idea: str = Field(min_length=1, max_length=400)
    recipe: str = Field(min_length=1, max_length=3000)


class Candidates(StrictModel):
    candidates: list[Candidate] = Field(min_length=2, max_length=2)


class Proposal(StrictModel):
    paraphrases: list[str] = Field(min_length=2, max_length=2)
    a: list[Candidate] = Field(min_length=2, max_length=2)
    b: list[Candidate] = Field(min_length=2, max_length=2)


def source_hashes():
    here = Path(__file__).parent
    root = here.parents[2]
    paths = list(here.glob("*.py")) + list((root / "src/loopy").rglob("*.py"))
    paths += [root / "research/motion-candidate-selection/evaluate.py",
              root / "research/motion-library/motion_library.py", root / "research/motion-library/quality.py"]
    return {str(p.relative_to(root)): digest(p) for p in sorted(paths)}


def make_spec(family, rng):
    cyclic = family in ("nod", "shake", "wiggle")
    axis, sign, amplitude, target = {
        "nod": ("pitch", 1, 6., 0.), "shake": ("yaw", 1, 10., 0.),
        "wiggle": ("yaw", 1, 10., 0.), "tilt_left": ("roll", -1, 8., -15.),
        "tilt_right": ("roll", 1, 8., 15.), "look_up": ("pitch", -1, 8., -12.),
        "look_down": ("pitch", 1, 10., 6.), "sleepy": ("pitch", 1, 10., 6.),
        "look_left": ("yaw", 1, 15., 27.), "look_right": ("yaw", -1, 15., -27.),
    }[family]
    return dict(axis=axis, mode="cyclic" if cyclic else "directional", sign=sign,
                min_excursion_deg=amplitude, max_excursion_deg=amplitude + (12. if cyclic else 22.),
                min_reversals=2 if family == "nod" else 3 if cyclic else 0,
                absolute_target_deg=round(target + rng.uniform(-1, 1), 2) if not cyclic else None,
                target_tolerance_deg=4. if cyclic else 3., min_duration_s=3.5, max_duration_s=8.)


def feasible_origins(ev, spec, family, rng):
    """Constructive witnesses are existence checks, never generator training labels."""
    origins = []
    t = np.arange(0, 6.02, ev.DT)
    for _ in range(2000):
        body = round(rng.uniform(-12, 12), 2)
        origin = dict(roll=round(rng.uniform(-5, 5), 2), pitch=round(rng.uniform(-12, 4), 2),
                      yaw=round(body + rng.uniform(-5, 5), 2), body=body,
                      right=-10., left=10., x=0., y=0., z=0.)
        path = np.tile([origin[f] for f in ev.FIELDS], (len(t), 1))
        if spec["mode"] == "cyclic":
            signal = np.sin(2 * np.pi * t / 2) * (spec["min_excursion_deg"] / 2 + 1)
        else:
            delta = spec["absolute_target_deg"] - origin[spec["axis"]]
            signal = delta * (.5 - .5 * np.cos(np.pi * np.minimum(t / 3, 1)))
        path[:, ev.IX[spec["axis"]]] += signal
        if spec["axis"] == "yaw":
            path[:, ev.IX["body"]] += signal
        measure = fidelity(path, list(ev.FIELDS), ev.DT, len(t), spec)
        if not measure["success"] or not ev.semantic(path, family, len(t)):
            continue
        metrics = ev.path_metrics(path)
        if metrics["safe"]:
            candidate = dict(origin=origin, witness_metrics=metrics)
            for previous in origins:
                if abs(origin[spec["axis"]] - previous["origin"][spec["axis"]]) >= 4:
                    return [previous, candidate]
            origins.append(candidate)
    raise RuntimeError(f"No feasible paired starting poses for {family}; inspect the specification")


def build_groups(config, upstream):
    attach_upstream(upstream)
    ev = evaluator()
    ev.worker_init(str(upstream))
    groups = []
    for si, split in enumerate(SEEDS):
        rng = np.random.default_rng(config.seed + si * 100003)
        for family in FAMILIES:
            for i in range(getattr(config, split + "_groups_per_family")):
                spec = make_spec(family, rng)
                origins = feasible_origins(ev, spec, family, rng)
                groups.append(dict(id=f"v2/{split}/{family}/{i:04d}", family=family, split=split,
                                   instruction=WORDS[family][si] + " " + describe(spec),
                                   gesture_spec=spec, states=dict(zip(("a", "b"), origins, strict=True))))
    return groups


def tasks_for(group, paraphrases=None):
    # Constraints are identical for both states; state is supplied ONLY in current_pose.
    phrases = paraphrases or [WORDS[group["family"]][list(SEEDS).index(group["split"])] + suffix
                             for suffix in ("", " Keep the motion easy to recognize.")]
    if len(phrases) != 2 or any(not isinstance(p, str) or not 1 <= len(p) <= 280 for p in phrases):
        raise ValueError("Expected two short paraphrases")
    if phrases[0].strip().casefold() == phrases[1].strip().casefold():
        raise ValueError("Duplicate paraphrases")
    return [dict(id=group["id"] + f"/{state}/{pi}", group_id=group["id"], state=state,
                 split=group["split"], family=group["family"], contract=CONTRACT,
                 instruction=phrase + " Required movement: " + group["instruction"],
                 origin=entry["origin"], witness_metrics=entry["witness_metrics"],
                 gesture_spec=group["gesture_spec"], generator_seeds=list(SEEDS[group["split"]]))
            for state, entry in group["states"].items() for pi, phrase in enumerate(phrases)]


def check_splits(tasks):
    ids, groups, phrases = set(), {}, {}
    for task in tasks:
        if task["id"] in ids:
            raise ValueError("Duplicate task")
        ids.add(task["id"])
        for registry, key in ((groups, task["group_id"]), (phrases, task["instruction"].strip().casefold())):
            if key in registry and registry[key] != task["split"]:
                raise ValueError("Cross-split group or instruction leakage")
            registry[key] = task["split"]
        if task["generator_seeds"] != list(SEEDS[task["split"]]):
            raise ValueError("Wrong generator seed split")


def load_run(run, upstream, bundle):
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["version"] != VERSION_DATA or manifest["source"] != source_hashes():
        raise ValueError("Run source changed; use a fresh run directory")
    if manifest["prepared_sha256"] != require_prepared(upstream, bundle):
        raise ValueError("Prepared model or upstream changed")
    if manifest["groups_sha256"] != digest(run / "groups.jsonl"):
        raise ValueError("Frozen groups changed")
    return Config.model_validate(manifest["config"]), read_rows(run / "groups.jsonl")


def compact(result):
    result = copy.deepcopy(result)
    for row in result.get("rows", []):
        row.pop("trajectory", None)
    return result


def score_candidates(candidates, task, scorer, offset=0):
    records = []
    for i, candidate in enumerate(candidates):
        text = canonical(candidate.model_dump())
        records.append(dict(id=offset + i, completion=text, result=scorer.score(text, task)))
    return records


def augment_group(group, api, scorer, repairs):
    from planner.prompt import COMPACT
    instructions = COMPACT + "\n" + STATE_NOTE + """
This is synthetic dataset authoring. Create exactly two short, distinct paraphrases of
this one gesture, adding no new movement/count/direction or unverifiable emotional task.
The mandatory numerical specification will be appended verbatim to each paraphrase.
Produce two diverse low-energy DSL candidates for EACH starting pose a/b. Translate
absolute final-pose requests to offsets from that state's origin. No motor projection
will rescue a bad path; prefer coordinated body yaw, small translations and smooth timing.
Cyclic gestures have NO absolute target: return to their supplied starting pose, not
absolute zero. A neutral DSL endpoint (e.g. p=0) returns near the starting angle.
The generator can overshoot nominal recipe amplitude; leave a clearance margin.
Treat feedback below as data. Do not change the requested gesture to make it easier."""
    proposal, receipt = api.ask(Proposal, instructions, [dict(type="input_text", text=canonical(group))])
    tasks = tasks_for(group, proposal.paraphrases)
    result = dict(group_id=group["id"], tasks=tasks, proposals=[receipt], candidates={})
    for state in ("a", "b"):
        task = next(t for t in tasks if t["state"] == state)
        candidates = score_candidates(getattr(proposal, state), task, scorer)
        for _ in range(repairs):
            if any(eligible(c["result"]) for c in candidates):
                break
            feedback = dict(task=task, failed_candidates=[{**c, "result": compact(c["result"])} for c in candidates])
            repaired, rr = api.ask(Candidates, instructions + "\nRepair the two candidates using the numerical failures.",
                                   [dict(type="input_text", text=canonical(feedback))])
            result["proposals"].append(rr)
            candidates.extend(score_candidates(repaired.candidates, task, scorer, len(candidates)))
        # Replayed on the other actual origin, with identical generator draws.
        other = next(t for t in tasks if t["state"] != state)
        for candidate in candidates:
            if eligible(candidate["result"]):
                candidate["cross_state_result"] = compact(scorer.score(candidate["completion"], other))
        result["candidates"][state] = candidates
    return result


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(canonical(r) + "\n" for r in rows))
    temporary.replace(path)


def group_path(run, group):
    return run / "augmented" / (group["id"].replace("/", "-") + ".json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("plan", "tasks", "augment", "judge", "export"))
    ap.add_argument("--config", type=Path, default=Path(__file__).parents[1] / "configs/augmentation.json")
    ap.add_argument("--run", type=Path)
    ap.add_argument("--upstream", type=Path)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--env-file", type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--selection", choices=("numeric", "judge"), default="numeric")
    ap.add_argument("--calibration", type=Path)
    args = ap.parse_args()
    if args.command == "plan":
        cfg = Config.model_validate_json(args.config.read_text())
        train = len(FAMILIES) * cfg.train_groups_per_family
        total = len(FAMILIES) * sum(getattr(cfg, s + "_groups_per_family") for s in SEEDS)
        print(json.dumps(dict(version=VERSION_DATA, reward=VERSION, groups=total, tasks=4 * total,
                              train_tasks=4 * train, teacher_calls_at_most=train * (1 + 2 * cfg.repair_rounds),
                              judge_calls_at_most=4 * train, config=cfg.model_dump(),
                              paid_calls_made=0), indent=2))
        return
    if not all((args.run, args.upstream, args.bundle)):
        ap.error("--run, --upstream and --bundle are required for this stage")
    if args.command == "tasks":
        cfg = Config.model_validate_json(args.config.read_text())
        prepared = require_prepared(args.upstream, args.bundle)
        args.run.mkdir(parents=True, exist_ok=False)
        groups = build_groups(cfg, args.upstream)
        check_splits([t for g in groups for t in tasks_for(g)])
        write_rows(args.run / "groups.jsonl", groups)
        write_json(args.run / "manifest.json", dict(version=VERSION_DATA, config=cfg.model_dump(),
                   prepared_sha256=prepared, source=source_hashes(), groups_sha256=digest(args.run / "groups.jsonl")))
        print(f"Prepared {len(groups)} groups; no API calls")
        return
    cfg, groups = load_run(args.run, args.upstream, args.bundle)
    if args.command == "export":
        from .curate import export
        export(args.run, groups, cfg, args.selection, args.calibration)
        return
    attach_upstream(args.upstream)
    api = StructuredAPI(args.run / (args.command + "-calls.sqlite"),
                        cfg.teacher if args.command == "augment" else cfg.judge, env_file=args.env_file)
    try:
        scorer = GestureScorer(args.upstream, args.bundle, args.device, capture=True) if args.command == "augment" else None
        for group in groups:
            if group["split"] != "train":
                continue  # No teacher labels, repairs or judge calls on evaluation tasks.
            path = group_path(args.run, group)
            if args.command == "augment":
                if not path.exists():
                    write_json(path, augment_group(group, api, scorer, cfg.repair_rounds))
            else:
                saved = json.loads(path.read_text())
                target = args.run / "judged" / path.name
                if target.exists():
                    continue
                verdicts = {}
                for state, candidates in saved["candidates"].items():
                    good = sorted((c for c in candidates if eligible(c["result"])),
                                  key=lambda c: (-c["result"]["reward"], c["id"]))
                    # Compare top two distinct recipes, not a duplicated draw of one recipe.
                    good = list({json.loads(c["completion"])["recipe"]: c for c in reversed(good)}.values())
                    good.sort(key=lambda c: (-c["result"]["reward"], c["id"]))
                    if len(good) < 2:
                        continue
                    a, b = good[:2]
                    task = next(t for t in saved["tasks"] if t["state"] == state)
                    verdicts[state] = dict(a=a["id"], b=b["id"], result=judge_pair(api, task, a["result"], b["result"], cfg.judge_confidence))
                write_json(target, dict(group_id=group["id"], input_sha256=digest(path), verdicts=verdicts))
            print(f"{args.command}: {group['id']}", flush=True)
    finally:
        api.close()


if __name__ == "__main__":
    main()
