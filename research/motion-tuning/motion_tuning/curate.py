"""Export independently reviewable numerical and calibrated-judge selection arms."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .augmentation_api import fingerprint
from .core import digest, read_rows, write_json
from .gesture import eligible
from .motion_render import render
from .qualitative import qualitative_bonus


def export(run, groups, config, selection, calibration=None):
    from .augmentation import check_splits, compact, group_path, tasks_for, write_rows
    report = None
    if selection == "judge":
        if calibration is None:
            raise ValueError("Judge selection requires a reviewed calibration report")
        report = json.loads(calibration.read_text())
        if not report.get("passed"):
            raise ValueError("Judge calibration did not pass")
        for name, sha in report["evidence_sha256"].items():
            if digest(Path(name)) != sha:
                raise ValueError("Calibration evidence changed")
    destination = run / ("export-" + selection)
    if destination.exists():
        raise FileExistsError("Export exists; retain each frozen selection arm")
    tasks, targets, details, preferences, inputs = [], [], [], [], {}
    counts, contrasts = Counter(), Counter()
    for group in groups:
        if group["split"] != "train":
            tasks.extend(tasks_for(group))
            continue
        path = group_path(run, group)
        inputs[str(path.relative_to(run))] = digest(path)
        saved = json.loads(path.read_text())
        if saved["group_id"] != group["id"]:
            raise ValueError("Mismatched augmented group")
        group_tasks = saved["tasks"]
        # Bind origins, specs, split and group IDs to the frozen scaffold, not API output.
        expected = {t["id"]: t for t in tasks_for(group)}
        for task in group_tasks:
            if task["id"] not in expected or any(task[k] != v for k, v in expected[task["id"]].items() if k != "instruction"):
                raise ValueError("Augmented task changed frozen metadata")
        if len(group_tasks) != len(expected):
            raise ValueError("Incomplete augmented tasks")
        tasks.extend(group_tasks)
        judge = {}
        if selection == "judge":
            jp = run / "judged" / path.name
            inputs[str(jp.relative_to(run))] = digest(jp)
            j = json.loads(jp.read_text())
            if j["input_sha256"] != digest(path):
                raise ValueError("Judge input changed")
            judge = j["verdicts"]
            if any(v["result"]["judge_signature"] != report["judge_signature"] for v in judge.values()):
                raise ValueError("Calibration is for a different judge configuration")
        winners = {}
        for state, candidates in saved["candidates"].items():
            if state not in ("a", "b"):
                raise ValueError("Unknown paired state")
            for candidate in candidates:
                details.append(dict(group_id=group["id"], state=state, **{**candidate, "result": compact(candidate["result"])}))
            good = [c for c in candidates if eligible(c["result"])]
            if not good:
                continue
            v = judge.get(state)
            def value(candidate, v=v):
                bonus = 0.
                if v and candidate["id"] in (v["a"], v["b"]):
                    label = "A" if candidate["id"] == v["a"] else "B"
                    bonus = qualitative_bonus(candidate["result"], v["result"], label, config.qualitative_weight)
                return candidate["result"]["reward"] + bonus, -candidate["id"]
            winner = max(good, key=value)
            winners[state] = winner
            for task in group_tasks:
                if task["state"] == state:
                    targets.append(dict(task=task, completion=winner["completion"],
                                        reward=winner["result"]["reward"], selection_score=value(winner)[0]))
                    counts[group["family"]] += 1
            if v and v["result"]["winner"] in ("A", "B"):
                by_id = {c["id"]: c for c in good}
                chosen, rejected = (v["a"], v["b"]) if v["result"]["winner"] == "A" else (v["b"], v["a"])
                preferences.append(dict(group_id=group["id"], state=state, chosen=by_id[chosen]["completion"],
                                        rejected=by_id[rejected]["completion"], judge=v["result"]))
        if len(winners) == 2 and all(not eligible(c["cross_state_result"]) for c in winners.values()):
            contrasts[group["family"]] += 1
    check_splits(tasks)
    if not targets:
        raise ValueError("No numerically verified targets; inspect candidate failures")
    destination.mkdir()
    write_rows(destination / "tasks.jsonl", tasks)
    write_rows(destination / "sft-rank0.jsonl", targets)
    write_rows(destination / "sft-candidates-rank0.jsonl", details)
    write_rows(destination / "preferences.jsonl", preferences)
    receipt = dict(rank=0, world_size=1, tasks=sum(t["split"] == "train" for t in tasks),
                   tasks_sha256=digest(destination / "tasks.jsonl"), target_sha256=digest(destination / "sft-rank0.jsonl"),
                   details_sha256=digest(destination / "sft-candidates-rank0.jsonl"), counts=counts,
                   state_contrast_groups=contrasts, selection=selection,
                   source_input_sha256=inputs, calibration_sha256=digest(calibration) if calibration else None)
    write_json(destination / "sft-summary-rank0.json", receipt)
    write_json(destination / "review-summary.json", dict(accepted_targets=len(targets), counts=counts,
               state_contrast_groups=contrasts, missing_families=sorted(set(g["family"] for g in groups) - counts.keys()),
               note="Numerical witnesses and replay acceptance are not physical validation."))
    print(json.dumps(dict(export=str(destination), targets=len(targets), counts=counts, state_contrast_groups=contrasts)))


def review_packets(run):
    """Blind human labels: no judge outputs, candidate recipes, or model identities."""
    packets = []
    directory = run / "human-review"
    directory.mkdir(exist_ok=False)
    for jp in sorted((run / "judged").glob("*.json")):
        judge = json.loads(jp.read_text())
        path = run / "augmented" / jp.name
        if judge["input_sha256"] != digest(path):
            raise ValueError("Judge input changed")
        saved = json.loads(path.read_text())
        for state, pair in judge["verdicts"].items():
            pair_id = fingerprint([judge["group_id"], state])[:20]
            task = next(t for t in saved["tasks"] if t["state"] == state)
            packet = dict(pair_id=pair_id, instruction=task["instruction"], origin=task["origin"],
                          gesture_spec=task["gesture_spec"], label=None)
            candidates = {c["id"]: c for c in saved["candidates"][state]}
            for label, key in (("A", "a"), ("B", "b")):
                packet[label] = []
                for index, row in enumerate(candidates[pair[key]]["result"]["rows"]):
                    image = directory / f"{pair_id}-{label}-{index}.png"
                    image.write_bytes(render(row["trajectory"]))
                    packet[label].append(image.name)
            packets.append(packet)
    if not packets:
        raise ValueError("No judge pairs available for human calibration")
    from .augmentation import write_rows
    write_rows(directory / "labels.jsonl", packets)
    return directory / "labels.jsonl"


def calibrate(run, labels):
    gold = read_rows(labels)
    if len({r["pair_id"] for r in gold}) != len(gold):
        raise ValueError("Duplicate human labels")
    pairs, evidence = {}, {str(labels.resolve()): digest(labels)}
    for jp in sorted((run / "judged").glob("*.json")):
        j = json.loads(jp.read_text())
        source = run / "augmented" / jp.name
        if digest(source) != j["input_sha256"]:
            raise ValueError("Judge evidence changed")
        evidence[str(jp.resolve())] = digest(jp)
        evidence[str(source.resolve())] = digest(source)
        for state, verdict in j["verdicts"].items():
            pairs[fingerprint([j["group_id"], state])[:20]] = (j["group_id"].split("/")[2], verdict["result"])
    known, signatures, families = [], set(), set()
    for row in gold:
        if row["pair_id"] not in pairs or row["label"] not in ("A", "B", "tie", "unscorable"):
            raise ValueError("Unknown pair or unfinished human label")
        family, result = pairs[row["pair_id"]]
        known.append((row["label"], result))
        signatures.add(result["judge_signature"])
        families.add(family)
    scorable = [(label, r) for label, r in known if label != "unscorable"]
    covered = [(label, r) for label, r in scorable if r["winner"] != "unscorable"]
    covered_families = {pairs[row["pair_id"]][0] for row in gold
                        if row["label"] != "unscorable" and pairs[row["pair_id"]][1]["winner"] != "unscorable"}
    agreement = sum(label == r["winner"] for label, r in covered) / max(1, len(covered))
    coverage = len(covered) / max(1, len(scorable))
    order_consistency = sum(r["order_consistent"] for _, r in known) / max(1, len(known))
    passed = (len(covered) >= 25 and len(covered_families) >= 5 and agreement >= .8
              and coverage >= .7 and order_consistency >= .9 and len(signatures) == 1)
    return dict(passed=passed, labeled=len(known), covered=len(covered), families=sorted(families),
                covered_families=sorted(covered_families),
                agreement=agreement, coverage=coverage, order_consistency=order_consistency,
                judge_signature=next(iter(signatures)) if len(signatures) == 1 else None, evidence_sha256=evidence)


def main():
    ap = argparse.ArgumentParser(description="Prepare blind human packets or score completed labels; no API calls")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--labels", type=Path)
    args = ap.parse_args()
    if args.labels:
        result = calibrate(args.run, args.labels)
        target = args.run / "judge-calibration.json"
        if target.exists():
            raise FileExistsError(target)
        write_json(target, result)
        print(json.dumps(result, indent=2))
    else:
        print(review_packets(args.run))


if __name__ == "__main__":
    main()
