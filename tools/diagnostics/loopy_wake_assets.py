#!/usr/bin/env python3
"""Prepare, evaluate, and freeze local Hey Loopy artifacts without cloud or robot I/O."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from loopy.behavior.wake import (  # noqa: E402
    HOP,
    PHRASE,
    READY_SAMPLES,
    SAMPLE_RATE,
    LivekitDetector,
    file_sha256,
    inference_identity,
    validate_manifest,
)


def digest_json(value: dict, field: str) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in value.items() if k != field},
                                    sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def accept_for_operator(model: Path, manifest: Path, output: Path, evidence: str) -> dict:
    """Record an operator's attended acceptance without inventing a held-out test."""
    if not evidence.strip():
        raise ValueError("Operator acceptance requires an evidence note")
    detector = LivekitDetector(model, manifest, evaluation=True)
    original = detector.manifest
    report = {**original, "stage": "operator_accepted", "evaluation_only": False,
              "physical_acceptance": True, "household_acceptance": "operator_accepted",
              "operator_acceptance": {
                  "at_unix": time.time(), "evidence": evidence,
                  "source_manifest_sha256": file_sha256(manifest),
                  "scope": "Attended operator acceptance; not a quantitative held-out household evaluation"},
              "note": "Operator accepted the installed model and threshold. Existing evaluation metrics and their scopes are unchanged."}
    # Keep both the source artifact and all numerical evaluation evidence intact.
    # Validate against normal deployment requirements before publishing the file.
    if original["threshold"] <= .01 or original["recall"] < .8 or original["fpph"] > .5:
        raise ValueError("Wake operating point does not meet runtime minimums")
    write_json(output, report)
    validate_manifest(model, output)
    return report


def selected_metrics(metrics: dict, *, fixed: bool = False) -> tuple[dict, str]:
    """0.2.1's plain fields are fixed-0.5; never mix them with optimal fields."""
    prefix = "" if fixed else "optimal_"
    try:
        selected = {key: metrics[prefix + key] for key in ("threshold", "recall", "fpph")}
    except KeyError as exc:
        raise ValueError("Expected complete optimal_* trio; use --fixed-operating-point only deliberately") from exc
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in selected.values()):
        raise ValueError("Operating-point metrics must be finite numbers")
    if not 0 < selected["threshold"] < 1 or not 0 <= selected["recall"] <= 1 or selected["fpph"] < 0:
        raise ValueError("Invalid operating point")
    return selected, "fixed_explicit" if fixed else "upstream_0.2.1_optimal"


def prepare_manifest(model: Path, evaluation: Path, *, fixed: bool = False) -> dict:
    metrics = json.loads(evaluation.read_text())
    selected, source = selected_metrics(metrics, fixed=fixed)
    eligible = selected["threshold"] > .01 and selected["recall"] >= .8 and selected["fpph"] <= .5
    return {"schema_version": 2, "phrase": PHRASE, "sha256": file_sha256(model), **selected,
            "inference": inference_identity(), "evaluation": "synthetic_validation",
            "stage": "candidate", "runtime_minimums_met": eligible, "physical_acceptance": False,
            "selection": {"source": source, "evaluation_sha256": file_sha256(evaluation),
                          "evaluator_environment": "not_recorded_by_upstream_report",
                          "selected": selected,
                          "fixed_comparison": {key: metrics.get(key) for key in ("threshold", "recall", "fpph")}},
            "note": "Synthetic validation is not independent heldout or acoustic acceptance."}


def wav_metadata(path: Path) -> int:
    with wave.open(str(path)) as stream:
        if stream.getsampwidth() != 2 or stream.getframerate() != SAMPLE_RATE or stream.getnchannels() != 1:
            raise ValueError("Evaluation WAVs must be PCM16 mono at 16 kHz")
        return stream.getnframes()


def wav_chunks(path: Path):
    wav_metadata(path)
    with wave.open(str(path)) as stream:
        while raw := stream.readframes(HOP):
            yield np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def read_wav(path: Path) -> np.ndarray:
    return np.concatenate(list(wav_chunks(path)))


def score_stream(detector, path: Path) -> dict:
    """Streaming cold start, 2s debounce and reset on hit, no fabricated padding.

    Scoring pauses during debounce, like WakeService after an immediate rearm.
    Its following 2s warmup remains blind. Only scored time counts toward the
    statistical exposure; total recorded time is reported separately.
    No unbounded PCM or score history is retained.
    """
    detector.reset()
    hits, offset, position, skip_until, scored_samples = [], 0, 0, 0, 0
    started = time.perf_counter()
    for chunk in wav_chunks(path):
        if position < skip_until:
            position += len(chunk)
            offset = position
            continue
        frames = detector.feed_scores(chunk)
        # Exactly one hop per call prevents silently consuming audio after a hit.
        for frame in frames:
            if frame.score is not None:
                scored_samples += HOP
            if frame.score is not None and frame.score >= detector.threshold:
                sample = offset + frame.end_sample
                hits.append({"sample": sample, "score": frame.score})
                skip_until = sample + 2 * SAMPLE_RATE
                detector.reset()
                offset = position + len(chunk)
        position += len(chunk)
    return {"detections": hits, "num_samples": position,
            "scored_samples": scored_samples,
            "compute_seconds": time.perf_counter() - started,
            "initial_warmup_samples": min(position, READY_SAMPLES),
            "count_policy": "2s_debounce_then_real_2s_warmup_after_each_hit"}


def score_clip(detector, path: Path) -> tuple[int, float, float]:
    """Legacy unannotated diagnostic only; not a recall/acceptance measurement."""
    result = score_stream(detector, path)
    return len(result["detections"]), result["num_samples"] / SAMPLE_RATE, result["compute_seconds"]


def match_events(events: list[dict], detections: list[dict]) -> dict:
    """One hit per target; partial-phrase hits never count as successful wake.

    Hits end..end+500ms count as timely; end+500..end+2000ms are late.
    Any further hit in that target interval is a duplicate, including after an
    early trigger. No first false hit can inflate the measured recall.
    """
    assigned = [[] for _ in events]
    unmatched = []
    for hit in detections:
        index = next((i for i, event in enumerate(events)
                      if event["start_sample"] <= hit["sample"] <= event["end_sample"] + 2 * SAMPLE_RATE), None)
        if index is None and events and hit["sample"] < events[0]["start_sample"]:
            index = 0  # A false wake in positive preroll is not a successful target.
        if index is None:
            unmatched.append(hit)
        else:
            assigned[index].append(hit)
    outcomes, latencies = [], []
    for event, hits in zip(events, assigned, strict=True):
        outcome = {"start_sample": event["start_sample"], "end_sample": event["end_sample"],
                   "duplicate_hits": max(0, len(hits) - 1)}
        if not hits:
            outcome["outcome"] = "miss"
        else:
            latency = (hits[0]["sample"] - event["end_sample"]) / SAMPLE_RATE
            outcome["latency_ms"] = latency * 1000
            outcome["outcome"] = "early" if latency < 0 else "timely" if latency <= .5 else "late"
            if latency >= 0:
                latencies.append(latency * 1000)
        outcomes.append(outcome)
    return {"events": outcomes, "unmatched_detections": unmatched, "latencies_ms": latencies}


def wilson_interval(hits: int, total: int) -> list[float] | None:
    if not total:
        return None
    z, p = 1.959963984540054, hits / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0., center - half), min(1., center + half)]


def poisson_upper95(count: int, hours: float) -> float | None:
    """Exact one-sided 95% Poisson rate upper limit; no scipy dependency."""
    if not hours:
        return None
    def cdf(mean):
        # log-sum-exp remains stable when a deliberately bad model has many hits.
        logs = [-mean + k * math.log(mean) - math.lgamma(k + 1) for k in range(count + 1)]
        peak = max(logs)
        return math.exp(peak) * sum(math.exp(value - peak) for value in logs)
    low, high = max(.000000001, float(count)), max(4., 2. * (count + 1))
    while cdf(high) > .05:
        high *= 2
    for _ in range(60):
        mid = (low + high) / 2
        if cdf(mid) > .05:
            low = mid
        else:
            high = mid
    return high / hours


def load_dataset(path: Path) -> dict:
    dataset = json.loads(path.read_text())
    if dataset.get("schema_version") != 1 or dataset.get("sample_rate") != SAMPLE_RATE or dataset.get("frozen") is not True:
        raise ValueError("Expected frozen version 1 dataset with 16kHz sample rate")
    if dataset.get("manifest_sha256") != digest_json(dataset, "manifest_sha256"):
        raise ValueError("Dataset manifest digest does not match")
    if not isinstance(dataset.get("clips"), list) or not dataset["clips"]:
        raise ValueError("Dataset must contain clips")
    from tools.calibration.loopy_wake_dataset import wav_facts
    hashes, pcm_hashes, sources, sessions, splits = {}, {}, {}, {}, set()
    for clip in dataset["clips"]:
        for name in ("path", "sha256", "pcm_sha256", "speaker_id", "session_id", "source_id", "split", "kind", "origin"):
            if not isinstance(clip.get(name), str) or not clip[name]:
                raise ValueError(f"Clip requires {name}")
        split, kind = clip["split"], clip["kind"]
        if not isinstance(clip.get("conditions", {}), dict):
            raise ValueError("Clip conditions must be an object")
        if split not in ("calibration", "test") or kind not in ("positive", "negative", "challenge"):
            raise ValueError("Invalid dataset split or clip kind")
        splits.add(split)
        for values, value, unique in ((hashes, clip["sha256"], True), (pcm_hashes, clip["pcm_sha256"], True),
                                      (sources, clip["source_id"], True), (sessions, clip["session_id"], False)):
            if value in values and (unique or values[value] != split):
                raise ValueError("Duplicate audio or source/session leakage between splits")
            values[value] = split
        audio = path.parent / clip["path"]
        facts = wav_facts(audio)
        if any(facts[key] != clip[key] for key in ("sha256", "pcm_sha256")):
            raise ValueError("Dataset audio digest does not match")
        length = wav_metadata(audio)
        if clip.get("num_samples") != length or length <= 0:
            raise ValueError("Dataset audio duration does not match")
        events = clip.get("events")
        if not isinstance(events, list) or (kind == "positive" and not events) or (kind == "negative" and events):
            raise ValueError("Invalid events for clip kind")
        previous_end = -2 * SAMPLE_RATE
        for event in events:
            start, end = event.get("start_sample"), event.get("end_sample")
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= length:
                raise ValueError("Event requires valid absolute start/end sample offsets")
            if start < previous_end + 2 * SAMPLE_RATE:
                raise ValueError("Targets must be separated by at least 2s for unambiguous matching")
            if clip.get("scenario", "steady_state") == "steady_state" and start < READY_SAMPLES:
                raise ValueError("Steady-state targets require real 2s preroll; mark cold_start otherwise")
            previous_end = end
    if len(splits) != 1:
        raise ValueError("Freeze calibration and test as separate manifests")
    return dataset


def verified_report(path: Path) -> dict:
    report = json.loads(path.read_text())
    if report.get("report_sha256") != digest_json(report, "report_sha256"):
        raise ValueError("Evaluation report digest does not match")
    return report


def summarize_clips(clips: list[dict]) -> dict:
    """Compact comparable speaker/condition evidence, with no extra gates."""
    positives = [clip for clip in clips if clip["kind"] == "positive"
                 and clip["scenario"] == "steady_state"]
    events = [event for clip in positives for event in clip["events"]]
    latencies = [value for clip in positives for value in clip["latencies_ms"]]
    hits = sum(event["outcome"] == "timely" for event in events)
    negatives = [clip for clip in clips if clip["kind"] == "negative"
                 and clip["source_audit"]["eligible"]]
    hours = sum(clip["scored_samples"] for clip in negatives) / SAMPLE_RATE / 3600
    false_wakes = sum(len(clip["detections"]) for clip in negatives)
    return {"clips": len(clips), "positive_events": len(events), "timely_hits": hits,
            "recall": hits / len(events) if events else None,
            "recall_interval95": wilson_interval(hits, len(events)),
            "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
            "early": sum(event["outcome"] == "early" for event in events),
            "late": sum(event["outcome"] == "late" for event in events),
            "misses": sum(event["outcome"] == "miss" for event in events),
            "duplicates": sum(event["duplicate_hits"] for event in events),
            "negative_hours": hours, "false_wakes": false_wakes,
            "excluded_negative_clips": sum(clip["kind"] == "negative" and not clip["source_audit"]["eligible"]
                                           for clip in clips),
            "fpph": false_wakes / hours if hours else None}


def breakdowns(results: list[dict]) -> dict:
    speakers, conditions = {}, {}
    for clip in results:
        speakers.setdefault(clip["speaker_id"], []).append(clip)
        for name, value in clip["conditions"].items():
            key = name, json.dumps(value, sort_keys=True, allow_nan=False)
            conditions.setdefault(key, []).append(clip)
    return {"speakers": [{"speaker_id": name, **summarize_clips(clips)}
                         for name, clips in sorted(speakers.items())],
            "conditions": [{"condition": name, "value": json.loads(value), **summarize_clips(clips)}
                           for (name, value), clips in sorted(conditions.items())]}


def evaluate_dataset(detector, path: Path, *, calibration: dict | None = None) -> dict:
    from tools.calibration.loopy_wake_dataset import (
        negative_source_status,
        validate_negative_intervals,
    )
    dataset = load_dataset(path)
    split = dataset["clips"][0]["split"]
    identities = {name: sorted({clip[name] for clip in dataset["clips"]})
                  for name in ("sha256", "pcm_sha256", "source_id", "session_id")}
    if split == "test":
        if not calibration or calibration.get("split") != "calibration":
            raise ValueError("Test evaluation requires a frozen calibration report")
        if calibration["sha256"] != detector.manifest["sha256"] or calibration["threshold"] != detector.threshold:
            raise ValueError("Model and threshold must match frozen calibration")
        if calibration.get("inference") != getattr(detector, "identity", {}):
            raise ValueError("Inference environment must match frozen calibration")
        for name, values in identities.items():
            if set(values) & set(calibration["dataset_identities"][name]):
                raise ValueError("Test audio/source/session overlaps calibration")
    negative_sources = [{key: clip[key] for key in ("kind", "num_samples", "source_provenance") if key in clip}
                        for clip in dataset["clips"] if clip["kind"] == "negative"]
    validate_negative_intervals(negative_sources, against=calibration.get("negative_sources", []) if calibration else [])
    results, outcomes, latencies, robot_outcomes, robot_latencies = [], [], [], [], []
    excluded_negatives = []
    negative_samples = negative_recorded_samples = false_wakes = genuine_events = 0
    for clip in dataset["clips"]:
        result = score_stream(detector, path.parent / clip["path"])
        matched = match_events(clip["events"], result["detections"])
        result.update({"path": clip["path"], "kind": clip["kind"], "speaker_id": clip["speaker_id"],
                       "scenario": clip.get("scenario", "steady_state"), "conditions": clip.get("conditions", {}),
                       **matched})
        if clip["kind"] == "positive" and result["scenario"] == "steady_state":
            outcomes.extend(matched["events"])
            latencies.extend(matched["latencies_ms"])
            if clip.get("origin") == "robot_microphone":
                genuine_events += len(matched["events"])
                robot_outcomes.extend(matched["events"])
                robot_latencies.extend(matched["latencies_ms"])
        elif clip["kind"] == "negative":
            negative_recorded_samples += result["num_samples"]
            result["source_audit"] = negative_source_status(clip)
            result["repeat_window_diagnostic"] = clip.get("repeat_window_diagnostic")
            if result["source_audit"]["eligible"]:
                negative_samples += result["scored_samples"]
                false_wakes += len(result["detections"])
            else:
                excluded_negatives.append({"path": clip["path"], "reason": result["source_audit"]["reason"],
                                           "recorded_hours": result["num_samples"] / SAMPLE_RATE / 3600,
                                           "detections": len(result["detections"])})
        results.append(result)
    timely = sum(event["outcome"] == "timely" for event in outcomes)
    hours = negative_samples / SAMPLE_RATE / 3600
    recall = timely / len(outcomes) if outcomes else None
    p95 = float(np.percentile(latencies, 95)) if latencies else None
    robot_timely = sum(event["outcome"] == "timely" for event in robot_outcomes)
    robot_recall = robot_timely / genuine_events if genuine_events else None
    robot_p95 = float(np.percentile(robot_latencies, 95)) if robot_latencies else None
    upper = poisson_upper95(false_wakes, hours)
    gates = {"fresh_test": split == "test", "positive_count": len(outcomes) >= 120,
             "runtime_threshold": .01 < detector.threshold < 1,
             "real_robot_positives": genuine_events >= 120,
             "recall": robot_recall is not None and robot_recall >= .9,
             "latency": robot_p95 is not None and robot_p95 <= 500,
             "negative_duration": hours >= 12,
             "negative_source_audit": bool(negative_sources) and not excluded_negatives,
             "fpph": hours > 0 and false_wakes / hours <= .1,
             "fpph_upper95": upper is not None and upper <= .5}
    report = {"schema_version": 2, "phrase": PHRASE, "sha256": detector.manifest["sha256"],
              "threshold": detector.threshold, "inference": getattr(detector, "identity", {}),
              "split": split, "dataset_sha256": dataset["manifest_sha256"],
              "dataset_identities": identities,
              "negative_sources": negative_sources, "excluded_negatives": excluded_negatives,
              "calibration_report_sha256": calibration["report_sha256"] if calibration else None,
              "positive_events": len(outcomes), "timely_hits": timely, "recall": recall,
              "recall_interval95": wilson_interval(timely, len(outcomes)), "latency_p95_ms": p95,
              "robot_positive_events": genuine_events, "robot_timely_hits": robot_timely,
              "robot_recall": robot_recall, "robot_latency_p95_ms": robot_p95,
              "robot_recall_interval95": wilson_interval(robot_timely, genuine_events),
              "acceptance_population": "steady_state_robot_microphone",
              "early": sum(event["outcome"] == "early" for event in outcomes),
              "late": sum(event["outcome"] == "late" for event in outcomes),
              "misses": sum(event["outcome"] == "miss" for event in outcomes),
              "duplicates": sum(event["duplicate_hits"] for event in outcomes),
              "negative_hours": hours, "false_wakes": false_wakes,
              "negative_recorded_hours": negative_recorded_samples / SAMPLE_RATE / 3600,
              "fpph": false_wakes / hours if hours else None, "fpph_upper95": upper,
              "gates": gates, "heldout_acceptance": all(gates.values()),
              "physical_acceptance": False, "clips": results, "breakdowns": breakdowns(results),
              "note": "Recorded-input evaluation only. Live self-wake, request retention and on-bot load are separate."}
    report["report_sha256"] = digest_json(report, "report_sha256")
    return report


def production_parity(detector, samples: np.ndarray) -> dict:
    """Compare every aligned production hop against upstream stateless predict.

    Both paths receive the same complete causal 2s window. No future samples or
    invented startup padding participate in either side of the comparison.
    """
    detector.reset()
    differences, milliseconds = [], []
    for start in range(0, len(samples), HOP):
        began = time.perf_counter()
        frames = detector.feed_scores(samples[start:start + HOP])
        milliseconds.append((time.perf_counter() - began) * 1000)
        for frame in frames:
            end = frame.end_sample
            if frame.score is None:
                continue
            reference = detector.model.predict(samples[end - READY_SAMPLES:end])
            expected = float(next(iter(reference.values())))
            differences.append(abs(frame.score - expected))
    if not differences:
        raise ValueError("Parity needs at least 2s of unpadded audio")
    return {"compared_hops": len(differences), "maximum_score_difference": max(differences),
            "passed": max(differences) <= 1e-6,
            "step_p95_ms": float(np.percentile(milliseconds, 95)),
            "step_mean_ms": float(np.mean(milliseconds)), "physical_acceptance": False}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--model", required=True, type=Path)
    prepare.add_argument("--eval", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--fixed-operating-point", action="store_true")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--model", required=True, type=Path)
    evaluate.add_argument("--manifest", required=True, type=Path)
    evaluate.add_argument("--dataset", type=Path)
    evaluate.add_argument("--calibration-report", type=Path)
    evaluate.add_argument("--threshold", type=float, help="Calibration only; freeze before test")
    evaluate.add_argument("--positive", nargs="+", type=Path)
    evaluate.add_argument("--negative", nargs="+", type=Path)
    evaluate.add_argument("--output", required=True, type=Path)
    parity = sub.add_parser("parity")
    parity.add_argument("--model", required=True, type=Path)
    parity.add_argument("--manifest", required=True, type=Path)
    parity.add_argument("--wav", type=Path)
    parity.add_argument("--output", type=Path)
    promote = sub.add_parser("promote")
    for name in ("model", "manifest", "calibration-report", "test-report", "output"):
        promote.add_argument("--" + name, required=True, type=Path)
    accept = sub.add_parser("accept-operator", help="Record explicit attended acceptance, without claiming held-out evaluation")
    for name in ("model", "manifest", "output"):
        accept.add_argument("--" + name, required=True, type=Path)
    accept.add_argument("--evidence", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        report = prepare_manifest(args.model, args.eval, fixed=args.fixed_operating_point)
        write_json(args.output, report)
        validate_manifest(args.model, args.output, candidate=True)
    elif args.command == "accept-operator":
        report = accept_for_operator(args.model, args.manifest, args.output, args.evidence)
    elif args.command == "promote":
        original = validate_manifest(args.model, args.manifest, candidate=True)
        calibration, test = verified_report(args.calibration_report), verified_report(args.test_report)
        if (not test.get("heldout_acceptance") or test.get("calibration_report_sha256") != calibration["report_sha256"]
                or any(r["sha256"] != original["sha256"] for r in (calibration, test))
                or test["threshold"] != calibration["threshold"]
                or any(r.get("inference") != original["inference"] for r in (calibration, test))):
            raise ValueError("Promotion requires matching frozen model, calibration and passing heldout report")
        report = {**original, "threshold": test["threshold"], "recall": test["robot_recall"], "fpph": test["fpph"],
                  "stage": "heldout_evaluated", "runtime_minimums_met": True, "physical_acceptance": False,
                  "evaluation_only": False, "household_acceptance": "heldout_evaluated",
                  "selection": {"source": "frozen_calibration_and_heldout", "calibration_report_sha256": calibration["report_sha256"],
                                "test_report_sha256": test["report_sha256"], "synthetic_selection": original["selection"]}}
        write_json(args.output, report)
    else:
        detector = LivekitDetector(args.model, args.manifest, evaluation=True)
        if args.command == "parity":
            samples = read_wav(args.wav) if args.wav else np.random.default_rng(0).normal(0, .05, 8 * SAMPLE_RATE).astype(np.float32)
            report = production_parity(detector, samples)
            report.update({"sha256": detector.manifest["sha256"], "inference": detector.identity})
            if args.output:
                write_json(args.output, report)
        elif args.dataset:
            calibration = verified_report(args.calibration_report) if args.calibration_report else None
            if args.threshold is not None:
                if calibration or not math.isfinite(args.threshold) or not 0 < args.threshold < 1:
                    raise ValueError("Choose a finite calibration threshold before freezing test")
                detector.threshold = args.threshold
            if calibration:
                detector.threshold = calibration["threshold"]
            report = evaluate_dataset(detector, args.dataset, calibration=calibration)
            write_json(args.output, report)
        else:
            if not args.positive or not args.negative or args.calibration_report or args.threshold:
                raise ValueError("Supply --dataset or legacy --positive and --negative clips")
            positives = [score_clip(detector, path) for path in args.positive]
            negatives = [score_clip(detector, path) for path in args.negative]
            duration = sum(value[1] for value in negatives)
            report = {"phrase": PHRASE, "sha256": detector.manifest["sha256"], "threshold": detector.threshold,
                      "unannotated_positive_clips_with_hits": sum(hits > 0 for hits, _, _ in positives),
                      "positive_clips": len(positives), "negative_hours": duration / 3600,
                      "false_wakes": sum(v[0] for v in negatives),
                      "fpph": sum(v[0] for v in negatives) / duration * 3600 if duration else None,
                      "heldout_acceptance": False, "physical_acceptance": False,
                      "note": "Unannotated diagnostic only: any hit is not proof of correct recall or latency."}
            write_json(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if args.command == "parity" and not report["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
