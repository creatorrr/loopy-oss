"""Compare a frozen candidate across runtime versions using saved local traces.

No recordings or weights are changed, no threshold is selected, and nothing is
uploaded. Only an evaluation-only manifest is produced after full-window scores,
threshold crossings, and reset/rearm detections agree with the reference runtime.
The original aggregate evaluation metrics remain reference-environment evidence.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from loopy.behavior.wake import (
    HOP,
    LivekitDetector,
    file_sha256,
    inference_identity,
    validate_manifest,
)
from tools.diagnostics.loopy_wake_assets import (
    score_stream,
    wav_chunks,
    wav_metadata,
    write_json,
)

# Different ORT kernels may differ at float32 rounding scale. Ten millionths
# is the explicit cross-runtime numeric bound; EVERY threshold decision and
# reset/rearm event must still agree. Same-runtime parity tests are unchanged.
RUNTIME_ATOL = 1e-5


def compare_frames(reference, actual, threshold, tolerance=RUNTIME_ATOL):
    if len(reference) != len(actual) or not reference:
        raise ValueError("Reference and actual frame counts differ or are empty")
    maximum, scored = 0., 0
    for index, (old, new) in enumerate(zip(reference, actual, strict=True), 1):
        if old["end_sample"] != index * HOP or old["end_sample"] != new["end_sample"]:
            raise ValueError("Reference PCM timeline differs")
        a, b = old["score"], new["score"]
        if a is None or b is None:
            if a is not b:
                raise ValueError("Warmup differs")
            continue
        if not np.isfinite(a) or not np.isfinite(b) or not 0 <= a <= 1 or not 0 <= b <= 1:
            raise ValueError("Invalid reference or actual score")
        maximum = max(maximum, abs(a - b))
        scored += 1
        if (a >= threshold) != (b >= threshold):
            raise ValueError("Threshold decisions differ")
    if not scored or maximum > tolerance:
        raise ValueError(f"Runtime score parity failed: max difference {maximum:.9g}, limit {tolerance:.9g}, scored windows {scored}")
    return dict(scored_windows=scored, maximum_score_difference=maximum,
                bit_exact=maximum == 0, threshold_crossings_identical=True)


def requalify(model, source_manifest, references, output):
    model, source_manifest, output = map(Path, (model, source_manifest, output))
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    original = validate_manifest(model, source_manifest, candidate=True)
    identity = inference_identity()
    previous = original.get("inference", {})
    if ({k: v for k, v in identity.items() if k != "packages"}
            != {k: v for k, v in previous.items() if k != "packages"}
            or identity["packages"]["livekit-wakeword"] != previous.get("packages", {}).get("livekit-wakeword")):
        raise ValueError("Only NumPy/ORT version migration is supported; keep frontend and algorithm fixed")
    references = [Path(p) for p in references]
    if not references:
        raise ValueError("Reference traces are required")
    manifest = {**original, "inference": identity, "stage": "candidate", "evaluation_only": True,
                "physical_acceptance": False, "household_acceptance": "pending"}
    reports, seen = [], set()
    # This provisional manifest exists only for measurement and is never published.
    with tempfile.TemporaryDirectory(prefix="loopy-wake-requalification-") as temp:
        provisional = Path(temp) / "candidate.json"
        provisional.write_text(json.dumps(manifest))
        detector = LivekitDetector(model, provisional, evaluation=True)
        for ref_path in references:
            reference = json.loads(ref_path.read_text())
            wav = ref_path.parent / "audio.wav"
            digest = file_sha256(wav)
            if (reference.get("model_sha256") != original["sha256"]
                    or reference.get("manifest_sha256") != file_sha256(source_manifest)
                    or reference.get("inference") != previous
                    or reference.get("threshold") != original["threshold"]
                    or reference.get("audio_sha256") != digest or digest in seen):
                raise ValueError("Reference identity, threshold or source differs; duplicate recordings refused")
            seen.add(digest)
            frames = reference.get("continuous_frames", reference.get("frames"))
            replay_path = ref_path.parent / "production-replay.json"
            saved_replay = reference.get("production_replay")
            if saved_replay is None:
                saved_replay = json.loads(replay_path.read_text())
                if saved_replay.get("model_sha256") != original["sha256"] or saved_replay.get("audio_sha256") != digest:
                    raise ValueError("Reset/rearm reference identity differs")
            detector.reset()
            actual = []
            for chunk in wav_chunks(wav):
                actual.extend(dict(end_sample=f.end_sample, score=f.score) for f in detector.feed_scores(chunk))
            comparison = compare_frames(frames, actual, detector.threshold)
            reset = score_stream(detector, wav)
            if ([h["sample"] for h in reset["detections"]] != [h["sample"] for h in saved_replay["detections"]]
                    or reset["scored_samples"] != saved_replay["scored_samples"]
                    or reset["num_samples"] != saved_replay["num_samples"]):
                raise ValueError("Reset/rearm events or exposure differ")
            if any(abs(a["score"] - b["score"]) > RUNTIME_ATOL
                   for a, b in zip(reset["detections"], saved_replay["detections"], strict=True)):
                raise ValueError("Reset/rearm scores differ")
            item = dict(reference=str(ref_path), reference_sha256=file_sha256(ref_path),
                        audio_sha256=digest, audio_samples=wav_metadata(wav),
                        **comparison, reset_rearm_identical=True, detection_count=len(reset["detections"]))
            reports.append(item)
            print(f"Verified {ref_path.parent.name}: {comparison['scored_windows']} windows", flush=True)
    evidence = dict(model_sha256=original["sha256"], source_manifest_sha256=file_sha256(source_manifest),
                    reference_inference=previous, inference=identity, threshold=original["threshold"],
                    threshold_changed=False, tolerance=RUNTIME_ATOL, recordings=reports,
                    scored_windows=sum(r["scored_windows"] for r in reports),
                    maximum_score_difference=max(r["maximum_score_difference"] for r in reports),
                    script_sha256=file_sha256(Path(__file__)), uploaded=False,
                    scope="Recorded-trace runtime parity, not a repeat of the full synthetic/public evaluation or acoustic acceptance")
    output.mkdir(parents=True, mode=0o700)
    write_json(output / "runtime-parity.json", evidence)
    manifest["runtime_requalification"] = dict(
        source_manifest_sha256=evidence["source_manifest_sha256"], reference_inference=previous,
        evidence_sha256=file_sha256(output / "runtime-parity.json"),
        metrics_scope="Aggregate recall/fpph copied from reference runtime; target runtime checked on recorded traces only",
        scored_windows=evidence["scored_windows"], maximum_score_difference=evidence["maximum_score_difference"])
    write_json(output / "hey_loopy.manifest.json", manifest)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = requalify(args.model, args.manifest, args.reference, args.output)
    print(json.dumps({k: result[k] for k in ("scored_windows", "maximum_score_difference", "threshold_changed")}, indent=2))


if __name__ == "__main__":
    main()
