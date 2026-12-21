#!/usr/bin/env python3
"""Plan deliberate recordings and freeze annotated local WAV datasets; no device I/O."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import select
import shutil
import sys
import tempfile
import time
import wave
from fractions import Fraction
from pathlib import Path

RATE = 16000
KINDS = {"positive", "negative", "challenge"}
ORIGINS = {"robot_microphone", "local_microphone", "synthetic", "playback"}
SCENARIOS = {"steady_state", "cold_start", "challenge"}
SPLITS = {"calibration", "test"}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path):
    def invalid(value):
        raise ValueError(f"Non-finite JSON number: {value}")
    return json.loads(path.read_text(), object_pairs_hook=_object, parse_constant=invalid)


def digest(value: dict) -> str:
    payload = {k: v for k, v in value.items() if k != "manifest_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def write_new(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def identifier(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise ValueError(f"Invalid {name}")
    return value


def plan_recordings(speakers: list[str], seed: int = 20260920) -> dict:
    """Balance 12 conditions; reuse people across splits only in fresh sessions."""
    if not speakers or len(set(speakers)) != len(speakers):
        raise ValueError("Supply distinct speaker IDs")
    for speaker in speakers:
        identifier(speaker, "speaker_id")
    conditions = [(distance, style, mode) for distance in (1, 3)
                  for style in ("ordinary", "quiet", "fast")
                  for mode in ("standalone", "no_pause_command")]
    prompts = []
    rng = random.Random(seed)
    for split, rounds in (("calibration", 5), ("test", 10)):
        rows = []
        for repeat in range(rounds):
            for index, (distance, style, mode) in enumerate(conditions):
                speaker = speakers[(index + repeat) % len(speakers)]
                rows.append({"speaker_id": speaker, "session_id": f"{split}-{speaker}-01",
                             "split": split, "kind": "positive", "scenario": "steady_state",
                             "conditions": {"distance_m": distance, "style": style, "mode": mode},
                             "say": "Hey Loopy" if mode == "standalone" else
                                    "Hey Loopy, please count from one to five.",
                             "lead_in_seconds": 2.5, "trailing_seconds": 1.0})
        rng.shuffle(rows)
        for index, row in enumerate(rows, 1):
            row["clip_id"] = f"{split}-{index:03d}"
        prompts.extend(rows)
    return {"schema_version": 1, "sample_rate": RATE, "seed": seed, "prompts": prompts,
            "instructions": "Deliberate recording only, with each person's agreement. Use fresh "
                            "calibration and test sessions. Record real room sound during lead-in; "
                            "do not insert zero padding. Annotate only Hey Loopy, excluding the command. "
                            "Quiet means a quiet voice, not an artificial gain change."}


def annotation_template(plan: dict, recordings: Path, dataset_id: str, origin: str) -> dict:
    if origin not in ORIGINS:
        raise ValueError("Invalid origin")
    clips = []
    for prompt in plan["prompts"]:
        clips.append({key: prompt[key] for key in
                      ("clip_id", "speaker_id", "session_id", "split", "kind", "scenario", "conditions")})
        clips[-1].update(path=str((recordings / f"{prompt['clip_id']}.wav").resolve()),
                         source_id=prompt["clip_id"], origin=origin, events=[])
    return {"schema_version": 1, "sample_rate": RATE, "dataset_id": identifier(dataset_id, "dataset_id"),
            "frozen": False, "clips": clips}


def annotate(catalog_path: Path, clip_id: str, events: list[dict]):
    catalog = read_json(catalog_path)
    if catalog.get("frozen") is not False:
        raise ValueError("Annotations require an unfrozen working catalog")
    matches = [c for c in catalog["clips"] if c.get("clip_id") == clip_id]
    if len(matches) != 1:
        raise ValueError("clip_id must identify exactly one clip")
    matches[0]["events"] = events
    source = Path(matches[0]["path"])
    if not source.is_absolute():
        source = catalog_path.parent / source
    check_clip(matches[0], wav_facts(source)["num_samples"])
    descriptor, name = tempfile.mkstemp(prefix=f".{catalog_path.name}.", suffix=".tmp",
                                        dir=catalog_path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(catalog, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, catalog_path)
    finally:
        temporary.unlink(missing_ok=True)


def wav_facts(path: Path) -> dict:
    """Hash PCM separately so a new WAV header cannot disguise duplicated audio."""
    content = hashlib.sha256()
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getcomptype()) != (RATE, 1, 2, "NONE"):
            raise ValueError("WAV must contain PCM16 mono at 16000 Hz")
        count = stream.getnframes()
        total = 0
        while block := stream.readframes(RATE * 30):
            total += len(block)
            content.update(block)
        if count <= 0 or total != count * 2:
            raise ValueError("Empty or truncated WAV")
    with path.open("rb") as stream:
        file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"sha256": file_hash, "pcm_sha256": content.hexdigest(), "num_samples": count}



def negative_source_status(clip: dict) -> dict:
    """Evidence eligibility, not proof against dishonest original-source labels."""
    source = clip.get("source_provenance")
    result = {"eligible": False, "reason": "missing_source_provenance"}
    if not isinstance(source, dict):
        return result
    if source.get("kind") not in {"continuous_capture", "source_excerpt"}:
        result["reason"] = "unsupported_or_assembled_source"
        return result
    ident = source.get("original_source_id")
    start, end, rate = (source.get(key) for key in ("start_sample", "end_sample", "sample_rate"))
    count = clip.get("num_samples")
    if (not isinstance(ident, str) or not ident.strip() or len(ident) > 200
            or any(type(value) is not int for value in (start, end, rate, count))
            or start < 0 or end <= start or rate <= 0 or count <= 0):
        result["reason"] = "invalid_original_source_interval"
        return result
    result.update(original_source_id=ident, start_sample=start, end_sample=end, sample_rate=rate)
    if (end - start) * RATE != count * rate:
        result["reason"] = "original_source_duration_mismatch"
        return result
    if (source.get("audited") is not True
            or not isinstance(source.get("auditor_id"), str) or not source["auditor_id"].strip()
            or not isinstance(source.get("audit_note"), str) or not source["audit_note"].strip()):
        result["reason"] = "original_source_not_audited"
        return result
    result.update(eligible=True, reason="audited_original_source")
    return result


def validate_negative_intervals(clips: list[dict], against=()):
    """Reject overlapping exposure; forbid original-source reuse across splits."""
    def intervals(items):
        result = []
        for clip in items:
            if clip.get("kind") != "negative":
                continue
            status = negative_source_status(clip)
            if "original_source_id" in status:
                result.append((status["original_source_id"],
                               Fraction(status["start_sample"], status["sample_rate"]),
                               Fraction(status["end_sample"], status["sample_rate"])))
        return result
    ordered = sorted(intervals(clips))
    for previous, current in zip(ordered, ordered[1:], strict=False):
        if previous[0] == current[0] and current[1] < previous[2]:
            raise ValueError("Overlapping original negative-source intervals")
    previous_sources = {source for source, _, _ in intervals(against)}
    if any(source in previous_sources for source, _, _ in ordered):
        raise ValueError("Original negative source crosses calibration/test split")


def negative_repeat_diagnostic(path: Path) -> dict:
    """Flag identical 1 s windows for inspection; silence/music are not auto-rejected."""
    seen, examples, windows, duplicates, trailing = {}, [], 0, 0, 0
    with wave.open(str(path), "rb") as stream:
        while data := stream.readframes(RATE):
            if len(data) < RATE * 2:
                trailing = len(data) // 2
                break
            key = hashlib.sha256(data).digest()
            if key in seen:
                duplicates += 1
                if len(examples) < 8:
                    examples.append([seen[key] * RATE, windows * RATE])
            else:
                seen[key] = windows
            windows += 1
    return {"window_samples": RATE, "windows": windows, "duplicate_windows": duplicates,
            "examples_start_samples": examples, "trailing_samples": trailing,
            "note": "Exact repetition needs source review; this is not an independence proof or a silence/music rejection."}


def check_clip(clip: dict, num_samples: int):
    for field in ("clip_id", "speaker_id", "session_id", "source_id"):
        identifier(clip.get(field), field)
    if clip.get("split") not in SPLITS or clip.get("kind") not in KINDS:
        raise ValueError("Invalid split or kind")
    if clip.get("origin") not in ORIGINS or clip.get("scenario", "steady_state") not in SCENARIOS:
        raise ValueError("Explicit valid origin and scenario are required")
    events = clip.get("events")
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    if clip["kind"] == "negative" and events:
        raise ValueError("Target-containing audio is not a negative")
    if clip["kind"] == "positive" and not events:
        raise ValueError("Positive clip needs phrase start/end annotations")
    last = -1
    for event in events:
        start, end = event.get("start_sample"), event.get("end_sample")
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= num_samples or start < last):
            raise ValueError("Events must be ordered non-overlapping sample intervals inside the WAV")
        if clip.get("scenario", "steady_state") == "steady_state" and start < RATE * 2:
            raise ValueError("Steady-state positives require 2 seconds of actual recorded lead-in")
        last = end


def load_frozen(path: Path) -> dict:
    manifest = read_json(path)
    if (manifest.get("schema_version") != 1 or manifest.get("sample_rate") != RATE
            or manifest.get("frozen") is not True or manifest.get("manifest_sha256") != digest(manifest)):
        raise ValueError("Invalid or changed frozen dataset manifest")
    for clip in manifest["clips"]:
        relative = Path(clip["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Frozen paths must remain inside the dataset")
        actual = wav_facts(path.parent / relative)
        check_clip(clip, actual["num_samples"])
        if any(clip.get(key) != value for key, value in actual.items()):
            raise ValueError("Frozen audio changed")
    return manifest


def _disjoint(clips: list[dict], others: list[dict]):
    for field in ("sha256", "pcm_sha256", "source_id", "session_id"):
        known = {c[field] for c in others if field in c}
        if any(c.get(field) in known for c in clips):
            raise ValueError(f"Dataset leakage or repeated exposure: overlapping {field}")


def freeze_dataset(catalog_path: Path, split: str, output: Path, against: list[Path] = ()) -> Path:
    """Publish a copy-once immutable snapshot after validating all selected WAVs."""
    if output.exists():
        raise ValueError("Output exists; create a new dataset version")
    catalog = read_json(catalog_path)
    if (catalog.get("schema_version") != 1 or catalog.get("sample_rate") != RATE
            or catalog.get("frozen") is not False or split not in SPLITS):
        raise ValueError("Expected an unfrozen version-1 16 kHz catalog")
    selected = [dict(c) for c in catalog["clips"] if c.get("split") == split]
    if not selected:
        raise ValueError("No clips in selected split")
    other_split = [c for c in catalog["clips"] if c.get("split") != split]
    _disjoint(selected, other_split)
    sources = []
    for clip in selected:
        source = Path(clip["path"])
        if not source.is_absolute():
            source = catalog_path.parent / source
        source = source.resolve(strict=True)
        facts = wav_facts(source)
        check_clip(clip, facts["num_samples"])
        clip.update(facts)
        clip.setdefault("scenario", "steady_state")
        sources.append(source)
    for field in ("clip_id", "sha256", "pcm_sha256"):
        if len({c[field] for c in selected}) != len(selected):
            raise ValueError(f"Duplicate {field}; repeated audio is not independent evidence")
    # One source/excerpt per negative WAV. Unknown/assembled provenance can be
    # imported for diagnostics but is explicitly ineligible for exposure gates.
    for clip, source in zip(selected, sources, strict=True):
        if clip["kind"] == "negative":
            if not isinstance(clip.get("source_provenance"), dict):
                raise ValueError("Negative clips require explicit source_provenance")
            clip["source_eligibility"] = negative_source_status(clip)
            clip["repeat_window_diagnostic"] = negative_repeat_diagnostic(source)
    positive_sources = [c["source_id"] for c in selected if c["kind"] != "negative"]
    if len(set(positive_sources)) != len(positive_sources):
        raise ValueError("Duplicate source_id for target clips")
    validate_negative_intervals(selected)
    references = [load_frozen(path) for path in against]
    if split == "test" and not any(m.get("split") == "calibration" for m in references):
        raise ValueError("Test freeze requires --against the frozen calibration manifest")
    for reference in references:
        _disjoint(selected, reference["clips"])
        validate_negative_intervals(selected, reference["clips"])
    manifest = {"schema_version": 1, "sample_rate": RATE,
                "dataset_id": identifier(catalog["dataset_id"], "dataset_id") + ":" + split,
                "split": split, "frozen": True, "clips": selected,
                "disjoint_from": [m["manifest_sha256"] for m in references]}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".wake-dataset-", dir=output.parent))
    try:
        (staging / "audio").mkdir()
        for clip, source in zip(selected, sources, strict=True):
            relative = Path("audio") / f"{clip['sha256']}.wav"
            target = staging / relative
            shutil.copyfile(source, target)
            if wav_facts(target) != {k: clip[k] for k in ("sha256", "pcm_sha256", "num_samples")}:
                raise ValueError("Source audio changed during import")
            target.chmod(0o444)
            clip["path"] = relative.as_posix()
        manifest["manifest_sha256"] = digest(manifest)
        write_new(staging / "manifest.json", manifest)
        (staging / "manifest.json").chmod(0o444)
        # mkdir reserves the destination without overwriting another dataset.
        output.mkdir()
        os.replace(staging / "audio", output / "audio")
        os.replace(staging / "manifest.json", output / "manifest.json")
    finally:
        shutil.rmtree(staging)
    return output / "manifest.json"



def record_stdin(output: Path, seconds: float, stream):
    """Bounded explicit raw PCM input; never selects or opens a microphone."""
    if not 0 < seconds <= 120:
        raise ValueError("Recording duration must be in (0, 120] seconds")
    expected = round(seconds * RATE) * 2
    if expected == 0:
        raise ValueError("Recording must contain at least one sample")
    if output.exists():
        raise ValueError("Output exists; never overwrite a recording")
    deadline = time.monotonic() + seconds + 10
    chunks, remaining = [], expected
    while remaining:
        budget = deadline - time.monotonic()
        if budget <= 0 or not select.select([stream], [], [], max(0, budget))[0]:
            raise ValueError("PCM input timed out; no recording saved")
        chunk = os.read(stream.fileno(), min(remaining, 65536))
        if not chunk:
            raise ValueError("PCM input ended early; no recording saved")
        chunks.append(chunk)
        remaining -= len(chunk)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as target, wave.open(target, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(b"".join(chunks))
    return wav_facts(output)


def event_argument(value: str) -> dict:
    try:
        start, end = (int(part) for part in value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use START_SAMPLE:END_SAMPLE") from exc
    return {"start_sample": start, "end_sample": end}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Write 60 calibration + 120 test prompts, without recording")
    plan.add_argument("--speakers", nargs="+", required=True)
    plan.add_argument("--seed", type=int, default=20260920)
    plan.add_argument("--output", type=Path, required=True)
    template = commands.add_parser("template", help="Create a mutable local annotation catalog")
    template.add_argument("--plan", type=Path, required=True)
    template.add_argument("--recordings", type=Path, required=True)
    template.add_argument("--dataset-id", required=True)
    template.add_argument("--origin", choices=sorted(ORIGINS), required=True)
    template.add_argument("--output", type=Path, required=True)
    annotation = commands.add_parser("annotate", help="Set phrase intervals in an unfrozen catalog")
    annotation.add_argument("--catalog", type=Path, required=True)
    annotation.add_argument("--clip-id", required=True)
    annotation.add_argument("--event", action="append", type=event_argument, required=True)
    freeze = commands.add_parser("freeze", help="Validate/copy local WAVs into a new frozen split")
    freeze.add_argument("--catalog", type=Path, required=True)
    freeze.add_argument("--split", choices=sorted(SPLITS), required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.add_argument("--against", type=Path, action="append", default=[])
    capture = commands.add_parser("record-stdin", help="Save explicitly piped raw s16le mono 16 kHz PCM; no device selection")
    capture.add_argument("--seconds", type=float, required=True)
    capture.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="Check the frozen manifest and every audio hash")
    verify.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            write_new(args.output, plan_recordings(args.speakers, args.seed))
        elif args.command == "template":
            write_new(args.output, annotation_template(read_json(args.plan), args.recordings,
                                                       args.dataset_id, args.origin))
        elif args.command == "annotate":
            annotate(args.catalog, args.clip_id, args.event)
        elif args.command == "record-stdin":
            print(json.dumps(record_stdin(args.output, args.seconds, sys.stdin.buffer)))
        elif args.command == "freeze":
            print(freeze_dataset(args.catalog, args.split, args.output_dir, args.against))
        else:
            manifest = load_frozen(args.manifest)
            print(json.dumps({"verified": True, "clips": len(manifest["clips"]),
                              "manifest_sha256": manifest["manifest_sha256"]}))
    except (ValueError, OSError, KeyError, wave.Error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
