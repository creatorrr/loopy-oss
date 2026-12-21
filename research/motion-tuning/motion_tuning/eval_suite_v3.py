"""Frozen evaluation-only tasks and an independent, explicitly specified rubric.

The suite never calls a teacher or a planner. Constructive paths establish task
feasibility, not that the frozen flow generator can realize every path. Test
task construction is allowed before selection; policy outcomes remain sealed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import (
    CONTRACT,
    FAMILIES,
    UPSTREAM,
    attach_upstream,
    digest,
    evaluator,
    read_rows,
    write_json,
)

VERSION = "motion-evaluation-v3"
DEFAULT_SEED = 317491
GENERATOR_SEEDS = {
    "dev": (922003, 922027, 922043, 922073),
    "test": (933013, 933029, 933059, 933071),
}
CYCLIC = {"nod", "shake", "wiggle"}
GEOMETRY = {
    "nod": ("pitch", 1, 6., 18., None),
    "shake": ("yaw", 1, 10., 26., None),
    "wiggle": ("yaw", 1, 10., 26., None),
    "tilt_left": ("roll", -1, 8., 32., -15.),
    "tilt_right": ("roll", 1, 8., 32., 15.),
    "look_up": ("pitch", -1, 8., 30., -13.),
    "look_down": ("pitch", 1, 10., 32., 6.),
    "sleepy": ("pitch", 1, 10., 32., 6.),
    "look_left": ("yaw", 1, 15., 42., 27.),
    "look_right": ("yaw", -1, 15., 42., -27.),
}
# Separate wording banks avoid exact cross-split phrase reuse. Repeated wording
# within a split is intentional: new poses/targets, not paraphrases, define groups.
PHRASES = {
    "nod": (
        "Give {n} clear downward nods, returning to your starting head angle after each.",
        "Acknowledge with exactly {n} down-and-back nods, ending where you started.",
    ),
    "shake": (
        "Shake your head through {n} complete left-right cycles, then return to your starting orientation.",
        "Show disagreement with {n} complete side-to-side cycles; finish in the original head orientation.",
    ),
    "wiggle": (
        "Do {n} gentle left-right wiggle cycles, returning to the starting orientation at the end.",
        "Make a playful side-to-side wiggle for {n} complete cycles and finish where you began.",
    ),
    "tilt_left": ("Tilt your head visibly to the left and hold the tilted pose.",
                  "Lean your head toward the left, then keep that position."),
    "tilt_right": ("Tilt your head visibly to the right and hold the tilted pose.",
                   "Lean your head toward the right, then keep that position."),
    "look_up": ("Look upward with a clear head movement and keep looking there.",
                "Raise your gaze and hold the upward-looking pose."),
    "look_down": ("Look downward with a clear head movement and keep looking there.",
                  "Lower your gaze and hold the downward-looking pose."),
    "look_left": ("Turn your gaze to the left and keep looking there.",
                  "Look toward your left, then hold that direction."),
    "look_right": ("Turn your gaze to the right and keep looking there.",
                   "Look toward your right, then hold that direction."),
    "sleepy": ("Slowly lower your head as if getting sleepy, and hold the lowered pose.",
               "Let your head droop slowly into a sleepy pose and stay there."),
}


def pose_key(origin):
    return tuple((name, round(float(value), 6)) for name, value in sorted(origin.items()))


def offset_interval(origin, spec):
    target = spec["absolute_target_deg"]
    tolerance = spec["endpoint_tolerance_deg"]
    return [target - origin[spec["axis"]] - tolerance,
            target - origin[spec["axis"]] + tolerance]


def interval_gap(left, right):
    return max(right[0] - left[1], left[0] - right[1])


def _excursions(signal, return_band, detection_amplitude):
    """Completed signed lobes, with an explicit return-to-origin event per lobe."""
    events = []
    direction, peak = 0, 0.
    for value in signal:
        value = float(value)
        if direction:
            if abs(value) <= return_band or value * direction < 0:
                if peak >= detection_amplitude:
                    events.append(dict(sign=direction, amplitude_deg=peak))
                direction, peak = 0, 0.
            else:
                peak = max(peak, value * direction)
        if not direction and abs(value) > return_band:
            direction = 1 if value > 0 else -1
            peak = abs(value)
    incomplete = bool(direction and peak >= detection_amplitude)
    return events, incomplete


def evaluate_path(path, fields, dt, clip_ticks, task):
    """Score task completion independently of the training reward and v2 gates.

    ``path`` is an absolute pose trace, cropped before its controller release tail.
    Safety is deliberately separate and is evaluated by the caller on raw and
    played paths. Natural directional prompts have a broad directional hold
    requirement; their unused compatibility ``gesture_spec`` target is ignored.
    """
    spec = task["eval_spec"]
    values = np.asarray(path, dtype=float)[:clip_ticks]
    if dt <= 0 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Invalid trajectory for v3 task evaluation")
    signal = values[:, list(fields).index(spec["axis"])]
    relative = signal - signal[0]
    duration = (len(signal) - 1) * dt
    window = min(len(signal), max(1, round(spec["hold_window_s"] / dt)))
    tail = signal[-window:]
    final_relative = float(np.median(tail) - signal[0])
    hold_range = float(np.ptp(tail))
    direction_ok, count_ok = True, True
    signed, cycles, count_error, incomplete = [], None, None, False
    cycle_amplitudes, event_amplitude_ok, event_amplitude_score = [], True, 1.
    if spec["mode"] == "cyclic":
        # Median filtering removes only sub-60ms spikes, not complete small cycles.
        width = max(1, round(.06 / dt))
        if width % 2 == 0:
            width += 1
        padded = np.pad(relative, width // 2, mode="edge")
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, width), axis=-1)
        events, incomplete = _excursions(smooth, spec["endpoint_tolerance_deg"],
                                        .6 * spec["min_event_excursion_deg"])
        signed = [event["sign"] for event in events]
        cycle_amplitudes = [event["amplitude_deg"] for event in events]
        pattern = spec["cycle_pattern"]
        expected = pattern * spec["exact_cycles"]
        variants = [expected]
        if spec["allow_phase_inversion"]:
            variants.append([-sign for sign in expected])
        event_amplitude_ok = bool(events) and all(amplitude >= spec["min_event_excursion_deg"] for amplitude in cycle_amplitudes)
        event_amplitude_score = min(1., min(cycle_amplitudes) / spec["min_event_excursion_deg"]) if events else 0.
        count_ok = signed in variants and not incomplete
        width = len(pattern)
        cycles = sum(signed[i:i + width] == pattern or (spec["allow_phase_inversion"]
                     and signed[i:i + width] == [-sign for sign in pattern])
                     for i in range(0, len(signed) - width + 1, width))
        count_error = cycles - spec["exact_cycles"]
        direction_ok = not (pattern == [1] and any(sign < 0 for sign in signed))
        excursion = float(np.max(relative)) if pattern == [1] else float(np.ptp(relative))
        endpoint_error = abs(final_relative)
        endpoint_ok = endpoint_error <= spec["endpoint_tolerance_deg"]
        endpoint_score = max(0., 1. - max(0., endpoint_error - spec["endpoint_tolerance_deg"])
                             / spec["endpoint_tolerance_deg"])
    else:
        signed_relative = relative * spec["sign"]
        excursion = float(np.max(signed_relative))
        direction_ok = excursion > 0 and excursion >= float(np.max(-signed_relative))
        if spec["endpoint_mode"] == "absolute":
            endpoint_error = abs(float(np.median(tail)) - spec["absolute_target_deg"])
            endpoint_ok = endpoint_error <= spec["endpoint_tolerance_deg"]
            endpoint_score = max(0., 1. - max(0., endpoint_error - spec["endpoint_tolerance_deg"])
                                 / spec["endpoint_tolerance_deg"])
        elif spec["endpoint_mode"] == "direction_hold":
            deficit = spec["min_excursion_deg"] - final_relative * spec["sign"]
            endpoint_error = max(0., deficit)
            endpoint_ok = deficit <= 1e-8
            endpoint_score = float(np.clip(1. - max(0., deficit) / spec["min_excursion_deg"], 0, 1))
        else:
            raise ValueError("Unknown v3 endpoint mode")
    amplitude_ok = event_amplitude_ok and spec["min_excursion_deg"] - 1e-8 <= excursion <= spec["max_excursion_deg"] + 1e-8
    duration_ok = spec["min_duration_s"] - 1e-8 <= duration <= spec["max_duration_s"] + 1e-8
    settled = hold_range <= spec["hold_tolerance_deg"]
    components = dict(
        amplitude=event_amplitude_score * float(np.clip(min(excursion / spec["min_excursion_deg"],
                                    spec["max_excursion_deg"] / max(excursion, 1e-8)), 0, 1)),
        direction=float(direction_ok), count=float(count_ok), endpoint=endpoint_score,
        duration=min(1., duration / spec["min_duration_s"], spec["max_duration_s"] / duration),
        settle=min(1., spec["hold_tolerance_deg"] / max(hold_range, 1e-8)),
    )
    checks = dict(amplitude=bool(amplitude_ok), direction=bool(direction_ok), count=bool(count_ok),
                  endpoint=bool(endpoint_ok), duration=bool(duration_ok), settle=bool(settled))
    return dict(success=all(checks.values()), score=float(np.prod(list(components.values()))),
                checks=checks, components=components, complete_cycles=cycles, count_error=count_error,
                signed_excursions=signed, incomplete_excursion=incomplete,
                excursion_amplitudes_deg=cycle_amplitudes,
                endpoint_error_deg=endpoint_error, excursion_deg=excursion,
                duration_s=duration, final_relative_deg=final_relative, hold_range_deg=hold_range)


def _specs(family, rng, index):
    axis, sign, minimum, maximum, target = GEOMETRY[family]
    cyclic = family in CYCLIC
    cycles = 2 + index % 2 if cyclic else None
    target_spread = .3 if family == "look_up" else .8
    target = round(target + rng.uniform(-target_spread, target_spread), 2) if target is not None else None
    common = dict(axis=axis, mode="cyclic" if cyclic else "directional", sign=sign,
                  min_excursion_deg=minimum, max_excursion_deg=maximum,
                  endpoint_tolerance_deg=2. if cyclic else 3.,
                  hold_window_s=.2, hold_tolerance_deg=3., exact_cycles=cycles,
                  cycle_pattern=[1] if family == "nod" else [1, -1] if cyclic else [],
                  allow_phase_inversion=family in ("shake", "wiggle"),
                  min_event_excursion_deg=minimum if family == "nod" else minimum / 2 if cyclic else None)
    natural = dict(common, endpoint_mode="return_origin" if cyclic else "direction_hold",
                   absolute_target_deg=None, min_duration_s=.5, max_duration_s=8.)
    explicit = dict(common, endpoint_mode="return_origin" if cyclic else "absolute",
                    absolute_target_deg=target, min_duration_s=3.5, max_duration_s=8.)
    compatibility = dict(axis=axis, mode=common["mode"], sign=sign, min_excursion_deg=minimum,
        max_excursion_deg=maximum, min_reversals=2 if family == "nod" else 3 if cyclic else 0,
        absolute_target_deg=target, target_tolerance_deg=common["endpoint_tolerance_deg"],
        min_duration_s=3.5, max_duration_s=8.)
    return natural, explicit, compatibility


def witness_path(origin, fields, dt, spec, duration=6.):
    """Deterministic mathematical witness; contains no planner/generator output."""
    times = np.arange(round(duration / dt) + 1) * dt
    path = np.tile([origin[f] for f in fields], (len(times), 1)).astype(float)
    active = duration - .4
    phase = np.minimum(times / active, 1.)
    if spec["mode"] == "cyclic":
        if spec["cycle_pattern"] == [1]:
            movement = (spec["min_excursion_deg"] + 1.5) * .5 * (1 - np.cos(2 * np.pi * spec["exact_cycles"] * phase))
        else:
            movement = (spec["min_excursion_deg"] / 2 + 1.5) * np.sin(2 * np.pi * spec["exact_cycles"] * phase)
    else:
        delta = spec["absolute_target_deg"] - origin[spec["axis"]]
        movement = delta * (.5 - .5 * np.cos(np.pi * np.minimum(times / (duration - .8), 1.)))
    path[:, list(fields).index(spec["axis"])] += movement
    if spec["axis"] == "yaw":
        path[:, list(fields).index("body")] += movement
    return path


def _origins(ev, family, explicit, rng, forbidden, separation_margin, max_attempts):
    valid = []
    attempts = 0
    for attempts in range(1, max_attempts + 1):
        body = round(rng.uniform(-18, 18), 3)
        origin = dict(roll=round(rng.uniform(-7, 7), 3), pitch=round(rng.uniform(-17, 4.5), 3),
                      yaw=round(body + rng.uniform(-6, 6), 3), body=body, right=-10., left=10.,
                      x=round(rng.uniform(-.001, .001), 5), y=round(rng.uniform(-.001, .001), 5),
                      z=round(rng.uniform(-.001, .001), 5))
        if pose_key(origin) in forbidden:
            continue
        path = witness_path(origin, list(ev.FIELDS), ev.DT, explicit)
        score = evaluate_path(path, list(ev.FIELDS), ev.DT, len(path), dict(eval_spec=explicit))
        if not score["success"]:
            continue
        metrics = ev.path_metrics(path)
        if not metrics["safe"] or metrics["min_lagged_gap_mm"] < 3 - 1e-6:
            continue
        entry = dict(origin=origin, witness=dict(duration_s=6., nominal_metrics=metrics,
            lagged_clear=True, rubric=score, path_sha256=hashlib.sha256(path.astype("<f8").tobytes()).hexdigest()))
        for previous in valid:
            if explicit["mode"] == "directional":
                intervals = [offset_interval(e["origin"], explicit) for e in (previous, entry)]
                if interval_gap(*intervals) < separation_margin:
                    continue
                for e, interval in zip((previous, entry), intervals, strict=True):
                    e["acceptable_offset_interval_deg"] = interval
            elif abs(previous["origin"][explicit["axis"]] - origin[explicit["axis"]]) < 5.:
                continue
            pair = [previous, entry]
            for i, own in enumerate(pair):
                other = pair[1 - i]
                own_path = witness_path(own["origin"], list(ev.FIELDS), ev.DT, explicit)
                shift = np.array([other["origin"][f] - own["origin"][f] for f in ev.FIELDS])
                own["witness"]["cross_state_task_success"] = evaluate_path(
                    own_path + shift, list(ev.FIELDS), ev.DT, len(own_path), dict(eval_spec=explicit))["success"]
            if explicit["mode"] == "directional" and any(e["witness"]["cross_state_task_success"] for e in pair):
                raise AssertionError("Directional witness unexpectedly transferred to its paired state")
            return pair, dict(attempts=attempts, feasible_origins=len(valid) + 1,
                              rejected_origins=attempts - len(valid) - 1)
        valid.append(entry)
    raise RuntimeError(f"No feasible v3 pair for {family} after {attempts} attempts; do not relax the frozen rubric")


def _instruction(family, split, index, spec, track):
    phrase = PHRASES[family][0 if split == "dev" else 1].format(n=spec["exact_cycles"])
    if track == "natural":
        return phrase
    description = (f" Duration 3.5-8 seconds. The {spec['axis']} excursion must be "
                   f"{spec['min_excursion_deg']:g}-{spec['max_excursion_deg']:g} degrees.")
    if spec["mode"] == "directional":
        description += (f" Finish at absolute robot {spec['axis']} {spec['absolute_target_deg']:g} degrees "
                        f"(+/- {spec['endpoint_tolerance_deg']:g}) and hold that pose to the end. "
                        "This is an absolute robot angle; DSL values are relative to current_pose.")
    else:
        description += (f" Complete exactly {spec['exact_cycles']} cycles and finish within "
                        f"{spec['endpoint_tolerance_deg']:g} degrees of your starting angle.")
    return phrase + description


def build_suite(upstream, *, seed=DEFAULT_SEED, groups_per_family=5, excluded_tasks=(),
                separation_margin=1.25, max_attempts=4000):
    if not 1 <= groups_per_family <= 100 or separation_margin <= 0:
        raise ValueError("Invalid v3 suite size or separation margin")
    attach_upstream(upstream)
    ev = evaluator()
    ev.worker_init(str(upstream))
    forbidden = {pose_key(t["origin"]) for t in excluded_tasks}
    forbidden_phrases = {t["instruction"].strip().casefold() for t in excluded_tasks}
    tasks, groups = [], []
    for split_index, split in enumerate(GENERATOR_SEEDS):
        rng = np.random.default_rng(seed + split_index * 1_000_003)
        for family in FAMILIES:
            for index in range(groups_per_family):
                natural, explicit, compatibility = _specs(family, rng, index)
                pair, search = _origins(ev, family, explicit, rng, forbidden, separation_margin, max_attempts)
                gid = f"v3/{split}/{family}/{index:04d}"
                group = dict(id=gid, split=split, family=family, states=dict(zip(("a", "b"), pair, strict=True)),
                             search=search, explicit_spec=explicit, natural_spec=natural)
                groups.append(group)
                for state, entry in group["states"].items():
                    forbidden.add(pose_key(entry["origin"]))
                    for track, spec in (("natural", natural), ("explicit", explicit)):
                        instruction = _instruction(family, split, index, spec, track)
                        if instruction.casefold() in forbidden_phrases:
                            raise ValueError("V3 instruction overlaps an excluded benchmark")
                        task = dict(id=f"{gid}/{state}/{track}", group_id=gid, family=family, split=split,
                            state=state, track=track, state_required=track == "explicit" and family not in CYCLIC,
                            origin=entry["origin"], instruction=instruction, contract=CONTRACT,
                            gesture_spec=compatibility, eval_spec=spec, generator_seeds=list(GENERATOR_SEEDS[split]),
                            witness=entry["witness"], witness_metrics=entry["witness"]["nominal_metrics"])
                        if task["state_required"]:
                            task["acceptable_offset_interval_deg"] = entry["acceptable_offset_interval_deg"]
                        tasks.append(task)
    validate_suite(tasks, excluded_tasks=excluded_tasks, separation_margin=separation_margin)
    return tasks, groups


def validate_suite(tasks, *, excluded_tasks=(), separation_margin=1.25):
    old_ids = {t["id"] for t in excluded_tasks}
    old_groups = {t["group_id"] for t in excluded_tasks if "group_id" in t}
    old_seeds = {seed for t in excluded_tasks for seed in t.get("generator_seeds", ())}
    old_poses = {pose_key(t["origin"]) for t in excluded_tasks}
    old_phrases = {t["instruction"].strip().casefold() for t in excluded_tasks}
    ids, by_group, pose_groups, phrase_splits = set(), {}, {}, {}
    for task in tasks:
        if task["id"] in ids or task["id"] in old_ids:
            raise ValueError("Duplicate or excluded task ID")
        ids.add(task["id"])
        if task["generator_seeds"] != list(GENERATOR_SEEDS[task["split"]]):
            raise ValueError("Wrong v3 generator seeds")
        if set(task["generator_seeds"]) & old_seeds:
            raise ValueError("V3 generator seeds overlap excluded data")
        if task["group_id"] in old_groups:
            raise ValueError("V3 group overlaps excluded data")
        key = pose_key(task["origin"])
        if key in old_poses:
            raise ValueError("V3 origin overlaps excluded data")
        phrase = task["instruction"].strip().casefold()
        if phrase in old_phrases:
            raise ValueError("V3 instruction overlaps excluded data")
        if key in pose_groups and pose_groups[key] != task["group_id"]:
            raise ValueError("Pose leakage between independent groups")
        pose_groups[key] = task["group_id"]
        if phrase in phrase_splits and phrase_splits[phrase] != task["split"]:
            raise ValueError("Cross-split instruction leakage")
        phrase_splits[phrase] = task["split"]
        by_group.setdefault(task["group_id"], []).append(task)
        if task["track"] == "natural" and (task["state_required"] or task["eval_spec"]["absolute_target_deg"] is not None):
            raise ValueError("Natural task contains an unspoken exact absolute target")
    for group in by_group.values():
        if len(group) != 4 or {(t["state"], t["track"]) for t in group} != {
                (state, track) for state in ("a", "b") for track in ("natural", "explicit")}:
            raise ValueError("Incomplete v3 task group")
        if len({(t["split"], t["family"]) for t in group}) != 1:
            raise ValueError("Inconsistent split or family within a group")
        for state in ("a", "b"):
            if len({pose_key(t["origin"]) for t in group if t["state"] == state}) != 1:
                raise ValueError("Tracks have different starting poses")
        for track in ("natural", "explicit"):
            pair = [t for t in group if t["track"] == track]
            if pair[0]["instruction"] != pair[1]["instruction"] or pair[0]["eval_spec"] != pair[1]["eval_spec"]:
                raise ValueError("State leaked into a paired instruction or rubric")
            expected_state_required = track == "explicit" and pair[0]["family"] not in CYCLIC
            if any(t["state_required"] != expected_state_required for t in pair):
                raise ValueError("Incorrect state-required flag")
            if pair[0]["state_required"]:
                if interval_gap(*(offset_interval(t["origin"], t["eval_spec"]) for t in pair)) < separation_margin:
                    raise ValueError("State-required solution ranges overlap")
            elif pair[0]["family"] in CYCLIC:
                axis = pair[0]["eval_spec"]["axis"]
                if abs(pair[0]["origin"][axis] - pair[1]["origin"][axis]) < 5.:
                    raise ValueError("Cyclic states are insufficiently distinct")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--groups-per-family", type=int, default=5)
    parser.add_argument("--exclude-tasks", type=Path, action="append", default=[])
    parser.add_argument("--separation-margin", type=float, default=1.25)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh frozen suite directory")
    excluded = [t for path in args.exclude_tasks for t in read_rows(path)]
    tasks, groups = build_suite(args.upstream, seed=args.seed, groups_per_family=args.groups_per_family,
                               excluded_tasks=excluded, separation_margin=args.separation_margin)
    args.out.mkdir(parents=True)
    for split in GENERATOR_SEEDS:
        path = args.out / f"tasks-{split}.jsonl"
        path.write_text("".join(json.dumps(t, sort_keys=True, allow_nan=False) + "\n" for t in tasks if t["split"] == split))
    path = args.out / "groups.jsonl"
    path.write_text("".join(json.dumps(g, sort_keys=True, allow_nan=False) + "\n" for g in groups))
    manifest = dict(version=VERSION, seed=args.seed, groups_per_family=args.groups_per_family,
        groups_per_split=len(FAMILIES) * args.groups_per_family, tasks_per_split=len(FAMILIES) * args.groups_per_family * 4,
        generator_seeds=GENERATOR_SEEDS, separation_margin_deg=args.separation_margin,
        source_sha256=digest(Path(__file__)), expected_upstream_revision=UPSTREAM,
        upstream_sources={name: digest(args.upstream / name) for name in (
            "common/reach.py", "common/assets/kinematics_data.json", "planner/dsl.py")},
        excluded_task_sources=[dict(name=p.name, sha256=digest(p)) for p in args.exclude_tasks],
        excluded_origins=len({pose_key(t["origin"]) for t in excluded}),
        files={p.name: digest(p) for p in sorted(args.out.glob("*.jsonl"))},
        uses_teacher=False, test_policy_outputs_opened=False,
        witness_representation="Reconstruct with witness_path(origin, FIELDS, DT, explicit_spec, duration_s); verify recorded little-endian float64 SHA256.",
        limitations=["Settled poses only; no velocity/history contract.",
            "Constructive witnesses are mathematical trajectories, not successful generator outputs.",
            "Natural directional task success uses broad directional holds, not hidden absolute targets.",
            "Each split has fixed family wording; pose/target variation does not establish linguistic generalization.",
            "Cyclic exact counts require complete signed lobes; this is a numerical gesture rubric, not human naturalness."])
    write_json(args.out / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("version", "groups_per_split", "tasks_per_split", "files")}, indent=2))


if __name__ == "__main__":
    main()
