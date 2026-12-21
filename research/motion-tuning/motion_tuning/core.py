"""Frozen inputs, source validation and the state-conditioned prompt contract."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = "binhpham/reachy-mini-motion-planner-4b"
REVISION = "1b60d8f16b85473ceb20e3b62e464780c532b519"
UPSTREAM = "18ff98574a8f0652b21db32f204a8029f8930d88"
CONTRACT = "settled-relative-v1"
FAMILIES = ("nod", "shake", "tilt_left", "tilt_right", "look_up", "look_down", "look_left", "look_right", "sleepy", "wiggle")
# Disjoint from the exploratory pilot and each other. Evaluation never feeds rewards.
SEEDS = {"train": (11003, 11027), "dev": (22003, 22027), "test": (33013, 33029)}
STATE_NOTE = """State-aware motion contract (settled-relative-v1):
The robot is settled at the supplied current_pose. Angles are degrees and x/y/z are metres.
Positive pitch looks down, positive yaw looks left, positive roll tilts right.
Your recipe still starts at the DSL neutral pose. Playback converts the generated clip
into offsets from its first frame and adds them to current_pose; recipe angles are NOT
absolute robot targets. Preserve the requested gesture after this anchoring.
Choose amplitude, timing and body coordination to fit the current pose. Head yaw is
world-frame; move body yaw with head yaw when needed for head-shell clearance.
Do not assume lifting the head increases the modeled clearance. Avoid fast moves,
large translations and excessive energy. Return only the usual JSON with idea and recipe.
"""


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def attach_upstream(path):
    path = Path(path).resolve()
    if not (path / "planner/dsl.py").is_file():
        raise ValueError(f"Missing pinned upstream checkout: {path}")
    sys.path.insert(0, str(path))


@lru_cache(maxsize=1)
def evaluator():
    # Reuse the exact numerical evaluator, with its headless pinned SDK namespaces.
    parent = ROOT / "research/motion-candidate-selection"
    sys.path.insert(0, str(parent))
    spec = importlib.util.spec_from_file_location("_motion_candidate_evaluate", parent / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def messages(task):
    from planner.prompt import student_messages
    result = student_messages(task["instruction"])
    result[0]["content"] += "\n\n" + STATE_NOTE
    result[-1]["content"] += "\ncurrent_pose=" + json.dumps(task["origin"], sort_keys=True)
    return result


def parse_completion(text):
    """Strict bounded JSON/DSL parser; no retries, extraction or silent repair."""
    from planner.dsl import check
    if not isinstance(text, str) or len(text) > 6000:
        return None
    try:
        d = json.loads(text.strip())
        if not isinstance(d, dict) or set(d) != {"idea", "recipe"}:
            return None
        recipe = d["recipe"]
        if not isinstance(d["idea"], str) or not isinstance(recipe, str):
            return None
        if len(recipe) > 3000 or not 1 <= len(recipe.split("|")) <= 24:
            return None
        # The upstream checker permits nonfinite oscillator amplitudes and uses
        # float conversion before allocating frames. Bound every numerical token first.
        import math
        total_duration = 0.
        for segment in recipe.split("|"):
            tokens = segment.split()
            if len(tokens) < 2:
                return None
            total_duration += float(tokens[1])
            values = [tokens[1]]
            if tokens[0] == "osc":
                if len(tokens) < 5:
                    return None
                values += tokens[3:5]
            values += [t.split("=", 1)[1] for t in tokens[2:] if "=" in t]
            if any(not math.isfinite(float(x)) or abs(float(x)) > 180 for x in values):
                return None
        if not .5 <= total_duration <= 16:
            return None
        return recipe if check(recipe) is None else None
    except (TypeError, ValueError, OverflowError, IndexError):
        return None


def require_prepared(upstream, bundle):
    """Require the setup receipt and reject changed artifacts before naming a revision."""
    import subprocess
    bundle = Path(bundle).resolve()
    receipt = json.loads((bundle.parent / "prepared.json").read_text())
    if receipt["revision"] != REVISION or receipt["upstream"] != UPSTREAM:
        raise ValueError("Prepared revision mismatch")
    actual = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if actual != UPSTREAM:
        raise ValueError("Upstream checkout changed after preparation")
    if subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain"], text=True).strip():
        raise ValueError("Upstream source modified")
    for name, saved in receipt["file_stats"].items():
        stat = (bundle / name).stat()
        if [stat.st_size, stat.st_mtime_ns] != saved:
            raise ValueError(f"Artifact changed since setup: {name}; rerun prepare")
    return digest(bundle.parent / "prepared.json")
