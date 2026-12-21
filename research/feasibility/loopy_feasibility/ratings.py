"""Blinded paired-scene ratings for E04/E05/E06/E08 (kit METHODS.md, Human evaluation).

At least 12 paired scenes, randomized and counterbalanced, condition labels
hidden, two independent familiar raters per scene, each dimension scored 1-5
(1 disruptive/wrong, 3 usable but visibly artificial, 5 convincing and
context-appropriate), a forced preference and concrete failure notes.

Raters only ever see neutral clip labels X and Y. Which arm hides behind each
label lives in a separate key file the operator keeps away from raters; the
rater sheets never contain an arm name. Unblinding turns filled sheets into
the kit's rating rows (templates/RESULT_FORMAT.md, Paired ratings) and the
kit's own ``score_ratings`` does the arithmetic. Two ratings of one scene are
averaged by that scorer; they are not two scenes.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from .paths import kit_tool

DIMENSIONS = ("appropriateness", "naturalness", "coherence", "responsiveness")
ANCHORS = {1: "disruptive or wrong", 3: "usable but visibly artificial", 5: "convincing and context-appropriate"}
ARMS = ("baseline", "candidate")
LABELS = ("X", "Y")
PREFERENCES = ("X", "Y", "tie")
MIN_RATERS = 2
KEY_FILE = "counterbalance_key.json"   # operator only; never give to raters
SHEETS_DIR = "sheets"
KEY_SCHEMA = "loopy.ratings.key/1"


def plan(scenes: Iterable[str], raters: Iterable[str], seed: int) -> dict:
    """Counterbalance key plus one blank sheet per rater.

    Exactly half the scenes (one more at random when odd) show the candidate
    as X, so first-shown position cannot favour one arm. Each rater gets an
    independently shuffled scene order.
    """
    scenes, raters = list(scenes), list(raters)
    for name, items in (("scene", scenes), ("rater", raters)):
        if any(not isinstance(i, str) or not i for i in items) or len(set(items)) != len(items):
            raise ValueError(f"{name} ids must be unique non-empty strings")
    if len(raters) < MIN_RATERS:
        raise ValueError(f"need at least {MIN_RATERS} independent raters")
    if not scenes:
        raise ValueError("no scenes")
    rng = random.Random(seed)
    order = scenes[:]
    rng.shuffle(order)
    half = len(order) // 2 + (rng.random() < 0.5 if len(order) % 2 else 0)
    candidate_first = set(order[:half])
    key = {"schema": KEY_SCHEMA, "seed": seed, "raters": raters,
           "scenes": {s: {"X": "candidate", "Y": "baseline"} if s in candidate_first
                      else {"X": "baseline", "Y": "candidate"} for s in scenes},
           "clip_files": {s: {label: f"{s}-{label}" for label in LABELS} for s in scenes},
           "note": "Operator only. Name each recorded clip by the label its arm has here; show X then Y."}
    sheets = {}
    for rater in raters:
        shown = scenes[:]
        rng.shuffle(shown)
        sheets[rater] = [blank_row(s, rater, i + 1) for i, s in enumerate(shown)]
    return {"key": key, "sheets": sheets}


def blank_row(scene: str, rater: str, position: int) -> dict:
    return {"scene_id": scene, "rater_id": rater, "position": position,
            "clip_X": dict.fromkeys(DIMENSIONS), "clip_Y": dict.fromkeys(DIMENSIONS),
            "preference": None, "note": ""}


def rater_instructions() -> str:
    anchors = "; ".join(f"{k} = {v}" for k, v in ANCHORS.items())
    return (
        "# Rating sheet instructions\n\n"
        "Rate on your own; do not discuss clips with the other rater until both sheets are handed in.\n\n"
        "For each scene, watch clip X, then clip Y (file names `<scene>-X`, `<scene>-Y`). Score each clip "
        f"1-5 on {', '.join(DIMENSIONS)} ({anchors}). Then set `preference` to \"X\", \"Y\" or \"tie\", "
        "and write concrete failures in `note` (wrong social meaning, too much motion, abrupt change, "
        "repeated gesture, missed reaction, looking at the wrong thing).\n\n"
        "Quiet listening and doing nothing can be the right response; more motion is not more "
        "expressive. Edit only the null values, `preference` and `note`; keep one JSON object per line.\n")


def write_plan(directory: Path, planned: dict) -> dict[str, Path]:
    """Key file at the top level; sheets and instructions under sheets/ for the raters."""
    directory = Path(directory)
    sheets = directory / SHEETS_DIR
    sheets.mkdir(parents=True, exist_ok=True)
    written = {"key": directory / KEY_FILE, "instructions": sheets / "INSTRUCTIONS.md"}
    written["key"].write_text(json.dumps(planned["key"], indent=2) + "\n", encoding="utf-8")
    written["instructions"].write_text(rater_instructions(), encoding="utf-8")
    for rater, rows in planned["sheets"].items():
        path = sheets / f"{rater}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        written[rater] = path
    return written


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{n}: expected a JSON object")
            rows.append(row)
    return rows


def load_sheets(paths: Iterable[Path]) -> list[dict]:
    """Rows from sheet files, or every *.jsonl in a directory."""
    rows = []
    for path in map(Path, paths):
        for item in (sorted(path.glob("*.jsonl")) if path.is_dir() else [path]):
            rows += read_jsonl(item)
    return rows


def load_key(path: Path) -> dict:
    key = json.loads(Path(path).read_text(encoding="utf-8"))
    if key.get("schema") != KEY_SCHEMA or not isinstance(key.get("scenes"), dict):
        raise ValueError(f"{path}: not a counterbalance key")
    for scene, labels in key["scenes"].items():
        if sorted(labels) != sorted(LABELS) or sorted(labels.values()) != sorted(ARMS):
            raise ValueError(f"{path}: scene {scene} must map X and Y to baseline and candidate")
    return key


def _scores(value, where: str) -> dict:
    if not isinstance(value, dict) or set(value) != set(DIMENSIONS):
        raise ValueError(f"{where}: needs exactly {', '.join(DIMENSIONS)}")
    for dim, v in value.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 1 <= v <= 5:
            raise ValueError(f"{where}.{dim}: expected a rating from 1 to 5, got {v!r}")
    return {d: value[d] for d in DIMENSIONS}


def unblind(sheets: Iterable[dict], key: dict, *, min_raters: int = MIN_RATERS) -> list[dict]:
    """Filled sheets + key -> kit rating rows (scene_id, rater_id, baseline, candidate, preference, note).

    Rejects unknown scenes or raters, duplicate scene/rater pairs, missing or
    out-of-range ratings, and any scene with fewer than ``min_raters``
    independent raters.
    """
    mapping, raters = key["scenes"], set(key.get("raters") or ())
    rows, seen = [], set()
    for sheet in sheets:
        scene, rater = sheet.get("scene_id"), sheet.get("rater_id")
        if not (isinstance(scene, str) and scene and isinstance(rater, str) and rater):
            raise ValueError("every sheet row needs scene_id and rater_id")
        where = f"{scene}/{rater}"
        if scene not in mapping:
            raise ValueError(f"{where}: scene not in the counterbalance key")
        if raters and rater not in raters:
            raise ValueError(f"{where}: rater not in the counterbalance key")
        if (scene, rater) in seen:
            raise ValueError(f"{where}: duplicate scene/rater")
        seen.add((scene, rater))
        if sheet.get("preference") not in PREFERENCES:
            raise ValueError(f"{where}: preference must be X, Y or tie")
        arms = mapping[scene]
        scored = {arms[label]: _scores(sheet.get(f"clip_{label}"), f"{where}.clip_{label}") for label in LABELS}
        preference = sheet["preference"]
        note = sheet.get("note") or ""
        if not isinstance(note, str):
            raise ValueError(f"{where}: note must be text")
        rows.append({"scene_id": scene, "rater_id": rater, "baseline": scored["baseline"],
                     "candidate": scored["candidate"],
                     "preference": "tie" if preference == "tie" else arms[preference], "note": note})
    counts = Counter(scene for scene, _ in seen)
    short = sorted(s for s in mapping if counts[s] < min_raters)
    if short:
        raise ValueError(f"fewer than {min_raters} independent raters for scenes: {', '.join(short)}")
    return sorted(rows, key=lambda r: (r["scene_id"], r["rater_id"]))


def score(rows: list[dict], path: Path) -> dict:
    """Write kit rating rows to ``path`` and score them with the kit's own scorer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return kit_tool("score_ratings").score_ratings(path)


def medians_at_least(report: dict, dimensions: Iterable[str], floor: float = 4.0) -> dict:
    """Absolute gate on the candidate's scene-median scores, as computed by the kit scorer."""
    medians = report["candidate_median_scene_scores"]
    return {d: {"median": medians[d], "pass": medians[d] >= floor} for d in dimensions}
