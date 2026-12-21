"""E08 · does it feel like one robot? (kit/experiments/E08-integrated-session.md)

At most two systems: A, the frozen current baseline, and B, the best coherent
combination of components qualified in E02-E07 (see the decision register).
Two matched ten-minute sessions in randomized AB/BA order, then a fresh
scenario set with the order reversed; base relocation only as a separate
supervised segment afterwards.

Steps: ``plan`` (session order and the operator checklist), ``log-template``
(intervention/event log to fill during sessions), ``blind`` (rater sheets for
12 paired scene-level segments), ``score`` (kit paired-rating gate, E08
absolute gate, operator-entered E04/E06 results, stale/conflicting effects
from the log -> a gate table; the verdict stays with the operator) and
``handoff`` (register.handoff). Nothing here starts the robot or a session.
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

from . import manifest as mf
from . import ratings, register, reporting
from .paths import run_dir

SEED = 20260927
SESSION_MINUTES = 10
SCENARIO = (
    ("greeting", "Greeting after manual wake (scripts/loopy_ctl.py wake)"),
    ("technical_question", "A technical question"),
    ("quiet_thinking", "Quiet thinking: the person thinks aloud, then is silent"),
    ("addressing_someone_else", "A person addresses someone else"),
    ("show_object", "Showing an object"),
    ("ambiguous_that", "An ambiguous “that”"),
    ("move_object", "Moving the object"),
    ("correct_name", "Correcting a name"),
    ("leave_reenter", "Leaving and re-entering view"),
    ("interrupt_resume", "Interrupting speech and resuming"),
    ("slow_provider_stall", "A planned slow-provider stall"),
)
RELOCATION = ("Base relocation: a separate supervised segment after all paired sessions, never inside them, "
              "so it cannot silently poison the comparison.")
EVENTS = {
    "intervention": "the operator had to step in (say what and why)",
    "repeated_phrase": "the same phrase or filler repeated without reason",
    "missing_reaction": "an expected reaction did not happen",
    "false_social_signal": "a gesture or line that means the wrong thing (e.g. agreement on disagreement)",
    "incoherent_target_switch": "attention jumped to the wrong or a stale target",
    "claimed_action_not_completed": "said it did something it did not do",
    "stale_or_conflicting_effect": "an obsolete or conflicting effect reached speaker or motors",
    "sustained_success": "a scenario item handled well end to end (count these too, not only highlights)",
}
LOG_FIELDS = ("session_id", "arm", "t_session_s", "scenario_item", "event_type", "count", "note")
GATES = {"paired_improvement": "METHODS.md improvement gate incl. no-regression", "candidate_median_all_min": 4,
         "e04_interruption_gate": "preserved", "e06_timing_gate": "preserved",
         "stale_or_conflicting_effects": 0, "scenes_min": 12}
OPERATOR_GATE = ("pass", "fail", "unknown")


def plan(seed: int = SEED) -> dict:
    """Randomized AB/BA order for set 1; set 2 is a fresh scenario set with the order reversed."""
    rng = random.Random(seed)
    first = rng.choice(("AB", "BA"))
    later = [key for key, _ in SCENARIO[1:]]
    rng.shuffle(later)
    sets = [{"set": "set1", "order": first, "items": [key for key, _ in SCENARIO],
             "note": "common scenario script for both sessions of this set"},
            {"set": "set2", "order": first[::-1], "items": [SCENARIO[0][0], *later],
             "note": "fresh set: new wording, objects and names; do not reuse set-1 phrasing"}]
    sessions = [{"session_id": f"{s['set']}-{i + 1}", "set": s["set"], "arm": arm, "minutes": SESSION_MINUTES,
                 "items": s["items"]} for s in sets for i, arm in enumerate(s["order"])]
    return {"seed": seed, "arms": {"A": "frozen current baseline", "B": "best coherent qualified combination"},
            "sets": sets, "sessions": sessions, "relocation": RELOCATION}


def checklist_md(planned: dict, candidate: list[str]) -> str:
    labels = dict(SCENARIO)
    lines = ["# E08 session checklist", "",
             f"Seed {planned['seed']}. Order: set 1 {planned['sets'][0]['order']}, set 2 "
             f"{planned['sets'][1]['order']} (reversed). Same character instructions, voice and scenario script "
             "for A and B; do not give either a more charming persona or richer annotations.", "",
             "Arm B components (QUALIFIED in the register): " + ("; ".join(candidate) or "none yet"), ""]
    for s in planned["sessions"]:
        lines += [f"## {s['session_id']} · arm {s['arm']} · {s['minutes']} min", ""]
        lines += [f"- [ ] {labels[item]} — start mm:ss ____ ; notes ____" for item in s["items"]]
        lines += ["- [ ] Event log rows entered (including sustained successes)", ""]
    lines += ["## Separate supervised segment", "", f"- [ ] {RELOCATION}", "",
              "Capture enough annotated segments for 12 paired scene-level ratings (same scenario item in A and "
              "B), then run `e08 blind`. Score silence or stillness as appropriate where intended.", ""]
    return "\n".join(lines)


def read_event_log(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for n, row in enumerate(rows, 2):
        if row.get("event_type") not in EVENTS:
            raise ValueError(f"{path}:{n}: event_type must be one of {', '.join(EVENTS)}")
        if row.get("arm") not in ("A", "B"):
            raise ValueError(f"{path}:{n}: arm must be A or B")
        try:
            row["count"] = int(row.get("count") or 1)
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: count must be an integer") from exc
        if row["count"] < 0:
            raise ValueError(f"{path}:{n}: count must be >= 0")
    return rows


def event_counts(rows: list[dict]) -> dict:
    counts = {arm: Counter() for arm in ("A", "B")}
    for row in rows:
        counts[row["arm"]][row["event_type"]] += row["count"]
    return {arm: {e: c[e] for e in EVENTS} for arm, c in counts.items()}


def gate_table(report: dict, counts: dict | None, e04: str, e06: str) -> tuple[dict, list[str]]:
    medians = report["candidate_median_scene_scores"]
    absolute = ratings.medians_at_least(report, ratings.DIMENSIONS)
    stale = None if not counts or not any(counts["B"].values()) else counts["B"]["stale_or_conflicting_effect"]
    gates = {"paired_improvement_gate": report["provisional_improvement_gate"],
             "paired_improvement_checks": report["provisional_improvement_checks"],
             "median_all_dimensions_ge_4": all(v["pass"] for v in absolute.values()),
             "median_by_dimension": absolute,
             "e04_interruption_gate_preserved": {"pass": True, "fail": False}.get(e04),
             "e06_timing_gate_preserved": {"pass": True, "fail": False}.get(e06),
             "stale_or_conflicting_effects_zero": None if stale is None else stale == 0,
             "stale_or_conflicting_effects_B": stale}
    gates["all_gates_pass"] = all(gates[k] is True for k in (
        "paired_improvement_gate", "median_all_dimensions_ge_4", "e04_interruption_gate_preserved",
        "e06_timing_gate_preserved", "stale_or_conflicting_effects_zero"))
    lines = ["| Gate | Value | Pass |", "|---|---|---|",
             f"| Paired improvement (kit scorer, provisional) | preferred {report['candidate_preferred_scenes']}/"
             f"{report['non_tied_scenes']} non-tied; naturalness {report['mean_scene_deltas']['naturalness']:+.2f} | "
             f"{gates['paired_improvement_gate']} |",
             f"| Candidate median >= 4 on all four | {medians} | {gates['median_all_dimensions_ge_4']} |",
             f"| E04 interruption gate preserved (operator) | {e04} | {gates['e04_interruption_gate_preserved']} |",
             f"| E06 timing gate preserved (operator) | {e06} | {gates['e06_timing_gate_preserved']} |",
             f"| Stale/conflicting effects admitted (B) = 0 | "
             f"{'no B rows logged' if stale is None else stale} | {gates['stale_or_conflicting_effects_zero']} |",
             f"| All gates | — | {gates['all_gates_pass']} |"]
    return gates, lines


def add_parser(sub) -> None:
    p = sub.add_parser("e08", help="integrated session: plan, event log, blinded ratings, gate table, handoff",
                       description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    s = steps.add_parser("plan", help="randomized AB/BA session order and the operator checklist")
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--register", type=Path, default=register.REGISTER)
    s.add_argument("--runs-root", type=Path)
    s.set_defaults(func=cmd_plan)
    t = steps.add_parser("log-template", help="blank intervention/event log (CSV) with definitions")
    t.add_argument("--out-dir", type=Path, help="existing run directory (e.g. the plan's)")
    t.add_argument("--runs-root", type=Path)
    t.set_defaults(func=cmd_log_template)
    b = steps.add_parser("blind", help="rater sheets + private key for 12 paired scene-level segments")
    b.add_argument("--segments", nargs="+", default=[f"P{i:02d}" for i in range(1, 13)])
    b.add_argument("--raters", nargs="+", default=["rater_a", "rater_b"])
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--runs-root", type=Path)
    b.set_defaults(func=cmd_blind)
    r = steps.add_parser("score", help="gate table from ratings, the event log and operator-entered E04/E06 results")
    r.add_argument("--sheets", type=Path, nargs="+", required=True)
    r.add_argument("--key", type=Path, required=True)
    r.add_argument("--event-log", type=Path, required=True, help="filled event_log.csv")
    r.add_argument("--e04-gate", choices=OPERATOR_GATE, default="unknown", help="E04 interruption gate, as measured")
    r.add_argument("--e06-gate", choices=OPERATOR_GATE, default="unknown", help="E06 timing gate, as measured")
    r.add_argument("--evidence", type=Path, nargs="*", default=[], help="E04/E06 run directories backing those")
    r.add_argument("--runs-root", type=Path)
    r.set_defaults(func=cmd_score)
    h = steps.add_parser("handoff", help="draft FINAL_DESIGN_HANDOFF.md from the register (QUALIFIED entries only)")
    h.add_argument("--register", type=Path, default=register.REGISTER)
    h.add_argument("--runs-root", type=Path)
    h.add_argument("--out-dir", type=Path)
    h.set_defaults(func=cmd_handoff)


def cmd_plan(args) -> int:
    planned = plan(args.seed)
    reg = register.load(args.register)
    candidate = [f"{d['experiment_id']}: {d['selected']}" for d in reg["decisions"]
                 if d["status"] == register.QUALIFIED and d["experiment_id"] not in ("E08", "E09")]
    out = run_dir("E08", "plan", args.runs_root)
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E08", out.name, random_seed=args.seed, frozen_gates=GATES, attended=True,
        notes=[f"set1 {planned['sets'][0]['order']}, set2 {planned['sets'][1]['order']}",
               "plan only: nothing was started"]))
    (out / "plan.json").write_text(json.dumps({**planned, "candidate_components": candidate}, indent=2) + "\n",
                                   encoding="utf-8")
    (out / "CHECKLIST.md").write_text(checklist_md(planned, candidate), encoding="utf-8")
    write_log_template(out)
    mf.finish(manifest_path, "COMPLETED", evidence_paths=sorted(p.name for p in out.iterdir()))
    print((out / "CHECKLIST.md").read_text(encoding="utf-8"))
    print(f"Plan written to {out}")
    return 0


def write_log_template(directory: Path) -> Path:
    path = Path(directory) / "event_log.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(LOG_FIELDS)
    (Path(directory) / "EVENT_LOG.md").write_text(
        "# E08 event log\n\nOne row per observation in `event_log.csv` (" + ", ".join(LOG_FIELDS) + "). "
        "`arm` is A or B; `t_session_s` is seconds from session start; `count` defaults to 1.\n\n"
        + "\n".join(f"- `{k}`: {v}" for k, v in EVENTS.items()) + "\n", encoding="utf-8")
    return path


def cmd_log_template(args) -> int:
    out = args.out_dir or run_dir("E08", "log", args.runs_root)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Event log template: {write_log_template(out)}")
    return 0


def cmd_blind(args) -> int:
    out = run_dir("E08", "blind", args.runs_root)
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E08", out.name, random_seed=args.seed, unique_episode_count=len(args.segments), frozen_gates=GATES,
        notes=["baseline = A (frozen current); candidate = B (qualified combination)", "key is operator-only"]))
    written = ratings.write_plan(out, ratings.plan(args.segments, args.raters, args.seed))
    mf.finish(manifest_path, "COMPLETED", evidence_paths=sorted(str(p.relative_to(out)) for p in written.values()))
    print(f"Key (operator only): {written['key']}\nRater sheets: {out / ratings.SHEETS_DIR}")
    return 0


def cmd_score(args) -> int:
    key = ratings.load_key(args.key)
    rows = ratings.unblind(ratings.load_sheets(args.sheets), key)
    log_rows = read_event_log(args.event_log)
    out = run_dir("E08", "score", args.runs_root)
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E08", out.name, random_seed=key.get("seed"), unique_episode_count=len(key["scenes"]), frozen_gates=GATES,
        hashes={"counterbalance_key": mf.sha256_file(args.key), "event_log": mf.sha256_file(args.event_log)},
        evidence_paths=[str(p) for p in args.evidence]))
    report = ratings.score(rows, out / "ratings.jsonl")
    (out / "rating_score.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    counts = event_counts(log_rows)
    gates, lines = gate_table(report, counts, args.e04_gate, args.e06_gate)
    (out / "gates.json").write_text(json.dumps({**gates, "event_counts": counts}, indent=2) + "\n", encoding="utf-8")
    summary = [*lines, "", "| Event | A | B |", "|---|---|---|",
               *(f"| {e} | {counts['A'][e]} | {counts['B'][e]} |" for e in EVENTS), "",
               "A system that wins ratings but fails ownership/cancellation is not ready for integrated "
               "implementation. A combined failure calls for a replay/ablation, not rejection of every component.",
               "Verdict: left to the operator (record per component with `run.py register set`)."]
    (out / "report.md").write_text(reporting.seed("E08", out.name, "GATE TABLE COMPUTED — verdict pending operator", {
        "Architecture role being tested": "integrated configuration B vs frozen baseline A",
        "Gate values frozen before confirmation": json.dumps(GATES),
        "Independent scene count; repetitions separately": f"{report['scene_count']} segments, "
                                                           f"{report['rating_count']} ratings",
        "Randomization/counterbalance": f"sessions AB/BA per plan; clip X/Y from key seed {key.get('seed')}",
    }, summary), encoding="utf-8")
    mf.finish(manifest_path, "COMPLETED", evidence_paths=sorted(p.name for p in out.iterdir()))
    print("\n".join(lines))
    return 0


def cmd_handoff(args) -> int:
    path = register.handoff(args.register, runs_root=args.runs_root, out_dir=args.out_dir)
    print(f"Draft handoff written to {path}")
    return 0
