"""The decision register (kit templates/decision_register.json) and the final-design handoff draft.

The working copy lives at research/feasibility/decision_register.json and
starts as the kit template: every experiment NOT RUN. ``set`` changes one
entry. Verdicts are the operator's; this module only refuses records that
cannot be true: an unknown status, an evidence path that does not exist, or a
QUALIFIED / DISQUALIFIED entry with no evidence at all (both are claims about
something that was tested). ``all_experiments_not_run`` is recomputed on
every save.

``handoff`` drafts FINAL_DESIGN_HANDOFF.md from the register: the Selected
components table is filled only from QUALIFIED entries, BLOCKED and
INCONCLUSIVE entries are listed as deferred questions (blocked separately
from disproven), and the document stays a draft for the operator to finish.
"""
from __future__ import annotations

import copy
import datetime
import json
import sys
from pathlib import Path

from . import manifest as mf
from .paths import FEASIBILITY, KIT, REPO, run_dir

REGISTER = FEASIBILITY / "decision_register.json"
TEMPLATE = KIT / "templates/decision_register.json"
HANDOFF_TEMPLATE = KIT / "templates/FINAL_DESIGN_HANDOFF.md"
QUALIFIED = "QUALIFIED FOR PROTOTYPE"
STATUSES = ("NOT RUN", QUALIFIED, "DISQUALIFIED FOR ROLE", "INCONCLUSIVE", "BLOCKED")
NEEDS_EVIDENCE = (QUALIFIED, "DISQUALIFIED FOR ROLE")
LIST_FIELDS = ("evidence_paths", "rejected_alternatives", "remaining_uncertainty")
# Handoff table rows -> the register entry whose verdict fills them.
ROLES = (("Sensorimotor loop", "E00"), ("Live speech owner", "E08"),
         ("Fast cue and attention decisions", "E01"), ("Turn-taking and interruption", "E04"),
         ("Expressive skill selection/execution", "E05"), ("Playback/gesture coordination", "E06"),
         ("Orientation and hot memory", "E02"), ("Slow semantic refinement", "E07"),
         ("Optional learned motion", "E09"))


def template() -> dict:
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def load(path: Path = REGISTER) -> dict:
    """The working register; created from the kit template if absent."""
    path = Path(path)
    if not path.exists():
        save(template(), path)
    register = json.loads(path.read_text(encoding="utf-8"))
    problems = validate(register, check_files=False)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return register


def resolve(p: str | Path) -> Path:
    """Evidence paths are stored repo-relative; accept absolute, cwd- or repo-relative input."""
    p = Path(p)
    if p.is_absolute():
        return p
    return p.resolve() if p.exists() else REPO / p


def stored(p: str | Path) -> str:
    full = resolve(p)
    if not full.exists():
        raise ValueError(f"evidence path does not exist: {p}")
    try:
        return full.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(full.resolve())


def validate(register: dict, *, check_files: bool = True) -> list[str]:
    problems = []
    expected = [d["experiment_id"] for d in template()["decisions"]]
    decisions = register.get("decisions")
    if not isinstance(decisions, list) or [d.get("experiment_id") for d in decisions] != expected:
        return [f"decisions must be exactly {', '.join(expected)} in order"]
    for d in decisions:
        eid, status = d["experiment_id"], d.get("status")
        if status not in STATUSES:
            problems.append(f"{eid}: unknown status {status!r}")
        if any(not isinstance(d.get(k), list) for k in LIST_FIELDS):
            problems.append(f"{eid}: {', '.join(LIST_FIELDS)} must be lists")
            continue
        if status in NEEDS_EVIDENCE and not d["evidence_paths"]:
            problems.append(f"{eid}: {status} needs at least one evidence path")
        if status == QUALIFIED and not d.get("selected"):
            problems.append(f"{eid}: {QUALIFIED} needs the selected component (--selected)")
        if check_files:
            problems += [f"{eid}: missing evidence {p}" for p in d["evidence_paths"] if not resolve(p).exists()]
    flag = all(d.get("status") == "NOT RUN" for d in decisions)
    if register.get("all_experiments_not_run") is not flag:
        problems.append(f"all_experiments_not_run must be {str(flag).lower()}")
    return problems


def save(register: dict, path: Path = REGISTER) -> Path:
    register = dict(register)
    register["all_experiments_not_run"] = all(d.get("status") == "NOT RUN" for d in register["decisions"])
    problems = validate(register, check_files=False)
    if problems:
        raise ValueError("; ".join(problems))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(register, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def update(register: dict, eid: str, *, status: str | None = None, selected: str | None = None,
           conditions: str | None = None, evidence=(), rejected=(), uncertainty=(),
           next_action: str | None = None, replace_lists: bool = False) -> dict:
    """A new register with one entry changed. Lists append unless ``replace_lists``."""
    register = copy.deepcopy(register)
    entry = next((d for d in register["decisions"] if d["experiment_id"] == eid), None)
    if entry is None:
        raise ValueError(f"unknown experiment {eid}")
    if status is not None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of: {', '.join(STATUSES)}")
        entry["status"] = status
    for field, value in (("selected", selected), ("conditions", conditions), ("next_action", next_action)):
        if value is not None:
            entry[field] = value or None
    for field, values in (("evidence_paths", [stored(p) for p in evidence]),
                          ("rejected_alternatives", list(rejected)), ("remaining_uncertainty", list(uncertainty))):
        if replace_lists and values:
            entry[field] = []
        entry[field] += [v for v in values if v not in entry[field]]
    register["all_experiments_not_run"] = all(d["status"] == "NOT RUN" for d in register["decisions"])
    problems = validate(register, check_files=False)
    if problems:
        raise ValueError("; ".join(problems))
    return register


def table(register: dict) -> str:
    lines = ["| ID | Decision | Status | Selected | Evidence | Next |", "|---|---|---|---|---|---|"]
    for d in register["decisions"]:
        lines.append(f"| {d['experiment_id']} | {d['decision']} | {d['status']} | {d['selected'] or '—'} | "
                     f"{len(d['evidence_paths'])} | {d['next_action'] or '—'} |")
    return "\n".join(lines)


def _cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def handoff_text(register: dict, source: str = "decision_register.json") -> str:
    """FINAL_DESIGN_HANDOFF.md with only register-backed facts filled; the rest stays for the operator."""
    text = HANDOFF_TEMPLATE.read_text(encoding="utf-8")
    by_id = {d["experiment_id"]: d for d in register["decisions"]}
    e08 = by_id["E08"]["status"]
    today = datetime.date.today().isoformat()
    status = (f"Status: DRAFT ({today}) from `{source}`. E08 is {e08}; "
              + ("an operator must still complete and review every section." if e08 == QUALIFIED
                 else "NOT READY until E08 qualifies a configuration or the blocked branches are recorded."))
    text = text.replace(next(line for line in text.splitlines() if line.startswith("Status:")), status, 1)
    for role, eid in ROLES:
        d = by_id[eid]
        if d["status"] == QUALIFIED:
            chosen = d["selected"] + (f" (conditions: {d['conditions']})" if d["conditions"] else "")
            row = (f"| {role} | {_cell(chosen)} | {eid} {QUALIFIED}: {_cell(', '.join(d['evidence_paths']))} | "
                   f"{_cell('; '.join(d['rejected_alternatives']) or '—')} |")
        else:
            row = f"| {role} | — | not selected ({eid}: {d['status']}) | — |"
        text = text.replace(f"| {role} | — | — | — |", row, 1)
    e03 = by_id["E03"]
    if e03["status"] == QUALIFIED:
        line = "- Observable input fidelity by task; clocks, timestamps and uncertainty:"
        text = text.replace(line, f"{line} {e03['selected']} (E03; {', '.join(e03['evidence_paths'])})", 1)

    def listed(statuses):
        items = [d for d in register["decisions"] if d["status"] in statuses]
        if not items:
            return ["- none"]
        return [f"- {d['experiment_id']} · {d['decision']} — {d['status']}"
                + (f"; uncertainty: {'; '.join(d['remaining_uncertainty'])}" if d["remaining_uncertainty"] else "")
                + (f"; next: {d['next_action']}" if d["next_action"] else "")
                + (f"; evidence: {', '.join(d['evidence_paths'])}" if d["evidence_paths"] else "")
                for d in items]

    deferred = "\n".join([
        "", "### Unavailable artifacts, access or calibration (BLOCKED; not evidence against the idea)",
        *listed(("BLOCKED",)), "", "### Inconclusive (insufficient, ambiguous or confounded evidence)",
        *listed(("INCONCLUSIVE",)), "", "### Disqualified for the tested role (another role may remain feasible)",
        *listed(("DISQUALIFIED FOR ROLE",)), "", "### Not run", *listed(("NOT RUN",)), "",
        "Operator: add dataset and local-rater limitations, and the deployment evidence needed beyond this phase.",
        ""])
    marker = "## Deferred questions\n"
    head, _, tail = text.partition(marker)
    body, sep, rest = tail.partition("\nNo component should")
    return head + marker + body.rstrip("\n") + "\n" + deferred + sep + rest


def handoff(register_path: Path = REGISTER, *, runs_root: Path | None = None, out_dir: Path | None = None) -> Path:
    """Write the draft into ``out_dir`` or a fresh E08 run directory."""
    register = load(register_path)
    out = Path(out_dir) if out_dir else run_dir("E08", "handoff", runs_root)
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "decision_register.snapshot.json"
    snapshot.write_text(json.dumps(register, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path = out / "manifest.json"
    own = not manifest_path.exists()   # never rewrite another run's manifest
    if own:
        mf.write(manifest_path, mf.build("E08", out.name, input_data_scope="decision register only",
                                         notes=["FINAL_DESIGN_HANDOFF draft; no verdict is issued here"]))
    path = out / "FINAL_DESIGN_HANDOFF.md"
    path.write_text(handoff_text(register, f"{snapshot.name} (sha256 {mf.sha256_file(snapshot)[:12]})"),
                    encoding="utf-8")
    if own:
        mf.finish(manifest_path, "COMPLETED", evidence_paths=sorted(p.name for p in out.iterdir()))
    problems = validate(register)
    if problems:
        print("warning: " + "; ".join(problems), file=sys.stderr)
    return path


def add_parser(sub) -> None:
    p = sub.add_parser("register", help="show/update the decision register; draft the final design handoff",
                       description=__doc__)
    p.add_argument("--register", type=Path, default=REGISTER, help="register file (default: %(default)s)")
    steps = p.add_subparsers(dest="step", required=True)
    s = steps.add_parser("show", help="print the register as a table (or JSON)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_show)
    u = steps.add_parser("set", help="change one experiment's entry")
    u.add_argument("experiment", help="E00 .. E09")
    u.add_argument("--status", choices=STATUSES)
    u.add_argument("--selected", help="the selected component/role, as it should appear in the handoff")
    u.add_argument("--conditions", help="operating conditions under which it qualified")
    u.add_argument("--evidence", nargs="+", default=[], metavar="PATH", help="existing evidence files/dirs")
    u.add_argument("--rejected", nargs="+", default=[], metavar="TEXT", help="rejected alternative and why")
    u.add_argument("--uncertainty", nargs="+", default=[], metavar="TEXT", help="remaining uncertainty")
    u.add_argument("--next", dest="next_action", help="next smallest action")
    u.add_argument("--replace-lists", action="store_true", help="replace list fields instead of appending")
    u.set_defaults(func=cmd_set)
    v = steps.add_parser("validate", help="check statuses, evidence rules and that evidence files exist")
    v.set_defaults(func=cmd_validate)
    h = steps.add_parser("handoff", help="draft FINAL_DESIGN_HANDOFF.md from QUALIFIED entries")
    h.add_argument("--runs-root", type=Path)
    h.add_argument("--out-dir", type=Path, help="existing run directory to write into")
    h.set_defaults(func=cmd_handoff)


def cmd_show(args) -> int:
    register = load(args.register)
    print(json.dumps(register, indent=2, ensure_ascii=False) if args.json else table(register))
    for problem in validate(register):
        print(f"warning: {problem}", file=sys.stderr)
    return 0


def cmd_set(args) -> int:
    try:
        register = update(load(args.register), args.experiment, status=args.status, selected=args.selected,
                          conditions=args.conditions, evidence=args.evidence, rejected=args.rejected,
                          uncertainty=args.uncertainty, next_action=args.next_action,
                          replace_lists=args.replace_lists)
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    save(register, args.register)
    print(table(register))
    return 0


def cmd_validate(args) -> int:
    problems = validate(load(args.register))
    print(json.dumps({"valid": not problems, "problems": problems}, indent=2))
    return 1 if problems else 0


def cmd_handoff(args) -> int:
    path = handoff(args.register, runs_root=args.runs_root, out_dir=args.out_dir)
    print(f"Draft handoff written to {path}")
    return 0
