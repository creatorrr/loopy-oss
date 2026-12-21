"""E01 · qualify fast reasoning by role (kit/experiments/E01-fast-decisions.md).

Arms are provider specs (see providers.build): rules, qwen@never, openai:gpt-6-luna@none,
openai:gpt-6-luna@low, openai:gpt-5.6-luna@low, jev:jev-1.13.0, cerebras:<model>.
None of them speaks or moves anything. Each arm gets one synthetic probe (its
cold start, recorded once), then all arms are interleaved case by case in a
seeded order at concurrency one. Only each case's ``input`` is sent; gold is
read by the stock kit scorer after every row is written.
"""
from __future__ import annotations

import asyncio
import json
import random
from collections import Counter
from pathlib import Path

from . import manifest as mf
from . import providers
from .events import EventLog
from .paths import FIXTURES, KIT, kit_tool, run_dir

CASES = KIT / "fixtures/decision_cases.jsonl"
GOLD = KIT / "fixtures/gold/decision_gold.jsonl"
GATES = {"useful_by_deadline_min": 0.90, "valid_output_min": 0.98, "critical_stratum_useful_min": 0.80,
         "fast_cue_p95_ms": 350, "attention_p95_ms": 800, "fresh_unique_episodes_min": 60,
         "fresh_abstention_correct_min": 10, "stale_effect_admissions": 0}
SEED = 20260927
STRATA = {"fast_cue": 350, "attention": 800, "grounding": 800}  # fresh-set strata and their deadlines


def load_inputs(path: Path) -> list[dict]:
    """Cases with only the observable input and join keys; refuses leaked fields."""
    common = kit_tool("common")
    cases = list(common.unique(common.read_jsonl(path), "case_id").values())
    for case in cases:
        if set(case["input"]) != {"question", "options", "state"}:
            raise ValueError(f"{case['case_id']}: input must contain only question, options, state")
    return cases


def schedule(case_ids: list[str], arms: list[str], seed: int = SEED) -> list[tuple[str, str]]:
    """Cases in a seeded order; within each case the arms in a seeded rotation.

    Interleaving keeps network drift and cache warmth from favouring one arm.
    """
    rng = random.Random(seed)
    order = list(case_ids)
    rng.shuffle(order)
    plan = []
    for cid in order:
        arm_order = list(arms)
        rng.shuffle(arm_order)
        plan += [(cid, arm) for arm in arm_order]
    return plan


def row_for(run_id: str, adapter: providers.Adapter, spec: str, case_id: str, a: providers.Attempt) -> dict:
    return {"run_id": run_id, "provider": adapter.provider, "model": adapter.model,
            "condition": adapter.condition, "case_id": case_id, "status": a.status, "schema_valid": a.schema_valid,
            "prediction": a.prediction, "t_evidence_ready_ms": round(a.t_evidence_ready_ms, 3),
            "t_request_sent_ms": None if a.t_request_sent_ms is None else round(a.t_request_sent_ms, 3),
            "t_terminal_ms": round(a.t_terminal_ms, 3), "retry_count": 0, "note": a.note[:200],
            "arm": spec, "resolved_model": a.resolved_model, "confidence": a.confidence}


def trace(log: EventLog, row: dict) -> None:
    """The same attempt as event rows, so E00's join check covers E01 too."""
    pid = f"{row['arm']}/{row['case_id']}"
    common = {"episode_id": row["case_id"], "proposal_id": pid}
    log.emit("evidence_ready", t_ms=row["t_evidence_ready_ms"], **common)
    if row["t_request_sent_ms"] is not None:
        log.emit("request_sent", t_ms=row["t_request_sent_ms"], **common)
    if row["status"] == "ok":
        log.emit("decision_ready", t_ms=row["t_terminal_ms"], prediction=row["prediction"], **common)
    else:
        log.emit("decision_terminal", t_ms=row["t_terminal_ms"], status=row["status"], note=row["note"], **common)


async def run(arms: list[str], *, cases_path: Path = CASES, gold_path: Path = GOLD, label: str = "screen",
              split: str | None = None, wait_limit_s: float = 5.0, seed: int = SEED, gap_ms: float = 0.0,
              runs_root: Path | None = None, frozen: Path | None = None, condition_suffix: str = "",
              provider_options: dict | None = None) -> Path:
    cases = load_inputs(cases_path)
    splits = sorted({c.get("split", "unknown") for c in cases})
    split = split or ",".join(splits)
    if split == "confirmation" or "confirmation" in splits:
        check_frozen(frozen, cases_path, gold_path)
    out = run_dir("E01", label, runs_root)
    run_id = out.name
    adapters = {spec: providers.build(spec, **(provider_options or {}).get(spec.split("@")[0].split(":")[0], {}))
                for spec in arms}
    if condition_suffix:
        for adapter in adapters.values():
            adapter.condition = f"{adapter.condition}_{condition_suffix}"
    manifest_path = mf.write(out / "manifest.json", mf.build(
        "E01", run_id, split=split, unique_episode_count=len(cases), repetitions_per_episode=1,
        modality="text", cache_condition="one synthetic probe per arm (cold start), then interleaved warm",
        concurrency=1, retry_policy="no retries (SDK max_retries=0; one terminal row per case)",
        random_seed=seed, prompt_hash=providers.PROMPT_HASH, case_set_hash=mf.sha256_file(cases_path),
        gold_hash=mf.sha256_file(gold_path), frozen_gates=GATES, provider=arms,
        input_data_scope="observable case inputs only; gold read after results by the kit scorer",
        notes=[f"wait_limit_s={wait_limit_s}", f"gap_ms={gap_ms}"]))
    probes, available = {}, []
    for spec, adapter in adapters.items():
        probes[spec] = await adapter.probe()
        probes[spec]["settings"] = adapter.settings()
        if probes[spec].get("availability") == "AVAILABLE":
            available.append(spec)
    (out / "probes.json").write_text(json.dumps(probes, indent=2) + "\n", encoding="utf-8")
    by_id = {c["case_id"]: c for c in cases}
    rows = []
    with EventLog(out / "events.jsonl", run_id) as log:
        for case_id, spec in schedule(list(by_id), available, seed):
            adapter = adapters[spec]
            attempt = await providers.attempt(adapter, by_id[case_id]["input"], wait_limit_s=wait_limit_s)
            row = row_for(run_id, adapter, spec, case_id, attempt)
            rows.append(row)
            trace(log, row)
            if gap_ms:
                await asyncio.sleep(gap_ms / 1000)
    for adapter in adapters.values():
        await adapter.aclose()
    (out / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                       encoding="utf-8")
    blocked = sorted(set(arms) - set(available))
    status = "COMPLETED" if available else "BLOCKED"
    if rows:
        score_and_tabulate(out, cases_path, gold_path, rows, blocked, probes)
    else:
        (out / "report.md").write_text(report_md(None, blocked, probes, run_id), encoding="utf-8")
    mf.finish(manifest_path, status, resolved_model={s: probes[s].get("resolved_model") for s in arms},
              blocked_arms=blocked, evidence_paths=[str(p.name) for p in sorted(out.iterdir())],
              cold_start_ms={s: probes[s].get("probe_ms") for s in arms})
    return out


def score_and_tabulate(out: Path, cases_path: Path, gold_path: Path, rows: list[dict], blocked: list[str],
                       probes: dict) -> dict:
    report = kit_tool("score").score(cases_path, gold_path, out / "results.jsonl")
    kit_tool("common").dump(report, out / "score.json")
    (out / "roles.md").write_text(role_table(report), encoding="utf-8")
    (out / "report.md").write_text(report_md(report, blocked, probes, out.name), encoding="utf-8")
    return report


def role_table(report: dict) -> str:
    """Role-by-arm table. Numbers only; the role verdict stays with the operator."""
    groups = report["groups"]
    rules = next((g for g in groups if g["provider"] == "rules"), None)
    lines = ["# E01 role-by-provider table", "",
             "Computed from score.json. p95 needs ≥20 valid decisions per cell (else `insufficient`). "
             "The verdict column is for the operator after the manual gates in the card.", "",
             "| Arm (provider / model / condition) | Role (deadline) | Useful-by-deadline | Wilson 95% | Valid | "
             "p95 decision ms | Δ useful vs rules | Verdict |", "|---|---|---:|---|---:|---:|---:|---|"]
    for g in groups:
        for deadline, m in g["by_deadline_ms"].items():
            role = {"350": "fast cue (350 ms)", "800": "referent/attention (800 ms)"}.get(deadline, f"{deadline} ms")
            p95 = m["conditional_decision_latency_ms"]["p95"]
            base = None if rules is None else rules["by_deadline_ms"].get(deadline)
            delta = "—" if base is None or g is rules else f"{m['useful_rate'] - base['useful_rate']:+.2f}"
            ci = m["useful_wilson_95"]
            lines.append(f"| {g['provider']} / {g['model']} / {g['condition']} | {role} | {m['useful_rate']:.2f} "
                         f"({m['useful_count']}/{m['planned_cases']}) | "
                         f"{'—' if ci is None else f'{ci[0]:.2f}–{ci[1]:.2f}'} | {m['valid_rate']:.2f} | "
                         f"{'insufficient' if p95 is None else round(p95)} | {delta} | operator |")
    lines += ["", "## Critical strata (useful rate)", "",
              "| Arm | " + " | ".join(sorted({c for g in groups for c in g["by_category"]})) + " |",
              "|---|" + "---:|" * len({c for g in groups for c in g["by_category"]})]
    for g in groups:
        cats = sorted({c for gg in groups for c in gg["by_category"]})
        lines.append(f"| {g['provider']} / {g['condition']} | " + " | ".join(
            f"{g['by_category'][c]['useful_rate']:.2f}" if c in g["by_category"] else "—" for c in cats) + " |")
    return "\n".join(lines) + "\n"


def report_md(report: dict | None, blocked: list[str], probes: dict, run_id: str) -> str:
    template = (KIT / "templates/EXPERIMENT_REPORT.md").read_text(encoding="utf-8")
    text = template.replace("# E__ · Run report", "# E01 · Run report").replace(
        "Status: NOT RUN", f"Status: {'BLOCKED' if report is None else 'RUN — verdict pending operator review'}"
        f"\n\nRun: `{run_id}`")
    summary = ["## Harness summary (computed)", ""]
    for spec, p in probes.items():
        summary.append(f"- `{spec}`: {p.get('availability')} · resolved `{p.get('resolved_model')}` · "
                       f"cold probe {p.get('probe_ms')} ms{' · ' + p['reason'] if p.get('reason') else ''}")
    if blocked:
        summary.append(f"- BLOCKED arms (no rows, not evidence against them): {', '.join(blocked)}")
    if report is not None:
        for g in report["groups"]:
            m, checks = g["metrics"], g["numeric_confirmation_checks"]
            summary.append(f"- {g['provider']} / {g['condition']}: useful {m['useful_count']}/{m['planned_cases']}, "
                           f"valid {m['valid_count']}, timeouts {m['timeout_count']}, correct-but-late "
                           f"{m['correct_but_late_count']}; numeric checks: "
                           + ", ".join(f"{k}={'pass' if v else 'FAIL'}" for k, v in checks.items()))
        summary += ["", "Manual gates still open: fresh representative episodes, no stale-effect admission "
                    "(run E07 admission), same observable evidence, role-specific p95 and benefit over rules. "
                    "See roles.md."]
    return text.replace("## Results", "\n".join(summary) + "\n\n## Results", 1)


def check_frozen(frozen: Path | None, cases_path: Path, gold_path: Path) -> dict:
    """Confirmation runs need hashes frozen before results were seen."""
    if frozen is None:
        raise SystemExit("confirmation split: pass --frozen FILE written by `e01 freeze` before running")
    record = json.loads(Path(frozen).read_text(encoding="utf-8"))
    from .providers.rules import POLICY_HASH
    current = {"case_set_hash": mf.sha256_file(cases_path), "gold_hash": mf.sha256_file(gold_path),
               "prompt_hash": providers.PROMPT_HASH, "rules_policy_hash": POLICY_HASH, "gates": GATES}
    changed = [k for k, v in current.items() if record.get(k) != v]
    if changed:
        raise SystemExit(f"frozen record does not match current {changed}; a change after freezing needs a new "
                         "fresh set, not a quiet re-run")
    return record


def freeze(cases_path: Path, gold_path: Path, out: Path) -> dict:
    from .providers.rules import POLICY_HASH
    problems = validate_fresh(cases_path, gold_path)
    if problems:
        raise SystemExit("fresh set invalid:\n- " + "\n- ".join(problems))
    record = {"case_set_hash": mf.sha256_file(cases_path), "gold_hash": mf.sha256_file(gold_path),
              "prompt_hash": providers.PROMPT_HASH, "rules_policy_hash": POLICY_HASH, "gates": GATES,
              "cases": str(cases_path), "gold": str(gold_path)}
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def validate_fresh(cases_path: Path, gold_path: Path) -> list[str]:
    """Shape checks for the 60-episode confirmation set (card step 3). Returns problems."""
    common = kit_tool("common")
    problems = []
    try:
        cases = common.unique(common.read_jsonl(cases_path), "case_id")
        gold = common.unique(common.read_jsonl(gold_path), "case_id")
        kit_tool("score").validate_cases(cases, gold)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return [str(exc)]
    for cid, case in cases.items():
        if set(case["input"]) != {"question", "options", "state"}:
            problems.append(f"{cid}: input has fields beyond question/options/state")
        blob = json.dumps(case["input"]).lower()
        if "acceptable" in blob or "rationale" in blob or "gold" in blob:
            problems.append(f"{cid}: input mentions gold/rationale")
    per_category = Counter(c["category"] for c in cases.values())
    if len(cases) < GATES["fresh_unique_episodes_min"]:
        problems.append(f"{len(cases)} episodes; need ≥{GATES['fresh_unique_episodes_min']} unique")
    if set(per_category) != set(STRATA) or any(n < 20 for n in per_category.values()):
        problems.append(f"need ≥20 in each of {list(STRATA)} (grounding = ambiguity/staleness/correction); "
                        f"got {dict(per_category)}")
    abstain_correct = sum(1 for cid, c in cases.items()
                          if set(gold[cid]["acceptable_choices"]) & set(c.get("abstain_choices", [])))
    if abstain_correct < GATES["fresh_abstention_correct_min"]:
        problems.append(f"{abstain_correct} cases where abstention/reacquisition is correct; need ≥10")
    problems += [f"{cid}: {c['category']} takes a {STRATA[c['category']]} ms deadline, not {c['deadline_ms']}"
                 for cid, c in cases.items() if c["category"] in STRATA and c["deadline_ms"] != STRATA[c["category"]]]
    texts = Counter(json.dumps(c["input"], sort_keys=True) for c in cases.values())
    problems += [f"duplicate input repeated {n}×: repeated readings are not independent episodes"
                 for n in texts.values() if n > 1]
    return problems


# ----- CLI -----------------------------------------------------------------

def add_parser(sub) -> None:
    p = sub.add_parser("e01", help="fast decision services by role (offline scoring; paid APIs opt-in)",
                       description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    r = steps.add_parser("run", help="probe arms, interleave all cases, score with the kit scorer")
    r.add_argument("--provider", dest="arms", action="append", required=True,
                   help="arm spec, repeatable: rules | qwen@never | openai:gpt-6-luna@none | jev:jev-1.13.0 | "
                        "cerebras:<model>")
    r.add_argument("--cases", type=Path, default=CASES)
    r.add_argument("--gold", type=Path, default=GOLD, help="read only by the scorer, after all rows exist")
    r.add_argument("--label", default="screen")
    r.add_argument("--split", help="override the split label recorded in the manifest")
    r.add_argument("--wait-limit-s", type=float, default=5.0,
                   help="terminal timeout per case; later answers are timeouts, earlier-but-late are correct-late")
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--gap-ms", type=float, default=0.0, help="idle time between requests")
    r.add_argument("--condition-suffix", default="", help="e.g. 'loaded' for the realistic-load repeat")
    r.add_argument("--frozen", type=Path, help="freeze record; required for a confirmation split")
    r.add_argument("--qwen-url", default="http://127.0.0.1:8080")
    r.add_argument("--runs-root", type=Path)
    r.set_defaults(func=_cmd_run)
    s = steps.add_parser("score", help="re-score a results.jsonl with the kit scorer")
    s.add_argument("results", type=Path)
    s.add_argument("--cases", type=Path, default=CASES)
    s.add_argument("--gold", type=Path, default=GOLD)
    s.set_defaults(func=_cmd_score)
    v = steps.add_parser("validate-fresh", help="check a fresh 60-episode set before any run")
    v.add_argument("cases", type=Path)
    v.add_argument("gold", type=Path)
    v.set_defaults(func=_cmd_validate)
    f = steps.add_parser("freeze", help="record case/gold/prompt/policy/gate hashes before confirmation")
    f.add_argument("cases", type=Path)
    f.add_argument("gold", type=Path)
    f.add_argument("--out", type=Path, default=FIXTURES / "e01_frozen.json")
    f.set_defaults(func=_cmd_freeze)


async def _cmd_run(args) -> int:
    options = {"qwen": {"url": args.qwen_url}}
    out = await run(args.arms, cases_path=args.cases, gold_path=args.gold, label=args.label, split=args.split,
                    wait_limit_s=args.wait_limit_s, seed=args.seed, gap_ms=args.gap_ms, runs_root=args.runs_root,
                    frozen=args.frozen, condition_suffix=args.condition_suffix, provider_options=options)
    print(f"E01 run written to {out}")
    if (out / "roles.md").exists():
        print((out / "roles.md").read_text(encoding="utf-8"))
    return 0


def _cmd_score(args) -> int:
    report = kit_tool("score").score(args.cases, args.gold, args.results)
    kit_tool("common").dump(report, args.results.with_name("score.json"))
    (args.results.with_name("roles.md")).write_text(role_table(report), encoding="utf-8")
    print(role_table(report))
    return 0


def _cmd_validate(args) -> int:
    problems = validate_fresh(args.cases, args.gold)
    print(json.dumps({"valid": not problems, "problems": problems}, indent=2, ensure_ascii=False))
    return 1 if problems else 0


def _cmd_freeze(args) -> int:
    record = freeze(args.cases, args.gold, args.out)
    print(json.dumps(record, indent=2))
    return 0
