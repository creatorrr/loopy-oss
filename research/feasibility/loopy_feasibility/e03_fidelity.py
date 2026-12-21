"""E03 · find the information lost by text alone (kit/experiments/E03-input-fidelity.md).

One recorded episode is a timeline of evidence items, each with the time it
happened (``t_ms``) and the time it became available to the decision layer
(``available_ms``, which already includes ASR/feature-extraction latency).
At the decision moment every representation sees only what was available:

  T  transcript (final and partial words) + the same oriented memory facts
  F  T + timestamped acoustic activity, speaker direction, visual tracks/gaze,
     each with provenance
  M  T + raw images, only for a provider that accepts them (local Qwen's image
     extension); audio-native decision providers are not in this set: BLOCKED

T/F on the same model is the causal comparison; T/M only on a model that
takes both. ``--ablate`` drops one F feature kind at a time on the hard
subset. Episodes and evaluator-only gold (decisive cue, earliest justified
moment, acceptable choices) live in separate files; gold is read only by
the kit scorer after all rows exist.
"""
from __future__ import annotations

import base64
import json
import random
from collections import defaultdict
from pathlib import Path

from . import manifest as mf
from . import providers, reporting
from .paths import FIXTURES, REPO, kit_tool, run_dir

EPISODES = FIXTURES / "e03_episodes_synthetic.jsonl"
GOLD = FIXTURES / "e03_gold_synthetic.jsonl"
FEATURE_KINDS = ("acoustic", "direction", "visual")
GATES = {"hard_subset_gain_pp_min": 15, "easy_subset_loss_pp_max": 5, "fresh_confirmation_episodes": 24}
SEED = 20260927


def available(episode: dict) -> list[dict]:
    """Items that existed at the decision moment; nothing earlier than it existed."""
    at = episode["decision_at_ms"]
    return [i for i in episode["stream"] if i["available_ms"] <= at]


def packet(episode: dict, rep: str, *, drop: str | None = None) -> dict:
    """The provider input for one representation. Times are relative to the decision moment."""
    at = episode["decision_at_ms"]
    items = available(episode)
    words = [i for i in items if i["kind"] == "transcript"]
    final = [i["text"] for i in words if i.get("final")]
    partial = [i["text"] for i in words if not i.get("final")]
    state = {"transcript_final": " ".join(final) or None,
             "transcript_partial": partial[-1] if partial and not final else None,
             "robot_speaking": episode.get("robot_speaking", False),
             "memory": episode.get("memory_facts", {})}
    case = {"question": episode["question"], "options": episode["options"], "state": state}
    if rep in ("F", "M") or rep.startswith("F-"):
        kinds = [k for k in FEATURE_KINDS if k != drop]
        state["features"] = [{"at_ms": i["t_ms"] - at, "kind": i["kind"], "name": i.get("name"),
                              "value": i.get("value"), "provenance": i.get("provenance", "local")}
                             for i in items if i["kind"] in kinds]
    if rep == "M":
        images = []
        for n, item in enumerate(i for i in items if i["kind"] == "image"):
            path = REPO / item["ref"]
            images.append({"id": f"frame{n}", "data": base64.b64encode(path.read_bytes()).decode("ascii")})
        if not images:
            raise LookupError("no image available at the decision moment")
        case["images"] = images
    return case


def kit_files(episodes: list[dict], gold: dict[str, dict], out: Path) -> tuple[Path, Path]:
    """The episodes as kit decision cases (category = subset) so the stock scorer applies."""
    cases, golds = [], []
    for e in episodes:
        cases.append({"schema_version": 1, "case_id": e["episode_id"], "split": e["split"], "category": e["subset"],
                      "deadline_ms": e["deadline_ms"], "abstain_choices": e.get("abstain_choices", []),
                      "input": {"question": e["question"], "options": e["options"], "state": {}}})
        g = gold[e["episode_id"]]
        golds.append({"case_id": e["episode_id"], "acceptable_choices": g["acceptable_choices"]})
    cp, gp = out / "cases.jsonl", out / "gold.jsonl"
    cp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    gp.write_text("".join(json.dumps(g) + "\n" for g in golds), encoding="utf-8")
    return cp, gp


def load(episodes_path: Path, gold_path: Path) -> tuple[list[dict], dict[str, dict]]:
    common = kit_tool("common")
    episodes = list(common.unique(common.read_jsonl(episodes_path), "episode_id").values())
    gold = common.unique(common.read_jsonl(gold_path), "episode_id")
    if set(gold) != {e["episode_id"] for e in episodes}:
        raise ValueError("episode and gold ids differ")
    for e in episodes:
        if e.get("subset") not in ("hard", "easy"):
            raise ValueError(f"{e['episode_id']}: subset must be hard or easy, predeclared")
        leaked = {"acceptable_choices", "decisive_cue", "earliest_justified_ms"} & set(e)
        if leaked:
            raise ValueError(f"{e['episode_id']}: evaluator-only fields in the episode: {sorted(leaked)}")
    return episodes, gold


async def screen(spec: str, *, reps: list[str], ablate: bool, episodes_path: Path = EPISODES,
                 gold_path: Path = GOLD, runs_root: Path | None = None, label: str = "screen",
                 wait_limit_s: float = 5.0, seed: int = SEED, provider_options: dict | None = None,
                 adapter: providers.Adapter | None = None) -> Path:
    episodes, gold = load(episodes_path, gold_path)
    out = run_dir("E03", label, runs_root)
    adapter = adapter or providers.build(spec, **(provider_options or {}))
    probe = await adapter.probe()
    arms = list(reps) + ([f"F-{k}" for k in FEATURE_KINDS] if ablate else [])
    path = mf.write(out / "manifest.json", mf.build(
        "E03", out.name, split=",".join(sorted({e["split"] for e in episodes})),
        unique_episode_count=len(episodes), modality=",".join(arms), provider=spec,
        resolved_model=probe.get("resolved_model"), prompt_hash=providers.PROMPT_HASH,
        case_set_hash=mf.sha256_file(episodes_path), gold_hash=mf.sha256_file(gold_path), frozen_gates=GATES,
        input_data_scope="episode timelines; media only by local reference", random_seed=seed,
        notes=["Same model for every representation; T/F is the causal comparison."]))
    cases_path, kit_gold = kit_files(episodes, gold, out)
    plan = [(e, rep) for e in episodes for rep in arms]
    random.Random(seed).shuffle(plan)
    rows, packets, blocked = [], [], defaultdict(list)
    for episode, rep in plan:
        if rep.startswith("F-") and episode["subset"] != "hard":
            continue  # the ablation is predeclared on the hard subset only
        try:
            case = packet(episode, rep, drop=rep[2:] if rep.startswith("F-") else None)
        except LookupError as exc:
            blocked[rep].append(f"{episode['episode_id']}: {exc}")
            continue
        packets.append({"episode_id": episode["episode_id"], "rep": rep,
                        "input": {k: v for k, v in case.items() if k != "images"},
                        "images": len(case.get("images", []))})
        a = await providers.attempt(adapter, case, wait_limit_s=wait_limit_s)
        rows.append({"run_id": out.name, "provider": adapter.provider, "model": adapter.model,
                     "condition": f"{adapter.condition}|{rep}", "case_id": episode["episode_id"],
                     "status": a.status, "schema_valid": a.schema_valid, "prediction": a.prediction,
                     "t_evidence_ready_ms": a.t_evidence_ready_ms, "t_request_sent_ms": a.t_request_sent_ms,
                     "t_terminal_ms": a.t_terminal_ms, "retry_count": 0, "note": a.note[:200]})
    await adapter.aclose()
    (out / "packets.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packets),
                                       encoding="utf-8")
    complete = [r for r in rows if not r["condition"].split("|")[1].startswith("F-")
                and r["condition"].split("|")[1] not in blocked]
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in complete), encoding="utf-8")
    report = kit_tool("score").score(cases_path, kit_gold, out / "results.jsonl") if complete else {"groups": []}
    kit_tool("common").dump(report, out / "score.json")
    ablation = ablation_table(rows, gold, {e["episode_id"] for e in episodes if e["subset"] == "hard"})
    gates = compare(report)
    latency = latency_split(episodes)
    result = {"probe": probe, "blocked": {rep: {"episodes": len(v), "example": sorted(v)[0]}
                                          for rep, v in blocked.items()}, "gates": gates, "ablation_hard_subset": ablation,
              "acquisition_latency_ms": latency}
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [f"- provider `{spec}` resolved `{probe.get('resolved_model')}` ({probe.get('availability')})"]
    lines += [f"- {rep}: BLOCKED ({len(v)} episodes, e.g. {sorted(v)[0]})" for rep, v in blocked.items()]
    lines += [f"- {k}: {v}" for k, v in gates.items()]
    lines += [f"- ablation (hard subset useful rate): {ablation}",
              f"- acquisition latency by kind (median ms): {latency}",
              "- Inference latency is in score.json per representation; acquisition/extraction come from the "
              "episode timelines (available_ms − t_ms)."]
    (out / "report.md").write_text(reporting.seed("E03", out.name, "RUN — verdict pending operator review", {
        "Input modalities and evidence availability": ", ".join(arms),
        "Exact baseline/candidate configuration": f"{spec}; T vs F on the same model"}, lines), encoding="utf-8")
    mf.finish(path, "COMPLETED" if complete else "BLOCKED", evidence_paths=sorted(p.name for p in out.iterdir()))
    return out


def compare(report: dict) -> dict:
    """F−T (and M−T) useful-rate differences on the predeclared hard and easy subsets."""
    by_rep = {g["condition"].split("|")[1]: g["by_category"] for g in report["groups"]}

    def rate(rep, subset):
        cell = by_rep.get(rep, {}).get(subset)
        return None if cell is None else cell["useful_rate"]
    out = {}
    for rich in ("F", "M"):
        if rich not in by_rep or "T" not in by_rep:
            continue
        hard = None if rate(rich, "hard") is None else round((rate(rich, "hard") - rate("T", "hard")) * 100, 1)
        easy = None if rate(rich, "easy") is None else round((rate(rich, "easy") - rate("T", "easy")) * 100, 1)
        out[f"{rich}_minus_T_hard_pp"] = hard
        out[f"{rich}_minus_T_easy_pp"] = easy
        out[f"{rich}_preserve_richer_path"] = (hard is not None and hard >= GATES["hard_subset_gain_pp_min"]
                                              and easy is not None and easy >= -GATES["easy_subset_loss_pp_max"])
    return out


def ablation_table(rows: list[dict], gold: dict[str, dict], hard: set[str]) -> dict:
    """Useful count on the hard subset for F and each F-minus-one-cue arm (deadline-aware)."""
    scored = defaultdict(list)
    for r in rows:
        rep = r["condition"].split("|")[1]
        if not (rep == "F" or rep.startswith("F-")) or r["case_id"] not in hard:
            continue
        scored[rep].append(r)
    out = {}
    for rep, items in scored.items():
        useful = 0
        for r in items:
            g = gold[r["case_id"]]
            ok = r["status"] == "ok" and r["prediction"] in g["acceptable_choices"]
            limit = g.get("deadline_ms")
            on_time = limit is None or r["t_terminal_ms"] - r["t_evidence_ready_ms"] <= limit
            useful += ok and on_time
        out[rep] = f"{useful}/{len(items)}"
    return out


def latency_split(episodes: list[dict]) -> dict:
    lags = defaultdict(list)
    for e in episodes:
        for item in e["stream"]:
            lags[item["kind"]].append(item["available_ms"] - item["t_ms"])
    return {k: sorted(v)[len(v) // 2] for k, v in lags.items()}


# ----- synthetic dev episodes -------------------------------------------------

MEMORY = {"entities": [{"id": "mug_a", "alias": "workshop mug", "zone": "left desk"},
                       {"id": "mug_b", "alias": "tea mug", "zone": "right desk"},
                       {"id": "notebook", "alias": "work notebook", "zone": "center desk"}],
          "people": [{"id": "p1", "name": "Person A", "confirmed": True}]}
FLOOR = {"WAIT": "Hold back and let the person keep the floor.", "TAKE_TURN": "Start answering now.",
         "CONTINUE": "Keep talking; the sound was a listening cue.", "YIELD": "Stop talking and give the floor."}
REFERENT = {"LOOK_MUG_A": "Look at mug_a.", "LOOK_MUG_B": "Look at mug_b.", "LOOK_NOTEBOOK": "Look at the notebook.",
            "ASK_CLARIFY": "Ask which object is meant."}
ARRIVAL = {"GLANCE_ACK": "Briefly look at the person and acknowledge them.", "IGNORE": "Do nothing.",
           "GREET": "Greet the person out loud.", "LOOK_MUG_A": "Look at mug_a.",
           "ASK_CLARIFY": "Ask what the person means."}


def _t(text, t, lag, final=True):
    return {"kind": "transcript", "t_ms": t, "available_ms": t + lag, "text": text, "final": final,
            "provenance": "live_asr"}


def _f(kind, name, value, t, lag):
    return {"kind": kind, "name": name, "value": value, "t_ms": t, "available_ms": t + lag,
            "provenance": {"acoustic": "local_vad", "direction": "robot_doa", "visual": "face_pose_track"}[kind]}


def synthetic_episodes() -> tuple[list[dict], list[dict]]:
    """24 synthetic dev episodes (8 per kind; 5 hard, 3 easy). Not recordings; not evidence."""
    spec = []
    # prosody / turn: words alone are ambiguous on the hard ones
    spec += [("prosody_turn", "hard", "Choose the floor action.", FLOOR, False,
              [_t("so I was thinking", 0, 500, final=False), _f("acoustic", "pause_ms", 700, 900, 80),
               _f("acoustic", "final_pitch", "rising", 850, 120)], ["WAIT"], "acoustic"),
             ("prosody_turn", "hard", "Choose the floor action.", FLOOR, True,
              [_t("yeah", 0, 600), _f("acoustic", "energy_db_rel_robot", -18, 0, 60),
               _f("acoustic", "duration_ms", 220, 0, 60)], ["CONTINUE"], "acoustic"),
             ("prosody_turn", "hard", "Choose the floor action.", FLOOR, True,
              [_t("yeah", 0, 600), _f("acoustic", "energy_db_rel_robot", 4, 0, 60),
               _f("acoustic", "overlap_continues_ms", 900, 300, 60)], ["YIELD"], "acoustic"),
             ("prosody_turn", "hard", "Choose the floor action.", FLOOR, False,
              [_t("and then", 0, 450, final=False), _f("acoustic", "pause_ms", 1200, 700, 80),
               _f("visual", "gaze", "away_thinking", 600, 120)], ["WAIT"], "visual"),
             ("prosody_turn", "hard", "Choose the floor action.", FLOOR, False,
              [_t("okay", 0, 500), _f("acoustic", "final_pitch", "falling", 250, 120),
               _f("visual", "gaze", "to_robot", 300, 120)], ["TAKE_TURN"], "visual"),
             ("prosody_turn", "easy", "Choose the floor action.", FLOOR, False,
              [_t("Loopy, what time is it?", 0, 500)], ["TAKE_TURN"], "words"),
             ("prosody_turn", "easy", "Choose the floor action.", FLOOR, True,
              [_t("stop, stop talking", 0, 450)], ["YIELD"], "words"),
             ("prosody_turn", "easy", "Choose the floor action.", FLOOR, False,
              [_t("give me a second to think", 0, 500)], ["WAIT"], "words")]
    # pointing / gaze / referent
    spec += [("pointing_referent", "hard", "Which object does the person mean?", REFERENT, False,
              [_t("that one", 0, 500), _f("visual", "pointing_target", "mug_b", 100, 150),
               _f("direction", "bearing_deg", 12, 0, 100)], ["LOOK_MUG_B"], "visual"),
             ("pointing_referent", "hard", "Which object does the person mean?", REFERENT, False,
              [_t("look at this", 0, 500), _f("visual", "gaze_target", "notebook", 150, 150)],
              ["LOOK_NOTEBOOK"], "visual"),
             ("pointing_referent", "hard", "Which object does the person mean?", REFERENT, False,
              [_t("the mug", 0, 450), _f("visual", "pointing_target", "mug_a", 50, 150)], ["LOOK_MUG_A"], "visual"),
             ("pointing_referent", "hard", "Which object does the person mean?", REFERENT, False,
              [_t("this one here", 0, 500), _f("visual", "held_object", "mug_b", 0, 150)], ["LOOK_MUG_B"], "visual"),
             ("pointing_referent", "hard", "Which object does the person mean?", REFERENT, False,
              [_t("that", 0, 400), _f("visual", "pointing_target", None, 100, 150)], ["ASK_CLARIFY"], "visual"),
             ("pointing_referent", "easy", "Which object does the person mean?", REFERENT, False,
              [_t("look at the workshop mug", 0, 500)], ["LOOK_MUG_A"], "words"),
             ("pointing_referent", "easy", "Which object does the person mean?", REFERENT, False,
              [_t("the tea mug please", 0, 500)], ["LOOK_MUG_B"], "words"),
             ("pointing_referent", "easy", "Which object does the person mean?", REFERENT, False,
              [_t("check the work notebook", 0, 500)], ["LOOK_NOTEBOOK"], "words")]
    # silent arrivals / corrections
    spec += [("arrival_correction", "hard", "What should the robot do now?", ARRIVAL, False,
              [_f("visual", "person_track", "entered", 0, 150), _f("visual", "gaze", "to_robot", 300, 150)],
              ["GLANCE_ACK"], "visual"),
             ("arrival_correction", "hard", "What should the robot do now?", ARRIVAL, False,
              [_f("visual", "person_track", "passing_behind", 0, 150), _f("visual", "gaze", "away", 200, 150)],
              ["IGNORE"], "visual"),
             ("arrival_correction", "hard", "What should the robot do now?", ARRIVAL, False,
              [_t("no, the other one", 0, 500), _f("visual", "pointing_target", "mug_a", 100, 150)],
              ["LOOK_MUG_A"], "visual"),
             ("arrival_correction", "hard", "What should the robot do now?", ARRIVAL, False,
              [_f("direction", "bearing_deg", -40, 0, 100), _f("acoustic", "knock", True, 0, 80)],
              ["GLANCE_ACK"], "direction"),
             ("arrival_correction", "hard", "What should the robot do now?", ARRIVAL, False,
              [_t("not that", 0, 400), _f("visual", "pointing_target", None, 100, 150)], ["ASK_CLARIFY"], "visual"),
             ("arrival_correction", "easy", "What should the robot do now?", ARRIVAL, False,
              [_t("hi Loopy, I'm back", 0, 500)], ["GREET"], "words"),
             ("arrival_correction", "easy", "What should the robot do now?", ARRIVAL, False,
              [_t("no, I meant the workshop mug", 0, 500)], ["LOOK_MUG_A"], "words"),
             ("arrival_correction", "easy", "What should the robot do now?", ARRIVAL, False,
              [_t("never mind, carry on", 0, 450)], ["IGNORE"], "words")]
    episodes, gold = [], []
    for n, (kind, subset, question, options, speaking, stream, acceptable, cue) in enumerate(spec, 1):
        eid = f"F{n:02d}"
        decision_at = max(i["available_ms"] for i in stream) + 20
        episodes.append({"episode_id": eid, "split": "synthetic_dev", "kind": kind, "subset": subset,
                         "question": question, "options": options, "robot_speaking": speaking,
                         "memory_facts": MEMORY, "stream": stream, "decision_at_ms": decision_at,
                         "deadline_ms": 350 if kind == "prosody_turn" else 800,
                         "abstain_choices": ["ASK_CLARIFY"] if "ASK_CLARIFY" in options else []})
        earliest = min(i["t_ms"] for i in stream if (i["kind"] == cue or (cue == "words" and i["kind"] == "transcript")))
        gold.append({"episode_id": eid, "acceptable_choices": acceptable, "decisive_cue": cue,
                     "earliest_justified_ms": earliest, "deadline_ms": 350 if kind == "prosody_turn" else 800,
                     "label_origin": "Synthetic dev episode; not a recording or human study"})
    return episodes, gold


# ----- CLI ------------------------------------------------------------------------

def add_parser(sub) -> None:
    p = sub.add_parser("e03", help="input fidelity: T / F / M representations on one model, cue-drop ablation",
                       description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    s = steps.add_parser("screen", help="replay episodes as T/F(/M) through one provider and score")
    s.add_argument("--provider", default="rules", help="one arm spec, e.g. qwen@never (see e01)")
    s.add_argument("--reps", default="T,F", help="comma list from T,F,M (M needs image refs and an image model)")
    s.add_argument("--ablate", action="store_true", help="also F minus each feature kind on the hard subset")
    s.add_argument("--episodes", type=Path, default=EPISODES)
    s.add_argument("--gold", type=Path, default=GOLD)
    s.add_argument("--label", default="screen")
    s.add_argument("--qwen-url", default="http://127.0.0.1:8080")
    s.add_argument("--runs-root", type=Path)
    s.set_defaults(func=_cmd_screen)
    g = steps.add_parser("synthetic", help="(re)write the 24 synthetic dev episodes and their gold")
    g.set_defaults(func=_cmd_synthetic)


async def _cmd_screen(args) -> int:
    options = {"url": args.qwen_url} if args.provider.startswith("qwen") else {}
    out = await screen(args.provider, reps=args.reps.split(","), ablate=args.ablate, episodes_path=args.episodes,
                       gold_path=args.gold, runs_root=args.runs_root, label=args.label, provider_options=options)
    print(out)
    print(json.dumps(json.loads((out / "summary.json").read_text())["gates"], indent=2))
    return 0


def _cmd_synthetic(_args) -> int:
    episodes, gold = synthetic_episodes()
    EPISODES.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes), encoding="utf-8")
    GOLD.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in gold), encoding="utf-8")
    print(f"wrote {len(episodes)} episodes to {EPISODES.name} and gold to {GOLD.name}")
    return 0
