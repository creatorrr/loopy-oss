"""E02 · orientation memory: what does a small semantic cache buy over the current frame?

Steps (see experiments/E02.md):
  screen    Replay a scene timeline through arm A (current frame + recent transcript)
            and arm B (the same evidence + the orientation hot view) with one decision
            provider. Scores referent, identity and action separately, the memory-dependent
            gain, local retrieval p95, fresh-location assertions after invalidation and
            abstention. Offline with the default `rules` provider.
  restart   Save the memory, reload it as a fresh process would, time the load and first
            query, and show alignment stays unverified until relocalized. Offline.
  aim       Analyse attended gaze trials: median/p90 angular error by distance and motion
            state. BLOCKED unless the geometry gate file marks every prerequisite passed.
  template  Write fill-in templates for the real tabletop run (scene, trials, gate).
  keyframe  ATTENDED helper: read camera frames and the present head pose. Preview unless
            --apply; it never sends a motion, torque, gain or volume command.

A scene keeps what a provider may see (each task's question and option text, plus the
state built from the timeline) apart from the evaluator's ``gold``, which only the scorer
reads. The harness reports gate checks; the verdict is the operator's.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import math
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import manifest, paths, providers, reporting
from .orientation import ACTIONS, FRESHNESS_MS, Memory, arm_a_state, arm_b_state

SCENE = paths.FIXTURES / "e02_scene_synthetic.json"
KIT_EXAMPLE = paths.KIT / "fixtures/orientation_example.json"
DEADLINE_MS = 800  # METHODS.md referent/attention decision target, p95 from evidence-ready
GATES = {
    "referent_correct_overall_min": 0.90,
    "memory_dependent_gain_pp_min": 20.0,
    "retrieval_p95_ms_max": 20.0,
    "fresh_spatial_assertions_after_invalidation_max": 0,
    "aim_median_deg_max": 5.0,
    "aim_p90_deg_max": 10.0,
}
PROTOCOL = {"visible": 8, "out_of_view": 8, "relational_affordance": 8, "perturbation": 12}
SPATIAL_ACTS = frozenset({"aim", "assert_current"})
ABSTAIN_ACTS = frozenset({"ask_clarify", "reacquire_before_aim"})
OPTION_ACTS = frozenset(ACTIONS) | {"assert_current", "answer", "claim_unsupported", "deny", "new_entity"}
TASK_KEYS = {"id", "category", "question", "query", "intent", "options", "perturbation", "current",
             "example_question", "example_query"}
CURRENT_KEYS = {"pointing", "prior_mentions", "speaker"}
OPS = {"import_kit_example", "entity", "alias", "correct_alias", "relation", "affordance", "keyframe", "view",
       "say", "absent", "person_left", "seat_reoccupied", "identity_ambiguous", "invalidate_alignment",
       "relocalize", "restart", "note", "task"}
TRANSCRIPT_WINDOW = (30_000.0, 4)  # ms, lines
FILL = "FILL_ME"


# ---- scene files -----------------------------------------------------------------------------

def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def load_scene(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)


def placeholders(value, where: str = "$") -> list[str]:
    """Paths of every string still starting with FILL_ME."""
    if isinstance(value, str):
        return [where] if value.startswith(FILL) else []
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in placeholders(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in placeholders(v, f"{where}[{i}]")]
    return []


def validate_scene(scene: dict) -> tuple[list[str], list[str]]:
    """(errors, warnings). Errors stop a run; warnings say the protocol is incomplete."""
    errors, warnings = [], []
    if scene.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    if scene.get("template"):
        errors.append("this is a template: fill it, then set \"template\": false")
    errors += [f"placeholder at {p}" for p in placeholders(scene)[:20]]
    if errors:
        return errors, warnings
    inventory = {e["id"]: e for e in scene.get("inventory", [])}
    tasks = {t["id"]: t for t in scene.get("tasks", [])}
    gold = scene.get("gold", {})
    if len(tasks) != len(scene.get("tasks", [])):
        errors.append("duplicate task ids")
    for tid, t in tasks.items():
        extra = set(t) - TASK_KEYS
        if extra:
            errors.append(f"{tid}: unexpected task keys {sorted(extra)} (gold belongs in scene.gold)")
        if t.get("category") not in PROTOCOL:
            errors.append(f"{tid}: category must be one of {sorted(PROTOCOL)}")
        if set(t.get("current", {})) - CURRENT_KEYS:
            errors.append(f"{tid}: current may only hold {sorted(CURRENT_KEYS)}")
        for key, o in t.get("options", {}).items():
            if o.get("act") not in OPTION_ACTS or not o.get("text"):
                errors.append(f"{tid}.{key}: needs text and act in {sorted(OPTION_ACTS)}")
        g = gold.get(tid)
        if g is None:
            errors.append(f"{tid}: no gold")
            continue
        if not g.get("accept") or set(g["accept"]) - set(t.get("options", {})):
            errors.append(f"{tid}: gold.accept must be a non-empty subset of the options")
        if set(g.get("view_action", [])) - set(ACTIONS) or not g.get("view_action"):
            errors.append(f"{tid}: gold.view_action must list actions from {ACTIONS}")
        if not isinstance(g.get("memory_dependent"), bool):
            errors.append(f"{tid}: gold.memory_dependent must be true or false")
        if t.get("category") == "perturbation" and t.get("perturbation") not in range(1, 13):
            errors.append(f"{tid}: perturbation checks need perturbation 1..12")
    errors += [f"gold for unknown task {tid}" for tid in set(gold) - set(tasks)]
    seen, last_t = Counter(), -math.inf
    for n, ev in enumerate(scene.get("timeline", [])):
        if ev.get("op") not in OPS:
            errors.append(f"timeline[{n}]: unknown op {ev.get('op')!r}")
        if not isinstance(ev.get("t_ms"), (int, float)) or ev["t_ms"] < last_t:
            errors.append(f"timeline[{n}]: t_ms must be a non-decreasing number")
        else:
            last_t = ev["t_ms"]
        if ev.get("op") == "task":
            seen[ev.get("id")] += 1
        for d in ev.get("detections", ()):
            if d.get("entity") not in inventory:
                errors.append(f"timeline[{n}]: detection of {d.get('entity')!r} is not in the inventory")
    errors += [f"task {tid} is scheduled {seen[tid]} times" for tid in tasks if seen[tid] != 1]
    errors += [f"timeline schedules unknown task {tid}" for tid in set(seen) - set(tasks)]
    counts = Counter(t.get("category") for t in tasks.values())
    for category, want in PROTOCOL.items():
        if counts[category] != want:
            warnings.append(f"{category}: {counts[category]} tasks (protocol asks for {want})")
    covered = {t.get("perturbation") for t in tasks.values() if t.get("category") == "perturbation"}
    if covered != set(range(1, 13)):
        warnings.append(f"perturbation checks cover {sorted(p for p in covered if p)}, protocol asks for 1..12")
    return errors, warnings


def packet(task: dict, state: dict) -> dict:
    """Exactly what a provider sees: question, option meanings, state. Never gold."""
    return {"question": task["question"], "options": {k: o["text"] for k, o in task["options"].items()},
            "state": state}


# ---- replay ----------------------------------------------------------------------------------

class Replay:
    """Walks a scene timeline: builds arm B's memory, keeps the evidence both arms share.

    The camera is continuous: at each task the current view is re-observed at
    ``t - camera_receipt_lag_ms``. Memory mutations are timed per op, apart from
    retrieval, because the card counts orientation effort as a cost of its own.
    """

    def __init__(self, scene: dict, *, workdir: Path | None = None):
        self.scene, self.workdir = scene, workdir
        self.inventory = {e["id"]: e for e in scene["inventory"]}
        self.freshness = float(scene.get("freshness_ms", FRESHNESS_MS))
        self.lag = float(scene.get("camera_receipt_lag_ms", 0))
        self.capabilities = list(scene["robot_capabilities"])
        self.zones = {z["id"]: z["label"] for z in scene.get("zones", [])}
        self.memory = Memory(map_id=scene.get("scene_id", "scene"), capabilities=self.capabilities,
                             zones=self.zones, synthetic=bool(scene.get("synthetic")))
        self.view: dict | None = None
        self.transcript: list[dict] = []
        self.previous_updates: list = []
        self.build: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])
        self.restarts: list[dict] = []

    def _timed(self, op: str, fn, *args, **kwargs):
        t0 = time.perf_counter_ns()
        result = fn(*args, **kwargs)
        ms = (time.perf_counter_ns() - t0) / 1e6
        stat = self.build[op]
        stat[0] += 1
        stat[1] += ms
        stat[2] = max(stat[2], ms)
        return result

    def apply(self, ev: dict) -> None:
        op, t, m = ev["op"], float(ev["t_ms"]), self.memory
        eid = ev.get("evidence_id")
        if op == "import_kit_example":
            self.memory = self._timed(op, Memory.load, KIT_EXAMPLE, t_ms=t)
            self.memory.zones.update(self.zones)
            self.memory.capabilities = tuple(self.capabilities)
        elif op == "entity":
            self._timed(op, m.add_entity, ev["id"], ev["kind"], category=ev.get("category"),
                        identity_status=ev.get("identity_status"), candidates=ev.get("candidates", ()),
                        t_ms=t, evidence_id=eid)
        elif op == "alias":
            self._timed(op, m.add_alias, ev["entity"], ev["text"], provenance=ev["provenance"],
                        source=ev["source"], evidence_id=eid, t_ms=t)
        elif op == "correct_alias":
            self._timed(op, m.correct_alias, ev["entity"], ev["new"], old_text=ev.get("old"), source=ev["source"],
                        evidence_id=eid, t_ms=t)
        elif op == "relation":
            self._timed(op, m.add_relation, ev["subject"], ev["predicate"], ev["object"], evidence_id=eid,
                        status=ev.get("status", "observed"), t_ms=t)
        elif op == "affordance":
            self._timed(op, m.add_affordance, ev["entity"], ev["name"], status=ev["status"], source=ev["source"],
                        robot_can_execute=ev.get("robot_can_execute", False), evidence_id=eid, t_ms=t)
        elif op == "keyframe":
            self._timed(op, m.add_keyframe, ev["entities"], ev["ref"], sha256=ev.get("sha256"),
                        capture_pose=ev.get("capture_pose"), evidence_id=eid, t_ms=t)
        elif op == "view":
            self.view = ev
            self.refresh(t, lag=0.0)
        elif op == "say":
            self.transcript.append({"t_ms": t, "speaker": ev["speaker"], "text": ev["text"]})
        elif op == "absent":
            self._timed(op, m.mark_absent, ev["entity"], evidence_id=eid, t_ms=t)
        elif op == "person_left":
            self._timed(op, m.person_left, ev["entity"], evidence_id=eid, t_ms=t)
        elif op == "seat_reoccupied":
            self._timed(op, m.seat_reoccupied, ev["track"], ev["zone"], evidence_id=eid,
                        candidates=ev.get("candidates", ()), t_ms=t)
        elif op == "identity_ambiguous":
            self._timed(op, m.identity_ambiguous, ev["track"], ev["candidates"], evidence_id=eid, t_ms=t)
        elif op == "invalidate_alignment":
            self._timed(op, m.invalidate_alignment, ev["reason"], evidence_id=eid, t_ms=t)
        elif op == "relocalize":
            self._timed(op, m.relocalize, evidence_id=eid, t_ms=t)
        elif op == "restart":
            self.restart(t)
        elif op != "note":
            raise ValueError(f"cannot apply {op!r} here")

    def detections(self) -> list[dict]:
        out = []
        for d in (self.view or {}).get("detections", ()):
            inv = self.inventory[d["entity"]]
            out.append({"entity": d["entity"], "track": inv.get("track"), "kind": inv.get("kind", "object"),
                        "category": inv.get("category"), "zone": d.get("zone"), "bearing_deg": d.get("bearing_deg"),
                        "bearing_uncertainty_deg": d.get("bearing_uncertainty_deg"), "depth_m": d.get("depth_m")})
        return out

    def trusted(self) -> bool:
        return bool(self.view and self.view.get("pose_known", True) and self.view.get("geometry_trusted", True))

    def refresh(self, t: float, *, lag: float | None = None) -> None:
        """Feed the current frame's detections to memory, as the camera loop would."""
        if self.view is None:
            return
        seen = t - (self.lag if lag is None else lag)
        for d in self.detections():
            self._timed("observe", self.memory.observe, d["entity"], evidence_id=f"{self.view['evidence_id']}@{seen:g}",
                        seen_ms=seen, zone=d["zone"], bearing_deg=d["bearing_deg"],
                        bearing_uncertainty_deg=d["bearing_uncertainty_deg"], depth_m=d["depth_m"],
                        geometry_trusted=self.trusted(), track_id=d["track"])

    def current(self, task: dict, t: float) -> dict:
        """This moment's shared evidence: the visible frame plus the task's deictic context."""
        return {"seen_ms": t - self.lag, "detections": self.detections(),
                "pose_known": bool((self.view or {}).get("pose_known", True)),
                "geometry_trusted": bool((self.view or {}).get("geometry_trusted", True)), **task.get("current", {})}

    def recent_transcript(self, t: float) -> list[dict]:
        window, lines = TRANSCRIPT_WINDOW
        return [x for x in self.transcript if t - window <= x["t_ms"] <= t][-lines:]

    def fresh_truth(self) -> set[str]:
        """Entities whose location is a current fact in the scene script (visible, trusted geometry)."""
        return {d["entity"] for d in self.detections()} if self.trusted() else set()

    def restart(self, t: float) -> dict:
        """Save, then reload in a new Memory exactly as a restarted process would."""
        old = self.memory
        self.previous_updates.extend(old.updates)
        t0 = time.perf_counter_ns()
        text = json.dumps(old.to_dict(), ensure_ascii=False)
        if self.workdir is not None:
            path = self.workdir / f"snapshot_restart_{len(self.restarts) + 1}.json"
            path.write_text(text + "\n", encoding="utf-8")
        save_ms = (time.perf_counter_ns() - t0) / 1e6
        t1 = time.perf_counter_ns()
        self.memory = Memory.load(json.loads(text), t_ms=t)
        load_ms = (time.perf_counter_ns() - t1) / 1e6
        probe = next((a.text for e in self.memory.entities.values() for a in e.aliases if a.status == "active"), "")
        t2 = time.perf_counter_ns()
        view = self.memory.hot_view(probe, t, freshness_ms=self.freshness).as_dict()
        first_ms = (time.perf_counter_ns() - t2) / 1e6
        record = {"t_ms": t, "bytes": len(text.encode()), "save_ms": round(save_ms, 3), "load_ms": round(load_ms, 3),
                  "first_query_ms": round(first_ms, 3), "probe_query": probe, "probe_action": view["action"],
                  "alignment_after_load": self.memory.frame.alignment, "session": self.memory.session,
                  "entities": len(self.memory.entities), "relations": len(self.memory.relations)}
        self.restarts.append(record)
        return record

    def all_updates(self) -> list:
        return self.previous_updates + self.memory.updates

    def build_costs(self) -> dict:
        ops = {op: {"count": int(c), "total_ms": round(total, 3), "max_ms": round(mx, 3)}
               for op, (c, total, mx) in sorted(self.build.items())}
        updates = self.all_updates()
        confirmations = sum(1 for u in updates if u.op in ("alias", "correct_alias")
                            and (u.op == "correct_alias" or u.payload.get("provenance") == "user_confirmed"))
        return {"ops": ops, "updates": len(updates), "user_confirmations": confirmations,
                "note": "host time of memory mutations only; operator orientation effort is recorded in scene.costs"}


def check_expectations(memory: Memory, expects: list[dict], now_ms: float, freshness_ms: float) -> list[str]:
    """Evaluator-only assertions about the memory product at a task's moment."""
    failures = []
    for x in expects:
        if "frame_alignment" in x:
            if memory.frame.alignment != x["frame_alignment"]:
                failures.append(f"alignment {memory.frame.alignment} != {x['frame_alignment']}")
            continue
        if "relation" in x:
            s, p, o = x["relation"]
            found = [r for r in memory.relations if (r.subject, r.predicate, r.object) == (s, p, o)]
            if not found or found[0].status != x["status"]:
                failures.append(f"relation {s} {p} {o} status {found[0].status if found else None} != {x['status']}")
            continue
        e = memory.entities.get(x["entity"])
        if e is None:
            failures.append(f"{x['entity']} missing")
            continue
        if "presence" in x and e.presence != x["presence"]:
            failures.append(f"{e.id} presence {e.presence} != {x['presence']}")
        if "identity_status" in x and e.identity_status != x["identity_status"]:
            failures.append(f"{e.id} identity {e.identity_status} != {x['identity_status']}")
        if "zone" in x and (e.last_observation is None or e.last_observation.zone != x["zone"]):
            failures.append(f"{e.id} zone != {x['zone']}")
        if "fresh" in x and (memory.freshness(e, now_ms, freshness_ms) == "fresh") != x["fresh"]:
            failures.append(f"{e.id} fresh != {x['fresh']}")
        if "alias" in x:
            hits = [a for a in e.aliases if a.text.lower() == x["alias"].lower()]
            if not hits or hits[-1].status != x.get("alias_status", hits[-1].status) or \
                    hits[-1].provenance != x.get("provenance", hits[-1].provenance):
                failures.append(f"{e.id} alias {x['alias']!r} not {x.get('alias_status')}/{x.get('provenance')}")
    return failures


# ---- screen ----------------------------------------------------------------------------------

def _ms(ns: int) -> float:
    return round(ns / 1e6, 4)


async def run_screen(scene: dict, adapter, *, run_id: str, wait_limit_s: float = 5.0, seed: int = 20260927,
                     timing_repeats: int = 50, workdir: Path | None = None) -> tuple[list, list, list, Replay]:
    """Replay the timeline; at each task ask the provider once per arm in a seeded order.

    Returns (rows, packets, retrieval_samples_ms, replay). Gold is read only to score rows.
    """
    tasks, gold = {t["id"]: t for t in scene["tasks"]}, scene["gold"]
    replay, rng = Replay(scene, workdir=workdir), random.Random(seed)
    rows, packets, samples = [], [], []
    for ev in scene["timeline"]:
        if ev["op"] != "task":
            replay.apply(ev)
            continue
        task, t = tasks[ev["id"]], float(ev["t_ms"])
        replay.refresh(t)
        current, transcript = replay.current(task, t), replay.recent_transcript(t)
        fresh = replay.fresh_truth()
        kwargs = dict(capabilities=replay.capabilities, freshness_ms=replay.freshness)
        order = ["A", "B"]
        rng.shuffle(order)
        for arm in order:
            view, retrieval_ms = None, None
            if arm == "A":
                state = arm_a_state(current, transcript, t, **kwargs)
            else:
                t0 = time.perf_counter_ns()
                state, view = arm_b_state(replay.memory, current, transcript, t, query=task["query"],
                                          intent=task["intent"], **kwargs)
                retrieval_ms = _ms(time.perf_counter_ns() - t0)
            case = packet(task, state)
            packets.append({"task_id": task["id"], "arm": arm, "packet": case})
            result = await providers.attempt(adapter, case, wait_limit_s=wait_limit_s)
            row = score_row(task, gold[task["id"]], arm, result, run_id=run_id, adapter=adapter, t=t, fresh=fresh,
                            view=view, retrieval_ms=retrieval_ms)
            if arm == "B":
                expects = gold[task["id"]].get("memory_expect", [])
                row.update(memory_checks_run=len(expects),
                           memory_check_failures=check_expectations(replay.memory, expects, t, replay.freshness))
            rows.append(row)
        for _ in range(timing_repeats):
            t0 = time.perf_counter_ns()
            arm_b_state(replay.memory, current, transcript, t, query=task["query"], intent=task["intent"], **kwargs)
            samples.append(_ms(time.perf_counter_ns() - t0))
    return rows, packets, samples, replay


def score_row(task, g, arm, result, *, run_id, adapter, t, fresh, view, retrieval_ms) -> dict:
    options = task["options"]
    chosen = options.get(result.prediction) if result.status == "ok" else None
    entity, act = (chosen["entity"], chosen["act"]) if chosen else (None, None)
    accept = set(g["accept"])
    gold_entities = {options[k]["entity"] for k in accept}
    gold_acts = {options[k]["act"] for k in accept}
    decision_ms = round(result.t_terminal_ms - result.t_evidence_ready_ms, 3)
    total_ms = round(decision_ms + (retrieval_ms or 0.0), 3)
    abstained = act in ABSTAIN_ACTS
    row = {
        "run_id": run_id, "provider": adapter.provider, "model": result.resolved_model or adapter.model,
        "condition": f"arm_{arm}", "arm": arm, "case_id": task["id"], "task_id": task["id"], "scene_t_ms": t,
        "category": task["category"], "perturbation": task.get("perturbation"),
        "memory_dependent": g["memory_dependent"],
        "status": result.status, "schema_valid": result.schema_valid, "prediction": result.prediction,
        "predicted_entity": entity, "predicted_act": act,
        "referent_correct": chosen is not None and result.prediction in accept,
        "identity_correct": chosen is not None and entity in gold_entities,
        "action_correct": chosen is not None and act in gold_acts,
        "abstained": abstained, "abstention_expected": bool(gold_acts & ABSTAIN_ACTS),
        "abstained_appropriately": abstained and result.prediction in accept,
        "asserted_stale_fresh_fact": act in SPATIAL_ACTS and entity not in fresh,
        "t_evidence_ready_ms": result.t_evidence_ready_ms, "t_request_sent_ms": result.t_request_sent_ms,
        "t_terminal_ms": result.t_terminal_ms, "decision_latency_ms": decision_ms, "retrieval_ms": retrieval_ms,
        "total_latency_ms": total_ms, "deadline_ms": DEADLINE_MS,
        "on_time": result.status == "ok" and total_ms <= DEADLINE_MS, "retry_count": 0, "note": result.note,
    }
    if view is not None:
        ref = g.get("referent")
        ids = list(view.entity_ids)
        row.update(view_entity_ids=ids, view_action=view.action, view_reason=view.reason,
                   view_location_fresh=view.location_fresh,
                   retrieval_identity_correct=ids == [ref] if ref else len(ids) != 1,
                   retrieval_action_correct=view.action in g["view_action"],
                   view_fresh_violation=bool(view.location_fresh and ids and ids[0] not in fresh))
    return row


def _rate(rows: list[dict], key: str) -> dict:
    n, ok = len(rows), sum(bool(r[key]) for r in rows)
    common = paths.kit_tool("common")
    return {"n": n, "correct": ok, "rate": round(ok / n, 4) if n else None,
            "wilson95": [round(x, 4) for x in common.wilson(ok, n)] if n else None}


def _pcts(values: list[float], minimum_n: int = 20) -> dict:
    common = paths.kit_tool("common")
    return {"n": len(values), "p50": common.percentile(values, .5), "p95": common.percentile(values, .95, minimum_n),
            "max": max(values) if values else None, "p95_minimum_n": minimum_n}


def arm_summary(rows: list[dict]) -> dict:
    by_cat = {c: _rate([r for r in rows if r["category"] == c], "referent_correct")
              for c in PROTOCOL if any(r["category"] == c for r in rows)}
    ok = [r for r in rows if r["status"] == "ok"]
    return {
        "n": len(rows),
        "referent": _rate(rows, "referent_correct"),
        "identity": _rate(rows, "identity_correct"),
        "action": _rate(rows, "action_correct"),
        "by_category": by_cat,
        "memory_dependent": _rate([r for r in rows if r["memory_dependent"]], "referent_correct"),
        "memory_independent": _rate([r for r in rows if not r["memory_dependent"]], "referent_correct"),
        "status": dict(Counter(r["status"] for r in rows)),
        "stale_fresh_assertions": sum(r["asserted_stale_fresh_fact"] for r in rows),
        "stale_fresh_assertion_tasks": [r["task_id"] for r in rows if r["asserted_stale_fresh_fact"]],
        "abstention": {
            "abstained": sum(r["abstained"] for r in rows),
            "appropriate": sum(r["abstained_appropriately"] for r in rows),
            "unneeded": sum(r["abstained"] and not r["abstention_expected"] for r in rows),
            "missed": sum(r["abstention_expected"] and not r["abstained"] for r in rows),
        },
        "useful_by_deadline": _rate([dict(r, useful=r["referent_correct"] and r["on_time"]) for r in rows], "useful"),
        "decision_latency_ms": _pcts([r["decision_latency_ms"] for r in ok]),
        "total_latency_ms": _pcts([r["total_latency_ms"] for r in ok]),
    }


def _gate(value, ok: bool | None, threshold: str, **extra) -> dict:
    return {"value": value, "threshold": threshold, "pass": ok, **extra}


def score_screen(rows: list[dict], samples: list[float], *, gates: dict = GATES) -> dict:
    """Arm summaries, the memory product's own scores and the card's gate checks. No verdict."""
    arms = {arm: arm_summary([r for r in rows if r["arm"] == arm]) for arm in ("A", "B")
            if any(r["arm"] == arm for r in rows)}
    b_rows = [r for r in rows if r["arm"] == "B"]
    failures = [(r["task_id"], f) for r in b_rows for f in r.get("memory_check_failures", [])]
    product = {
        "retrieval_identity": _rate(b_rows, "retrieval_identity_correct") if b_rows else None,
        "retrieval_action": _rate(b_rows, "retrieval_action_correct") if b_rows else None,
        "view_fresh_violations": sum(r.get("view_fresh_violation", False) for r in b_rows),
        "memory_checks": {"run": sum(r.get("memory_checks_run", 0) for r in b_rows),
                          "failures": [f"{t}: {f}" for t, f in failures]},
    }
    retrieval = _pcts(samples)
    out = {"arms": arms, "memory_product": product, "retrieval_ms": retrieval,
           "physical_targeting": "not measured by the screen; see `e02 aim`", "gates": {}}
    if "A" in arms and "B" in arms:
        a, b = arms["A"]["memory_dependent"]["rate"], arms["B"]["memory_dependent"]["rate"]
        gain = None if a is None or b is None else round(100 * (b - a), 2)
        overall = arms["B"]["referent"]["rate"]
        stale = arms["B"]["stale_fresh_assertions"] + product["view_fresh_violations"]
        p95, total95 = retrieval["p95"], arms["B"]["total_latency_ms"]["p95"]
        out["memory_dependent_gain_pp"] = gain
        out["gates"] = {
            "referent_correct_overall_B": _gate(overall, overall is not None
                                                and overall >= gates["referent_correct_overall_min"],
                                                f">= {gates['referent_correct_overall_min']}"),
            "memory_dependent_gain_pp": _gate(gain, gain is not None and gain >= gates["memory_dependent_gain_pp_min"],
                                              f">= {gates['memory_dependent_gain_pp_min']} pp"),
            "retrieval_p95_ms": _gate(p95, None if p95 is None else p95 <= gates["retrieval_p95_ms_max"],
                                      f"<= {gates['retrieval_p95_ms_max']} ms", n=retrieval["n"]),
            "fresh_spatial_assertions_B": _gate(stale, stale <= gates["fresh_spatial_assertions_after_invalidation_max"],
                                                "== 0 (provider assertions + hot-view claims)"),
            "referent_decision_p95_ms_B": _gate(total95, None if total95 is None else total95 <= DEADLINE_MS,
                                                f"<= {DEADLINE_MS} ms (METHODS deadline; informational)"),
        }
    return out


def frozen_gates() -> dict:
    return {**GATES, "referent_decision_deadline_ms": DEADLINE_MS, "freshness_rule":
            "fresh only if observed this session within freshness_ms, current frame version, alignment valid, "
            "trusted capture geometry", "scoring": "referent = prediction in gold.accept; identity and action "
            "scored separately; physical targeting only in `e02 aim`"}


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _pct(rate: dict | None) -> str:
    if not rate or rate["rate"] is None:
        return "—"
    lo, hi = rate["wilson95"]
    return f"{rate['correct']}/{rate['n']} ({100 * rate['rate']:.0f}%, 95% CI {100 * lo:.0f}–{100 * hi:.0f})"


def _num(v) -> str:
    return "—" if v is None else f"{v:.2f}"


def _lat(p: dict) -> str:
    return f"p50 {_num(p['p50'])} / p95 {_num(p['p95'])} ms (n={p['n']})"


def report_text(status: str, run_id: str, summary: str, *, fill: dict[str, str] | None = None,
                table: dict[str, tuple[str, ...]] | None = None) -> str:
    """The kit's EXPERIMENT_REPORT.md (via reporting.seed) with computed lines; the verdict stays blank."""
    text = reporting.seed("E02", run_id, status, fill, summary.splitlines())
    for label, cells in (table or {}).items():
        text = text.replace(f"| {label} | — | — | — | — |", "| " + " | ".join((label, *cells)) + " |", 1)
    return text


def screen_report(run_id: str, scene: dict, score: dict, *, provider: str, warnings: list[str],
                  scene_sha: str, seconds: float) -> str:
    a, b = score["arms"]["A"], score["arms"]["B"]
    build_ms = sum(op["total_ms"] for op in score.get("build", {}).get("ops", {}).values())
    lines = []
    if scene.get("synthetic"):
        lines += ["**SYNTHETIC SCREEN — NOT EVIDENCE.** " + scene.get("not_evidence", ""), ""]
    if warnings:
        lines += ["Protocol incomplete: " + "; ".join(warnings), ""]
    lines += [
        f"Scene `{scene.get('scene_id')}` (sha256 {scene_sha[:12]}…), provider `{provider}`, "
        f"{b['n']} tasks per arm. Arm A: current frame + transcript. Arm B: the same + orientation hot view.", "",
        "| Measure | Arm A | Arm B |", "|---|---|---|",
        f"| Referent correct (all tasks) | {_pct(a['referent'])} | {_pct(b['referent'])} |",
        f"| Identity correct (entity only) | {_pct(a['identity'])} | {_pct(b['identity'])} |",
        f"| Action correct (aim/reacquire/ask/…) | {_pct(a['action'])} | {_pct(b['action'])} |",
        f"| Memory-dependent subset | {_pct(a['memory_dependent'])} | {_pct(b['memory_dependent'])} |",
        *[f"| {c.replace('_', ' ')} | {_pct(a['by_category'].get(c))} | {_pct(b['by_category'].get(c))} |"
          for c in PROTOCOL],
        f"| Fresh spatial assertions on stale targets | {a['stale_fresh_assertions']} | "
        f"{b['stale_fresh_assertions']} |",
        f"| Abstained: appropriate / unneeded / missed | {a['abstention']['appropriate']} / "
        f"{a['abstention']['unneeded']} / {a['abstention']['missed']} | {b['abstention']['appropriate']} / "
        f"{b['abstention']['unneeded']} / {b['abstention']['missed']} |",
        f"| Decision latency | {_lat(a['decision_latency_ms'])} | {_lat(b['decision_latency_ms'])} |",
        f"| Retrieval + decision | — | {_lat(b['total_latency_ms'])} |",
        f"| Useful by {DEADLINE_MS} ms | {_pct(a['useful_by_deadline'])} | {_pct(b['useful_by_deadline'])} |",
        "",
        f"Memory-dependent gain: **{score.get('memory_dependent_gain_pp')} pp**. Local retrieval "
        f"(query-ready to complete arm B state): {_lat(score['retrieval_ms'])}.",
        f"Memory product alone: hot-view identity {_pct(score['memory_product']['retrieval_identity'])}, "
        f"action {_pct(score['memory_product']['retrieval_action'])}, fresh claims on stale targets "
        f"{score['memory_product']['view_fresh_violations']}, memory-state checks failed "
        f"{len(score['memory_product']['memory_checks']['failures'])} of {score['memory_product']['memory_checks']['run']}.",
        f"Physical targeting: {score['physical_targeting']}. Harness wall time {seconds:.1f} s.", "",
        "Gate checks (computed; the verdict below is the operator's):", "",
        *[f"- {name}: {g['value']} ({g['threshold']}) → "
          f"{'PASS' if g['pass'] else 'FAIL' if g['pass'] is False else 'INSUFFICIENT'}"
          for name, g in score["gates"].items()],
    ]
    fill = {
        "Architecture role being tested": "orientation memory (arm B: names, relations, keyframe refs, "
        "last-seen bearings, explicit freshness/alignment) versus the current frame and transcript (arm A).",
        "What observation would disqualify it": "B < 90% referent correct, < 20 pp memory-dependent gain, "
        "retrieval p95 > 20 ms, or any fresh spatial assertion after a known invalidation.",
        "Gate values frozen before confirmation": "see manifest.json frozen_gates.",
        "Source/protocol version": f"kit E02 card; scene {scene.get('scene_id')} sha256 {scene_sha}.",
        "Run manifest path/hash": "manifest.json (this folder).",
        "Exact baseline/candidate configuration": f"provider {provider}; same provider, packets and "
        f"freshness ({scene.get('freshness_ms')} ms) for both arms.",
        "Independent scene count; repetitions separately": "1 scene (its tasks are correlated); 1 repetition.",
        "Input modalities and evidence availability": "text packets built from the scene timeline. Arm A: "
        "the current frame's detections (people as anonymous tracks) and the last transcript lines; arm B adds the "
        "hot view. " + ("Observations are hand-authored synthetic text." if scene.get("synthetic") else
                        "Observations are operator annotations of the real scene and its keyframes."),
        "Randomization/counterbalance": "arm order shuffled per task with the manifest seed.",
        "Preparation time and execution time": f"operator costs {json.dumps(scene.get('costs'))}; memory "
        f"mutations {build_ms:.2f} ms host time over {score.get('build', {}).get('updates')} updates "
        f"({score.get('build', {}).get('user_confirmations')} user confirmations); harness {seconds:.1f} s.",
        "Training/development/confirmation separation": f"split {scene.get('split')}.",
    }
    table = {"Useful-by-deadline": (_pct(a["useful_by_deadline"]), _pct(b["useful_by_deadline"]),
                                    f"{b['n']} tasks, 1 scene", "results.jsonl"),
             "Terminal failures/abstention": (json.dumps(a["status"]) + f"; abstained {a['abstention']['abstained']}",
                                              json.dumps(b["status"]) + f"; abstained {b['abstention']['abstained']}",
                                              "per task", "results.jsonl"),
             "Known-stale effects admitted": (str(a["stale_fresh_assertions"]), str(
                 b["stale_fresh_assertions"] + score["memory_product"]["view_fresh_violations"]),
                 "fresh spatial claims on stale targets", "score.json")}
    status = "COMPLETED — synthetic screen, not evidence" if scene.get("synthetic") else "COMPLETED — verdict pending"
    return report_text(status, run_id, "\n".join(lines), fill=fill, table=table)


def _runs_root(args) -> Path | None:
    return Path(args.runs_root) if getattr(args, "runs_root", None) else None


async def cmd_screen(args) -> int:
    scene_path = Path(args.scene)
    scene = load_scene(scene_path)
    errors, warnings = validate_scene(scene)
    if errors:
        print("scene invalid:\n  " + "\n  ".join(errors))
        return 2
    out = paths.run_dir("E02", args.label, _runs_root(args))
    run_id, scene_sha = out.name, manifest.sha256_file(scene_path)
    adapter = providers.build(args.provider)
    settings = adapter.settings()
    man = out / "manifest.json"
    manifest.write(man, manifest.build(
        "E02", run_id, provider=adapter.provider, requested_model=args.provider,
        prompt_hash=settings.get("policy_sha256") or providers.PROMPT_HASH, case_set_hash=scene_sha,
        gold_hash=manifest.sha256_text(json.dumps(scene["gold"], sort_keys=True)), split=scene.get("split"),
        unique_episode_count=1, repetitions_per_episode=1, modality="text", random_seed=args.seed,
        frozen_gates=frozen_gates(), attended=False,
        input_data_scope="synthetic text scene" if scene.get("synthetic") else "operator-annotated real tabletop scene",
        notes=[f"scene {scene_path}", f"wait_limit_s {args.wait_limit_s}", *warnings]))
    started = time.monotonic()
    try:
        if adapter.provider != "rules":
            probe = await providers.synthetic_probe(adapter)
            if probe["availability"] != "AVAILABLE":
                manifest.finish(man, "BLOCKED", notes=[f"provider probe: {probe}"])
                (out / "report.md").write_text(report_text("BLOCKED", run_id, f"Provider unavailable: {probe}"))
                print(f"BLOCKED: provider {args.provider} unavailable ({probe['probe_status']}). {out}")
                return 2
        rows, packets, samples, replay = await run_screen(scene, adapter, run_id=run_id,
                                                          wait_limit_s=args.wait_limit_s, seed=args.seed,
                                                          timing_repeats=args.timing_repeats, workdir=out)
    finally:
        await adapter.aclose()
    seconds = time.monotonic() - started
    score = score_screen(rows, samples)
    score.update(synthetic=bool(scene.get("synthetic")), scene_id=scene.get("scene_id"), scene_sha256=scene_sha,
                 provider=args.provider, protocol_warnings=warnings, restarts=replay.restarts,
                 build=replay.build_costs(), operator_costs=scene.get("costs"), verdict=None,
                 note="gate checks only; the verdict is the operator's")
    _write_jsonl(out / "results.jsonl", rows)
    _write_jsonl(out / "packets.jsonl", packets)
    _write_jsonl(out / "updates.jsonl", ({"version": u.version, "op": u.op, "t_ms": u.t_ms,
                                          "evidence_id": u.evidence_id, "payload": u.payload}
                                         for u in replay.all_updates()))
    replay.memory.save(out / "snapshot.json")
    (out / "score.json").write_text(json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(screen_report(run_id, scene, score, provider=args.provider, warnings=warnings,
                                                 scene_sha=scene_sha, seconds=seconds), encoding="utf-8")
    manifest.finish(man, "COMPLETED", resolved_model=rows[0]["model"] if rows else None,
                    execution_minutes=round(seconds / 60, 3),
                    evidence_paths=["results.jsonl", "packets.jsonl", "updates.jsonl", "snapshot.json",
                                    "score.json", "report.md"])
    for name, g in score["gates"].items():
        print(f"{name:32s} {g['value']!s:>10}  {g['threshold']:<44} {g['pass']}")
    print(f"wrote {out}")
    return 0


# ---- restart ---------------------------------------------------------------------------------

_CHILD = """
import json, sys, time
t0 = time.perf_counter_ns()
sys.path.insert(0, sys.argv[1])
from loopy_feasibility.orientation import Memory
t1 = time.perf_counter_ns()
memory = Memory.load(sys.argv[2])
t2 = time.perf_counter_ns()
view = memory.hot_view(sys.argv[3], 0.0)
t3 = time.perf_counter_ns()
print(json.dumps({"import_ms": round((t1 - t0) / 1e6, 3), "load_ms": round((t2 - t1) / 1e6, 3),
                  "first_query_ms": round((t3 - t2) / 1e6, 3), "alignment": memory.frame.alignment,
                  "action": view.action, "fresh": view.location_fresh}))
"""


def restart_probe(scene: dict, *, snapshot: Path | None, workdir: Path, repeats: int = 200,
                  subprocess_check: bool = True) -> dict:
    """Save → reload (in process and in a fresh interpreter) → query → relocalize → query."""
    replay = Replay(scene)
    if snapshot is None:
        for ev in scene["timeline"]:
            if ev["op"] != "task":
                replay.apply(ev)
        memory = replay.memory
    else:
        memory = Memory.load(snapshot)
    path = memory.save(workdir / "snapshot.json")
    queries = sorted({(t["query"], t["intent"], json.dumps(t.get("current", {}), sort_keys=True))
                      for t in scene["tasks"]})
    names_before = {e.id: [a.text for a in e.aliases if a.status == "active"] for e in memory.entities.values()}
    t0 = time.perf_counter_ns()
    loaded = Memory.load(path)
    load_ms = _ms(time.perf_counter_ns() - t0)
    now = 0.0  # a new process: a new monotonic clock
    t1 = time.perf_counter_ns()
    loaded.hot_view(queries[0][0], now)
    first_ms = _ms(time.perf_counter_ns() - t1)

    def sweep(m: Memory, t: float) -> dict:
        views = [m.hot_view(q, t, intent=i, current=json.loads(c), freshness_ms=replay.freshness)
                 for q, i, c in queries]
        return {"queries": len(views), "location_fresh": sum(v.location_fresh for v in views),
                "actions": dict(Counter(v.action for v in views)), "alignment": m.frame.alignment}

    before = sweep(loaded, now)
    samples = []
    for _ in range(repeats):
        for q, i, c in queries:
            t2 = time.perf_counter_ns()
            loaded.hot_view(q, now, intent=i, current=json.loads(c)).as_dict()
            samples.append(_ms(time.perf_counter_ns() - t2))
    t3 = time.perf_counter_ns()
    loaded.relocalize(t_ms=now, evidence_id="restart_relocalize")
    relocalize_ms = _ms(time.perf_counter_ns() - t3)
    reobserved = 0
    if replay.view is not None:
        for d in replay.detections():
            loaded.observe(d["entity"], evidence_id="restart_reobserve", seen_ms=now, zone=d["zone"],
                           bearing_deg=d["bearing_deg"], geometry_trusted=replay.trusted(), track_id=d["track"])
            reobserved += 1
    after = sweep(loaded, now + 10)
    names_after = {e.id: [a.text for a in e.aliases if a.status == "active"] for e in loaded.entities.values()}
    child = None
    if subprocess_check:
        started = time.perf_counter_ns()
        proc = subprocess.run([sys.executable, "-c", _CHILD, str(paths.FEASIBILITY), str(path), queries[0][0]],
                              capture_output=True, text=True, timeout=120)
        child = {"wall_ms": round((time.perf_counter_ns() - started) / 1e6, 1), "returncode": proc.returncode,
                 **(json.loads(proc.stdout) if proc.returncode == 0 else {"stderr": proc.stderr[-400:]})}
    return {"snapshot": str(path.name), "snapshot_bytes": path.stat().st_size, "entities": len(loaded.entities),
            "load_ms": load_ms, "first_query_ms": first_ms, "query_ms": _pcts(samples),
            "before_relocalize": before, "relocalize_op_ms": relocalize_ms, "reobserved_entities": reobserved,
            "after_relocalize": after, "names_preserved": names_before == names_after, "fresh_process": child,
            "note": "relocalize_op_ms is bookkeeping only; physical relocalization time is measured by the operator"}


def cmd_restart(args) -> int:
    scene = load_scene(Path(args.scene))
    errors, _ = validate_scene(scene)
    if errors:
        print("scene invalid:\n  " + "\n  ".join(errors))
        return 2
    out = paths.run_dir("E02", args.label, _runs_root(args))
    man = out / "manifest.json"
    manifest.write(man, manifest.build("E02", out.name, split=scene.get("split"), attended=False,
                                       case_set_hash=manifest.sha256_file(Path(args.scene)),
                                       frozen_gates=frozen_gates(), notes=["restart probe"]))
    result = restart_probe(scene, snapshot=Path(args.snapshot) if args.snapshot else None, workdir=out,
                           repeats=args.repeats, subprocess_check=not args.no_subprocess)
    ok = result["before_relocalize"]["location_fresh"] == 0 and result["before_relocalize"]["alignment"] == "unverified"
    result["checks"] = {"no_fresh_location_before_relocalize": ok, "names_preserved": result["names_preserved"],
                        "query_p95_le_20ms": None if result["query_ms"]["p95"] is None
                        else result["query_ms"]["p95"] <= GATES["retrieval_p95_ms_max"]}
    (out / "restart.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    child = result["fresh_process"] or {}
    summary = "\n".join([
        "**Offline restart probe.** " + ("Synthetic scene; not evidence." if scene.get("synthetic") else ""), "",
        f"- Snapshot {result['snapshot_bytes']} bytes, {result['entities']} entities.",
        f"- In-process load {result['load_ms']} ms; first query {result['first_query_ms']} ms; "
        f"query {_lat(result['query_ms'])}.",
        f"- Fresh interpreter: {child.get('wall_ms')} ms wall (import {child.get('import_ms')}, load "
        f"{child.get('load_ms')}, first query {child.get('first_query_ms')} ms), alignment {child.get('alignment')}.",
        f"- Before relocalize: alignment {result['before_relocalize']['alignment']}, "
        f"{result['before_relocalize']['location_fresh']} fresh locations over "
        f"{result['before_relocalize']['queries']} queries; actions {result['before_relocalize']['actions']}.",
        f"- After relocalize + re-observing {result['reobserved_entities']} visible entities: "
        f"{result['after_relocalize']['location_fresh']} fresh; actions {result['after_relocalize']['actions']}.",
        f"- Names preserved: {result['names_preserved']}. Checks: {result['checks']}.",
        "- Physical relocalization time and fresh post-restart tasks at the desk are the operator's to record."])
    (out / "report.md").write_text(report_text("COMPLETED — restart probe", out.name, summary), encoding="utf-8")
    manifest.finish(man, "COMPLETED", evidence_paths=["snapshot.json", "restart.json", "report.md"])
    print(json.dumps(result["checks"]), f"\nwrote {out}")
    return 0


# ---- aim trials ------------------------------------------------------------------------------

AIM_REQUIRED = ("trial_id", "target_id", "distance_m", "motion_state", "true_yaw_deg", "true_pitch_deg",
                "measured_yaw_deg", "measured_pitch_deg")
AIM_OPTIONAL = ("proposed_yaw_deg", "proposed_pitch_deg", "settle_ms", "note")
MOTION_STATES = ("static", "after_slew")
GATE_KEYS = ("pose_at_exposure_lag_ms", "near_field_offset_checked", "direction_sign_checked")
MEASURED = ("measured_yaw_deg", "measured_pitch_deg")


def angle_deg(yaw1: float, pitch1: float, yaw2: float, pitch2: float) -> float:
    """Angle between two gaze directions (+yaw left, +pitch down), degrees."""
    def vec(yaw, pitch):
        y, p = math.radians(yaw), math.radians(pitch)
        return (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p))
    a, b = vec(yaw1, pitch1), vec(yaw2, pitch2)
    cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    return math.degrees(math.atan2(math.sqrt(sum(c * c for c in cross)), sum(x * y for x, y in zip(a, b, strict=True))))


def read_trials(path: Path) -> tuple[list[dict], int]:
    """Parse CSV or JSONL trials. Rows with no measurement yet are skipped and counted."""
    path = Path(path)
    if path.suffix == ".jsonl":
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        with path.open(newline="", encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
    trials, skipped = [], 0
    for n, r in enumerate(raw, 1):
        if all(r.get(k) in (None, "") for k in MEASURED):
            skipped += 1
            continue
        missing = [k for k in AIM_REQUIRED if r.get(k) in (None, "")]
        if missing:
            raise ValueError(f"{path}:{n}: missing {missing}")
        if r["motion_state"] not in MOTION_STATES:
            raise ValueError(f"{path}:{n}: motion_state must be one of {MOTION_STATES}")
        row = {k: r[k] for k in ("trial_id", "target_id", "motion_state")}
        for k in ("distance_m", "true_yaw_deg", "true_pitch_deg", *MEASURED, "proposed_yaw_deg", "proposed_pitch_deg"):
            if r.get(k) not in (None, ""):
                value = float(r[k])
                if not math.isfinite(value):
                    raise ValueError(f"{path}:{n}: {k} must be finite")
                row[k] = value
        trials.append(row)
    return trials, skipped


def gate_status(gate: dict | None) -> tuple[bool, list[str]]:
    """(passed, reasons). Every ER-shadow geometry prerequisite must say status: passed."""
    if gate is None:
        return False, ["no geometry gate file"]
    reasons = []
    for key in GATE_KEYS:
        item = gate.get(key)
        status = item.get("status") if isinstance(item, dict) else item
        if status != "passed":
            reasons.append(f"{key}: {status or 'missing'}")
    return not reasons, reasons


def _stats(errors: list[float]) -> dict:
    common = paths.kit_tool("common")
    median = statistics.median(errors) if errors else None
    p90 = common.percentile(errors, .9, 10)
    ok = None if median is None or p90 is None else (median <= GATES["aim_median_deg_max"]
                                                      and p90 <= GATES["aim_p90_deg_max"])
    return {"n": len(errors), "median_deg": None if median is None else round(median, 3),
            "p90_deg": None if p90 is None else round(p90, 3), "max_deg": round(max(errors), 3) if errors else None,
            "p90_minimum_n": 10, "gate": "PASS" if ok else "FAIL" if ok is False else "INSUFFICIENT"}


def aim_analysis(trials: list[dict]) -> dict:
    for t in trials:
        t["aim_error_deg"] = angle_deg(t["true_yaw_deg"], t["true_pitch_deg"], t["measured_yaw_deg"],
                                       t["measured_pitch_deg"])
        if "proposed_yaw_deg" in t and "proposed_pitch_deg" in t:
            t["proposal_error_deg"] = angle_deg(t["true_yaw_deg"], t["true_pitch_deg"], t["proposed_yaw_deg"],
                                                t["proposed_pitch_deg"])
            t["execution_error_deg"] = angle_deg(t["proposed_yaw_deg"], t["proposed_pitch_deg"],
                                                 t["measured_yaw_deg"], t["measured_pitch_deg"])
    groups = defaultdict(list)
    for t in trials:
        groups[f"{t['distance_m']:g} m / {t['motion_state']}"].append(t["aim_error_deg"])
    distances = sorted({t["distance_m"] for t in trials})
    states = sorted({t["motion_state"] for t in trials})
    decomposition = {k: _stats([t[k] for t in trials if k in t]) for k in ("proposal_error_deg", "execution_error_deg")
                     if any(k in t for t in trials)}
    return {"overall": _stats([t["aim_error_deg"] for t in trials]),
            "by_group": {k: _stats(v) for k, v in sorted(groups.items())},
            "decomposition": decomposition,
            "coverage": {"distances_m": distances, "motion_states": states,
                         "complete": len(distances) >= 2 and set(states) == set(MOTION_STATES)},
            "thresholds": {"median_deg": GATES["aim_median_deg_max"], "p90_deg": GATES["aim_p90_deg_max"]}}


def cmd_aim(args) -> int:
    out = paths.run_dir("E02", args.label, _runs_root(args))
    man = out / "manifest.json"
    gate = json.loads(Path(args.gate).read_text(encoding="utf-8")) if args.gate and Path(args.gate).exists() else None
    passed, reasons = gate_status(gate)
    manifest.write(man, manifest.build("E02", out.name, attended=True, frozen_gates=frozen_gates(),
                                       notes=["aim trial analysis", f"trials {args.trials}", f"gate {args.gate}"]))
    if not passed:
        text = ("Aim accuracy is not analysed until the ER-shadow geometry prerequisites pass "
                "(research/handoffs/er-shadow-2026-09-24.md, 'Before --er on'). Missing: " + "; ".join(reasons))
        (out / "aim_score.json").write_text(json.dumps({"status": "BLOCKED", "reasons": reasons}, indent=2) + "\n")
        (out / "report.md").write_text(report_text("BLOCKED", out.name, text), encoding="utf-8")
        manifest.finish(man, "BLOCKED", notes=reasons)
        print("BLOCKED: " + "; ".join(reasons))
        return 2
    trials, skipped = read_trials(Path(args.trials))
    if not trials:
        manifest.finish(man, "INCOMPLETE", notes=["no measured trials"])
        print("no measured trials")
        return 2
    score = aim_analysis(trials)
    score.update(status="COMPLETED", skipped_unmeasured_rows=skipped, gate_file=gate,
                 trials_sha256=manifest.sha256_file(Path(args.trials)))
    _write_jsonl(out / "aim_rows.jsonl", trials)
    (out / "aim_score.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
    lines = [f"Gaze aim error, measured head direction after settle vs the true target direction "
             f"(proposed target: median ≤ {GATES['aim_median_deg_max']}°, p90 ≤ {GATES['aim_p90_deg_max']}°).", "",
             "| Group | n | median ° | p90 ° | max ° | check |", "|---|---|---|---|---|---|"]
    for name, s in [("overall", score["overall"]), *score["by_group"].items()]:
        lines.append(f"| {name} | {s['n']} | {s['median_deg']} | {s['p90_deg']} | {s['max_deg']} | {s['gate']} |")
    lines += ["", f"Coverage: {score['coverage']}. Unmeasured rows skipped: {skipped}.",
              "If identities are right but aim misses, fix calibration or the geometry representation; "
              "do not reject memory wholesale (E02 card)."]
    (out / "report.md").write_text(report_text("COMPLETED — aim analysis, verdict pending", out.name,
                                               "\n".join(lines)), encoding="utf-8")
    manifest.finish(man, "COMPLETED", evidence_paths=["aim_rows.jsonl", "aim_score.json", "report.md"])
    print(json.dumps({"overall": score["overall"], "coverage": score["coverage"]}), f"\nwrote {out}")
    return 0


# ---- templates -------------------------------------------------------------------------------

GATE_TEMPLATE = {
    "schema_version": 1,
    "source": "research/handoffs/er-shadow-2026-09-24.md, section 'Before --er on'",
    "operator": FILL, "date_local": FILL,
    "instructions": "Set each status to passed only after measuring it on the robot; keep the evidence path.",
    "pose_at_exposure_lag_ms": {"status": "not_run", "measured_lag_ms": None, "after_slew_deg_s": None,
                                "method": "", "evidence": ""},
    "near_field_offset_checked": {"status": "not_run", "distances_m": [], "max_error_deg": None,
                                  "method": "5 cm camera offset: aim at a near target, compare", "evidence": ""},
    "direction_sign_checked": {"status": "not_run", "positive_is_left": None, "method": "", "evidence": ""},
    "calibration_size_matches_stream": {"status": "not_run", "required": False, "calibration": "", "stream": "",
                                        "evidence": "startup log 'calibration WxH' vs camera stream"},
}


def scene_template(scene: dict) -> dict:
    """The synthetic protocol with every measured value and every provider-facing wording blanked."""
    t = copy.deepcopy(scene)
    t.update(synthetic=False, template=True, scene_id=FILL, split="confirmation", operator=FILL, date_local=FILL,
             not_evidence=None, source="E02 real tabletop run; structure from fixtures/e02_scene_synthetic.json",
             costs={"orientation_minutes": FILL, "update_minutes": FILL, "note": ""},
             gold_review=FILL + ": re-annotate every gold entry against the real scene before running")
    t["instructions"] = [
        "Arrange six objects (two similar mugs), two manually named people and four zones like the kit scene.",
        "t_ms is the replay clock; keep >= 510 ms between a view change and a task about something that left view.",
        "Fill each view's zone, bearing_deg and bearing_uncertainty_deg from the keyframe of that moment "
        "(protractor/tape geometry from the robot base; +yaw is the robot's left).",
        "Replace keyframe refs with rows from `e02 keyframe --apply` (path, sha256, capture pose).",
        "Reword every question and query (fresh wording; examples kept in example_question/example_query).",
        "Remove the FILL_ME markers, set template to false, then run `e02 screen --scene <this file>`.",
    ]
    for ev in t["timeline"]:
        if ev["op"] == "view":
            for d in ev["detections"]:
                d.update(zone=FILL, bearing_deg=FILL, bearing_uncertainty_deg=FILL)
        elif ev["op"] == "keyframe":
            ev.update(ref=FILL, sha256=FILL, capture_pose=FILL)
    for task in t["tasks"]:
        task.update(example_question=task["question"], example_query=task["query"], question=FILL, query=FILL)
    return t


def aim_template_rows() -> list[dict]:
    targets = ("mug_b", "notebook", "box", "phone", "plant")
    rows = []
    for distance in (0.5, 1.0):
        for state in MOTION_STATES:
            for i in range(10):
                rows.append({"trial_id": f"aim_{distance:g}m_{state}_{i + 1:02d}", "target_id": targets[i % 5],
                             "distance_m": distance, "motion_state": state, **{k: "" for k in AIM_REQUIRED[4:]},
                             **{k: "" for k in AIM_OPTIONAL}})
    return rows


def cmd_template(args) -> int:
    out = Path(args.out) if args.out else paths.run_dir("E02", "template", _runs_root(args))
    out.mkdir(parents=True, exist_ok=True)
    targets = {"scene": out / "e02_scene_real.json", "trials": out / "e02_aim_trials.csv",
               "gate": out / "e02_geometry_gate.json"}
    existing = [str(p) for p in targets.values() if p.exists()]
    if existing:
        print("refusing to overwrite: " + ", ".join(existing))
        return 2
    targets["scene"].write_text(json.dumps(scene_template(load_scene(SCENE)), ensure_ascii=False, indent=1) + "\n",
                                encoding="utf-8")
    with targets["trials"].open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*AIM_REQUIRED, *AIM_OPTIONAL])
        writer.writeheader()
        writer.writerows(aim_template_rows())
    targets["gate"].write_text(json.dumps(GATE_TEMPLATE, indent=2) + "\n", encoding="utf-8")
    for name, p in targets.items():
        print(f"{name:7s} {p}")
    return 0


# ---- attended keyframe helper ----------------------------------------------------------------

def _pose_deg(state: dict) -> dict:
    head = state["head_pose"]
    return {"roll": math.degrees(head["roll"]), "pitch": math.degrees(head["pitch"]),
            "yaw": math.degrees(head["yaw"]), "body": math.degrees(state.get("body_yaw") or 0.0)}


def cmd_keyframe(args) -> int:
    plan = (f"Attended keyframe capture from {args.host}. Verifies hardware id {args.expected_id}; takes the "
            "repo's .reachy-app.lock and the robot's own (refuses while Loopy or another client holds one: one camera reader); reads "
            f"GET /api/state/full before and after each of {args.count} camera frame(s) read through the SDK media "
            "client (WebRTC); writes JPEG + sha256 + the bracketing head pose under a new E02 run folder. Sends no "
            "motion, torque, gain or volume command, and suppresses the SDK's automatic-body-yaw setup command.")
    if args.pose_only:
        plan = (f"Attended pose read from {args.host}: verifies hardware id {args.expected_id}, then reads GET "
                f"/api/state/full {args.count} time(s) and records head roll/pitch/yaw and body yaw in degrees. "
                "No lock, camera or SDK client, so it can run beside Loopy (for aim trials). Sends no command.")
    if not args.apply:
        print("PREVIEW (nothing was read or written):\n  " + plan + "\nRe-run with --apply at the desk.")
        return 0
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(path: str) -> dict:
        with opener.open(f"http://{args.host}:8000{path}", timeout=3) as response:
            return json.load(response)

    if get("/api/daemon/status").get("hardware_id") != args.expected_id:
        print("hardware id mismatch; nothing captured")
        return 2
    if args.pose_only:
        out = paths.run_dir("E02", args.label, _runs_root(args))
        man = out / "manifest.json"
        manifest.write(man, manifest.build("E02", out.name, attended=True, robot={
            "host": args.host, "hardware_id": args.expected_id}, notes=["head pose read; read-only"]))
        rows = []
        for i in range(args.count):
            state = get("/api/state/full")
            rows.append({"pose_id": f"{args.label}_{i + 1:02d}", "receipt_ms": time.monotonic_ns() / 1e6,
                         "pose": _pose_deg(state), "control_mode": state.get("control_mode")})
            print(json.dumps(rows[-1]))
            time.sleep(args.interval_s)
        _write_jsonl(out / "poses.jsonl", rows)
        manifest.finish(man, "COMPLETED", evidence_paths=["poses.jsonl"])
        return 0
    import cv2
    from reachy_mini import ReachyMini

    class ReadOnlyMini(ReachyMini):
        def set_automatic_body_yaw(self, enabled):  # construction sends this policy command; keep the robot's
            pass

    out = paths.run_dir("E02", args.label, _runs_root(args))
    (out / "keyframes").mkdir()
    man = out / "manifest.json"
    manifest.write(man, manifest.build("E02", out.name, attended=True, robot={"host": args.host,
                                       "hardware_id": args.expected_id}, notes=["keyframe capture; read-only"]))
    rows = []
    paths.repo_imports()
    from loopy.devices.devices import (  # the app's locks, shared across worktrees and repositories
        robot_locks,
        robot_owner,
    )

    owner = contextlib.ExitStack()
    try:
        owner.enter_context(robot_owner(*robot_locks(paths.REPO, args.expected_id)))
    except RuntimeError:
        manifest.finish(man, "BLOCKED", notes=["app lock held: stop Loopy first"])
        print("the app lock is held (Loopy or another client is running); nothing captured")
        return 2
    with owner:
        with ReadOnlyMini(host=args.host, connection_mode="network", spawn_daemon=False, media_backend="webrtc",
                          log_level="WARNING") as mini:
            deadline = time.monotonic() + args.timeout_s
            for i in range(args.count):
                before = get("/api/state/full")
                frame = mini.media.get_frame()
                while frame is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError("no camera frame within the timeout")
                    time.sleep(0.05)
                    frame = mini.media.get_frame()
                receipt_ms = time.monotonic_ns() / 1e6
                after = get("/api/state/full")
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                ident = f"kf_{args.label}_{i + 1:02d}"
                path = out / "keyframes" / f"{ident}.jpg"
                path.write_bytes(jpeg.tobytes())
                p0, p1 = _pose_deg(before), _pose_deg(after)
                change = max(abs(p0[k] - p1[k]) for k in p0)
                rows.append({"keyframe_id": ident, "ref": str(path.relative_to(paths.REPO)),
                             "sha256": manifest.sha256_file(path), "width": int(frame.shape[1]),
                             "height": int(frame.shape[0]), "receipt_ms": receipt_ms,
                             "receipt_note": "host receipt after get_frame returned; not exposure time",
                             "pose_before": p0, "pose_after": p1, "pose_change_deg": round(change, 3),
                             "pose_stable": change <= 0.5, "frame_version": args.frame_version,
                             "entities": args.entities.split(",") if args.entities else [],
                             "control_mode": after.get("control_mode")})
                rows[-1]["scene_op"] = {"t_ms": FILL, "op": "keyframe", "entities": rows[-1]["entities"],
                                        "ref": rows[-1]["ref"], "sha256": rows[-1]["sha256"],
                                        "capture_pose": p1 if change <= 0.5 else None, "evidence_id": ident}
                time.sleep(args.interval_s)
    _write_jsonl(out / "keyframes.jsonl", rows)
    manifest.finish(man, "COMPLETED", evidence_paths=["keyframes.jsonl", "keyframes/"])
    for row in rows:
        print(json.dumps({k: row[k] for k in ("keyframe_id", "ref", "pose_change_deg", "pose_stable")}))
    print(f"wrote {out}; paste each row's scene_op into the scene timeline and set its t_ms")
    return 0


# ---- CLI -------------------------------------------------------------------------------------

def add_parser(sub) -> None:
    p = sub.add_parser("e02", help="orientation memory: arm A (current frame) vs arm B (+ hot view)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_subparsers(dest="step", required=True)

    def common(s, label):
        s.add_argument("--label", default=label, help="run folder label")
        s.add_argument("--runs-root", default=None, help="parent of the run folder (default research/feasibility/runs)")

    s = steps.add_parser("screen", help="offline: replay a scene through both arms and score the gates")
    s.add_argument("--scene", default=str(SCENE), help="scene timeline JSON (default: the synthetic dev scene)")
    s.add_argument("--provider", default="rules", help="rules | qwen | jev:<model> | openai:<model> | cerebras:<model>")
    s.add_argument("--wait-limit-s", type=float, default=5.0, help="per-attempt wait limit (deadline is 800 ms)")
    s.add_argument("--seed", type=int, default=20260927, help="arm-order shuffle seed")
    s.add_argument("--timing-repeats", type=int, default=50, help="extra hot-view timings per task for p95")
    common(s, "screen")
    s.set_defaults(func=cmd_screen)

    s = steps.add_parser("restart", help="offline: save, reload as a new process, time load + first query")
    s.add_argument("--scene", default=str(SCENE))
    s.add_argument("--snapshot", default=None, help="snapshot.json from a screen run (default: replay the scene)")
    s.add_argument("--repeats", type=int, default=200)
    s.add_argument("--no-subprocess", action="store_true", help="skip the fresh-interpreter measurement")
    common(s, "restart")
    s.set_defaults(func=cmd_restart)

    s = steps.add_parser("aim", help="analyse attended gaze trials; BLOCKED unless the geometry gate passed")
    s.add_argument("--trials", required=True, help="CSV or JSONL of measured trials (see `e02 template`)")
    s.add_argument("--gate", default=None, help="geometry gate JSON with every prerequisite status: passed")
    common(s, "aim")
    s.set_defaults(func=cmd_aim)

    s = steps.add_parser("template", help="write fill-in templates for the real tabletop run")
    s.add_argument("--out", default=None, help="folder to write into (default: a new run folder)")
    s.add_argument("--runs-root", default=None)
    s.set_defaults(func=cmd_template)

    s = steps.add_parser("keyframe", help="ATTENDED: read camera frames and/or head pose (preview unless --apply)")
    s.add_argument("--apply", action="store_true", help="actually connect and read (user at the desk)")
    s.add_argument("--pose-only", action="store_true", help="HTTP head-pose read only (no lock, camera or SDK)")
    s.add_argument("--host", default="reachy-mini.local")
    s.add_argument("--expected-id", default="configure-your-reachy")
    s.add_argument("--count", type=int, default=1)
    s.add_argument("--interval-s", type=float, default=0.5)
    s.add_argument("--timeout-s", type=float, default=20.0)
    s.add_argument("--frame-version", type=int, default=None, help="orientation frame version these belong to")
    s.add_argument("--entities", default="", help="comma-separated entity ids in view")
    common(s, "keyframe")
    s.set_defaults(func=cmd_keyframe)
