"""Offline end-to-end check of the pointer's shadow log on recorded ER looks.

    python research/perceptron/replay_pointer.py SESSION_DIR --trace ER_TRACE.jsonl [--limit 10]

Replays a recorded session's labelled ``look_at_point`` calls through the app's own
code: ``loopy_er.Embodied`` in pointer shadow mode, with the real ``loopy_pointer``
client (Perceptron's API first, OpenRouter as the fallback). Each look is put back
exactly as ER saw it: the JPEG ER received, its frame tag, the pose stored with it,
ER's request and call ids, point, label and outcome, and the ER trace's clock. The
pointer answers are written by Embodied's own trace code, then ``er_review`` joins
them to the ER trace on a scratch view of the session (symlinks; the recorded
session and its review are not touched).

No robot, ER socket, Live session or motion: requests run one at a time. Output goes
to ~/loopy-data/analysis/perceptron-pointer-<date>/ (never into git: frames and
labels are session data). Keys come from the environment or the main checkout's
ignored .env and are never printed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "research" / "feasibility"))

OUT = Path.home() / "loopy-data" / "analysis" / "perceptron-pointer-2026-09-28"
POSE = ("roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z")


def credential(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    from dotenv import dotenv_values

    env = REPO / ".env"
    if not env.exists():  # a worktree: the main checkout's untracked .env
        common = subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                         cwd=REPO, text=True).strip()
        env = Path(common).parent / ".env"
    return dotenv_values(env).get(name)


def recorded_looks(session: Path, trace: Path) -> list[dict]:
    """Labelled ER looks in this session's window, with the exact frame ER saw."""
    from loopy_feasibility.er_review import _jsonl, frames_and_prompts

    files, _turns = frames_and_prompts(session)
    notes = _jsonl(session / "notes.jsonl")
    since = notes[0]["t"] if notes else -math.inf
    summary = session / "summary.json"
    ended = json.loads(summary.read_text()).get("ended_monotonic", math.inf) if summary.exists() else math.inf
    rows = [r for r in _jsonl(trace) if since <= r.get("t", since) <= ended]
    requests = {r["id"]: r for r in rows if r["kind"] == "request"}
    cloud = {r["sequence"]: r for r in _jsonl(session / "cloud_frames.jsonl")}
    looks, seen = [], set()
    for r in rows:
        if r["kind"] != "tool_call" or r["name"] != "look_at_point" or not r.get("label"):
            continue
        frame = r["args"].get("frame")
        meta, request = cloud.get(frame), requests.get(r["request"])
        path = session / files[frame] if frame in files else session / (meta or {}).get("file", "missing")
        if meta is None or request is None or not path.exists() or (frame, r["label"]) in seen:
            continue
        seen.add((frame, r["label"]))
        looks.append({"row": r, "request": request, "meta": meta, "jpeg": path.read_bytes()})
    return looks


def replay(session: Path, trace: Path, limit: int) -> Path:
    from loopy_feasibility.er_review import calibration

    import loopy.providers.pointer as loopy_pointer
    from loopy.providers.er import Embodied, ErConfig, Trace
    from loopy.perception.fusion import ErRequest, Frame, Outcome, frame_ref, jpeg_size
    from loopy.runtime.runtime import Scope, State

    looks = recorded_looks(session, trace)[:limit]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"replay-{session.name}.pointer.jsonl"
    out.unlink(missing_ok=True)
    pointer = loopy_pointer.build(perceptron_key=credential("PERCEPTRON_API_KEY"),
                                  openrouter_key=credential("OPENROUTER_API_KEY"))
    anchor = [0.0, time.monotonic()]  # recorded time of the look being replayed, and when it began

    def clock() -> float:
        return anchor[0] + (time.monotonic() - anchor[1])

    runtime = SimpleNamespace(snapshot=SimpleNamespace(state=State.ENGAGED, scope=Scope(1, 0)))
    embodied = Embodied(runtime, None, None, None, None, config=ErConfig(paid_tier=True, pointer="shadow"),
                        calibration=calibration(), clock=clock, pointer=pointer,
                        pointer_trace=Trace(out, clock=clock))
    for i, look in enumerate(looks, 1):
        row, request_row, meta = look["row"], look["request"], look["meta"]
        anchor[:] = [row["t"], time.monotonic()]
        width, height = jpeg_size(look["jpeg"])
        pose = tuple(float(v) for v in meta["pose"]["values"]) if meta.get("pose") else None
        frame = Frame(f"f{meta['sequence']}", "camera", meta["captured_at"], meta["received_at"],
                      meta["captured_at"] + 10, meta["sequence"], width, height, pose,
                      (meta.get("pose") or {}).get("provenance"), look["jpeg"])
        embodied.rings.publish(frame)
        request = ErRequest(row["request"], request_row.get("request_kind") or "utterance", request_row.get("arm") or
                            "transcript", Scope(1, 0), 1, request_row["t"], request_row["t"] + 8, None, None, None,
                            None, (frame_ref(frame),), (frame.id,))
        embodied._remember(request)
        embodied._ledger[request.id].sent_at = request_row["t"]
        outcome = Outcome(row["outcome"], row.get("reason") or "", row.get("yaw"), row.get("pitch"))
        embodied._pointer_after_look(request, 1, row["call"], {**row["args"], "label": row["label"]}, outcome)
        while embodied._pointer_jobs:
            time.sleep(.02)
            embodied._pointer_tick(clock())
        answer = embodied.pointer_trace.events[-1]
        print(f"[{i}/{len(looks)}] {row['label'][:30]:30} ER {row['args']['y']},{row['args']['x']} "
              f"({row['outcome']}) -> {answer.get('point')} {answer.get('status')} "
              f"{answer.get('latency_s')} s gap {answer.get('gap_deg')} deg via {answer.get('provider')}", flush=True)
    embodied.pointer_trace.close()
    pointer.close()
    print(json.dumps(pointer.status(), indent=1))
    return out


def review(session: Path, trace: Path, pointer_trace: Path) -> dict:
    """er_review on a scratch view of the session, so its recorded review stays as it was."""
    from loopy_feasibility.er_review import review as er_review

    scratch = OUT / f"session-{session.name}"
    scratch.mkdir(parents=True, exist_ok=True)
    for name in ("ws", "cloud_frames", "cloud_frames.jsonl", "targets.jsonl", "robot_state.jsonl", "notes.jsonl",
                 "summary.json"):
        link = scratch / name
        if (session / name).exists() and not link.exists():
            link.symlink_to(session / name)
    return er_review(scratch, trace, pointer_trace)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--limit", type=int, default=10)
    args = p.parse_args(argv)
    pointer_trace = replay(args.session, args.trace, args.limit)
    summary = review(args.session, args.trace, pointer_trace)
    looks = [json.loads(line) for line in (OUT / f"session-{args.session.name}" / "er_review" / "looks.jsonl").open()]
    joined = [lk for lk in looks if lk.get("pointer")]
    print(json.dumps({"pointer_trace": str(pointer_trace), "looks": len(looks), "joined": len(joined),
                      "pointer": summary.get("pointer")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
