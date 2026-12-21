"""Review a recorded Robotics ER session: what it looked at, on the exact frames it saw.

Reads a session folder written by ``session_recorder`` (the ER websocket log with its
extracted JPEGs, ``cloud_frames.jsonl`` poses, ``targets.jsonl``, ``robot_state.jsonl``)
plus the ER receipt trace, and writes ``<session>/er_review/``:

  looks/NNN-<outcome>.jpg   each look_at_point drawn on its frame (point, label, outcome, reason)
  contact_sheet.jpg         all looks on one page
  looks.jsonl               per look: request kind, what the person said, latency, frame pose,
                            would-be yaw/pitch (computed here even when the gate rejected it),
                            commanded and measured head speed around exposure
  summary.json / .md        counts by outcome and reason, latency, spend

With a Perceptron pointer trace (``--pointer perceptron``; by default ``<trace>.pointer.jsonl``
beside the ER trace), each look also carries Perceptron's answer for the same label on the same
frame (point, latency, angular gap to ER's point), drawn in magenta, and the summary adds the
pointer's latency, gap, spend, its track re-grounds and, in "on" mode, what its answers did.

    python research/feasibility/loopy_feasibility/er_review.py SESSION_DIR --trace ER_TRACE.jsonl \
        [--pointer-trace POINTER_TRACE.jsonl]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
POSE = ("roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def calibration(width: int = 1280, height: int = 720):
    """The SDK's wireless-camera intrinsics rescaled to the stream, as loopy_app does."""
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "vendor/pollen-robotics/reachy_mini/src"))
    from reachy_mini.media.camera_constants import (
        CameraResolution,
        ReachyMiniWirelessCamSpecs,
    )
    from reachy_mini.media.camera_utils import scale_intrinsics

    from loopy.perception.fusion import Calibration
    specs = ReachyMiniWirelessCamSpecs()
    res = CameraResolution.R1280x720at30fps
    K = scale_intrinsics(specs.K, (CameraResolution.R3840x2592at30fps.value[0],
                                   CameraResolution.R3840x2592at30fps.value[1]), (width, height), res.value[3])
    return Calibration(K, specs.D, width, height)


def frames_and_prompts(session: Path) -> tuple[dict[int, str], dict[int, dict]]:
    """Frame tag -> JPEG file; and per ER turn index -> the text parts sent with it."""
    files: dict[int, str] = {}
    turns: dict[int, dict] = {}
    n = 0
    for path in sorted(glob.glob(str(session / "ws" / "*-er.jsonl"))):
        for row in _jsonl(Path(path)):
            if row["dir"] != "out":
                continue
            content = row["msg"].get("clientContent") or {}
            for turn in content.get("turns", []):
                parts, tag, texts = turn.get("parts", []), None, []
                for part in parts:
                    text = part.get("text")
                    if text and text.startswith("[FRAME "):
                        tag = int(text[7:-1])
                    elif "inlineData" in part and tag is not None and part["inlineData"].get("file"):
                        files[tag] = part["inlineData"]["file"]
                        tag = None
                    elif text:
                        texts.append(text)
                n += 1
                turns[n] = {"t": row["t"], "texts": texts}
    return files, turns


def speed_deg_s(rows: list[tuple[float, list[float]]], start: float, end: float) -> float | None:
    """Peak angular speed (roll/pitch/yaw/body) between samples inside [start, end]."""
    window = [(t, v) for t, v in rows if start <= t <= end]
    if len(window) < 2:
        return None
    return max(max(abs(b - a) for a, b in zip(v0[:4], v1[:4], strict=True)) / max(t1 - t0, 1e-3)
               for (t0, v0), (t1, v1) in zip(window, window[1:], strict=False))


def _quantiles(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    return {"p50": round(ordered[len(ordered) // 2], 3),
            "p90": round(ordered[min(len(ordered) - 1, int(len(ordered) * .9))], 3), "max": round(ordered[-1], 3)}


def pointer_summary(rows: list[dict]) -> dict:
    """Perceptron's answers by purpose: ER looks it re-pointed, track re-grounds, re-aims."""
    out = {}
    for purpose in ("er_look", "reground", "rescue"):
        mine = [r for r in rows if r.get("kind") == "pointer" and r.get("purpose") == purpose]
        if not mine:
            continue
        found = [r for r in mine if r.get("status") == "ok"]
        gaps = [r["gap_deg"] for r in found if r.get("gap_deg") is not None]
        actions = {}
        for r in mine:
            if r.get("action") is not None:
                actions[r["action"]] = actions.get(r["action"], 0) + 1
        for r in rows:
            if r.get("kind") == "pointer_action" and r.get("purpose") == purpose:
                key = f"{r['outcome']}:{r['reason']}" if r.get("reason") else r["outcome"]
                actions[f"seeded->{key}"] = actions.get(f"seeded->{key}", 0) + 1
        out[purpose] = {"asked": len(mine), "found": len(found),
                        "statuses": {s: sum(r.get("status") == s for r in mine) for s in {r.get("status") for r in mine}},
                        "latency_s": _quantiles([r["latency_s"] for r in found]),
                        "gap_deg": _quantiles(gaps), "within_5deg": sum(g <= 5 for g in gaps),
                        "fallbacks": sum(bool(r.get("fallback")) for r in mine),
                        "cost_usd": round(sum(r.get("cost_usd") or 0 for r in mine), 5),
                        "actions": actions or None}
    skipped = [r for r in rows if r.get("kind") == "pointer_skipped"]
    if skipped:
        out["skipped"] = {k: sum(f"{r.get('purpose')}:{r.get('reason')}" == k for r in skipped)
                          for k in {f"{r.get('purpose')}:{r.get('reason')}" for r in skipped}}
    return out


def review(session: Path, trace: Path, pointer_trace: Path | None = None) -> dict:
    import cv2
    out = session / "er_review"
    (out / "looks").mkdir(parents=True, exist_ok=True)
    files, turns = frames_and_prompts(session)
    rows = _jsonl(trace)
    # A trace file can span several app runs; keep this session's window only.
    notes = _jsonl(session / "notes.jsonl")
    since = notes[0]["t"] if notes else -math.inf
    ended = json.loads((session / "summary.json").read_text()).get("ended_monotonic", math.inf) \
        if (session / "summary.json").exists() else math.inf
    rows = [r for r in rows if since <= r.get("t", since) <= ended]
    if pointer_trace is None and trace.with_name(trace.stem + ".pointer.jsonl").exists():
        pointer_trace = trace.with_name(trace.stem + ".pointer.jsonl")
    pointer_rows = [r for r in _jsonl(pointer_trace) if since <= r.get("t", since) <= ended] if pointer_trace else []
    pointed = {(r.get("request"), r.get("call")): r for r in pointer_rows
               if r.get("kind") == "pointer" and r.get("purpose") == "er_look"}
    epoch_start = next((r["t"] for r in rows if r["kind"] == "er_start"), None)
    requests = {r["id"]: r for r in rows if r["kind"] == "request"}
    cloud = {r["sequence"]: r for r in _jsonl(session / "cloud_frames.jsonl")}
    commanded = []
    for r in _jsonl(session / "targets.jsonl"):
        head = r.get("head")
        if head:
            m = np.asarray(head)
            from scipy.spatial.transform import Rotation
            roll, pitch, yaw = Rotation.from_matrix(m[:3, :3]).as_euler("xyz", degrees=True)
            commanded.append((r["t"], [roll, pitch, yaw, math.degrees(r.get("body_yaw") or 0.0)]))
    measured = []
    for r in _jsonl(session / "robot_state.jsonl"):
        v = r.get("value")
        if v:
            hp = v["head_pose"]
            measured.append((r["t"] + r.get("latency_s", 0) / 2,
                             [math.degrees(hp[k]) for k in ("roll", "pitch", "yaw")] + [math.degrees(v["body_yaw"])]))
    cal = calibration()
    looks, latencies = [], []
    for r in rows:
        if r["kind"] != "tool_call" or r["name"] != "look_at_point":
            continue
        if epoch_start is not None and r["t"] < epoch_start:
            continue
        args, req = r["args"], requests.get(r["request"]) or {}
        frame = args.get("frame")
        meta = cloud.get(frame) or {}
        pose = (meta.get("pose") or {}).get("values")
        would = None
        if pose and "x" in args and "y" in args:
            yaw, pitch = cal.gaze(tuple(pose), args["y"], args["x"])
            would = {"yaw": round(yaw, 1), "pitch": round(pitch, 1)}
        captured = meta.get("captured_at")
        look = {"t": r["t"], "request": r["request"], "request_kind": req.get("request_kind"),
                "frame": frame, "x": args.get("x"), "y": args.get("y"), "label": r.get("label"),
                "outcome": r["outcome"], "reason": r["reason"],
                "latency_s": None if not req else round(r["t"] - req["t"], 2),
                "frame_age_s": None if captured is None else round(r["t"] - captured, 2),
                "frame_pose": None if not pose else {k: round(v, 1) for k, v in zip(POSE, pose, strict=True)},
                "would_be": would, "shadow": {"yaw": r.get("yaw"), "pitch": r.get("pitch")},
                "commanded_speed_deg_s": None if captured is None else speed_deg_s(commanded, captured - .35, captured + .1),
                "measured_speed_deg_s": None if captured is None else speed_deg_s(measured, captured - .35, captured + .1),
                "file": files.get(frame)}
        answer = pointed.get((r["request"], r.get("call")))
        if answer is not None:
            look["pointer"] = {k: answer.get(k) for k in ("status", "point", "latency_s", "gap_deg", "provider",
                                                          "fallback", "cost_usd", "nameable")}
        if look["latency_s"] is not None:
            latencies.append(look["latency_s"])
        looks.append(look)
    # user words per utterance request, from the [USER] parts ER received
    said = {}
    for turn in turns.values():
        for text in turn["texts"]:
            if text.startswith("[USER]"):
                said[round(turn["t"], 1)] = text[6:].strip()
    for look in looks:
        req = requests.get(look["request"]) or {}
        near = [v for k, v in said.items() if abs(k - req.get("t", -9)) < 0.5]
        look["said"] = near[0] if near else None
    # overlays
    tiles = []
    for i, look in enumerate(looks, 1):
        if not look["file"] or look["x"] is None:
            continue
        img = cv2.imread(str(session / look["file"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        px, py = int(look["x"] / 1000 * w), int(look["y"] / 1000 * h)
        color = {"shadow": (0, 200, 0), "commanded": (0, 200, 0)}.get(look["outcome"], (0, 140, 255))
        cv2.circle(img, (px, py), 14, color, 3)
        cv2.drawMarker(img, (px, py), color, cv2.MARKER_CROSS, 40, 2)
        lines = [f"#{i} {look['label']}", f"{look['outcome']} {look['reason']}".strip(),
                 f"{look['request_kind']} +{look['latency_s']}s" + (f" said: {look['said'][:40]}" if look["said"] else "")]
        pointer = look.get("pointer") or {}
        if pointer.get("point"):
            qx, qy = int(pointer["point"][1] / 1000 * w), int(pointer["point"][0] / 1000 * h)
            cv2.circle(img, (qx, qy), 10, (255, 0, 255), 2)
            cv2.drawMarker(img, (qx, qy), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 24, 2)
            lines.append(f"perceptron +{pointer['latency_s']}s gap {pointer['gap_deg']} deg")
        if look["would_be"]:
            lines.append(f"would look yaw {look['would_be']['yaw']} pitch {look['would_be']['pitch']}")
        for k, text in enumerate(lines):
            y0 = 22 + 22 * k
            cv2.putText(img, text, (8, y0), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, text, (8, y0), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        name = out / "looks" / f"{i:03d}-{look['outcome']}.jpg"
        cv2.imwrite(str(name), img)
        look["overlay"] = str(name.relative_to(session))
        tiles.append(cv2.resize(img, (480, int(480 * h / w))))
    if tiles:
        cols = 3
        th, tw = tiles[0].shape[:2]
        blank = np.zeros_like(tiles[0])
        grid = [tiles[i:i + cols] + [blank] * (cols - len(tiles[i:i + cols])) for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(out / "contact_sheet.jpg"), np.vstack([np.hstack(row) for row in grid]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    with (out / "looks.jsonl").open("w", encoding="utf-8") as handle:
        for look in looks:
            handle.write(json.dumps(look, ensure_ascii=False) + "\n")
    calls = [r for r in rows if r["kind"] == "tool_call" and (epoch_start is None or r["t"] >= epoch_start)]
    usage = [r for r in rows if r["kind"] == "usage" and (epoch_start is None or r["t"] >= epoch_start)]
    by = {}
    for r in calls:
        key = f"{r['name']}:{r['outcome']}" + (f":{r['reason']}" if r["reason"] else "")
        by[key] = by.get(key, 0) + 1
    speeds = [lk["commanded_speed_deg_s"] for lk in looks if lk["commanded_speed_deg_s"] is not None]
    summary = {"session": str(session), "requests": sum(1 for r in rows if r["kind"] == "request"
                                                         and (epoch_start is None or r["t"] >= epoch_start)),
               "tool_calls": by, "looks": len(looks),
               "look_latency_s": None if not latencies else {"median": round(statistics.median(latencies), 2),
                                                             "max": max(latencies)},
               "commanded_head_speed_at_exposure_deg_s": None if not speeds else {
                   "median": round(statistics.median(speeds), 1), "min": round(min(speeds), 1),
                   "max": round(max(speeds), 1), "gate": 6.0},
               "spent_usd": usage[-1]["spent_today"] if usage else None}
    if pointer_rows:
        summary["pointer"] = pointer_summary(pointer_rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# ER shadow review", "", f"- requests: {summary['requests']}", f"- looks: {summary['looks']}",
             f"- tool calls: {json.dumps(by)}", f"- look latency: {summary['look_latency_s']}",
             f"- head speed at exposure (commanded): {summary['commanded_head_speed_at_exposure_deg_s']}",
             f"- spend (day total so far): ${summary['spent_usd']}"]
    if summary.get("pointer"):
        lines.append(f"- perceptron pointer: {json.dumps(summary['pointer'])}")
    lines += ["", "| # | kind | said | label | outcome | would-be yaw/pitch | speed deg/s | perceptron gap deg / s |",
              "|---|---|---|---|---|---|---|---|"]
    for i, lk in enumerate(looks, 1):
        wb = "" if not lk["would_be"] else f"{lk['would_be']['yaw']} / {lk['would_be']['pitch']}"
        sp = "" if lk["commanded_speed_deg_s"] is None else f"{lk['commanded_speed_deg_s']:.1f}"
        pt = lk.get("pointer") or {}
        pg = "" if not pt else f"{pt.get('gap_deg')} / {pt.get('latency_s')}" if pt.get("point") else pt.get("status")
        lines.append(f"| {i} | {lk['request_kind']} | {(lk['said'] or '')[:40]} | {lk['label']} | "
                     f"{lk['outcome']} {lk['reason']} | {wb} | {sp} | {pg} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--pointer-trace", type=Path, help="default: <trace>.pointer.jsonl when it exists")
    args = p.parse_args(argv)
    print(json.dumps(review(args.session, args.trace, args.pointer_trace), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
