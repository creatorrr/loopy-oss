"""Offline probe: Perceptron Mk1.5 (via OpenRouter) against Gemini Robotics ER on the frames ER saw.

    python research/perceptron/probe.py ground [--effort none|low|default] [--limit N]
    python research/perceptron/probe.py decide [--limit N]
    python research/perceptron/probe.py sheet

Test set: every ``look_at_point`` ER made in the recorded sessions that have an ``er_review``
(``~/loopy-data/sessions/*/er_review/looks.jsonl``), deduplicated by (session, frame file, label).
Each row carries the exact JPEG ER saw, ER's point, label, latency and the head pose at exposure.

``ground`` asks Mk1.5 to locate ER's label in that frame (box markup, 0-1000 grid) and compares the
box centre with ER's point: normalised distance, whether ER's point lies in the box, and the head-angle
difference through the same camera calibration er_review uses. ``decide`` replays ER's own job for
spoken requests: ER's system prompt and look_at_point/ack tools, the frame, the transcript and the
body note, and compares Mk1.5's choice with ER's. Requests run one at a time so latencies are
comparable. Results, overlays and a contact sheet go to ~/loopy-data/analysis/perceptron-probe-<date>/
(never into git: frames and transcripts are session media). The API key is read from OPENROUTER_API_KEY
in the repo's .env and never printed or logged.
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "research" / "feasibility"))

SESSIONS = Path.home() / "loopy-data" / "sessions"
OUT = Path.home() / "loopy-data" / "analysis" / "perceptron-probe-2026-09-28"
PROVIDERS = {  # name -> (url, model, key variable)
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "perceptron/perceptron-mk1.5", "OPENROUTER_API_KEY"),
    "perceptron": ("https://api.perceptron.inc/v1/chat/completions", "perceptron-mk1.5", "PERCEPTRON_API_KEY"),
}
POSE = ("roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z")
COORD = r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)"


def api_key(name: str) -> str:
    key = os.environ.get(name)
    env = REPO / ".env"
    if not env.exists():  # a worktree: use the main checkout's (untracked) .env
        import subprocess
        common = subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                         cwd=REPO, text=True).strip()
        env = Path(common).parent / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            var, _, value = line.removeprefix("export ").partition("=")
            if var.strip() == name:
                key = value.strip().strip("'\"")
    if not key:
        raise SystemExit(f"{name} not set")
    return key


def looks() -> list[dict]:
    rows, seen = [], set()
    for path in sorted(glob.glob(str(SESSIONS / "*" / "er_review" / "looks.jsonl"))):
        session = Path(path).parents[1]
        for line in open(path):
            r = json.loads(line)
            key = (session.name, r.get("file"), r.get("label"))
            if not r.get("file") or key in seen or not (session / r["file"]).exists():
                continue
            seen.add(key)
            rows.append({"session": session.name, "file": r["file"], "label": r["label"], "er": [r["x"], r["y"]],
                         "er_latency_s": r.get("latency_s"), "er_outcome": r.get("outcome"),
                         "kind": r.get("request_kind"), "said": r.get("said"), "pose": r.get("frame_pose")})
    return rows


def call(body: dict, key: str, url: str, timeout: float = 60) -> tuple[float, dict]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          # Cloudflare in front of api.perceptron.inc rejects urllib's default agent (1010)
                                          "User-Agent": "loopy-perceptron-probe/0.1"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as exc:
        data = {"error": {"status": exc.code, "body": exc.read().decode(errors="replace")[:300]}}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:  # a stall or drop is a result too
        data = {"error": {"status": None, "body": f"{type(exc).__name__}: {exc}"[:300]}}
    return time.perf_counter() - t, data


def image_part(path: Path) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()}}


def parse(content: str) -> dict | None:
    """First point_box or point in Mk1.5 markup -> centre (x, y) and box on the 0-1000 grid."""
    box = re.search(r"<point_box[^>]*>\s*" + COORD + r"\s*" + COORD, content or "")
    if box:
        x1, y1, x2, y2 = map(float, box.groups())
        return {"centre": [(x1 + x2) / 2, (y1 + y2) / 2], "box": [x1, y1, x2, y2]}
    point = re.search(r"<point[^_>]*>\s*" + COORD, content or "")
    if point:
        x, y = map(float, point.groups())
        return {"centre": [x, y], "box": None}
    return None


_CAL = None


def angle_gap(pose: dict | None, a: list[float], b: list[float]) -> float | None:
    """Degrees between the head aims two points would produce (er_review's calibration)."""
    global _CAL
    if not pose:
        return None
    if _CAL is None:
        from loopy_feasibility.er_review import calibration
        _CAL = calibration(640, 360)
    values = tuple(float(pose.get(f, 0.0)) for f in POSE)
    ya, pa = _CAL.gaze(values, a[1], a[0])
    yb, pb = _CAL.gaze(values, b[1], b[0])
    return math.hypot(ya - yb, pa - pb)


def compare(row: dict, found: dict | None) -> dict:
    if not found:
        return {"found": False}
    er, c = row["er"], found["centre"]
    inside = None
    if found["box"]:
        x1, y1, x2, y2 = found["box"]
        inside = x1 <= er[0] <= x2 and y1 <= er[1] <= y2
    gap = angle_gap(row["pose"], er, c)
    return {"found": True, "dist_norm": round(math.hypot(er[0] - c[0], er[1] - c[1]), 1), "er_in_box": inside,
            "angle_gap_deg": None if gap is None else round(gap, 2)}


def ground(args) -> None:
    url, model, var = PROVIDERS[args.provider]
    key, rows = api_key(var), looks()[: args.limit or None]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"ground-{args.effort}" + ("" if args.provider == "openrouter" else f"-{args.provider}-{args.format}")
    out = (OUT / f"{tag}.jsonl").open("w")
    for i, row in enumerate(rows, 1):
        ask = (f"Locate the {row['label']}. Return one point_box around it." if args.format == "box"
               else f"Point to the centre of the {row['label']}. Return one point.")
        body = {"model": model, "max_tokens": 256, "temperature": 0,
                "messages": [{"role": "user", "content": [
                    image_part(SESSIONS / row["session"] / row["file"]), {"type": "text", "text": ask}]}]}
        if args.effort != "default":
            body["reasoning_effort"] = args.effort
        if args.provider == "perceptron":
            body["vision_config"] = {"annotation_format": args.format}
        dt, data = call(body, key, url)
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        found = parse(msg.get("content") or "")
        res = {**row, "latency_s": round(dt, 3), "content": msg.get("content"), "error": data.get("error"),
               "usage": data.get("usage"), **{"perceptron": found}, **compare(row, found)}
        out.write(json.dumps(res) + "\n")
        out.flush()
        print(f"[{i}/{len(rows)}] {dt:5.2f}s {row['label'][:28]:28} gap {res.get('angle_gap_deg')} deg"
              f" in_box {res.get('er_in_box')}", flush=True)
    summarize(OUT / f"{tag}.jsonl")


def tools_openai() -> list[dict]:
    return [{"type": "function", "function": {
                "name": "look_at_point",
                "description": "Turn Loopy's head to centre one point of a tagged frame. [y, x] normalised 0-1000.",
                "parameters": {"type": "object", "properties": {
                    "frame": {"type": "integer"}, "y": {"type": "integer"}, "x": {"type": "integer"},
                    "label": {"type": "string"}}, "required": ["frame", "y", "x", "label"]}}},
            {"type": "function", "function": {
                "name": "ack", "description": "Nothing needs Loopy's head right now.",
                "parameters": {"type": "object", "properties": {}}}}]


def decide(args) -> None:
    from loopy.perception.fusion import SYSTEM

    url, model, var = PROVIDERS[args.provider]
    key = api_key(var)
    rows = [r for r in looks() if r["kind"] == "utterance" and r["said"]][: args.limit or None]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "decide" + ("" if args.provider == "openrouter" else f"-{args.provider}")
    out = (OUT / f"{tag}.jsonl").open("w")
    for i, row in enumerate(rows, 1):
        pose = row["pose"] or {}
        turn = pose.get("yaw", 0.0)
        body_note = f"[BODY] head turned {abs(turn):.0f} degrees {'left' if turn > 0 else 'right'}, still"
        content = [{"type": "text", "text": "[FRAME 1]"}, image_part(SESSIONS / row["session"] / row["file"]),
                   {"type": "text", "text": f"[USER] {row['said']}\n{body_note}"}]
        body = {"model": model, "max_tokens": 512, "temperature": 0, "tools": tools_openai(), "tool_choice": "auto",
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]}
        dt, data = call(body, key, url)
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        calls = [{"name": c["function"]["name"], "args": c["function"].get("arguments")} for c in msg.get("tool_calls") or []]
        choice, cmp = None, {}
        if calls:
            choice = calls[0]["name"]
            if choice == "look_at_point":
                try:
                    a = json.loads(calls[0]["args"] or "{}")
                    cmp = compare(row, {"centre": [float(a["x"]), float(a["y"])], "box": None})
                    cmp["label"] = a.get("label")
                except (ValueError, KeyError, TypeError):
                    cmp = {"found": False, "bad_args": calls[0]["args"]}
        res = {**row, "latency_s": round(dt, 3), "calls": calls, "content": msg.get("content"),
               "error": data.get("error"), "usage": data.get("usage"), "choice": choice, **cmp}
        out.write(json.dumps(res) + "\n")
        out.flush()
        print(f"[{i}/{len(rows)}] {dt:5.2f}s ER {row['label'][:22]:22} -> {choice} {cmp.get('label')} "
              f"gap {cmp.get('angle_gap_deg')}", flush=True)
    summarize(OUT / f"{tag}.jsonl")


def summarize(path: Path) -> dict:
    rows = [json.loads(line) for line in open(path)]
    lat = sorted(r["latency_s"] for r in rows if not r.get("error"))
    gaps = sorted(r["angle_gap_deg"] for r in rows if r.get("angle_gap_deg") is not None)
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None  # noqa: E731
    s = {"file": path.name, "n": len(rows), "errors": sum(bool(r.get("error")) for r in rows),
         "found": sum(bool(r.get("found")) for r in rows),
         "latency_p50": q(lat, .5), "latency_p90": q(lat, .9), "latency_max": lat[-1] if lat else None,
         "er_latency_p50": statistics.median(r["er_latency_s"] for r in rows if r.get("er_latency_s")),
         "angle_gap_p50": q(gaps, .5), "angle_gap_p90": q(gaps, .9),
         "within_5deg": sum(g <= 5 for g in gaps), "er_in_box": sum(r.get("er_in_box") is True for r in rows),
         "prompt_tokens_p50": q(sorted(r["usage"]["prompt_tokens"] for r in rows if r.get("usage")), .5),
         "cost_usd": round(sum(r["usage"].get("cost", 0) or 0 for r in rows if r.get("usage")), 5)}
    if "choice" in rows[0]:
        s["choices"] = {c: sum(r.get("choice") == c for r in rows) for c in ("look_at_point", "ack", None)}
    print(json.dumps(s, indent=1))
    (OUT / f"summary-{path.stem}.json").write_text(json.dumps(s, indent=1) + "\n")
    return s


def sheet(args) -> None:
    from PIL import Image, ImageDraw

    rows = [json.loads(line) for line in open(OUT / "ground-default.jsonl")]
    (OUT / "overlays").mkdir(exist_ok=True)
    tiles = []
    for i, r in enumerate(rows, 1):
        im = Image.open(SESSIONS / r["session"] / r["file"]).convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        px = lambda p, w=w, h=h: (p[0] * w / 1000, p[1] * h / 1000)  # noqa: E731
        if r.get("perceptron") and r["perceptron"].get("box"):
            x1, y1, x2, y2 = r["perceptron"]["box"]
            d.rectangle([*px((x1, y1)), *px((x2, y2))], outline=(0, 255, 0), width=2)
        if r.get("perceptron"):
            cx, cy = px(r["perceptron"]["centre"])
            d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline=(0, 255, 0), width=2)
        ex, ey = px(r["er"])
        d.line([ex - 8, ey, ex + 8, ey], fill=(255, 0, 0), width=2)
        d.line([ex, ey - 8, ex, ey + 8], fill=(255, 0, 0), width=2)
        d.rectangle([0, 0, w, 16], fill=(0, 0, 0))
        d.text((3, 2), f"{i} {r['label'][:40]} gap {r.get('angle_gap_deg')}", fill=(255, 255, 255))
        im.save(OUT / "overlays" / f"{i:03d}.jpg", quality=85)
        tiles.append(im.resize((320, 180)))
    cols = 6
    sheet_im = Image.new("RGB", (cols * 320, math.ceil(len(tiles) / cols) * 180))
    for i, t in enumerate(tiles):
        sheet_im.paste(t, ((i % cols) * 320, (i // cols) * 180))
    sheet_im.save(OUT / "contact_sheet.jpg", quality=80)
    print(OUT / "contact_sheet.jpg")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("ground")
    g.add_argument("--effort", choices=["default", "none", "low"], default="default")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--format", choices=["box", "point"], default="box")
    dd = sub.add_parser("decide")
    dd.add_argument("--limit", type=int, default=0)
    sub.add_parser("sheet")
    for sp in (g, dd):
        sp.add_argument("--provider", choices=sorted(PROVIDERS), default="openrouter")
    args = p.parse_args(argv)
    {"ground": ground, "decide": decide, "sheet": sheet}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
