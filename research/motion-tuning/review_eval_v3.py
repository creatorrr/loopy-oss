"""Build a local blind review page from captured v3 development replays.

Only review.html is shared with a reviewer. private/mapping.json contains the
identities needed to interpret downloaded ratings, and must stay separate.
This helper consumes existing results; it never generates or scores motion.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import os
from pathlib import Path

VERSION = "motion-blind-review-v1"
FIELDS = ("roll", "pitch", "yaw", "body", "right", "left", "x", "y", "z")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read_json(path, receipts):
    data = path.read_bytes()
    receipts[str(path)] = sha256(data)
    return json.loads(data)


def read_rows(path, receipts):
    data = path.read_bytes()
    receipts[str(path)] = sha256(data)
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def inside(run, relative):
    path = Path(relative)
    if path.is_absolute() or not path.parts:
        raise ValueError("Run artifact paths must be relative")
    resolved = (run / path).resolve()
    if not resolved.is_relative_to(run):
        raise ValueError("Run artifact path escapes the run")
    return resolved


def comparison_candidates(selection):
    candidates = selection["candidates"]
    by_name = {c["name"]: c for c in candidates}
    if len(by_name) != len(candidates):
        raise ValueError("Duplicate selection candidate names")
    chosen = selection["selected"]
    selected = by_name[chosen["name"]]
    if chosen.get("policy_sha256", selected["policy_sha256"]) != selected["policy_sha256"]:
        raise ValueError("Selected policy disagrees with its candidate")
    sft = by_name["linear-0"]
    if selected["policy_sha256"] == sft["policy_sha256"]:
        pair = (sft, by_name["linear-1"])
        reason = "Selected policy equals SFT; compare SFT and RL endpoints."
    else:
        pair = (selected, sft)
        reason = "Compare selected policy and SFT endpoint."
    if pair[0]["policy_sha256"] == pair[1]["policy_sha256"]:
        raise ValueError("Both comparison policies are identical")
    return pair, reason


def captured_tasks(tasks):
    """Match eval_v3's capture rule without choosing examples by their outcome."""
    selected = [t for t in tasks if t["split"] == "dev"]
    if len({t["id"] for t in selected}) != len(selected):
        raise ValueError("Duplicate development tasks")
    output = []
    for family in sorted({t["family"] for t in selected}):
        cases = [t for t in selected if t["family"] == family and t["track"] == "natural" and t["state"] == "a"]
        if not cases:
            raise ValueError(f"No captured natural task for {family}")
        task = min(cases, key=lambda t: t["id"])
        seeds = task["generator_seeds"]
        if len(seeds) != 4 or len(set(seeds)) != 4 or any(type(s) is not int for s in seeds):
            raise ValueError("Blind review requires the four frozen generator draws")
        if set(task["origin"]) != set(FIELDS) or any(not math.isfinite(v) for v in task["origin"].values()):
            raise ValueError("Invalid task pose")
        output.append(task)
    if not output:
        raise ValueError("No development tasks")
    return output


def blind_order(tasks, pair):
    """Deterministic, balanced side allocation; seed material stays private."""
    seed = canonical([VERSION, [c["policy_sha256"] for c in pair]])
    ordered = sorted(tasks, key=lambda t: sha256(b"task-order" + seed + t["id"].encode()))
    by_side = sorted(ordered, key=lambda t: sha256(b"side-order" + seed + t["id"].encode()))
    first_on_a = {t["id"] for t in by_side[:(len(ordered) + 1) // 2]}
    return [(task, (0, 1) if task["id"] in first_on_a else (1, 0)) for task in ordered]


def load_evaluation(run, candidate, tasks_sha256, receipts):
    directory = inside(run, candidate["dev_directory"])
    files = sorted(directory.glob("eval-rank*.jsonl"))
    manifests = sorted(directory.glob("manifest-rank*.json"))
    if not files or {p.stem.removeprefix("eval-") for p in files} != {
            p.stem.removeprefix("manifest-") for p in manifests}:
        raise ValueError("Evaluation records and rank manifests do not match")
    records, ranks, common = {}, set(), None
    for path in files:
        manifest = read_json(directory / path.name.replace("eval-", "manifest-").replace(".jsonl", ".json"), receipts)
        expected = dict(policy_sha256=candidate["policy_sha256"], tasks_sha256=tasks_sha256,
                        split="dev", task_scope="all", prompt_state="actual", generator_draws=4)
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("Blind review needs the matching complete actual-state dev evaluation")
        if path.stem != f"eval-rank{manifest['rank']}" or manifest["rank"] in ranks:
            raise ValueError("Invalid evaluation rank")
        ranks.add(manifest["rank"])
        comparable = {key: value for key, value in manifest.items() if key != "rank"}
        if common is not None and comparable != common:
            raise ValueError("Mixed evaluation rank manifests")
        common = comparable
        for record in read_rows(path, receipts):
            if record["task_id"] in records:
                raise ValueError("Duplicate evaluation record")
            records[record["task_id"]] = record
    if ranks != set(range(common["world_size"])):
        raise ValueError("Incomplete evaluation rank set")
    return records, common


def record_traces(record, task):
    for field in ("group_id", "family", "track", "state", "state_required"):
        if record[field] != task[field]:
            raise ValueError("Evaluation task metadata mismatch")
    if record["scoring_origin"] != task["origin"] or record["prompt_origin"] != task["origin"]:
        raise ValueError("Blind review requires the actual task pose")
    result = record["result"]
    seeds = task["generator_seeds"]
    if result["expected_seeds"] != seeds:
        raise ValueError("Evaluation draw seeds do not match the task")
    if not result["valid"]:
        if result["rows"]:
            raise ValueError("Invalid evaluation contains partial draws")
        return [None] * len(seeds)
    if not record["terminated_with_eos"] or [row["seed"] for row in result["rows"]] != seeds:
        raise ValueError("Valid evaluation must terminate and include all ordered draws")
    traces = []
    for row in result["rows"]:
        trace = row.get("trajectory")
        if trace is None:
            raise ValueError("Captured trace missing from a valid natural task")
        if set(trace["fields"]) != set(FIELDS) or len(trace["fields"]) != len(FIELDS):
            raise ValueError("Unexpected schematic pose fields")
        if not math.isfinite(trace["dt"]) or trace["dt"] <= 0:
            raise ValueError("Invalid schematic sample interval")
        traces.append(trace)
    return traces


def score_control(packet_id, side, metric):
    name = f"{packet_id}-{side}-{metric}"
    options = '<option value="">Unrated</option>' + "".join(f'<option value="{n}">{n}</option>' for n in range(1, 6))
    return f'<label>{side} {metric} <select name="{name}" aria-label="{side} {metric}">{options}</select></label>'


def packet_html(packet):
    packet_id = packet["packet_id"]
    pose = " · ".join(f"{field} {packet['origin'][field]:g}{' m' if field in ('x', 'y', 'z') else '°'}" for field in FIELDS)
    panels = []
    for draw in range(4):
        sides = []
        for side in ("A", "B"):
            png = packet["views"][side][draw]
            if png is None:
                view = '<p class="unavailable">No schematic is available for this draw. You may mark the comparison unscorable.</p>'
            else:
                encoded = base64.b64encode(png).decode("ascii")
                view = (f'<button class="zoom" type="button" aria-label="Enlarge {side}, draw {draw + 1}">'
                        f'<img loading="lazy" width="1400" height="800" alt="{side}, draw {draw + 1}: chronological schematic" '
                        f'src="data:image/png;base64,{encoded}"></button>')
            sides.append(f'<div class="side"><h4>{side}</h4>{view}</div>')
        panels.append(f'<details class="draw"{" open" if draw == 0 else ""}><summary>Draw {draw + 1}</summary>'
                      f'<div class="pair">{"".join(sides)}</div></details>')
    choices = "".join(f'<label><input type="radio" name="{packet_id}-preference" value="{value}">{label}</label>'
                      for value, label in (("A", "Prefer A"), ("B", "Prefer B"), ("tie", "Tie"), ("unscorable", "Unscorable")))
    scores = "".join(score_control(packet_id, side, metric)
                     for side in ("A", "B") for metric in ("naturalness", "clarity"))
    return f'''<section data-packet="{packet_id}" id="{packet_id}">
<h2>Comparison {packet["number"]}</h2><p class="instruction">{html.escape(packet["instruction"])}</p>
<p class="pose">Settled starting pose: {html.escape(pose)}</p>
{"".join(panels)}<fieldset><legend>Across all four draws, which better expresses the request?</legend>{choices}</fieldset>
<details class="optional"><summary>Optional scores: 1 low, 5 high</summary><p>Naturalness: fluid, coherent expression. Clarity: how clearly the movement communicates the request.</p><div class="scores">{scores}</div></details>
<label class="notes">Optional notes<textarea name="{packet_id}-notes" rows="2"></textarea></label></section>'''


def review_html(packets, review_id):
    metadata = json.dumps(dict(schema=VERSION, review_id=review_id,
                               packets=[p["packet_id"] for p in packets]), separators=(",", ":"))
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; form-action 'none'; base-uri 'none'">
<title>Blind motion review</title><style>
:root{font:17px/1.5 system-ui,sans-serif;color:#183044;background:#f3f5f7}body{margin:0}main{max-width:1500px;margin:auto;padding:20px}
header,section{background:#fff;border:1px solid #d5dfe6;border-radius:12px;padding:22px;margin-bottom:22px}h1,h2,h4{margin-top:0}h4{margin-bottom:4px}
.instruction{font-size:1.2rem;font-weight:600}.pose{font-size:.88rem;color:#536374}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}.side{min-width:0}
summary{cursor:pointer;font-weight:600;padding:10px 0}.draw{border-top:1px solid #d5dfe6}.zoom{width:100%;background:none;border:0;padding:0;cursor:zoom-in}
img{display:block;width:100%;height:auto}.unavailable{min-height:150px;padding:30px;background:#f3f5f7}fieldset{border:0;padding:15px 0;display:flex;flex-wrap:wrap;gap:25px}
legend{font-weight:600;padding-top:18px}input[type=radio]{margin-right:7px;transform:scale(1.2)}.scores{display:flex;flex-wrap:wrap;gap:20px}select{font:inherit;margin-left:5px}
textarea{display:block;width:100%;box-sizing:border-box;font:inherit;margin-top:5px}.notes{display:block;margin-top:16px}button,input,select,textarea{accent-color:#2362a5}
button.action{border:0;border-radius:7px;background:#2362a5;color:white;padding:12px 20px;font:inherit;cursor:pointer}.toolbar{position:sticky;bottom:0;background:#fff;border-top:1px solid #d5dfe6;padding:14px;display:flex;align-items:center;gap:20px;flex-wrap:wrap}
dialog{width:min(1500px,94vw);max-width:94vw;border:1px solid #a5b5c2;border-radius:10px;padding:15px}dialog::backdrop{background:#000a}dialog button{font:inherit;margin-bottom:10px}.optional p{font-size:.9rem}
@media(max-width:750px){main{padding:10px}section,header{padding:14px}.pair{grid-template-columns:1fr}fieldset{gap:15px}}
</style></head><body><main><header><h1>Blind motion review</h1>
<p>Compare how clearly and naturally A and B express each request across all four draws. Open each draw before choosing a preference. Click any image to enlarge it.</p>
<p><strong>These are schematic numerical playbacks, not physical footage.</strong> Each sheet shows the played path and release tail, with front and side views in chronological order: left to right, then the next row. Static samples cannot establish smoothness between frames or physical safety.</p>
<p>Use “Unscorable” if these views are insufficient. Optional scores may stay blank. This page works offline; downloads contain only your entered ratings. Only share this HTML with reviewers; keep the separate mapping private.</p>
</header>''' + "".join(packet_html(p) for p in packets) + '''
<div class="toolbar"><button class="action" id="download" type="button">Download ratings (.jsonl)</button><span id="progress" aria-live="polite"></span><span id="storage"></span></div>
<dialog id="enlarged"><button type="button" id="close-view">Close enlarged view</button><img alt="Enlarged schematic"></dialog></main>
<script>
"use strict";
const packet = ''' + metadata + ''';
const storageKey = "motion-review-" + packet.review_id;
const controls = [...document.querySelectorAll("input, select, textarea")];
const progress = document.getElementById("progress");
function readRatings() {
  return packet.packets.map(id => {
    const picked = document.querySelector(`input[name="${id}-preference"]:checked`);
    const score = (side, metric) => {
      const value = document.querySelector(`[name="${id}-${side}-${metric}"]`).value;
      return value === "" ? null : Number(value);
    };
    return {schema: packet.schema, review_id: packet.review_id, packet_id: id,
      preference: picked ? picked.value : null,
      A: {naturalness: score("A", "naturalness"), clarity: score("A", "clarity")},
      B: {naturalness: score("B", "naturalness"), clarity: score("B", "clarity")},
      notes: document.querySelector(`[name="${id}-notes"]`).value};
  });
}
function update() {
  progress.textContent = `${readRatings().filter(row => row.preference !== null).length} / ${packet.packets.length} comparisons rated`;
  try {
    localStorage.setItem(storageKey, JSON.stringify(controls.map(el => ({name: el.name, value: el.value, checked: el.checked}))));
    document.getElementById("storage").textContent = "Draft saved in this browser. Download to keep a copy.";
  } catch (_) {
    document.getElementById("storage").textContent = "Draft storage unavailable; download before closing.";
  }
}
try {
  const saved = JSON.parse(localStorage.getItem(storageKey) || "[]");
  for (const el of controls) {
    const item = saved.find(row => row.name === el.name && (el.type !== "radio" || row.value === el.value));
    if (item) { if (el.type === "radio") el.checked = item.checked; else el.value = item.value; }
  }
} catch (_) { /* A fresh page is still fully usable without local storage. */ }
controls.forEach(el => el.addEventListener("input", update));
document.getElementById("download").addEventListener("click", () => {
  const text = readRatings().map(row => JSON.stringify(row)).join("\\n") + "\\n";
  const url = URL.createObjectURL(new Blob([text], {type: "application/x-ndjson"}));
  const link = document.createElement("a"); link.href = url;
  link.download = "motion-review-" + packet.review_id + ".jsonl";
  document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
const enlarged = document.getElementById("enlarged");
document.querySelectorAll("button.zoom").forEach(button => button.addEventListener("click", () => {
  enlarged.querySelector("img").src = button.querySelector("img").src;
  enlarged.showModal();
}));
document.getElementById("close-view").addEventListener("click", () => enlarged.close());
update();
</script></body></html>'''


def build_review(run, out):
    from motion_tuning.motion_render import VERSION as RENDER_VERSION
    from motion_tuning.motion_render import render

    run, out = Path(run).resolve(), Path(out).resolve()
    partial = out.with_name(f".{out.name}.partial")
    if out.exists() or partial.exists():
        raise FileExistsError("Use a fresh review output directory")
    receipts = {}
    selection_path, tasks_path = run / "selection.json", run / "suite/tasks-dev.jsonl"
    selection = read_json(selection_path, receipts)
    pair, reason = comparison_candidates(selection)
    tasks = captured_tasks(read_rows(tasks_path, receipts))
    evaluations = [load_evaluation(run, candidate, receipts[str(tasks_path)], receipts) for candidate in pair]
    # These inputs may differ by identity, but must share the numerical evaluator.
    for key in ("tasks_sha256", "source_sha256", "prepared_sha256", "eos_token_id", "max_new_tokens", "do_sample"):
        if evaluations[0][1].get(key) != evaluations[1][1].get(key):
            raise ValueError(f"Comparison evaluations differ in {key}")
    packets, private_packets = [], []
    for number, (task, order) in enumerate(blind_order(tasks, pair), start=1):
        packet_id = f"comparison-{number:02}"
        views, mappings = {}, {}
        for side, index in zip(("A", "B"), order, strict=True):
            record = evaluations[index][0][task["id"]]
            traces = record_traces(record, task)
            views[side] = [render(trace) if trace is not None else None for trace in traces]
            candidate = pair[index]
            mappings[side] = dict(candidate=candidate["name"], model=candidate["model"],
                policy_sha256=candidate["policy_sha256"], dev_directory=candidate["dev_directory"],
                invalid_reason=record["result"].get("error"),
                image_sha256=[sha256(image) if image is not None else None for image in views[side]])
        packets.append(dict(packet_id=packet_id, number=number, instruction=task["instruction"], origin=task["origin"], views=views))
        private_packets.append(dict(packet_id=packet_id, task_id=task["id"], family=task["family"],
                                    generator_seeds=task["generator_seeds"], sides=mappings))
    public_digest = [dict(packet_id=p["packet_id"], instruction=p["instruction"], origin=p["origin"],
                         images={side: [sha256(image) if image else None for image in images]
                                 for side, images in p["views"].items()}) for p in packets]
    review_id = sha256(canonical(public_digest))[:20]
    page = review_html(packets, review_id).encode()
    mapping = dict(schema=VERSION, review_id=review_id, comparison_reason=reason,
        selection_sha256=receipts[str(selection_path)], renderer_version=RENDER_VERSION,
        helper_sha256=sha256(Path(__file__).read_bytes()),
        renderer_sha256=sha256((Path(__file__).parent / "motion_tuning/motion_render.py").read_bytes()),
        source_files={str(Path(p).relative_to(run)): value for p, value in receipts.items()},
        review_html_sha256=sha256(page), packets=private_packets,
        evidence="Captured numerical playback only; no human ratings have been generated.")
    partial.mkdir(parents=True)
    (partial / "private").mkdir(mode=0o700)
    mapping_path = partial / "private/mapping.json"
    mapping_path.write_text(json.dumps(mapping, indent=2, allow_nan=False) + "\n")
    os.chmod(mapping_path, 0o600)
    (partial / "review.html").write_bytes(page)
    (partial / "README.txt").write_text(
        "Open review.html locally. Share only review.html with reviewers.\n"
        "private/mapping.json reveals model identities; keep it separate until ratings are complete.\n"
        "Use Download ratings to save your inputs as JSONL. Unanswered fields remain null.\n"
        "The schematic samples are numerical playback, not physical footage or hardware acceptance.\n")
    partial.rename(out)
    return dict(review_id=review_id, comparisons=len(packets), drawings=sum(
        image is not None for p in packets for images in p["views"].values() for image in images),
        html=str(out / "review.html"), private_mapping=str(out / "private/mapping.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_review(args.run, args.out), indent=2))


if __name__ == "__main__":
    main()
