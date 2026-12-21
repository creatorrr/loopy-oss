"""Eval harness for structured reads. Items and intended labels live in
eval_items.py and were committed before any of them was run.

    python eval.py            # loads the model itself (about five minutes)
    eval.run(reader)          # from a hold.py job, against the resident model

Writes results.json after every suite, then renders RESULTS.md from it.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))

import json
import platform
import re
import statistics
import time

import torch

import eval_items as E

RESULTS_JSON = "results.json"
PHASE5_STATE = {"ticket": E.TICKET_ITEMS[0][1]}


def _save(results):
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)


def _argmax_name(ans: dict) -> str:
    if "noul" in ans:
        return "yes" if ans["noul"] >= 0.5 else "no"
    p = ans["probabilities"]
    return max(p, key=p.get)


def _p_of(ans: dict, name: str) -> float:
    if "noul" in ans:
        return ans["noul"] if name == "yes" else 1 - ans["noul"]
    return ans["probabilities"][name]


def _expected_names(exp):
    if isinstance(exp, bool):
        return {"yes" if exp else "no"}
    return set(exp)


def _record(rows, suite, item, qid, ans, exp, log):
    want = _expected_names(exp)
    got = _argmax_name(ans)
    rows.append({
        "suite": suite, "item": item, "question": qid, "want": sorted(want), "got": got,
        "ok": got in want, "p_want": round(sum(_p_of(ans, w) for w in want), 4),
        "confidence": ans["confidence"], "reads": ans["reads"], "agreement": ans["agreement"],
        "stderr": ans["stderr"], "h1": ans["h1"], "label_mass": ans["label_mass"],
        "wall_ms": round(log["wall_ms"], 1), "prefill_ms": round(log["prefill_ms"], 1),
        "forward_ms": [round(x, 1) for x in log["forward_ms"]], "prompt_tokens": log["prompt_tokens"],
        "prefix_reused_tokens": log["prefix_reused_tokens"],
    })


def choice_q(instructions, names):
    return {"type": "choice", "instructions": instructions, "criteria": list(names)}


def suite_questions(suite):
    if suite == "prog":
        return {"language": choice_q("Which programming language is this code written in?", E.PROG_LANGS)}, None
    if suite == "human":
        return {"language": choice_q("Which language is this sentence written in?", E.HUMAN_LANGS)}, None
    if suite == "unit":
        return {"larger": choice_q("Which quantity is larger?", ["first", "second", "equal"])}, None
    if suite == "ticket":
        return E.TICKET_QUESTIONS, None
    if suite == "robot":
        return E.ROBOT_QUESTIONS, E.ROBOT_CONTEXT
    raise KeyError(suite)


def suite_items(suite):
    """(item name, state, {qid: expected}) triples."""
    if suite == "prog":
        return [(w, {"code": code}, {"language": {w}}) for w, code in E.PROG_ITEMS]
    if suite == "human":
        return [(w, {"sentence": s}, {"language": {w}}) for w, s in E.HUMAN_ITEMS]
    if suite == "unit":
        return [(f"{a} vs {b}", {"first": a, "second": b}, {"larger": {w}}) for w, a, b in E.UNIT_ITEMS]
    if suite == "ticket":
        return [(name, {"ticket": text}, exp) for name, text, exp in E.TICKET_ITEMS]
    if suite == "robot":
        return [(text[:40], {"heard": text}, exp) for text, exp in E.ROBOT_ITEMS]
    raise KeyError(suite)


def run_suite(reader, suite, rows, base_seed):
    questions, context = suite_questions(suite)
    for i, (name, state, expected) in enumerate(suite_items(suite)):
        r = reader.read(state, questions, seed=base_seed + i, context=context)
        for qid, exp in expected.items():
            if exp is None:
                continue
            _record(rows, suite, name, qid, r["answers"][qid], exp, r["log"])
        print(suite, name, {q: _argmax_name(a) for q, a in r["answers"].items()}, f"{r['log']['wall_ms']:.0f}ms", flush=True)


# ---- cross-check against ordinary generation ---------------------------------


@torch.no_grad()
def crosscheck(reader, results):
    out = []
    for suite, idx in E.CROSSCHECK:
        questions, context = suite_questions(suite)
        name, state, _ = suite_items(suite)[idx]
        qs = reader_parse(reader, questions)
        r = reader.read(state, questions, seed=7000 + idx, context=context)
        read_labels = {q.id: q.labels[q.names.index(_argmax_name(r["answers"][q.id]))] for q in qs}
        sys_text = __import__("structured_read").system_text(qs, context)
        ids = reader.prompt_ids(sys_text, json.dumps(state, ensure_ascii=False))
        torch.manual_seed(7000 + idx)
        torch.cuda.synchronize(); t = time.time()
        g = reader.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=64)
        torch.cuda.synchronize(); gen_ms = (time.time() - t) * 1000
        seq = g.sequences if hasattr(g, "sequences") else g
        text = reader.tok.decode(seq[0][ids.shape[1]:], skip_special_tokens=True)
        # Free generation does not always repeat the ids verbatim (it may write
        # "Question urgent: yes" or "id: F"), so labels are compared in order.
        gen_pairs = re.findall(r"^\s*([^:\n]+):\s*(\S+)\s*$", text.replace("thought\n", ""), flags=re.M)
        gen_labels = {k.strip(): v for k, v in gen_pairs}
        agree = [v for _, v in gen_pairs] == list(read_labels.values())
        passes = getattr(g, "decoder_forward_passes", None)
        out.append({"suite": suite, "item": name, "read": read_labels, "generated": gen_labels, "agree": agree,
                    "generated_text": text.strip()[:200], "generate_ms": round(gen_ms, 1),
                    "decoder_passes": (passes.tolist() if passes is not None else None),
                    "read_ms": round(r["log"]["wall_ms"], 1)})
        print("crosscheck", suite, name, "agree" if agree else "DISAGREE", read_labels, gen_labels, flush=True)
    results["crosscheck"] = out


def reader_parse(reader, questions):
    import structured_read
    return structured_read.parse_questions(questions)


# ---- latency and memory ------------------------------------------------------


def latency(reader, results):
    questions = E.TICKET_QUESTIONS
    lat = {"canvas": [], "requests": []}
    # decoder forward time and answers as a function of canvas width; four forced reads each
    import structured_read
    need = len(reader.template_for(structured_read.parse_questions(questions)).ids) + 1
    for width in (w for w in (16, 32, 64, 128, 256) if w >= need):
        runs = [reader.read(PHASE5_STATE, questions, seed=42, max_reads=4, gate=-1.0, canvas_length=width) for _ in range(3)]
        fw = [x for r in runs for x in r["log"]["forward_ms"]]
        a = runs[-1]["answers"]
        lat["canvas"].append({
            "canvas": width, "forward_ms_median": round(statistics.median(fw), 1), "forward_ms_min": round(min(fw), 1),
            "prefill_ms_median": round(statistics.median(r["log"]["prefill_ms"] for r in runs), 1),
            "peak_gib": round(max(r["log"]["peak_gib"] for r in runs), 2),
            "urgent": a["urgent"]["noul"], "team": a["team"]["probabilities"], "tone": a["tone"]["score"],
        })
        print("canvas", lat["canvas"][-1], flush=True)
    # whole-request wall time: one read and four reads; hooked and direct; prefix reuse on and off
    cases = [
        ("direct, prefix cached, 1 read", dict(mode="direct", reuse_prefix=True, max_reads=1)),
        ("direct, prefix cached, 4 reads", dict(mode="direct", reuse_prefix=True, max_reads=4, gate=-1.0)),
        ("direct, full prefill, 1 read", dict(mode="direct", reuse_prefix=False, max_reads=1)),
        ("direct, full prefill, 4 reads", dict(mode="direct", reuse_prefix=False, max_reads=4, gate=-1.0)),
        ("hooked (generate), 1 read", dict(mode="hooked", max_reads=1)),
        ("hooked (generate), 4 reads", dict(mode="hooked", max_reads=4, gate=-1.0)),
    ]
    for label, kw in cases:
        runs = [reader.read({"ticket": E.TICKET_ITEMS[i % 6][1]}, questions, seed=99 + i, **kw) for i in range(6)]
        runs = runs[1:]  # the first call may build the prefix cache
        lat["requests"].append({
            "case": label, "wall_ms_median": round(statistics.median(r["log"]["wall_ms"] for r in runs), 1),
            "prefill_ms_median": round(statistics.median(r["log"]["prefill_ms"] for r in runs), 1),
            "forward_ms_median": round(statistics.median(x for r in runs for x in r["log"]["forward_ms"]), 1),
            "prompt_tokens": runs[0]["log"]["prompt_tokens"], "prefix_reused_tokens": runs[-1]["log"]["prefix_reused_tokens"],
        })
        print("request", lat["requests"][-1], flush=True)
    # prefix reuse must not change the answer
    a = reader.read(PHASE5_STATE, questions, seed=5, reuse_prefix=True, max_reads=1)["answers"]
    b = reader.read(PHASE5_STATE, questions, seed=5, reuse_prefix=False, max_reads=1)["answers"]
    lat["prefix_reuse_max_abs_prob_diff"] = max(
        abs(a[q]["probabilities"][k] - b[q]["probabilities"][k]) for q in a for k in a[q]["probabilities"]
    )
    results["latency"] = lat


def environment(reader):
    import transformers
    return {
        "torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0), "python": platform.python_version(), "kernel": platform.release(),
        "load_s": round(reader.load_s, 1), "weights_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
        "experts_implementation": getattr(reader.model.config.text_config, "_experts_implementation", None),
        "attn_implementation": reader.model.config.text_config._attn_implementation,
    }


def run(reader, suites=("prog", "human", "unit", "ticket", "robot"), do_crosscheck=True, do_latency=True, resume=False):
    results = {"environment": environment(reader), "rows": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if resume:  # keep suites that already ran; redo only what is missing
        results = json.load(open(RESULTS_JSON))
    reader.read(PHASE5_STATE, E.TICKET_QUESTIONS, seed=1, max_reads=1)  # warm the kernels
    for n, suite in enumerate(suites):
        if any(r["suite"] == suite for r in results["rows"]):
            continue
        run_suite(reader, suite, results["rows"], base_seed=1000 * (n + 1))
        _save(results)
    if do_crosscheck:
        crosscheck(reader, results); _save(results)
    if do_latency:
        latency(reader, results); _save(results)
    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save(results)
    return results


if __name__ == "__main__":
    from structured_read import Reader
    run(Reader())
