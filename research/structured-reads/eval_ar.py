"""The same eval as eval.py, against an autoregressive model behind llama-server.

Items, intended labels, questions and scoring all come from eval_items.py and
eval.py unchanged; only the reader differs (ar_read.ARReader).

    ./serve_llama.sh MODEL.gguf [MMPROJ.gguf]          # in another shell
    python eval_ar.py --tag qwen38-27b-q6 --style lines

Writes results_ar_<tag>_<style>.json.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))

import argparse
import json
import re
import statistics
import subprocess
import time

import eval as ev
import eval_items as E
from ar_read import ARReader

SUITES = ("prog", "human", "unit", "ticket", "robot")


def run_suite(reader, suite, rows):
    questions, context = ev.suite_questions(suite)
    for name, state, expected in ev.suite_items(suite):
        r = reader.read(state, questions, context=context)
        for qid, exp in expected.items():
            if exp is None:
                continue
            ev._record(rows, suite, name, qid, r["answers"][qid], exp, r["log"])
            rows[-1].update(floored=r["answers"][qid]["floored"], argmax_is_label=r["answers"][qid]["argmax_is_label"],
                            tokens_processed=r["log"]["tokens_processed"], warm_ms=round(r["log"]["warm_ms"], 1))
        print(suite, name, {q: ev._argmax_name(a) for q, a in r["answers"].items()}, f"{r['log']['wall_ms']:.0f}ms", flush=True)


def crosscheck(reader, results):
    out = []
    for suite, idx in E.CROSSCHECK:
        questions, context = ev.suite_questions(suite)
        name, state, _ = ev.suite_items(suite)[idx]
        qs = ev.reader_parse(reader, questions)
        r = reader.read(state, questions, context=context)
        read_labels = [q.labels[q.names.index(ev._argmax_name(r["answers"][q.id]))] for q in qs]
        g = reader.generate(state, questions, context=context)
        text = g["text"].strip()
        if reader.style == "compact":
            gen_labels = text.split()
        else:
            gen_labels = [v for _, v in re.findall(r"^\s*([^:\n]+):\s*(\S+)\s*$", text, flags=re.M)]
        agree = gen_labels == read_labels
        out.append({"suite": suite, "item": name, "read": read_labels, "generated": gen_labels, "agree": agree,
                    "generated_text": text[:200], "generate_ms": round(g["ms"], 1),
                    "generated_tokens": g["timings"].get("predicted_n"), "read_ms": round(r["log"]["wall_ms"], 1)})
        print("crosscheck", suite, name, "agree" if agree else "DISAGREE", read_labels, gen_labels, flush=True)
    results["crosscheck"] = out


def latency(reader, results):
    questions = E.TICKET_QUESTIONS
    one = {"urgent": questions["urgent"]}
    cold = ARReader(str(reader.http.base_url), n_probs=reader.n_probs, style=reader.style, prime=False)
    cases = [
        ("3 questions, system prefix cached", reader, questions, lambda i: {}),
        ("1 question, system prefix cached", reader, one, lambda i: {}),
        ("3 questions, schema never seen before (full prefill once)", cold, questions, lambda i: {"context": f"Request {time.time_ns()}."}),
        ("3 questions, prompt cache off (full prefill per question)", cold, questions, lambda i: {"cache_prompt": False}),
    ]
    lat = []
    for label, rd, qn, kw in cases:
        runs = [rd.read({"ticket": E.TICKET_ITEMS[i % 6][1]}, qn, **kw(i)) for i in range(7)]
        runs = runs[1:]  # the first call may include the warm-up
        lat.append({
            "case": label, "wall_ms_median": round(statistics.median(r["log"]["wall_ms"] for r in runs), 1),
            "wall_ms_min": round(min(r["log"]["wall_ms"] for r in runs), 1),
            "first_question_ms_median": round(statistics.median(r["log"]["forward_ms"][0] for r in runs), 1),
            "later_question_ms_median": round(statistics.median([x for r in runs for x in r["log"]["forward_ms"][1:]] or [0]), 1),
            "prompt_tokens": runs[0]["log"]["prompt_tokens"], "tokens_processed": runs[-1]["log"]["tokens_processed"],
            "prefix_reused_tokens": runs[-1]["log"]["prefix_reused_tokens"],
        })
        print("request", lat[-1], flush=True)
    results["latency"] = {"requests": lat}


def gpumem() -> str:
    try:
        return subprocess.run(["./gpumem.sh"], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


def run(reader, tag, suites=SUITES):
    path = f"results_ar_{tag}_{reader.style}.json"
    results = {"environment": {"backend": "llama-server", "model_path": reader.model_path, "style": reader.style,
                               "n_probs": reader.n_probs, "build": reader.props.get("build_info"),
                               "gpu_memory_loaded": gpumem()},
               "rows": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    def save():
        json.dump(results, open(path, "w"), indent=1, ensure_ascii=False)

    reader.read(ev.PHASE5_STATE, E.TICKET_QUESTIONS)  # warm the kernels
    for suite in suites:
        run_suite(reader, suite, results["rows"])
        save()
    crosscheck(reader, results)
    save()
    latency(reader, results)
    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    rows = results["rows"]
    for suite in suites:
        rs = [r for r in rows if r["suite"] == suite]
        print(f"{suite}: {sum(r['ok'] for r in rs)}/{len(rs)}")
    print("misses:", [(r["suite"], r["item"], r["question"], r["got"], r["p_want"]) for r in rows if not r["ok"]])
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--style", default="lines", choices=("lines", "compact"))
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--n-probs", type=int, default=64)
    a = ap.parse_args()
    run(ARReader(a.url, n_probs=a.n_probs, style=a.style), a.tag)
