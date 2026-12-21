
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))
"""One suite with a thinking budget before the read.  think_suite.py SUITE BUDGET TAG [SEED_KEY]"""
import json, sys
import eval as ev
from ar_read import THINK_SEED, ARReader
SEEDS = {
    "none": "",
    "keyfact": THINK_SEED,
    "basically": "Quick take: basically, ",
}
suite, budget, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
seed_key = sys.argv[4] if len(sys.argv) > 4 else "none"
r = ARReader(); questions, context = ev.suite_questions(suite); rows = []
for name, state, expected in ev.suite_items(suite):
    o = r.read(state, questions, context=context, think_budget=budget, think_prefix=SEEDS[seed_key], seed=1)
    for qid, exp in expected.items():
        if exp is None: continue
        ev._record(rows, suite, name, qid, o["answers"][qid], exp, o["log"])
        rows[-1].update(think_tokens=o["think"]["tokens"], closed_itself=o["think"]["closed_itself"],
                        think_ms=round(o["think"]["ms"]), thought=o["think"]["text"][:400])
    print(name[:40], [(x["question"], x["got"], x["ok"]) for x in rows if x["item"] == name], o["think"]["tokens"], round(o["log"]["wall_ms"]), flush=True)
json.dump({"suite": suite, "budget": budget, "seed": SEEDS[seed_key], "rows": rows}, open(f"think_{suite}_{tag}_{budget}_{seed_key}.json", "w"), indent=1, ensure_ascii=False)
import statistics as st
print("SCORE", suite, budget, seed_key, sum(x["ok"] for x in rows), "/", len(rows), "closed", sum(x["closed_itself"] for x in rows), "median wall s", round(st.median(x["wall_ms"] for x in rows) / 1000, 1))
