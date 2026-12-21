
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))
"""All five suites under the service's default policy: read, and think briefly only when unsure.

    python eval_auto.py TAG [FLOOR] [BUDGET] [GAP_S]     GAP_S: idle time between requests
"""
import json, statistics as st, sys, time
import eval as ev
from ar_read import ARReader
tag = sys.argv[1]; floor = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7; budget = int(sys.argv[3]) if len(sys.argv) > 3 else 25
gap = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
r = ARReader(); rows = []; reqs = []
r.read(ev.PHASE5_STATE, ev.E.TICKET_QUESTIONS)
for suite in ("prog", "human", "unit", "ticket", "robot"):
    questions, context = ev.suite_questions(suite)
    for name, state, expected in ev.suite_items(suite):
        o = r.read_auto(state, questions, context=context, floor=floor, think_budget=budget, seed=1)
        reqs.append({"suite": suite, "item": name, "escalated": o["escalated"], "wall_ms": round(o["log"]["wall_ms"])})
        for qid, exp in expected.items():
            if exp is None: continue
            ev._record(rows, suite, name, qid, o["answers"][qid], exp, o["log"])
            rows[-1]["escalated"] = bool(o["escalated"])
            if o["escalated"]:
                rows[-1]["first_got"] = ev._argmax_name(o["first_answers"][qid])
        print(suite, name[:40], "escalated" if o["escalated"] else "", round(o["log"]["wall_ms"]), flush=True)
        time.sleep(gap)
json.dump({"floor": floor, "budget": budget, "gap_s": gap, "model_path": r.model_path, "rows": rows, "requests": reqs},
          open(f"auto_{tag}_{floor}_{budget}_gap{gap}.json", "w"), indent=1, ensure_ascii=False)
for suite in ("prog", "human", "unit", "ticket", "robot"):
    rs = [x for x in rows if x["suite"] == suite]; print(f"{suite}: {sum(x['ok'] for x in rs)}/{len(rs)}")
w = [x["wall_ms"] for x in reqs]; e = [x for x in reqs if x["escalated"]]
print("TOTAL", sum(x["ok"] for x in rows), "/", len(rows), "| requests", len(reqs), "escalated", len(e),
      "| wall ms median", st.median(w), "mean", round(st.mean(w)), "| fast median", st.median(x["wall_ms"] for x in reqs if not x["escalated"]),
      "| escalated median", st.median(x["wall_ms"] for x in e) if e else None)
print("misses", [(x["suite"], x["item"], x["question"], x["got"], x["confidence"], x["escalated"]) for x in rows if not x["ok"]])
print("flipped wrong by thought", [(x["item"], x["question"]) for x in rows if x["escalated"] and not x["ok"] and x.get("first_got") in x["want"]])
