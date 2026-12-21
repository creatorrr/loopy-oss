
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))
"""Latency of the three-question ticket request when N clients fire at the same moment.  conc_probe.py N [think_budget] [gap_s] [prime_copies]"""
import statistics as st, sys, threading, time
import eval_items as E
from ar_read import ARReader, THINK_SEED
n = int(sys.argv[1]); budget = int(sys.argv[2]) if len(sys.argv) > 2 else 0
gap = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0; copies = int(sys.argv[4]) if len(sys.argv) > 4 else 2
r = ARReader(prime_copies=copies); rounds = 6; walls = []; barrier = threading.Barrier(n)
def worker(k):
    for i in range(rounds):
        barrier.wait()
        o = r.read({"ticket": E.TICKET_ITEMS[(i + k) % 6][1]}, E.TICKET_QUESTIONS, think_budget=budget, think_prefix=THINK_SEED if budget else "", seed=1)
        if i: walls.append(o["log"]["wall_ms"])
        time.sleep(gap)
ts = [threading.Thread(target=worker, args=(k,)) for k in range(n)]
[t.start() for t in ts]; [t.join() for t in ts]
print(f"concurrency {n} think {budget} gap {gap}s copies {copies}: per-request wall median {round(st.median(walls))} ms, max {round(max(walls))} ms")
