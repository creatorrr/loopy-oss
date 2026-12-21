
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))
"""Three-question ticket latency with an idle gap between requests, as a robot would produce them.  gap_probe.py GAP_S"""
import statistics as st, sys, time
import eval_items as E
from ar_read import ARReader
gap = float(sys.argv[1]); r = ARReader(); walls = []; primed = 0
for i in range(9):
    o = r.read({"ticket": E.TICKET_ITEMS[i % 6][1]}, E.TICKET_QUESTIONS)
    if i >= 2: walls.append(o["log"]["wall_ms"]); primed += o["log"]["slot_was_primed"]
    time.sleep(gap)
print(f"gap {gap}s: wall median {round(st.median(walls))} ms, max {round(max(walls))} ms, primed {primed}/{len(walls)}")
