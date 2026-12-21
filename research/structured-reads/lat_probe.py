
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))
"""Median latency of the three-question ticket request and its parts, against whatever llama-server is up."""
import statistics as st, sys
import eval_items as E
from ar_read import ARReader
r = ARReader(); label = sys.argv[1] if len(sys.argv) > 1 else ""
runs = [r.read({"ticket": E.TICKET_ITEMS[i % 6][1]}, E.TICKET_QUESTIONS) for i in range(9)][2:]
med = lambda xs: round(st.median(xs))
print(label.ljust(34), "wall", med(x["log"]["wall_ms"] for x in runs), "| q1", med(x["log"]["forward_ms"][0] for x in runs),
      "q2", med(x["log"]["forward_ms"][1] for x in runs), "q3", med(x["log"]["forward_ms"][2] for x in runs),
      "| processed", runs[-1]["log"]["tokens_processed"], "cached", runs[-1]["log"]["tokens_cached"])
