"""Search the Reachy Mini massive motion library by text similarity. Offline; never touches the robot.

    python research/motion-library/search.py "startled by a loud noise" -k 5
    python research/motion-library/search.py "curious tilt toward the left" --usable --json

Ranges are relative to each clip's first frame, in Loopy's conventions:
pitch + = down, yaw + = left, roll + = right ear down; antennas right/left
joint degrees (right negative and left positive swing the ears back and
down). ``fit`` columns give the MoveSpec scale/speed that keep the writer
from bending the clip.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embedder import DEFAULT_MODEL, MODELS, Embedder  # noqa: E402
from index import DEFAULT_TEXT, TEXT_MODES, load_index, search  # noqa: E402


def fmt_range(lo: float, hi: float, unit: str = "") -> str:
    return f"{lo:+.0f}..{hi:+.0f}{unit}"


def render(hits: list[dict], query: str, elapsed_ms: float) -> str:
    lines = [f'query: "{query}"  ({elapsed_ms:.1f} ms embed+rank)']
    for rank, h in enumerate(hits, 1):
        r = h["ranges"]
        flags = f"  [{', '.join(h['flags'])}]" if h["flags"] else ""
        lines.append(f"{rank}. {h['score']:.3f}  ep {h['episode']} ({h['id']}, {h['source']})  "
                     f"{h['duration']:.1f}s{flags}")
        lines.append(f"   prompt: {h['prompt']}")
        if h["idea"]:
            lines.append(f"   idea:   {h['idea']}")
        lines.append(f"   {h['motion']}")
        lines.append(f"   head deg  pitch {fmt_range(*r['pitch'])}  yaw {fmt_range(*r['yaw'])}  "
                     f"roll {fmt_range(*r['roll'])}  body {fmt_range(*r['body'])}")
        lines.append(f"   ears deg  right {fmt_range(*r['right'])}  left {fmt_range(*r['left'])}   "
                     f"fit scale {h['scale']:.2f} speed {h['speed']:.2f}  usable {'yes' if h['usable'] else 'no'}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    ap.add_argument("--text", default=DEFAULT_TEXT, choices=TEXT_MODES)
    ap.add_argument("--usable", action="store_true", help="only episodes that pass the usable screen")
    ap.add_argument("--all-variants", action="store_true",
                    help="keep several episodes with the same prompt (astra and astra_lively share prompts)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    index = load_index(args.model, args.text)
    embedder = Embedder(args.model, threads=args.threads)
    embedder.encode("warm up", query=True)
    t0 = time.perf_counter()
    hits = search(index, embedder, args.query, args.k, usable_only=args.usable, dedupe=not args.all_variants)
    elapsed = (time.perf_counter() - t0) * 1000
    if args.json:
        print(json.dumps({"query": args.query, "ms": round(elapsed, 2), "hits": hits}, indent=2))
    else:
        print(render(hits, args.query, elapsed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
