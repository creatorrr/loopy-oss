"""Secondary spline experiment, kept separate from the registered comparison."""

import json
import sys
from pathlib import Path

from .evaluate import evaluate, summarize


def followup(folder):
    out = folder / "followup"
    out.mkdir(exist_ok=True)
    for name in ("trial", "worker.jsonl"):
        link = out / name
        if not link.exists():
            link.symlink_to(Path("..") / name)
    arms = ("v62", "quintic", "AB5")
    result = summarize(evaluate(out, arms), arms)
    (out / "paired.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


if __name__ == "__main__":
    followup(Path(sys.argv[1]))
