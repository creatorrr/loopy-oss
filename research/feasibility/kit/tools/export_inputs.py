#!/usr/bin/env python3
"""Export only observable provider inputs. Never reads evaluator gold labels."""
import argparse
import json
import random
from common import read_jsonl, unique


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases")
    p.add_argument("--seed", type=int, default=20260927)
    args = p.parse_args()
    try:
        cases = list(unique(read_jsonl(args.cases), "case_id").values())
        random.Random(args.seed).shuffle(cases)
        for c in cases:
            if set(c["input"]) != {"question", "options", "state"}:
                raise ValueError("input must contain only question, options, state")
            print(json.dumps({"case_id": c["case_id"], "input": c["input"]}, ensure_ascii=False))
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))
