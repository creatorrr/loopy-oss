#!/usr/bin/env python3
"""One entry point for the feasibility harnesses: ``run.py eNN <step> ...``.

    .venv/bin/python research/feasibility/run.py --help
    .venv/bin/python research/feasibility/run.py e01 run --provider rules

Offline steps need no robot, microphone, camera or network. Steps that touch
the robot or a paid API say so in their help and in experiments/ENN.md, and
default to printing their plan.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODULES = ("e00_baseline", "e01_decisions", "e02_orientation", "e03_fidelity", "e04_turns",
           "e05_skills", "e06_timing", "e07_slow", "e08_session", "e09_learned", "register")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="experiment", required=True)
    for name in MODULES:
        importlib.import_module(f"loopy_feasibility.{name}").add_parser(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = args.func(args)
    if inspect.isawaitable(result):
        result = asyncio.run(result)
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
