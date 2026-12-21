"""Where things live, and the two import roots the harnesses need."""
from __future__ import annotations

import datetime
import importlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEASIBILITY = HERE.parent
REPO = FEASIBILITY.parents[1]
KIT = FEASIBILITY / "kit"
FIXTURES = FEASIBILITY / "fixtures"
RUNS = FEASIBILITY / "runs"


def repo_imports() -> None:
    """Load this checkout's application and research/tool namespaces once."""
    for path in (REPO, REPO / "src"):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def kit_tool(name: str):
    """Import one of the kit's stdlib tools (score, score_ratings, common, ...).

    The kit's tools import each other as top-level modules, so its folder has
    to be on sys.path; the kit itself is never edited.
    """
    tools = str(KIT / "tools")
    if tools not in sys.path:
        sys.path.append(tools)
    return importlib.import_module(name)


def run_dir(experiment: str, label: str, root: Path | None = None, *, now=None) -> Path:
    """A fresh, uniquely named directory for one run's evidence."""
    if not re.fullmatch(r"E\d\d", experiment):
        raise ValueError(f"experiment id must look like E01, got {experiment!r}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", label):
        raise ValueError("label: 1-64 of letters, digits, _ . -")
    stamp = (now or datetime.datetime.now(datetime.UTC)).strftime("%Y%m%d-%H%M%S")
    base = (root or RUNS) / f"{stamp}-{experiment}-{label}"
    path, n = base, 1
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}-{n}")
    path.mkdir(parents=True)
    return path
