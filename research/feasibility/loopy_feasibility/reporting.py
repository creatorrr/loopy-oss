"""Seed a run's report.md from the kit's EXPERIMENT_REPORT.md template.

Only fields the harness actually knows are filled; the rest stay blank for
the operator. The verdict line is never filled automatically.
"""
from __future__ import annotations

from .paths import KIT


def seed(experiment: str, run_id: str, status: str, fields: dict[str, str] | None = None,
         summary: list[str] | None = None) -> str:
    text = (KIT / "templates/EXPERIMENT_REPORT.md").read_text(encoding="utf-8")
    text = text.replace("# E__ · Run report", f"# {experiment} · Run report")
    text = text.replace("Status: NOT RUN", f"Status: {status}\n\nRun: `{run_id}`", 1)
    lines = []
    for line in text.splitlines():
        for label, value in (fields or {}).items():
            if line.strip() == f"- {label}:" and value:
                line = f"- {label}: {value}"
        lines.append(line)
    text = "\n".join(lines) + "\n"
    if summary:
        block = "## Harness summary (computed)\n\n" + "\n".join(summary) + "\n\n"
        text = text.replace("## Results", block + "## Results", 1)
    return text
