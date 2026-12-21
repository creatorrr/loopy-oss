"""Standalone plot of the completed offline experiment."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = json.loads(args.results.read_text())
    summary = result["summary"]
    if not summary["complete"]:
        raise SystemExit("incomplete experiment")
    fig, (ax, families_ax) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.25]})
    colors = ["#8796A5", "#147D92", "#BC8248"]
    arms = [("baseline", "Greedy"), ("selected", "Useful + safe selection"), ("safety_only", "Safety-only selection")]
    metrics = [("safe", "Paths pass\nmodeled checks"), ("semantic", "Played gesture\npredicate passes"), ("useful_safe", "Useful gesture\nand modeled-safe paths")]
    x = np.arange(len(metrics))
    for i, (arm, label) in enumerate(arms):
        values = [100*summary["overall"][arm][key] for key, _ in metrics]
        bars = ax.bar(x+(i-1)*.24, values, .23, label=label, color=colors[i])
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
    ax.set_xticks(x, [label for _, label in metrics], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Held-out outcomes (%)")
    ax.set_title("Overall, across eight starting poses")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    families = list(summary["by_family"])
    y = np.arange(len(families))
    for i, (arm, label) in enumerate(arms):
        values = [100*summary["by_family"][f][arm]["useful_safe"] for f in families]
        families_ax.barh(y+(i-1)*.24, values, .23, label=label, color=colors[i])
    families_ax.set_yticks(y, [f.replace("_", " ") for f in families])
    families_ax.invert_yaxis()
    families_ax.set_xlim(0, 100)
    families_ax.set_xlabel("Useful gesture and modeled-safe paths (%)")
    families_ax.set_title("Breakdown by gesture family")
    for panel in (ax, families_ax):
        panel.spines[["top", "right"]].set_visible(False)
        panel.set_axisbelow(True)
    ax.grid(axis="y", alpha=.15)
    families_ax.grid(axis="x", alpha=.15)
    fig.suptitle("Reachy Motion Planner 4B: offline candidate selection", fontsize=16, x=.07, ha="left")
    fig.text(.07, .02, "30 prompts · 8 recipes each · 8 starting poses · selection and evaluation seeds separated\nSafety is model-based; gesture quality is a kinematic proxy. No robot test.", fontsize=9, color="#475569")
    fig.tight_layout(rect=[.03, .1, 1, .93])
    fig.savefig(args.out, dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    main()
