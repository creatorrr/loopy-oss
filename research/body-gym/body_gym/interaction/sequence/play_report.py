"""Check identical decisions, actual admissions and gesture travel on Play replays."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .verify import check, read
from .vivid_report import STORIES, compare

PANELS = (
    "brief",
    "extras",
    "clauses",
    "generated-test",
    "generated-prospective",
    "prefix",
    *STORIES,
)
ARMS = ("final-original", "final-brisk")


def outcomes(log):
    result = Counter()
    events = log["events"]
    result.update(
        played=log["played"], continued=log["continued"], decisions=len(events)
    )
    for i, e in enumerate(events):
        if e["status"] == "admitted" and e.get("decision") in (
            "quotation",
            "double-take",
        ):
            result[e["decision"]] += 1
        if e["status"] == "rejected":
            result["rejected"] += 1
        if e["status"] != "admitted" or not e["action"].get("playback_gesture"):
            continue
        result["admitted"] += 1
        # Observe disappearance at least 80 ms before the planned end.
        stop = e["start"] + e["duration"]
        for later in events[i + 1 :]:
            if later["t"] >= stop - 3:
                break
            if later["remaining"] <= 0:
                result["early_end"] += 1
                if e["action"].get("celebration_phase") is None:
                    result["single_early_end"] += 1
                break
    return result


def audit(root):
    totals = {arm: Counter() for arm in ARMS}
    motion = compare(root, PANELS, arms=ARMS, forward="recorded")
    for panel, group in motion["panels"].items():
        for row in group["rows"]:
            stem = row["id"] + ".json"
            source = read(root / panel / "v62" / stem)

            def events(x):
                return [(e["t"], e["start"], e["action"]) for e in x["events"]]

            logs = [read(root / panel / arm / stem) for arm in ARMS]
            for arm, log in zip(ARMS, logs, strict=True):
                check(
                    events(log) == events(source)
                    and not log["extra_calls"]
                    and not log["skipped_calls"],
                    "Changed prediction stream " + stem,
                )
                totals[arm].update(outcomes(log))
            row["status_changes"] = [
                (x["t"], x["status"], y["status"])
                for x, y in zip(*[q["events"] for q in logs], strict=True)
                if x["status"] != y["status"]
            ]
            row["continued"] = logs[1]["continued"]
            row["played"] = logs[1]["played"]
    motion["counts"] = totals
    return motion


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    result = audit(root)
    print(result["counts"], result["matched"]["all"])
    (root / "playful-motion.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
