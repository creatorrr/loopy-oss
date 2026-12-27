"""Tables for one or more scored runs, with paired intervals that resample whole situation families.

    python -m body_gym.v70.report run.json [more.json] [--against reference.json]

Branches of one opening share most of their content, and so do two takes of one song, so neither
counts as independent evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .score import parts, pool, tallies

HEADLINE = ("balance", "acts", "keeps", "answer", "choice", "seen", "restraint", "target", "timely", "early", "fitting", "recovered",
            "duplicates", "fades", "false_starts_per_hour", "stopped", "stayed", "admitted_after_stop", "stop_deg",
            "settle_s", "directive", "order", "count", "step_target", "cue", "ending", "dance_sync", "precision", "recall",
            "dance_lag_s", "drift_ms_per_s", "lock_s", "reacquired", "reacquire_s", "overrun_s", "dance_beat",
            "dance_half", "dance_double", "dance_none", "label_true", "label_direction", "label_covered",
            "latency_s")
LOWER = frozenset({"early", "duplicates", "false_starts_per_hour", "admitted_after_stop", "stop_deg", "settle_s",
                   "dance_lag_s", "drift_ms_per_s", "lock_s", "reacquire_s", "overrun_s", "latency_s"})
PER_KIND = ("answer", "responded", "target", "timely", "early", "fitting", "recovered", "duplicates", "latency_s",
            "restraint", "fades")
DERIVED = frozenset({"balance", "acts", "keeps"})
FEW = 8  # clusters below which an interval is only a hint


def cluster(card):
    """The unit that is really independent: the song when there is one, else the shared opening."""
    return "song:" + card["songs"][0] if card["songs"] else card["opening"]


def _matrix(rows, clusters, keys, groups):
    """(clusters, keys, 2) sums, so a bootstrap draw is one matrix product."""
    out = np.zeros((len(groups), len(keys), 2))
    at, key = {g: i for i, g in enumerate(groups)}, {k: i for i, k in enumerate(keys)}
    for table, group in zip(rows, clusters, strict=True):
        for k, pair in table.items():
            out[at[group], key[k]] += pair
    return out


def bootstrap(cards, against=None, *, draws=2000, seed=0):
    """{kind: {part: dict(value, low, high, clusters[, reference, change, change_low, change_high])}}.

    Kind "" covers everything. With ``against``, only situations present in both runs count and both
    runs share every draw.
    """
    runs = [cards]
    if against is not None:
        shared = {c["id"] for c in cards} & {c["id"] for c in against}
        if not shared:
            raise ValueError("the runs share no situations")
        runs = [[c for c in rows if c["id"] in shared] for rows in (cards, against)]
    rows = [[tallies(c) for c in run] for run in runs]
    clusters = [[cluster(c) for c in run] for run in runs]
    keys, groups = sorted({k for run in rows for t in run for k in t}), sorted(set(clusters[0]))
    data = [_matrix(r, c, keys, groups) for r, c in zip(rows, clusters, strict=True)]
    rng = np.random.default_rng(seed)
    # The first row is the data itself.
    weights = np.r_[np.ones((1, len(groups))), rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), draws)]
    totals = [np.einsum("dg,gkp->kpd", weights, m) for m in data]
    return {kind: _intervals(totals, data, [i for i, k in enumerate(keys) if kind in ("", k[1])], keys, len(groups))
            for kind in ["", *sorted({k for _, k in keys} - {"all"})]}


def _intervals(totals, data, use, keys, groups):
    values = [parts({keys[i]: (total[i, 0], total[i, 1]) for i in use}) for total in totals]
    out = {}
    for part in sorted(set.intersection(*(set(v) for v in values))):
        columns = [i for i in use if keys[i][0] == part]
        judged = [int((m[:, columns, 1].sum(1) > 0).sum()) for m in data]
        row = dict(value=float(values[0][part][0]), clusters=groups if part in DERIVED else min(judged),
                   **_interval(values[0][part][1:]))
        if len(values) == 2:
            change = values[0][part] - values[1][part]
            row.update(reference=float(values[1][part][0]), change=float(change[0]),
                       **{f"change_{k}": v for k, v in _interval(change[1:]).items()})
        out[part] = row
    return out


def _interval(draws):
    draws = draws[np.isfinite(draws)]
    if len(draws) < 100:
        return dict(low=float("nan"), high=float("nan"))
    low, high = np.percentile(draws, [2.5, 97.5])
    return dict(low=float(low), high=float(high))


def _number(x):
    return "    -" if not np.isfinite(x) else f"{x:5.2f}" if abs(x) < 100 else f"{x:5.0f}"


def table(runs) -> str:
    """Every part for several runs side by side. ``balance`` never appears without its parts."""
    values = {name: parts(pool(map(tallies, cards))) for name, cards in runs.items()}
    lines = [f"{'':22s}" + "".join(f"{name[:9]:>10s}" for name in runs)]
    for part in HEADLINE:
        if any(part in v for v in values.values()):
            mark = " (low)" if part in LOWER else ""
            lines.append(f"{part + mark:22s}" + "".join(f"{_number(v.get(part, np.nan)):>10s}" for v in values.values()))
    danced = {name: [m["asset"] for c in cards for m in c["dance"] if m["wanted"]] for name, cards in runs.items()}
    lines.append(f"{'dances / songs':22s}" + "".join(f"{f'{len(x)}/{len(set(x))}':>10s}" for x in danced.values()))
    return "\n".join(lines)


def compare(cards, against=None, *, draws=2000) -> str:
    """One run with intervals, per part and per event kind, beside a reference when given."""
    found = bootstrap(cards, against, draws=draws)
    rows = found[""]
    lines = [f"{'part':28s}{'value':>7s}  {'95% interval':16s}{'n':>4s}"
             + ("" if against is None else f"{'ref':>8s}{'change':>8s}  95% interval")]

    def show(name, r):
        few = "?" if r["clusters"] < FEW else " "
        line = f"{name:28s}{_number(r['value']):>7s}  [{_number(r['low'])}, {_number(r['high'])}]{few}{r['clusters']:4d}"
        if "change" in r:
            sure = "*" if r["clusters"] >= FEW and (r["change_low"] > 0 or r["change_high"] < 0) else " "
            line += (f"{_number(r['reference']):>9s}{_number(r['change']):>8s}{sure} "
                     f"[{_number(r['change_low'])}, {_number(r['change_high'])}]")
        return line

    lines += [show(p + (" (low)" if p in LOWER else ""), rows[p]) for p in HEADLINE if p in rows]
    for kind, by in found.items():
        if kind and by.keys() & {"answer", "restraint"}:
            lines.append(f"\n{kind}")
            lines += [show("  " + p, by[p]) for p in PER_KIND if p in by]
    lines.append("\nn counts independent openings or songs judged in every run shown. "
                 f"'?' marks fewer than {FEW}: treat the interval as a hint."
                 + ("" if against is None else " '*' marks a change whose interval excludes zero with at least that many."))
    unscored = sum(c["unscored"] for c in cards)
    if unscored:
        lines.append(f"{unscored} events had no acceptable set and were not judged.")
    return "\n".join(lines)


def load(path):
    data = json.loads(Path(path).read_text())
    return data["name"], data["cards"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--against", type=Path)
    args = p.parse_args()
    runs = dict(load(r) for r in args.runs)
    reference = load(args.against) if args.against else None
    print(table(runs | ({reference[0]: reference[1]} if reference else {})))
    for name, cards in runs.items():
        print(f"\n== {name}" + (f" against {reference[0]}" if reference else ""))
        print(compare(cards, reference[1] if reference else None))


if __name__ == "__main__":
    main()
