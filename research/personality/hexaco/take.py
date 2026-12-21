"""Quick-and-dirty HEXACO inventory taker for Loopy. Stdlib + fzf.

    uv run research/personality/hexaco/take.py            # 96-item short form
    uv run research/personality/hexaco/take.py --full     # all 238 items
    uv run research/personality/hexaco/take.py score      # re-score responses.json

Answer AS Loopy, Tinder style:

    ←  not me           →  that's me           space  meh / neither
    ↓  SO not me        ↑  SO me               0      doesn't apply to Loopy
    tab  add a note (why, in Loopy's voice)    backspace  previous    esc  quit

1-5 also work. Every answer autosaves to responses.json, so quit and resume freely.
Items are the public-domain IPIP scales for the HEXACO-PI constructs.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
ITEMS = json.loads((HERE / "items.json").read_text())["items"]
RESPONSES = HERE / "responses.json"
FACTORS = {
    "H": "Honesty-Humility",
    "E": "Emotionality",
    "X": "eXtraversion",
    "A": "Agreeableness",
    "C": "Conscientiousness",
    "O": "Openness to Experience",
}
KEYS = {"down": 1, "left": 2, "space": 3, "right": 4, "up": 5, "0": 0}
KEYS |= {str(n): n for n in range(1, 6)}
LEGEND = [
    "    ↑    SO me           (5 very accurate)",
    "    →    that's me       (4 moderately accurate)",
    "  space  meh             (3 neither)",
    "    ←    not me          (2 moderately inaccurate)",
    "    ↓    SO not me       (1 very inaccurate)",
    "    0    doesn't apply to Loopy",
    "   tab   note  ·  backspace  previous  ·  esc  quit",
]


def load() -> dict:
    return json.loads(RESPONSES.read_text()) if RESPONSES.exists() else {}


def save(responses: dict) -> None:
    RESPONSES.write_text(json.dumps(responses, indent=1, ensure_ascii=False))


def score(responses: dict) -> dict:
    """Facet and factor means on 1-5 after reverse-keying; 0 / missing are skipped."""
    facets: dict[str, list[float]] = {}
    for item in ITEMS:
        value = responses.get(item["id"], {}).get("value")
        if value:
            facets.setdefault(item["code"], []).append(
                value if item["key"] > 0 else 6 - value
            )
    names = {item["code"]: item["facet"] for item in ITEMS}
    out = {"factors": {}, "facets": {}}
    for code, values in facets.items():
        out["facets"][code] = dict(
            name=names[code], mean=round(statistics.mean(values), 2), n=len(values)
        )
    for letter, name in FACTORS.items():
        means = [f["mean"] for c, f in out["facets"].items() if c[0] == letter]
        if means:
            out["factors"][letter] = dict(
                name=name, mean=round(statistics.mean(means), 2)
            )
    return out


def bar(mean: float) -> str:
    filled = round((mean - 1) * 5)
    return "█" * filled + "·" * (20 - filled)


def write_results(responses: dict) -> str:
    result = score(responses)
    (HERE / "results.json").write_text(json.dumps(result, indent=1))
    lines = ["# Loopy HEXACO results", "", "Scale 1-5, 3 = midpoint.", ""]
    for letter, factor in result["factors"].items():
        lines += [f"## {factor['name']}  {factor['mean']:.2f}  `{bar(factor['mean'])}`", ""]
        for code, facet in result["facets"].items():
            if code[0] == letter:
                lines.append(
                    f"- {facet['name']}: {facet['mean']:.2f} `{bar(facet['mean'])}` (n={facet['n']})"
                )
        lines.append("")
    summary = "\n".join(lines)
    lines += ["## Item answers and notes", ""]
    for item in ITEMS:
        r = responses.get(item["id"])
        if r:
            sign = "+" if item["key"] > 0 else "−"
            note = f" — _{r['note']}_" if r.get("note") else ""
            lines.append(
                f"- [{item['code']} {sign}] {item['text']} **{r['value'] or 'n/a'}**{note}"
            )
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    return summary


def ask(item: dict, index: int, total: int, previous: dict | None) -> str:
    """One fzf card. Returns the pressed key name ('' on esc / ctrl-c)."""
    header = f"\n   I, Loopy…\n\n   {item['text']}\n"
    if previous:
        header += f"\n   (answered {previous['value']}" + (
            f" · note: {previous['note']}" if previous.get("note") else ""
        ) + ")\n"
    done = round(30 * index / total)
    proc = subprocess.run(
        [
            "fzf", "--disabled", "--no-info", "--no-sort", "--reverse", "--no-mouse",
            "--prompt", " ", "--pointer", " ", "--border", "rounded",
            "--border-label", f" {index + 1}/{total} {'━' * done}{'┄' * (30 - done)} ",
            "--header", header, "--header-first", "--margin", "2,6",
            "--color", "header:bold,fg:dim,fg+:dim,bg+:-1,label:yellow",
            "--expect", ",".join([*KEYS, "bspace", "tab", "esc"]),
        ],
        input="\n".join(LEGEND), stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    return proc.stdout.split("\n", 1)[0] if proc.stdout else ""


def take(items: list[dict]) -> None:
    responses = load()
    unanswered = (
        k for k, item in enumerate(items)
        if responses.get(item["id"], {}).get("value") is None
    )
    i = next(unanswered, len(items))
    while i < len(items):
        item = items[i]
        key = ask(item, i, len(items), responses.get(item["id"]))
        if key in KEYS:
            note = responses.get(item["id"], {}).get("note", "")
            responses[item["id"]] = dict(value=KEYS[key], note=note)
            save(responses)
            i += 1
        elif key == "bspace":
            i = max(0, i - 1)
        elif key == "tab":
            print(f"\n  {item['text']}")
            note = input("  Loopy's note > ").strip()
            entry = responses.setdefault(item["id"], dict(value=None, note=""))
            entry["note"] = note
            save(responses)
            if entry["value"] is not None:
                i += 1
        elif key in ("", "esc"):
            print(f"Paused at {i + 1}/{len(items)}. Run again to resume.")
            return
    print(write_results(responses))
    print(f"Wrote {HERE / 'results.md'} and results.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", nargs="?", choices=["score"])
    parser.add_argument("--full", action="store_true", help="all 238 items")
    args = parser.parse_args()
    if args.command == "score":
        print(write_results(load()))
        return
    items = [item for item in ITEMS if args.full or item["short"]]
    random.Random(7).shuffle(items)  # fixed order so resume and --full stay stable
    take(items)


if __name__ == "__main__":
    main()
