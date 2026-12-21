#!/usr/bin/env python3
"""Check bundle structure, fixture joins and local documentation links."""
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from common import dump, read_jsonl, unique
from check_contracts import check
from score import score, validate_cases
from score_ratings import score_ratings

ROOT = Path(__file__).resolve().parents[1]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"href", "src"} and value:
                self.links.append(value)


def main():
    cases = unique(read_jsonl(ROOT/"fixtures/decision_cases.jsonl"), "case_id")
    gold = unique(read_jsonl(ROOT/"fixtures/gold/decision_gold.jsonl"), "case_id")
    validate_cases(cases, gold)
    for c in cases.values():
        if set(c["input"]) != {"question", "options", "state"}:
            raise ValueError(f"gold/unsupported data may have leaked into {c['case_id']} input")
    for p in ROOT.rglob("*.json"):
        json.loads(p.read_text(encoding="utf-8"))
    for p in ROOT.rglob("*.jsonl"):
        read_jsonl(p)
    for p in ROOT.rglob("*.svg"):
        ElementTree.parse(p)
    broken = []
    checked = 0
    for p in list(ROOT.rglob("*.md"))+list(ROOT.rglob("*.html")):
        raw = p.read_text(encoding="utf-8")
        if p.suffix == ".md":
            refs = re.findall(r"\]\(([^)]+)\)", raw)
        else:
            parser = Links()
            parser.feed(raw)
            refs = parser.links
        for ref in refs:
            url = urlsplit(ref)
            if url.scheme or url.netloc or not url.path:
                continue
            target = (p.parent/unquote(url.path)).resolve()
            checked += 1
            if not target.exists():
                broken.append(f"{p.relative_to(ROOT)} -> {ref}")
            elif url.fragment and target.suffix == ".md" and re.fullmatch(r"[sr]\d+", url.fragment):
                if f'id="{url.fragment}"' not in target.read_text(encoding="utf-8"):
                    broken.append(f"missing source anchor: {ref}")
    if broken:
        raise ValueError("broken local links: " + repr(broken))
    contract = check(ROOT/"fixtures/admission_cases.jsonl")
    if contract["mismatches"]:
        raise ValueError("reference admission fixture mismatch")
    decisions = score(ROOT/"fixtures/decision_cases.jsonl", ROOT/"fixtures/gold/decision_gold.jsonl", ROOT/"examples/synthetic_results.jsonl")
    ratings = score_ratings(ROOT/"examples/synthetic_ratings.jsonl")
    checksum_file = ROOT/"SHA256SUMS"
    checksum_count = 0
    if checksum_file.exists():
        for line in checksum_file.read_text().splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"checksum mismatch: {name}")
            checksum_count += 1
    print(dump({"bundle_validation":"PASS", "decision_cases":len(cases), "reference_contract_cases":contract["cases"],
                "synthetic_example_useful_rate":decisions["groups"][0]["metrics"]["useful_rate"],
                "synthetic_rating_scenes":ratings["scene_count"], "local_links_checked":checked,
                "checksums_verified":checksum_count,
                "robot_or_provider_experiments_executed":False}), end="")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, ElementTree.ParseError) as exc:
        raise SystemExit(f"Validation failed: {exc}")
