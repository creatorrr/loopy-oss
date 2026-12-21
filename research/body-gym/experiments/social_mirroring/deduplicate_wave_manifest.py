"""Keep one copy per smartphone recording and exclude conflicting binary labels."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def clean(rows):
    result = []
    removed = []
    by_hash = defaultdict(list)
    for row in rows:
        if row["domain"] == "natural":
            with Path(row["path"]).open("rb") as f:
                by_hash[hashlib.file_digest(f, "sha256").hexdigest()].append(row)
        else:
            result.append(row)
    for digest, group in by_hash.items():
        if len({(r["group"], r["split"]) for r in group}) > 1:
            raise ValueError(f"Recording crosses participants or splits: {digest}")
        ordered = sorted(group, key=lambda r: r["cache"])
        if len({r["positive"] for r in ordered}) == 1:
            result.append(ordered.pop(0))
            reason = "duplicate"
        else:
            reason = "conflicting labels"
        removed.extend(
            dict(cache=r["cache"], sha256=digest, reason=reason) for r in ordered
        )
    return result, removed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows, removed = clean(json.loads(args.manifest.read_text()))
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "manifest.json").write_text(json.dumps(rows, indent=2))
    (args.output / "excluded.json").write_text(json.dumps(removed, indent=2))
