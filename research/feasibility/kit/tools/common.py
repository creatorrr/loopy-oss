"""Small, dependency-free helpers for the offline feasibility kit."""
import json
import math
from pathlib import Path


def _pairs(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _bad_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def read_jsonl(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_pairs, parse_constant=_bad_constant)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: expected JSON object")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def unique(rows, key):
    out = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"missing/non-string {key}")
        if value in out:
            raise ValueError(f"duplicate {key}: {value}")
        out[value] = row
    return out


def number(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name}: expected finite number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name}: expected finite number >= {minimum}")
    return value


def percentile(values, q, minimum_n=1):
    """Nearest-rank percentile; avoid unsupported tail precision in small samples."""
    if len(values) < minimum_n:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def wilson(successes, total, z=1.959963984540054):
    if not total:
        return None
    p = successes / total
    den = 1 + z*z/total
    center = (p + z*z/(2*total))/den
    radius = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total))/den
    return [max(0.0, center-radius), min(1.0, center+radius)]


def dump(value, path=None):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
    return text
