"""Timestamped event traces in the kit's event_row shape (templates/event_row.example.json).

One host monotonic clock, in milliseconds. A receipt stays a receipt: nothing
here renames a receipt time as a capture or exposure time. Rejected proposals
get rows too, so terminal failures stay visible when traces are joined.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

# The kit's suggested types plus the few this repo needs to say what it measured.
EVENT_TYPES = frozenset({
    "capture", "receipt", "evidence_ready", "request_sent", "decision_ready", "admission",
    "sdk_enqueue", "acoustic_onset", "acoustic_offset", "motion_onset", "motion_settled",
    "interrupt_onset", "generation_revoked", "alignment_invalidated",
    # repo additions
    "decision_terminal",   # timeout/error/invalid: the attempt ended without a valid decision
    "interrupt_detected",  # a detector or provider decided a barge-in happened
    "stop_requested",      # the host asked the output path to stop
    "marker",              # a clock-calibration marker (beep, clap, LED)
    "motion_command",      # a motion request returned by the output boundary (not a movement)
    "tick",                # one motor-writer tick, for continuity traces
    "note",
})
CLOCK_ID = "host_monotonic"
REQUIRED = ("run_id", "episode_id", "event_id", "event_type", "clock_id", "t_ms")


def monotonic_ms() -> float:
    return time.monotonic_ns() / 1e6


class EventLog:
    """Append-only JSONL writer. Thread-safe; flushes every row.

    ``clock`` returns milliseconds on the host monotonic clock unless a
    different ``clock_id`` is declared (for example a recorder's sample clock).
    """

    def __init__(self, path: Path | None, run_id: str, *, clock: Callable[[], float] = monotonic_ms,
                 clock_id: str = CLOCK_ID, default_uncertainty_ms: float = 0.1):
        if not run_id:
            raise ValueError("run_id required")
        self.path, self.run_id, self.clock, self.clock_id = path, run_id, clock, clock_id
        self.default_uncertainty_ms = default_uncertainty_ms
        self.rows: list[dict] = []
        self._n = 0
        self._lock = threading.Lock()
        self._file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")

    def emit(self, event_type: str, *, episode_id: str, t_ms: float | None = None,
             uncertainty_ms: float | None = None, evidence_ids: Iterable[str] = (),
             proposal_id: str | None = None, generation: int | None = None,
             clock_id: str | None = None, **payload) -> dict:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event_type {event_type!r}")
        t = self.clock() if t_ms is None else t_ms
        if type(t) not in (int, float) or not math.isfinite(t):
            raise ValueError("t_ms must be finite")
        with self._lock:
            self._n += 1
            row = {"run_id": self.run_id, "episode_id": str(episode_id), "event_id": f"ev{self._n:05d}",
                   "event_type": event_type, "clock_id": clock_id or self.clock_id, "t_ms": round(float(t), 3),
                   "timestamp_uncertainty_ms": self.default_uncertainty_ms if uncertainty_ms is None
                   else uncertainty_ms,
                   "evidence_ids": list(evidence_ids), "proposal_id": proposal_id, "generation": generation,
                   "payload": payload}
            self.rows.append(row)
            if self._file is not None:
                self._file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                self._file.flush()
        return row

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def read_events(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [k for k in REQUIRED if k not in row]
        if missing:
            raise ValueError(f"{path}:{n}: missing {missing}")
        if row["event_type"] not in EVENT_TYPES:
            raise ValueError(f"{path}:{n}: unknown event_type {row['event_type']!r}")
        rows.append(row)
    return rows


def join_report(rows: list[dict], *, decision_is_terminal: bool = False) -> dict:
    """Can every proposal be followed from evidence to a terminal outcome?

    A proposal is joined when its events share run, episode and proposal ids,
    it has an evidence_ready row, and it ends in exactly one terminal row:
    admission, or decision_terminal for an attempt that never produced a valid
    decision. Where nothing is admitted (E01 decision screens) pass
    ``decision_is_terminal`` so decision_ready ends the proposal. Missing
    terminals are the failure the kit warns about: a silently lost request
    looks like a fast one in any latency plot.
    """
    ending = ("admission", "decision_terminal") + (("decision_ready",) if decision_is_terminal else ())
    by_proposal: dict[tuple, list[dict]] = defaultdict(list)
    orphans, clocks = [], set()
    for row in rows:
        clocks.add(row["clock_id"])
        if row.get("proposal_id"):
            by_proposal[(row["run_id"], row["episode_id"], row["proposal_id"])].append(row)
        elif row["event_type"] in ("request_sent", "decision_ready", "admission", "decision_terminal"):
            orphans.append(row["event_id"])
    unjoined, multiple, terminals = [], [], defaultdict(int)
    for key, events in by_proposal.items():
        kinds = [e["event_type"] for e in events]
        ends = [e for e in events if e["event_type"] in ending]
        if not ends:
            unjoined.append("/".join(key))
        elif len(ends) > 1:
            multiple.append("/".join(key))
        for end in ends:
            label = end["event_type"] if end["event_type"] != "admission" else (
                "admitted" if end["payload"].get("admitted") else "rejected")
            terminals[label] += 1
        if "evidence_ready" not in kinds:
            unjoined.append("/".join(key) + ":no_evidence_ready")
    return {"proposals": len(by_proposal), "unjoined": sorted(unjoined), "multiple_terminals": sorted(multiple),
            "orphan_rows": orphans, "terminals": dict(terminals), "clock_ids": sorted(clocks),
            "joined": not unjoined and not multiple and not orphans}


def intervals(rows: list[dict]) -> list[dict]:
    """Per proposal: input age, decision latency, provider time, admission delay (ms).

    input_age = evidence_ready - capture (or receipt, labelled as such)
    decision_latency = decision_ready - evidence_ready
    provider = decision_ready - request_sent (diagnostic, never the headline)
    admission_delay = admission - decision_ready
    """
    out = []
    groups: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        if row.get("proposal_id"):
            groups[(row["run_id"], row["episode_id"], row["proposal_id"])].setdefault(row["event_type"], row)
    for (run, episode, proposal), ev in sorted(groups.items()):
        t = {k: v["t_ms"] for k, v in ev.items()}
        origin = "capture" if "capture" in t else "receipt" if "receipt" in t else None

        def diff(a, b, t=t):
            return None if a not in t or b not in t else round(t[a] - t[b], 3)
        admission = ev.get("admission")
        out.append({
            "run_id": run, "episode_id": episode, "proposal_id": proposal,
            "input_age_ms": diff("evidence_ready", origin) if origin else None, "input_age_origin": origin,
            "decision_latency_ms": diff("decision_ready", "evidence_ready"),
            "provider_ms": diff("decision_ready", "request_sent"),
            "admission_delay_ms": diff("admission", "decision_ready"),
            "terminal": ("decision_terminal:" + ev["decision_terminal"]["payload"].get("status", "?"))
            if "decision_terminal" in ev else None if admission is None
            else ("admitted" if admission["payload"].get("admitted") else
                  "rejected:" + str(admission["payload"].get("reason"))),
        })
    return out
