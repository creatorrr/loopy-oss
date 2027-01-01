"""What must never be taken in: a list beside the database, for this user alone and in no repository.

    closed.json   [{"visit": "20260504T193000Z", "why": ".."}, {"visit": "..", "from": 325, "to": 365}, ..]     whole visits, and seconds since the first event of one
    there.json    {"20260504T193000Z": {"here": ["Ada"], "voice": ""}}     who was there, for visits from before anything here could tell. ``voice``: who spoke, if it was a machine

Without ``closed.json`` nothing is built at all. A list that is lost must not open what was closed.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
from pathlib import Path

WORDS_S, PICTURES_S, BESIDE_S = 3., 10., 45.  # a line or a picture so near to something that somebody has closed goes with it, and what is less near is for nobody else


def write(file, data):
    """All of it or nothing, for this user alone."""
    new = Path(file).with_suffix(".new")
    new.unlink(missing_ok=True)
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        json.dump(data, out, ensure_ascii=False, indent=1)
        out.flush()
        os.fsync(out.fileno())
    os.replace(new, file)


@contextlib.contextmanager
def alone(folder):
    """One program at a time changes anything here."""
    Path(folder).mkdir(mode=0o700, parents=True, exist_ok=True)
    with (Path(folder) / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class Closed:
    def __init__(self, folder):
        self.file = Path(folder) / "closed.json"
        if not self.file.exists():
            raise FileNotFoundError(f"There is no {self.file}. It says what must never be taken in. If that is nothing, put [] in it")
        self.rows = json.loads(self.file.read_text())
        for row in self.rows:
            if not isinstance(row.get("visit"), str) or ("from" in row) != ("to" in row) or "from" in row and not float(row["from"]) <= float(row["to"]):
                raise ValueError(f"{self.file} has a row that says nothing: visit, and either from and to in seconds or neither")

    def whole(self, visit):
        return any(visit.startswith(row["visit"]) and "from" not in row for row in self.rows)

    def by_hand(self, visit):
        """Whether somebody has closed this visit or a part of it, and not only asked her to forget a line."""
        return any(visit.startswith(row["visit"]) and not row.get("line") and not row.get("picture") for row in self.rows)

    def shuts(self, visit, start, end=None, *, picture=False):
        """Whether something of this visit is not to be here. What was asked to be forgotten has the exact times of its lines ("line") or pictures ("picture"), and what somebody has
        written down by hand takes along whatever touches it."""
        end = start if end is None else end
        for row in self.rows:
            if visit.startswith(row["visit"]) and (picture or not row.get("picture")):
                margin = .5 if row.get("picture") or row.get("line") and not picture else PICTURES_S if picture else WORDS_S
                first, last = row.get("from", -math.inf) - margin, row.get("to", math.inf) + margin
                if first <= start <= last if row.get("line") else start <= last and end >= first:
                    return True
        return False

    def beside(self, visit, start, end):
        """Whether it stands right next to what somebody has closed by hand. That was closed for a reason, so what leads there and away from it counts as told in confidence."""
        return any(visit.startswith(row["visit"]) and "from" in row and not row.get("line") and not row.get("picture") and start <= row["to"] + BESIDE_S and end >= row["from"] - BESIDE_S for row in self.rows)

    def add(self, rows):
        self.rows += [row for row in rows if row not in self.rows]
        write(self.file, self.rows)
