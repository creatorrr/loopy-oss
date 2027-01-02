"""``loopy history build``: takes in the recordings that are new, or have changed, and leaves out what is closed or was forgotten."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from loopy.history.base import VERSION, Base
from loopy.history.closed import Closed, alone, write
from loopy.history.find import to_forget
from loopy.history.visits import (
    LOOPY,
    Visit,
    folders,
    name_of,
    on_the_clock,
    pairs,
    when,
)

WIDE, QUALITY = 384, 72  # a kept picture, some 12 kB. The recording has the large one
STARTS_S = 600.  # the app has begun so soon after its recording. Only for a talk of which nobody knows any more when it ended


def files_of(folder, first, last):
    """{file: what the app has written down itself (``talks.Talks``)} of the talk that began then, before the next one did. Two of them if it was started anew in the middle."""
    files = {file: json.loads(file.read_text()) for file in sorted((Path(folder) / "turns").glob("*.json"))}
    return {file: data for file, data in files.items() if first - 5 <= data["began"] < last}


def written(folder, first, last):
    """All of that as one. None if it wrote nothing."""
    files = [*files_of(folder, first, last).values()]
    return dict(written=[file["written"] for file in files], turns=[row for file in files for row in file["turns"]]) if files else None


def frame_of(film, second):
    """One picture out of a film, or None."""
    import cv2
    from PIL import Image
    reader = cv2.VideoCapture(str(film))
    try:
        reader.set(cv2.CAP_PROP_POS_MSEC, 1000 * second)
        fine, frame = reader.read()
    finally:
        reader.release()
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) if fine else None


def keep(folder, still):
    """The sharpest of some pictures that were taken within a second, made small and written down. Her head moves, and one of them is often blurred."""
    import numpy as np
    from PIL import Image
    best = (0., image) if "of" in still and (image := frame_of(*still["of"])) is not None else None
    for file in still["files"]:
        try:
            with Image.open(file) as image:
                image.draft("RGB", (WIDE * 2, WIDE))
                image = image.convert("RGB")
        except OSError:
            continue
        grey = np.asarray(image.convert("L").resize((320, 180)), np.float32)
        sharp = float(np.abs(np.diff(grey, axis=0)).mean() + np.abs(np.diff(grey, axis=1)).mean())
        if best is None or sharp > best[0]:
            best = sharp, image
    if best is None:
        return None
    out = Path(folder) / "stills" / still["file"]
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    image = best[1].resize((WIDE, round(WIDE * best[1].height / best[1].width)), Image.Resampling.LANCZOS)
    image.save(out, "JPEG", quality=QUALITY)
    out.chmod(0o600)
    return image


def with_neighbour(lines):
    """What is made a vector of. "Yes, all seven of them" says little without the line that it answers."""
    texts = []
    for n, line in enumerate(lines):
        before = lines[n - 1] if n and line["s"] - lines[n - 1]["ended"] < 20 else None
        texts.append(f"{before['text'][-160:]} / {line['text']}" if before and len(line["text"]) < 60 else line["text"])
    return texts


def build(folder, sessions, words, pictures, *, every=False, tell=print):
    """Returns how many visits were taken in. Nothing that it tells has a word of what was said. ``words`` and ``pictures`` are given as functions that load them, since most nights
    have little to do."""
    folder, began = Path(folder), time.monotonic()
    with alone(folder):
        carry_out(folder)
        again = sorted((folder / "wanted").glob("*.again"))
        closed, base = Closed(folder), Base(folder)
        there = json.loads((folder / "there.json").read_text()) if (folder / "there.json").exists() else {}
        known = {row["visit"]: row["made"] for row in base.read("SELECT visit, made FROM talks")}
        fresh, spoken, every_one = {}, None, folders(sessions)
        starts = [when(path) for path in every_one] + [float("inf")]
        for path, start, following in zip(every_one, starts, starts[1:], strict=False):
            name = name_of(path)
            if closed.whole(name):
                tell(f"{name}  closed")
                continue
            visit = Visit(path, there.get(name))
            visit.turns = written(folder, start, min(following, visit.ended()))  # and not those of a talk that nobody recorded
            made = visit.made(VERSION)
            if known.get(name) == made and not every:
                continue
            found = visit.read(closed)
            if found is None:
                tell(f"{name}  no words in it")
                continue
            spoken, seen = spoken or words(), []
            for row, vector in zip(found["lines"], spoken(with_neighbour(found["lines"])), strict=True):
                row["vector"] = vector.tolist()
            images = [(still, image) for still in found["stills"] if (image := keep(folder, still)) is not None]
            if images:
                for (still, _), vector in zip(images, pictures()([image for _, image in images]), strict=True):
                    seen.append(still | dict(vector=vector.tolist()))
            fresh[name] = dict(talk=found["talk"] | dict(made=made), lines=found["lines"], stills=seen)
            tell(f"{name}  {len(found['lines'])} lines, {sum(row['who'] == LOOPY for row in found['lines'])} of them hers, {len(seen)} pictures, {sum(row['secret'] for row in found['lines'])} lines in confidence, "
                 f"{sum(not row['here'] for row in found['lines'])} by whom nobody can tell who was there" + f", {found['talk']['left_out']} left out" * bool(found["talk"]["left_out"]))
        unwrite(folder, closed, [name for name in {*map(name_of, every_one), *known} if closed.by_hand(name)], sessions)
        gone = base.renew(fresh, closed) if fresh or not base.file.exists() or _stale(base, closed) else {}
        late = [row for file in again for row in to_forget(base, json.loads(file.read_text()), before=int(file.stem) / 1e9)]  # what was to be forgotten may have been said in a visit that has only come in now
        if again:
            closed.add(late)
            unwrite(folder, closed, {row["visit"] for row in late})
            for what, n in base.renew({}, closed).items():
                gone[what] = gone.get(what, 0) + n
            for file in again:
                file.unlink()
        status = base.status()
    tell(f"{len(fresh)} visits taken in, {sum(gone.values())} rows taken out. Now: " + ", ".join(f"{round(v, 1) if isinstance(v, float) else v} {k}" for k, v in status.items()) + f". {time.monotonic() - began:.0f} s")
    return len(fresh)


def _stale(base, closed):
    """Whether something is still in there that has been closed since."""
    return any(closed.whole(row["visit"]) for row in base.read("SELECT visit FROM talks")) or any(
        closed.shuts(row["visit"], row["s"], row["ended"], picture=row["picture"]) for row in
        base.read("SELECT visit, s, ended, false AS picture FROM lines UNION ALL SELECT visit, s, s AS ended, true AS picture FROM stills"))


# What was asked to be forgotten. The app only writes that down (``talks.Talks.forget``), and whoever reads or writes here next carries it out first.

def carry_out(folder):
    """Returns how many lines and pictures went. The caller is alone here. The request itself stays until the next building, for a visit that isn't in here yet."""
    folder = Path(folder)
    files = sorted((folder / "wanted").glob("*.json"))
    if not files:
        return 0
    closed, base, gone = Closed(folder), Base(folder), {}
    rows = [row for file in files for row in to_forget(base, json.loads(file.read_text()))]
    closed.add(rows)
    unwrite(folder, closed, {row["visit"] for row in rows})
    if base.file.exists():
        gone = base.renew({}, closed)
    for file in files:  # only now, or it would be lost if the power went
        file.rename(file.with_suffix(".again"))
    return sum(gone.values())


def unwrite(folder, closed, visits, sessions=None):
    """What is closed or forgotten of these visits goes out of the turns that the app wrote, too, and the whole file if all of the talk is closed. Before ``renew``: a turn goes with its
    line, and without the recording only the database still knows when that line began and ended."""
    base = Base(folder)
    known = {row["visit"]: row for row in base.read("SELECT visit, began, ended FROM talks")}
    paths = {name_of(path): path for path in folders(sessions)} if sessions else {}
    starts = [when(name) for name in {*known, *paths}]
    for name in visits:
        visit, first = Visit(paths[name]) if name in paths else None, when(name)
        last = visit.ended() if visit else math.inf
        last = last if last < math.inf else known[name]["ended"] if name in known else first + STARTS_S
        files = files_of(folder, first, min([last, *(start for start in starts if start > first)]))
        if closed.whole(name):
            for file in files:
                file.unlink()
            continue
        if not files:
            continue
        if visit and (lines := visit.heard()):
            began, lines = visit.zero + visit.ahead, [line | dict(first=line["first"] - visit.zero, last=line["last"] - visit.zero) for line in lines]
        elif name in known:
            began, lines = known[name]["began"], [row | dict(first=row["s"], last=row["ended"]) for row in base.read("SELECT s, ended, who, text FROM lines WHERE visit = ?", name)]
        else:
            continue
        for file, data in files.items():
            turns = on_the_clock(data["turns"], began)
            line_of = {m: lines[n] for n, m in pairs(lines, turns).items()}
            goes = [closed.shuts(name, line_of[m]["first"], line_of[m]["last"]) if m in line_of else any(closed.shuts(name, turn["at"] - late) for late in (0., 1., 2.)) for m, turn in enumerate(turns)]
            if any(goes):
                write(file, data | dict(turns=[turn for turn, gone in zip(data["turns"], goes, strict=True) if not gone]))
