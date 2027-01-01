"""Who Loopy may know by the face: put somebody into the gallery on this computer, see who is in it, take somebody out for good.

    faces.py list
    faces.py enrol NAME --consent "she said yes after the regatta, 1 May 2026" SOURCE ...
    faces.py remove NAME

A SOURCE is a folder of photos, or a recorded session (the folder with ``camera.jsonl``), with ``@12-40`` for the seconds in which
nobody else sits there. ``--side left`` or ``right`` takes that one of several faces, else pictures with several are left out.
Ask first. Whoever has not said yes is not put in, and what they said is kept beside their name.

The gallery is one file in ~/.local/share/loopy/faces, or in ``--gallery``: numbers, no pictures. ``remove`` writes it anew
without them. ``enrol`` for somebody who is in it already takes the place of what was there. Nothing goes over the network.
"""

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from loopy.perception.faces import (  # noqa: E402
    LIKE,
    Enrolled,
    Gallery,
    Matcher,
    fetched,
)

MOST, EVERY_S, FEWEST = 16, 1., 5  # views to keep, seconds between two pictures of a recording, and with fewer views nobody is put in


def pictures(source):
    """The pictures of one source, each with a word for where it is from."""
    path, _, part = source.partition("@")
    folder = Path(path).expanduser()
    if not (folder / "camera.jsonl").exists():
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        return [(f.name, cv2.imread(str(f))) for f in files]
    begin, end = map(float, part.split("-")) if re.fullmatch(r"[\d.]+-[\d.]+", part) else (0., float("inf"))
    rows, zero, last = [json.loads(line) for line in open(folder / "camera.jsonl")], None, -float("inf")
    events = folder / "app_events.jsonl"
    zero = json.loads(events.open().readline())["t_ms"] / 1000 if events.exists() else rows[0]["received_at"]
    out = []
    for row in rows:
        t = row["received_at"] - zero
        if begin <= t <= end and t - last >= EVERY_S:
            out.append((f"{t:.0f} s", cv2.imread(str(folder / row["file"]))))
            last = t
    return out


def views(matcher, sources, side=None):
    """Clear views of one person, from all sources alike. What does not look like the rest is somebody else or a bad picture."""
    found = []
    for source in sources:
        mine = []
        for _, picture in pictures(source):
            heads = [] if picture is None else sorted(matcher.heads(picture))
            if heads and (len(heads) == 1 or side):
                view = matcher(picture, heads[-1 if side == "right" else 0])
                mine += [view] if view is not None else []
        found.append(mine)
    every = [v for mine in found for v in mine]
    if not every:
        return [], 0
    middle = np.median(every, axis=0)
    good = [[v for v in mine if v @ middle / np.linalg.norm(middle) >= LIKE] for mine in found]
    share = max(1, MOST // max(1, sum(map(bool, good))))
    return [mine[int(i)] for mine in good if mine for i in np.linspace(0, len(mine) - 1, min(share, len(mine)))], len(every) - sum(map(len, good))


def enrol(gallery, matcher, name, consent, sources, side=None):
    """The gallery with this person in it."""
    if not re.search(r"\d", consent) or len(consent.split()) < 3:
        raise ValueError("--consent has to say who said yes, how, and on which day")
    others = Gallery([p for p in gallery.people if p.name.casefold() != name.casefold()], gallery.folder)
    kept, odd = views(matcher, sources, side)
    if len(kept) < FEWEST:
        raise ValueError(f"Only {len(kept)} clear views, at least {FEWEST} are needed: a face from the front, sharp, and nobody else in the picture")
    middle = np.mean(kept, axis=0)
    for other, alike in others.scores(middle / np.linalg.norm(middle)).items():
        if alike >= LIKE:
            raise ValueError(f"That is too much like {other}, who is in the gallery already")
    print(f"{len(kept)} views kept, {odd} left out because they are not like the rest")
    where = ", ".join(Path(s.partition("@")[0]).resolve().parent.name + "/" + Path(s).name if (Path(s.partition("@")[0]) / "camera.jsonl").exists() else Path(s).name for s in sources)
    person = Enrolled(name, tuple(np.asarray(v, float).tolist() for v in kept), consent, where, date.today().isoformat())
    return Gallery([*others.people, person], gallery.folder)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gallery", type=Path, help="another folder than ~/.local/share/loopy/faces")
    do = p.add_subparsers(dest="do", required=True)
    do.add_parser("list")
    new = do.add_parser("enrol")
    new.add_argument("name")
    new.add_argument("--consent", required=True)
    new.add_argument("--side", choices=("left", "right"))
    new.add_argument("source", nargs="+")
    do.add_parser("remove").add_argument("name")
    a = p.parse_args(argv)
    try:
        gallery = Gallery.load(a.gallery)
        if a.do == "enrol":
            if (files := fetched()) is None:
                raise ValueError("First run python -m loopy.perception.faces fetch")
            gallery = enrol(gallery, Matcher(files), a.name, a.consent, a.source, a.side)
            gallery.save()
        elif a.do == "remove":
            left = Gallery([p for p in gallery.people if p.name.casefold() != a.name.casefold()], gallery.folder)
            if len(left.people) == len(gallery.people):
                raise ValueError(f"Nobody here is called {a.name}")
            gallery = left
            gallery.save()
            print(f"{a.name} is gone from the gallery. A Loopy that is awake has to be started anew")
    except ValueError as wrong:
        return str(wrong)
    for q in gallery.people:
        print(f"{q.name}: {len(q.views)} views from {q.source}, put in on {q.added}. Consent: {q.consent}")
    if not gallery.people:
        print("Nobody is in the gallery")
    return 0


if __name__ == "__main__":
    sys.exit(main())
