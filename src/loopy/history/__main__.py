"""Loopy's past, searchable. Everything of it stays on this computer.

    loopy history setup                     once: DuckDB and the two small models, some 550 MB in a folder of their own
    loopy history build [--every]           take in the recordings of tools/robot/launch.sh that are new. After each run with --history on this happens by itself
    loopy history search "the walrus hat"   what was said, by whom and when, with the picture and the place in the film. --who Ada, --when "last week", --mine, --open
    loopy history close VISIT [FROM TO]     never have this visit here, or these seconds of it. Goes at once, and stays out. The recording itself stays
    loopy history forget "the tuba"         the same for whatever has these words
    loopy history status                    how much there is

A visit is called by when it began, like 20260504T193000Z, as its folder is. What was told in confidence is only counted, and --mine shows what you have told her so yourself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from loopy.history import FIRST, lacks, place

SESSIONS = Path.home() / "loopy-data/sessions"


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def _sum(file):
    return hashlib.file_digest(file.open("rb"), "sha256").hexdigest() if file.exists() else ""


def setup(folder):
    """Needs nothing but Python, uv and curl. What is there already is looked at and not fetched again."""
    from loopy.history.closed import write
    from loopy.history.models import FILES, HUB, NEEDS
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, "--no-deps", "--upgrade", "--target", str(folder / "lib"), *NEEDS], check=True)
    for name, (repo, version, there, sum_) in FILES.items():
        file = folder / "models" / name
        file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if _sum(file) != sum_:
            print(f"Fetching {name}")
            part = file.with_suffix(".part")
            subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(part), HUB.format(repo, version, there)], check=True)
            if _sum(part) != sum_:
                raise SystemExit(f"{name} is not what it should be, so it is not used")
            os.replace(part, file)
    if not (folder / "closed.json").exists():
        write(folder / "closed.json", [])
        print(f"{folder / 'closed.json'} is empty: write in it what must never be taken in, or use loopy history close, before the first build")
    print("Ready. loopy history build")


def show(finder, folder, args):
    owner = _owner() if args.mine else ""
    began = time.monotonic()
    out = finder.search(args.question, who=_called(args.who), when=args.when, mine=owner, most=args.most)
    took = 1000 * (time.monotonic() - began)
    if args.when and out["times"] is None:
        print(f"Nobody here understands “{args.when}” as a time, so all days were looked at.")
    if not out["found"]:
        print("Nothing here is about that.")
    elif not out["sure"]:
        print("Nothing fits well. This comes nearest:")
    for n, line in enumerate(out["found"], 1):
        at = datetime.fromtimestamp(line["at"])
        print(f"\n{n}  {at:%A %-d %B %Y, %-I:%M %p}" + ("" if line["text"] else "  (seen, not said)"))
        for row in sorted([*line["around"], *([line] if line["text"] else [])], key=lambda row: row["s"]):
            print(f"  {'>' if row is line else ' '} {row['who'][:10]:10s} {row['text']}")
        if line["film"]:
            print(f"    film     {args.sessions / line["film"]}  at {clock(line['film_s'])}")
        if line["sound"]:
            print(f"    sound    {args.sessions / line["sound"]}  at {clock(line['sound_s'])}")
        for still in line["stills"]:
            print(f"    {'picture' if still['frame'] else 'of her '}  {folder / 'stills' / still['file']}")
        if args.open and line["stills"] and sys.platform == "darwin":
            subprocess.run(["open", *(str(folder / "stills" / still["file"]) for still in line["stills"])], check=False)
    if out["hidden"]:
        print(f"\n{out['hidden']} more would fit and were told her in confidence.")
    print(f"\n{took:.0f} ms")


def _book():
    from loopy.book.shelf import Shelf
    from loopy.book.shelf import place as book
    try:
        return Shelf(book())
    except Exception:  # whatever has happened to those files, this needs none of them
        return None


def _owner():
    return next(iter((shelf := _book()) and shelf.book["reads"] or ()), "")


def _called(name):
    if name.casefold() in ("loopy", "you", "she", "her"):
        return "Loopy"
    return name and ((shelf := _book()) and shelf.called(name) or name.capitalize())


def serve(folder, models=None):
    """For the app: a question in a line, an answer in a line. The rule is kept in here. Ends when nobody holds the other end any more."""
    from loopy.book.shelf import Room
    from loopy.history.find import Finder, tidy
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # whatever a library has to say must not get between the lines
    finder, gone = None, 0

    def answer(**row):
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
    try:
        gone, finder = tidy(folder), models or Finder(folder)
        finder.search("What did they say?", room=Room())  # so that the first question doesn't wait for the words' model. That for pictures is large and loaded when it is needed
        answer(ready=True, gone=gone, **finder.base.status())
    except Exception as wrong:
        answer(ready=False, why=f"{type(wrong).__name__}: {wrong}"[:200])
        return
    for line in sys.stdin:
        ask = json.loads(line)
        try:
            gone = tidy(folder)
            found = {}
            if ask["do"] == "search":
                room = Room(frozenset(ask["names"]), ask["strangers"], ask["face"])
                found = finder.search(ask["question"], who=ask.get("who", ""), when=ask.get("when", ""), room=room, asker=ask.get("asker", ""), now=ask.get("now"))
                keep = ("id", "at", "who", "text", "fit")
                found = dict(sure=found["sure"], timed=found["times"] is not None, found=[{k: row[k] for k in keep} | dict(around=[{k: r[k] for k in ("id", "at", "who", "text", "s")} for r in row["around"]], s=row["s"]) for row in found["found"]])
            answer(n=ask["n"], gone=gone, **found)
        except Exception as wrong:  # its name and no word of what it was about
            answer(n=ask["n"], fault=type(wrong).__name__)


def main(argv=None):
    p = argparse.ArgumentParser(prog="loopy history", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", type=Path, default=place())
    p.add_argument("--sessions", type=Path, default=SESSIONS)
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("setup")
    sub.add_parser("build").add_argument("--every", action="store_true")
    ask = sub.add_parser("search")
    ask.add_argument("question")
    ask.add_argument("--who", default="")
    ask.add_argument("--when", default="")
    ask.add_argument("--most", type=int, default=5)
    ask.add_argument("--mine", action="store_true")
    ask.add_argument("--open", action="store_true")
    shut = sub.add_parser("close")
    shut.add_argument("visit")
    shut.add_argument("seconds", nargs="*", type=float)
    gone = sub.add_parser("forget")
    gone.add_argument("words")
    gone.add_argument("--all", action="store_true")
    sub.add_parser("status")
    sub.add_parser("serve")
    args = p.parse_args(argv)
    os.umask(0o077)
    sys.path.append(str(args.folder / "lib"))
    if args.what == "setup":
        return setup(args.folder)
    if args.what == "serve":
        return serve(args.folder)
    if why := lacks(args.folder, FIRST.get(args.what, ())):
        raise SystemExit(why[0].upper() + why[1:])
    from loopy.history.base import Base
    from loopy.history.closed import Closed, alone, write
    if args.what == "build":
        from loopy.history.build import build
        from loopy.history.models import Pictures, Words
        build(args.folder, args.sessions, lambda: Words(args.folder), lambda: Pictures(args.folder), every=args.every)
    elif args.what == "search":
        from loopy.history.find import Finder, tidy
        tidy(args.folder)
        show(Finder(args.folder), args.folder, args)
    elif args.what == "close":
        from loopy.history.build import unwrite
        if len(args.seconds) not in (0, 2) or not re.fullmatch(r"\d{8}T\d{6}Z", args.visit):
            raise SystemExit("A visit is called 20260504T193000Z, and after it come two numbers of seconds or none")
        with alone(args.folder):
            if not (args.folder / "closed.json").exists():
                write(args.folder / "closed.json", [])
            closed = Closed(args.folder)
            closed.add([dict(visit=args.visit) | (dict(zip(("from", "to"), sorted(args.seconds), strict=True)) if args.seconds else {})])
            unwrite(args.folder, closed, [args.visit], args.sessions)
            print("Gone: " + ", ".join(f"{n} {what}" for what, n in Base(args.folder).renew({}, closed).items()) if Base(args.folder).file.exists() else "Written down")
    elif args.what == "forget":
        from loopy.history.find import MANY, tidy, to_forget
        from loopy.history.talks import want
        if (many := len(to_forget(Base(args.folder), dict(what=args.words)))) > MANY and not args.all:
            raise SystemExit(f"{many} lines have to do with that, so nothing is gone yet. Say it in more words, or add --all")
        want(args.folder, dict(what=args.words))
        print(f"Gone: {tidy(args.folder)} lines and pictures. The recordings still have it")
    else:
        print(", ".join(f"{round(v, 1) if isinstance(v, float) else v} {k}" for k, v in Base(args.folder).status().items()))


if __name__ == "__main__":
    raise SystemExit(main())
