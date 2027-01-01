"""Loopy's memory from a shell. She has to be asleep for all but the first.

    python -m loopy.book show [WHOSE]       what she knows, and what is on its way. What somebody told her alone is only counted
    python -m loopy.book night [--every]    make cards of the last visits, send them to her store, write her pages anew. --every: also those of today
    python -m loopy.book strike CARD...     that is no memory: take a card out, also where it has gone
    python -m loopy.book erase              "forget me" was a lot. Ask her store for all of it now
    python -m loopy.book seed --home "Ada,Bruno" --reads Ada [--known FILE]   a new book: who lives here, who can read in her store, and what is in there already

Begin with seed, and ask everybody whose name you write there. The talk goes to OpenAI at night (OPENAI_API_KEY), the cards to her store at mem.store (LOOPY_MEMSTORE_TOKEN).
Without a key that part waits, and night says so. LOOPY_WIKI_TOKEN is for a wiki beside that store, and nobody needs one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from loopy.book.shelf import ANYONE, Shelf, place

KEYS = "OPENAI_API_KEY", "LOOPY_MEMSTORE_TOKEN", "LOOPY_WIKI_TOKEN"
ABOUT = {  # the pages that everybody's Loopy has, and what she asks her store for each
    "games and jokes": "Which games have I played, with whom, who won, and what stands open? Which jokes and invented things do I share with somebody?",
    "music and dancing": "Which songs have I picked or danced to, with whom, what do I like about them, and what do people say about my dancing?",
    "Loopy": "My own story in short: how I began, who named me, what I have been through, what I think and want, and what is new with me lately?",
}
OF = "What do I know about {0} that still holds: who {0} is to me, what we did together last, how {0} likes me to be, what {0} likes, the jokes between us, and what is still open between us?"


def key(name):
    """From the environment, or from the ignored file beside the main checkout. Never shown."""
    from dotenv import dotenv_values

    from loopy.devices.devices import owner_lock_path
    from loopy.paths import CHECKOUT_ROOT
    return (os.environ.get(name) or dotenv_values(owner_lock_path(CHECKOUT_ROOT, "book").parent / ".env").get(name) or "").strip()


def show(shelf, whose):
    """For whoever stands at the computer, and that may be anybody at home."""
    if not shelf.book["home"]:
        print(f"There is no book in {shelf.folder} yet. seed begins one")
    room = [line for line in shelf.lines() if not whose or line.subject == (shelf.called(whose) or whose)]
    alone = [line for line in room if line.hear != ANYONE and len(line.hear) < len(shelf.book["home"])]
    for subject in dict.fromkeys(line.subject for line in room):
        print(f"\n{subject}")
        for line in room:
            if line.subject == subject and line not in alone:
                print(f"  {'* ' if line.bring else '- '}{line.text}{'' if line.hear == ANYONE else '  [at home]'}")
    print(f"\n{len(alone)} things are for one person's ears alone. * is for her to bring up.\n")
    for card in shelf.cards:
        print(f"{card['id']}  {card['state']:8s} {card['text'] if card['hear'] == ANYONE or len(card['hear']) >= len(shelf.book['home']) else '(for one person alone)'}")
    for row in shelf.gone.values():
        print(f"to be forgotten: {row['id']} {row['state']} {row.get('reason', '')}")
    print(", ".join(f"{n} {what}" for what, n in shelf.status().items()))


def seed(shelf, args):
    """``known`` has a row for each memory that is in her store already: {"id": "M-...", "hear": "anyone" or "home"}, or {"gone": "M-..."} for one that is not to be used."""
    home, rows = [name.strip() for name in args.home.split(",") if name.strip()], [json.loads(x) for x in args.known.read_text().splitlines() if x.strip()] if args.known else []
    pages = [dict(subject=name, person=True, ask=OF.format(name)) for name in home] + [dict(subject=name, ask=ask) for name, ask in ABOUT.items()]
    with shelf.change("book", dict) as book:
        reads = None if args.reads is None else [name.strip() for name in args.reads.split(",") if name.strip()]  # None: nobody has said, so what is about somebody's life stays here
        book |= dict(home=home, reads=reads, pages=pages, ids={r["id"]: ANYONE if r["hear"] == ANYONE else home for r in rows if "id" in r})
    with shelf.change("gone") as gone:
        gone += [dict(id=r["gone"], why="", asked=0, state="left out") for r in rows if "gone" in r and r["gone"] not in {g["id"] for g in gone}]


def main():
    p = argparse.ArgumentParser(prog="python -m loopy.book", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", type=Path, default=place())
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("show").add_argument("whose", nargs="?", default="")
    sub.add_parser("night").add_argument("--every", action="store_true")
    sub.add_parser("strike").add_argument("cards", nargs="+")
    sub.add_parser("erase")
    new = sub.add_parser("seed")
    new.add_argument("--home", required=True)
    new.add_argument("--reads", help='everybody who can look into her store, or "" for nobody. Without it only what anybody may hear goes there')
    new.add_argument("--known", type=Path)
    args = p.parse_args()
    shelf = Shelf(args.folder)
    if args.what == "show":
        return show(shelf, args.whose)
    if args.what == "night":
        from loopy.book.night import Helper, night
        from loopy.book.store import Store
        openai, mine, wiki = map(key, KEYS)
        if mine.startswith("msa_"):  # which would be the key of everybody in her organization, and she does not use it while she is awake either
            print("LOOPY_MEMSTORE_TOKEN is the key of a service account and not her own, so it is not used")
            mine = ""
        helper = Helper(openai) if openai else None
        fine = asyncio.run(night(shelf, helper, (lambda thread: Store(mine, thread)) if mine else None, wiki=(lambda thread: Store(wiki, thread)) if wiki else None, every=args.every))
        print(f"The helper has cost ${helper.usd if helper else 0.:.2f}")
        return 0 if fine else 1
    with shelf.awake() as free:
        if not free:
            raise SystemExit("She is awake. Let her sleep first")
        if args.what == "seed":
            seed(shelf, args)
        elif args.what == "strike":
            shelf.forget(args.cards, "Somebody at home has read this note and says that it is not a true memory of Loopy's. A correction would keep something that never was.")[0]()
        else:
            with shelf.change("gone") as gone:
                for row in gone:
                    row.update(state="asked") if row["state"] == "listed" else None
    show(Shelf(args.folder), "")


if __name__ == "__main__":
    raise SystemExit(main())
