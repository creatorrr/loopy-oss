"""Loopy's memory from a shell. She has to be asleep for all but the first two.

    python -m loopy.book show [WHOSE]       what she knows, and what is on its way. What somebody told her alone is only counted
    python -m loopy.book morning [--mine]   the page of the morning: what she kept last night, what she left out and why, her dream, what waits. Strike any line of it by its number
    python -m loopy.book reads              what she has read by herself, what stays of it, and what she has wondered about
    python -m loopy.book night [--every]    make cards of the last visits, send them and her pictures to her store, write her pages anew. --every: also those of today
    python -m loopy.book strike CARD...     that is no memory: take a card out, also where it has gone
    python -m loopy.book erase              "forget me" was a lot. Ask her store for all of it now
    python -m loopy.book looked             she had said something wrong in her weekly questions, and somebody has looked. She writes again, and is asked again tonight
    python -m loopy.book dreams on|off      whether she dreams. Off until you say on
    python -m loopy.book seed --home "Ada,Bruno" --reads Ada [--known FILE]   a new book: who lives here, who can read in her store, and what is in there already

Begin with seed, and ask everybody whose name you write there. The talk goes to OpenAI at night (OPENAI_API_KEY), the cards and her pictures to her store at mem.store (LOOPY_MEMSTORE_TOKEN).
Without a key that part waits, and night says so. LOOPY_WIKI_TOKEN is for a wiki beside that store, and nobody needs one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime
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
    if shelf.halt:
        print(f"SHE HAS STOPPED WRITING. {shelf.halt['why']}")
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


STRUCK = "Somebody at home has read this note and says that it is not a true memory of Loopy's. A correction would keep something that never was."
NUMBER = "no one two three four five six seven eight nine ten".split()


def counted(n, one, more):
    return f"  And {NUMBER[n] if n < len(NUMBER) else n} {one if n == 1 else more}" if n else None


def morning(shelf, mine=False, plain=False):
    """What came of the last night, for whoever can read in her store. What is not theirs to read is only counted, and so is what they told her in confidence, since others may
    look on. Returns the lines, and what each number is. ``plain``: the names of the cards instead of numbers."""
    owner, visits, struck = set(shelf.book["reads"] or ()), shelf.visits, []
    if not visits:
        return ["She hasn't slept on anything yet."], struck
    visits = [row for row in visits if row["sorted"] > visits[-1]["sorted"] - 12 * 3600]
    slept, days = datetime.fromtimestamp(visits[-1]["sorted"]), {row["id"] for row in visits}

    def whose(row):
        return "theirs" if row["hear"] != ANYONE and not (owner and owner <= set(row["hear"])) else "own" if row.get("secret") and not mine else "open"

    def line(card, text):
        struck.append(card["id"])
        return f"  {card['id'] if plain else f'{len(struck):2d}'}  {text}"
    kept = [card for card in shelf.cards if card["day"] in days and "dream" not in card]
    left = [row for visit in visits for row in visit["left"]]
    dream = next((card for card in reversed(shelf.cards) if card["day"] in days and "dream" in card), None)
    out = [f"Loopy's night of {slept:%-d %B}, {slept:%-I:%M %p}", ""] + ([f"SHE HAS STOPPED WRITING. {shelf.halt['why']} When you have looked: book.sh looked", ""] if shelf.halt else [])
    for title, rows, text in (("KEPT", kept, lambda c: line(c, re.sub(r"^On \d+ \w+ \d{4},? (\w)", lambda m: m[1].upper(), c["text"]) + "  (stays at home)" * (c["state"] == "here"))),
                              ("LEFT OUT", left, lambda row: f"      {row['what'].rstrip('.')}: {row['why']}")):
        seen = [whose(row) for row in rows]
        out += [title, *(text(row) for row, who in zip(rows, seen, strict=True) if who == "open")] + ["  Nothing."] * (not rows)
        out += [*filter(None, [counted(seen.count("theirs"), "thing that is not yours to read.", "things that are not yours to read."),
                               counted(seen.count("own"), "thing that you told her in confidence (--mine shows it).", "things that you told her in confidence (--mine shows them).")]), ""]
    if shelf.book.get("dreams"):
        out += ["HER DREAM", line(dream, dream["dream"]) + ("  (told)" if dream["id"] in shelf.said else "") if dream else "  None. She slept like a stone.", ""]
    gone, days_left = [row["state"] for row in shelf.gone.values()], len(list((shelf.folder / "days").glob("*.json")))
    waits = [(sum(c["state"] in ("waiting", "sending") for c in shelf.cards), "card waits for her store", "cards wait for her store"), (days_left, "visit has not been sorted", "visits have not been sorted"),
             (gone.count("asked") + gone.count("pending"), "thing is still being erased from her store", "things are still being erased from her store"),
             (gone.count("listed"), "thing to be forgotten waits for your yes (book.sh erase)", "things to be forgotten wait for your yes (book.sh erase)")]
    out += ["WAITING", *([f"      {n} {one if n == 1 else more}." for n, one, more in waits if n] or ["  Nothing."]), ""]
    if (asked := shelf._file("quizzes", [])) and asked[-1]["at"] > visits[0]["sorted"] - 3600:
        last = asked[-1]
        out += ["HER WEEKLY QUESTIONS", f"      {last['asked'] - len(last['missing']) - len(last['wrong'])} of {last['asked']} fine, {len(last['wrong'])} wrong."] + [f"      She doesn't know any more: {q}" for q in last["missing"][:5]]
        out += [f"      Nobody had told her when the questions were written: “{one['ask']}” Now she has it from a visit: “{one['line']}” If that is right, take the question out of quiz.json." for one in last.get("news", ())] + [""]
    return out, struck


def strike(shelf, idents):
    shelf.forget(idents, STRUCK)[0]()


def read_morning(shelf, mine):
    plain = not sys.stdin.isatty()
    lines, cards = morning(shelf, mine, plain)
    print("\n".join(lines))
    if plain or not cards:
        return
    numbers = {int(n) for n in re.findall(r"\d+", input("Strike a line? Its number, or Enter for none: "))}
    if gone := [ident for n, ident in enumerate(cards, 1) if n in numbers]:
        with shelf.awake() as free:
            if not free:
                raise SystemExit("She is awake. Let her sleep first")
            strike(shelf, gone)
        print(f"Struck: {len(gone)}. If her store has it, the next night asks for it back.")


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
    sub.add_parser("morning").add_argument("--mine", action="store_true")
    sub.add_parser("reads")
    sub.add_parser("night").add_argument("--every", action="store_true")
    sub.add_parser("strike").add_argument("cards", nargs="+")
    sub.add_parser("erase")
    sub.add_parser("looked")
    sub.add_parser("dreams").add_argument("on", choices=("on", "off"))
    new = sub.add_parser("seed")
    new.add_argument("--home", required=True)
    new.add_argument("--reads", help='everybody who can look into her store, or "" for nobody. Without it only what anybody may hear goes there')
    new.add_argument("--known", type=Path)
    args = p.parse_args()
    shelf = Shelf(args.folder)
    if args.what == "show":
        return show(shelf, args.whose)
    if args.what == "reads":
        from loopy.curious.reading import shown
        return print("\n".join(shown(shelf)))
    if args.what == "morning":
        return read_morning(shelf, args.mine)
    if args.what == "night":
        from loopy.book.night import Helper, night
        from loopy.book.store import Store
        openai, mine, wiki = map(key, KEYS)
        if mine.startswith("msa_"):  # which would be the key of everybody in her organization, and she does not use it while she is awake either
            print("LOOPY_MEMSTORE_TOKEN is the key of a service account and not her own, so it is not used")
            mine = ""
        helper = Helper(openai) if openai else None
        fine = asyncio.run(night(shelf, helper, (lambda thread: Store(mine, thread)) if mine else None, wiki=(lambda thread: Store(wiki, thread)) if wiki and shelf.book.get("wiki", True) else None, every=args.every))
        print(f"The helper has cost ${helper.usd if helper else 0.:.2f}")
        return 0 if fine else 1
    with shelf.awake() as free:
        if not free:
            raise SystemExit("She is awake. Let her sleep first")
        if args.what == "seed":
            seed(shelf, args)
        elif args.what == "strike":
            strike(shelf, args.cards)
        elif args.what == "dreams":
            with shelf.change("book", dict) as book:
                book["dreams"] = args.on == "on"
        elif args.what == "looked":
            (shelf.folder / "halt.json").unlink(missing_ok=True)
            with shelf.change("quizzes") as asked:
                asked[-1:] = [dict(row, at=0.) for row in asked[-1:]]
        else:
            with shelf.change("gone") as gone:
                for row in gone:
                    row.update(state="asked") if row["state"] == "listed" else None
    show(Shelf(args.folder), "")


if __name__ == "__main__":
    raise SystemExit(main())
