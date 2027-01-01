"""Her photo album: the pictures she has taken, each with the line that she said about it.

    album = Album(shelf)
    one = album.keep(jpeg, began=.., who=("Ada",), hear=("Ada", "Bruno"))    a file under ``album/`` and its moment
    album.says(one.id, "Three people, four eyes open.")
    album.find("Do you remember the paper boat?", room)      the moment whose picture that is, of those that everybody who is here may hear
    album.take_out({one.id}, why)                            the picture, the moment and, the next time she sleeps, the copy in her store
    await send_pictures(shelf, store, tell)                  while she sleeps: picture and line become one memory of her store

A picture belongs to a moment (``moment.py``), which has when it was, who was there and her line. ``album.json`` beside it has what only concerns the file: how far it is on its
way to her store, whether somebody at home has put it away, and a few words of the talk around it. By those she finds it again, since her line on a hat need not say "hat".

Nobody in a picture is named by a model. The names are those that this computer knew by the face when it was taken, and whoever it did not know is somebody she doesn't know.
What is for one person alone never leaves this computer, and neither does its picture.
"""

from __future__ import annotations

import contextlib
import math
import os
import secrets
import time
from datetime import date, datetime

from loopy.book.moment import Moment, Moments
from loopy.book.shelf import ANYONE
from loopy.book.store import Lost, Refused
from loopy.providers.gpt_context import excerpt
from loopy.providers.talk_notes import alike, gist

FITS, SURELY = .3, .5  # so much of what somebody asks for has to be on a picture to be thought of, and so much before it is taken for the one they mean
UNKNOWN = .5  # a word that is on none of them counts for so much, since nobody wrote down everything
WORDS = 12  # of the talk around a picture
TRIES = 5  # so often her store may refuse a picture for a reason of its own, and it stays here
UNSURE_S = 26 * 3600.  # as for a card: what has not turned up there after so long never will
MOST = 8  # in one night. Her store takes 30 files an hour
OF_PICTURES = frozenset("picture pictures photo photos photograph photographs snapshot snap album image selfie show see look seen taken took take remember recall".split())
RECALLS = frozenset("remember recall see look seen take took taken".split())  # which alone ask for no picture
NEWEST = frozenset("last latest newest recent time day once back".split())
WHY = "Somebody at home asked Loopy to take this picture out of her album. It is theirs to decide, so please erase the memory and the file with it. A correction is not enough, because it would keep the picture."


def spelled(day, today=None):
    """The words by which somebody may mean that day."""
    today = today or date.today()
    near = {0: "today", 1: "yesterday"}.get((today - day).days, "")
    return f"{day:%A %B} {day.day} {day.year} {near} " + ("christmas" if (day.month, day.day) in ((12, 24), (12, 25), (12, 26)) else "")


def and_(names):
    return " and ".join(filter(None, (", ".join(names[:-1]), names[-1]))) if names else ""


class Album:
    """What lies in the folder ``album`` of her book. ``shelf`` is a ``shelf.Shelf``, and ``moments`` its ``moment.Moments`` if somebody has them open already."""

    def __init__(self, shelf, moments=None):
        self.shelf, self.moments, self.folder = shelf, moments or Moments(shelf), shelf.folder / "album"
        self.rows = shelf._file("album", {})

    @property
    def page(self):
        """The page of ``loopy album``, which has the pictures in it, see ``moment.Moments.page``."""
        return self.moments.page

    def __iter__(self):
        """Every moment with a picture, the newest first."""
        return iter(sorted((m for m in self.moments.all if m.picture and m.id in self.rows and self.rows[m.id]["state"] != "unwanted"), key=lambda m: -m.began))

    def file(self, moment):
        return self.folder / moment.picture

    def hidden(self, moment):
        return self.rows[moment.id].get("hidden", False)

    @contextlib.contextmanager
    def change(self):
        with self.shelf.change("album", dict) as rows:
            yield rows
        self.rows = rows

    # A new picture.

    def keep(self, jpeg, *, words=(), **parts):
        """The file first and then its moment, so that no moment ever tells of a picture that isn't there."""
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        name = f"{datetime.fromtimestamp(parts['began']):%Y%m%d-%H%M%S}-{secrets.token_hex(2)}.jpg"
        with os.fdopen(os.open(self.folder / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
            out.write(jpeg)
            out.flush()
            os.fsync(out.fileno())
        try:
            moment = self.moments.add(Moment(picture=name, **parts))
            with self.change() as rows:
                rows[moment.id] = dict(state="waiting", file=name, words=list(words)[:WORDS])
        except OSError:  # the disk is full, and nobody would ever know of this file
            (self.folder / name).unlink(missing_ok=True)
            raise
        return moment

    def says(self, ident, line, words=()):
        """Her line, once. What stands there already stays."""
        with self.change() as rows:
            if ident not in rows:
                return None
            rows[ident]["words"] = [*dict.fromkeys([*rows[ident].get("words", ()), *words])][:WORDS]
        return self.moments.learn(ident, what=line)

    def unsay(self, ident, words):
        """Somebody has taken back what they said around it. Those words go, and so does her line if it has one of them."""
        with self.change() as rows:
            if ident in rows:
                rows[ident]["words"] = [w for w in rows[ident].get("words", ()) if w not in words]
        if any(m.id == ident and any(alike(w, k) for w in words for k in gist(m.what)) for m in self.moments.all):
            self.moments.learn(ident, what="", over=True)

    def only_for(self, ident, name):
        """It has turned out to be between her and one of them."""
        return self.moments.learn(ident, hear=(name,), over=True)

    # Finding one.

    def find(self, question, room=None):
        """The moment that somebody means, or None."""
        return self.fits(question, room)[1]

    def fits(self, question, room=None, lately=""):
        """How well it fits, from 0 to 1, and the moment, or None. Rare words count for more, as on her pages. ``room`` is who may hear of it, or None for whoever sits at this computer,
        and ``lately`` the one that the talk is about already."""
        there = [m for m in self if not self.hidden(m) and (room is None or room.may_hear(m.hear))]
        words = gist(question)
        asked = [w for w in dict.fromkeys(words) if w not in OF_PICTURES | NEWEST]
        if not there or not asked:
            return (1., there[0]) if there and {*words} & OF_PICTURES - RECALLS else (0., None)
        shows = {m.id: {*gist(m.what), *self.rows[m.id].get("words", ())} for m in there}
        says = {m.id: shows[m.id] | {*gist(f"{' '.join(m.who)} {m.where} {spelled(m.day)}")} for m in there}
        holds = {w: {i for i, has in says.items() if any(alike(w, k) for k in has)} for w in asked}
        weight = {w: (math.log((1 + len(there)) / (.5 + len(ids))) + .1) * (1. if ids else UNKNOWN) for w, ids in holds.items()}
        best = max(there, key=lambda m: (round(sum(weight[w] for w, ids in holds.items() if m.id in ids), 3), m.began))
        share = sum(weight[w] for w, ids in holds.items() if best.id in ids) / sum(weight.values())
        meant = {*words} & OF_PICTURES - RECALLS or any(alike(w, k) for w in asked for k in shows[best.id])  # somebody's name and a day alone are no picture
        return (share, best) if meant and (share >= FITS or best.id == lately) else (share, None)

    def tells(self, moment):
        """What is known of it, for her own ear."""
        with_ = [*moment.who, *["somebody you don't know"] * moment.strangers]
        return f"A picture you took yourself on {moment.day:%A, %-d %B %Y}" + f", of {and_(with_)}" * bool(with_) + "." + f" Your line for it: “{moment.what}”" * bool(moment.what)

    # Taking one out.

    def take_out(self, idents, why=WHY, listed=False):
        """Gone from here at once, the file too. What her store has of it is asked back while she sleeps, as for a card. ``listed`` as in ``Shelf.forget``. Returns how many there were."""
        idents, asked = {i for i in idents if i in self.rows}, set()
        if idents:
            self.page.unlink(missing_ok=True)
        with self.change() as rows:
            for ident in idents:
                row = rows.get(ident, {})
                asked |= set(row.get("ids", ()))
                if row.get("state") in ("sending", "unwanted"):  # nobody knows yet whether her store has it, and somebody else may have taken it out just before
                    rows[ident] = dict(state="unwanted", file=row["file"], uri=row["uri"], sent_at=row["sent_at"], why=why)
                else:
                    rows.pop(ident, None)
                if row.get("file"):
                    (self.folder / row["file"]).unlink(missing_ok=True)
        for name in self.moments.forget(idents) if idents else ():  # and of what rests on them
            (self.folder / name).unlink(missing_ok=True)
        if asked:
            self.shelf.forget(asked, why, listed)[0]()
        return len(idents)

    def put_away(self, idents, hidden=True, asked=False):
        """She doesn't speak of it and the page doesn't show it. The file stays. ``asked``: somebody in it wants to be forgotten, and whoever looks after her album is told so."""
        if idents:
            self.page.unlink(missing_ok=True)
        with self.change() as rows:
            for ident in idents:
                if ident in rows:
                    rows[ident].update(hidden=hidden, asked=hidden and asked)

    def sweep(self):
        """What has been forgotten in another way, by its memory or by its moment, takes its picture along. So does a picture that the power has cut off from its moment."""
        there = {m.id for m in self.moments.all}
        lost = {i for i, row in self.rows.items() if row["state"] != "unwanted" and (i not in there or self.shelf.gone.keys() & set(row.get("ids", ())))}
        if lost:
            self.take_out(lost)
        known = {row["file"] for row in self.rows.values()}
        for file in self.folder.glob("*.jpg"):
            if file.name not in known and time.time() - file.stat().st_mtime > 60:
                file.unlink()
        return len(lost)


# On its way to her store.


def goes(shelf, moment):
    """Whether everybody who can read in her store may hear of it. What was told in confidence is for one person, and that is never enough."""
    reads = shelf.book["reads"]
    return moment.hear == ANYONE or len(moment.hear) > 1 and reads is not None and set(reads) <= set(moment.hear)


def written(moment):
    """The memory that the picture hangs on. By these words alone her store finds it, since it never looks into a file."""
    at = datetime.fromtimestamp(moment.began)
    who = [*moment.who, *["somebody I don't know"] * moment.strangers]
    return (f"On {at:%-d %B %Y} at {at:%-I:%M %p} I took a picture for my photo album, and it is attached. " + (f"In it: {and_(who)}. " if who else "")
            + (f"Where: {moment.where}. " if moment.where else "") + (f"My line for it: “{excerpt(moment.what, 300)}”" if moment.what else "It has no line."))


async def send_pictures(shelf, store, tell=print, *, most=MOST):
    """Each once, like a card: "sending" stands on the disk before it goes, and whether an answer that was lost meant yes is asked of the file itself. ``store`` is an open
    ``store.Store``. When the money of the day is used up its refusal is raised, and the rest waits. Returns how many have arrived."""
    album, sent = Album(shelf), 0
    album.sweep()
    for ident, row in [*album.rows.items()]:
        if row["state"] in ("sending", "unwanted"):
            try:
                await _look_for(album, ident, row, store, tell)
            except (Refused, Lost) as why:  # and her pages are still written tonight
                if getattr(why, "spent", False):
                    raise
                tell(f"{ident}: no answer about the picture ({str(why)[:80]}). The next night asks again")
    for moment in [m for m in reversed([*album]) if album.rows[m.id]["state"] == "waiting" and not album.hidden(m) and goes(shelf, m)][:most]:  # what is put away stays here
        ident = moment.id
        try:
            data = album.file(moment).read_bytes()
            address = await store.deposit(moment.picture, "image/jpeg", data, f"album-{moment.picture}")
            _settle(album, ident, state="sending", uri=address, sent_at=time.time())
            ids = await store.record(written(moment), datetime.fromtimestamp(moment.began).astimezone().isoformat(timespec="seconds"), files=[address])
        except FileNotFoundError:
            album.take_out({ident})
            tell(f"{ident}: its picture is not there any more")
            continue
        except Refused as no:
            tries = album.rows[ident].get("tries", 0) + (not no.spent)
            _settle(album, ident, state="here" if tries >= TRIES else "waiting", tries=tries)
            tell(f"{ident}: her store refuses the picture ({str(no)[:80]})")
            if no.spent:
                raise
            continue
        except Lost as why:
            tell(f"{ident}: no answer about the picture ({why}). The next night looks for it")
            continue
        sent += _arrived(album, ident, ids, tell)
    return sent


def _settle(album, ident, **fields):
    with album.change() as rows:
        if ident in rows:
            rows[ident].update(fields)


def _arrived(album, ident, ids, tell):
    _settle(album, ident, **(dict(state="sent", ids=ids) if ids else dict(state="here")))
    if ids and (moment := next((m for m in album.moments.all if m.id == ident), None)) is not None:
        album.moments.learn(ident, of=(*moment.of, *ids), over=True)  # so whoever has that memory forgotten takes the picture along
    tell(f"{ident}: {'the picture is in her store' if ids else 'her store does not want the picture, so it stays here'}")
    return bool(ids)


async def _look_for(album, ident, row, store, tell):
    """Has her store got it? The answer was lost, or somebody has taken the picture out meanwhile."""
    moment = next((m for m in album.moments.all if m.id == ident), None)
    ids = await store.holders(row["uri"], written(moment) if moment else f"The picture I took for my photo album on {datetime.fromtimestamp(row['sent_at']):%-d %B %Y}.")
    late = time.time() - row["sent_at"] > UNSURE_S
    if row["state"] == "unwanted":
        if ids or late:
            if ids:
                album.shelf.forget(ids, row["why"])[0]()
            with album.change() as rows:
                rows.pop(ident, None)
    elif ids:
        _arrived(album, ident, ids, tell)
    elif late:
        _settle(album, ident, state="here" if row.get("again") else "waiting", again=True)  # twice, and no more
    tell(f"{ident}: {'her store has the picture' if ids else 'her store does not have the picture' if late else 'nobody knows yet'}")
