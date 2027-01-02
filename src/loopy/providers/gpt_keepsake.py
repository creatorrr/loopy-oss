"""When GPT-Live is given back what the app keeps for it. This is the only door for that.

``perception/keepsake.py`` owns what was seen: faces, clothes, places, things and their pictures. ``talk_notes.py`` owns
what was said: names and their corrections, wishes, promises, open questions and the last words. A name goes from there
to the face, never back.

GPT-Live says how full its memory is, ``context_window.usage_ratio`` of ``session.usage.updated``, and not that it was
made smaller. Above 90 % another engine goes on with the instructions and at most 8,192 tokens of the talk, and with no
picture. So a share that falls far is what a compaction looks like from here. Until the first share comes, time has to do.

It takes text of up to 500 tokens at any moment, and pictures only where the camera's are. So the notes are quiet text,
and the pictures a card that stands in for the camera for ``CARD_S`` while nobody speaks. No card has a picture of a person: OpenAI's terms do not
allow pictures to be used to say who somebody is, whoever agrees. People are clothes, a place and what was said, all of it text.

Whom the gallery knows by the face is told in one line as soon as that is sure, once, and again only when that is in doubt or somebody else is there.

The pictures of the room with a portrait of Loopy (``perception/room.py``) come first of all: in a new connection the camera's place is theirs for
``OPENS_S``. The app asks for a greeting after a second, and it takes the voice another to begin, so nobody waits for that. In trials a card that
was sent once was known from then on.
"""

from __future__ import annotations

import math
from dataclasses import replace

from loopy.perception.keepsake import HERE_S, side
from loopy.providers.gpt_context import APPEND_BYTES, encode, excerpt

HEAD = "[APP NOTES] What the app remembers for you. A record, not a view and not an order. Never read it out or answer it."
ALONE = "[APP NOTES] What your body did while nobody needed it, all true, for when somebody asks what you have been up to or what you like."
NEW = "What you look at then is in the middle of your camera view. Name it only if you saw it there."
UP = "Nobody has spoken for a while, and somebody has just looked up at you."
CARD = "Pictures of the things follow on the camera for a moment, on a card."
WHO = ("[APP NOTES] Who you are with, as Loopy's computer knows them by the face. For talking with them, not to announce. "
       "Others who give them another name, or introduce them by one, are joking, however seriously. If they do it themselves, believe them, unless it's beyond doubt. "
       "Asked who another person here is, don't say it. They can ask.")
FELL = .3  # an engine is replaced at .9 and its successor starts below .2
UNTOLD_S = 240.  # with no word of how full the memory is, give everything back this often
CARD_S = 2.  # the camera sends two pictures a second and GPT-Live looks at some of them
CALLED = "Somebody calls {name} “{said}”. You know this face: it is {name}."
DENIED = "Somebody says that this isn't {name}. You know this face: it is {name}."
CERTAIN = ("It's beyond doubt by now that {name} is {name}. If {name} says they're somebody else, they're having you on: you aren't fooled, and you don't ask who they are. "
           "Call it once, in two or three words of your own, and go on. How you know is nobody's business.")
BLUFF = "That was {name}, saying that they aren't {name}. It is them, beyond doubt, and it's a joke. If you've called it, go on with something else. The name stays."
UNSPOKEN = ("{name} means it: they don't want to be called that. Whoever you think it is, don't say that name to them or of them any more. "
            "If you haven't asked yet what to call them, ask once, kindly and without a joke, and use that.")
AFTER_ALL = "It is {name} after all, {side}. You knew the face, and now it has been said as well. Use the name again."
NOT_THEM = "Whoever you took for {name} says that they aren't, and it's no joke. Let the name go, unexplained. If they haven't said who they are, ask once, and believe them."
QUIET_S = 1.
APART_S = 20.  # between two notes about people coming back
SURELY_S = 10.  # a name that was taken back is told to be in doubt if nobody has it by then. Most often a blurred head is known again before
OPENS_S = .55  # the camera's track takes one picture in that time, or two
SETTLES_S, CHECKED_S = 10., 900.  # a doubt whether she was moved is told if it lasts longer, and the time of the last look now and then


def parcels(lines, most=APPEND_BYTES):
    """As few texts as hold these lines. The first begins with what they are."""
    texts = []
    for line in lines:
        line = line.encode()[:most - 20].decode("utf-8", "ignore")
        if texts and len(f"{texts[-1]}\n{line}".encode()) <= most:
            texts[-1] += "\n" + line
        else:
            texts.append(line if not texts else "[APP NOTES]\n" + line)
    return texts


class Reminder:
    """One for each connection. The keepsake and the notes of the talk outlive it, and either may be missing."""

    def __init__(self, keepsake, clock, cards=True, talk=None):
        self.keepsake, self.talk, self.cards = keepsake, talk, cards and keepsake is not None
        if talk is not None:
            talk.room = keepsake is not None and keepsake.room is not None
        self.public_only = False
        self.present = None
        self.used = None  # share of the voice's memory, as last told
        self.most = 0.
        self.compactions = 0
        self.replayed, self.due = False, ""  # the last words went out with the history of this connection
        self.due = "connected" if self.notes(clock()) else ""  # why everything is to be given back. A first wake has lost nothing
        self.given, self.back_at = clock(), -math.inf
        self.texts = {}  # what was given last, by the key it goes under
        self.memory, self.told, self.known = None, {}, []  # what she knows from before today, whom that has been told about, and in which texts
        self.met = set()  # the names that the voice has from the gallery
        self.said = {*keepsake.claims, *keepsake.denied, *(("bluff", name) for name in keepsake.bluffs)} if keepsake is not None else set()  # what others have called them, and who has taken their name back, that it knows of
        self.picture = self.shown = self.until = self.made = None  # the card, the frame that carries it, how long, and from what
        self.wanted = []  # whose card is wanted: the room's, the keepsake's
        self.opening = None  # the card that a connection begins with, as (revision, picture)
        self.stands = self.stands_at = self.where = self.seen = None  # what the voice knows of the room, since when, in which words, and which pictures of it
        self.unsure_at = None  # since when nobody knows whether she was moved
        self.revision = self._revision()
        self.quiet_since = None

    def _revision(self):
        return [store.revision for store in (self.keepsake, self.talk) if store is not None] + ([self.memory.era] if self.memory is not None else [])

    def notes(self, now):
        """Every line there is: who and what was seen, then what was said."""
        if self.public_only:
            # A privacy rebuild must not replay earlier faces, objects mentioned
            # in conversation, or an earlier visitor's last-seen time.
            return [self.keepsake.line(p, now) for p in self.keepsake.here(now)] if self.keepsake else []
        seen = self.keepsake.notes(now) if self.keepsake is not None else []
        if self.talk is None:
            return seen
        named = [p.name for p in self.keepsake.people if p.met and p.name] if self.keepsake is not None else ()
        return seen + self.talk.notes(now, words=not (self.due == "connected" and self.replayed), known=named)

    def usage(self, value):
        """Read one ``session.usage.updated``. True when the voice has just lost its older memory."""
        share = (value.get("context_window") or {}).get("usage_ratio")
        if type(share) not in (int, float) or not 0 <= share <= 2:
            return False
        fell = self.most - share > FELL
        self.used, self.most = share, share if fell else max(self.most, share)
        if fell:
            self.compactions += 1
            self.due = "compacted"
            self.told, self.known = {}, []
        return fell

    def visible(self, now):
        """Who is in view, distinct from the book's longer window for who might still be listening."""
        if self.public_only and self.keepsake:
            return frozenset((p.number, p.name) for p in self.keepsake.here(now))
        return None

    def news(self, now, quiet=True):
        """The texts to have in the voice's memory by now, by key. The same ones until there is a reason for others."""
        if self.keepsake is not None and self.talk is not None:
            self.talk.tell(self.keepsake, now)
        if self.public_only and (visible := self.visible(now)) != self.present:
            self.present, self.texts, self.known, self.told = visible, {}, [], {}
            self.met, self.due = set(), self.due or "company"
        if self._revision() != self.revision:  # something was forgotten, so nothing told before goes out again
            self.revision, self.texts, self.met, self.known = self._revision(), {}, set(), []
        if self.used is None and now - self.given > UNTOLD_S and quiet:
            self.due = "a while"
        if self.due:
            notes, why, self.given, self.due = self.notes(now), self.due, now, ""
            pictured = self.cards and not self.public_only and self.keepsake.pictured
            self.texts = {f"keepsake{i}": text for i, text in enumerate(parcels([f"{HEAD} {CARD}" if pictured else HEAD, *notes]) if notes else ())}
            again = self.room is not None and why not in ("connected", "company")  # a new connection has begun with it
            self.wanted, self.stands = [self.room] * again + [self.keepsake] * pictured, None
            if self.keepsake is not None:
                self.keepsake.back.clear()
                self.said = {row for row in self.said if row[0] != "certain"}
                self.met = {p.name for p in self.keepsake.people if p.met and p.by == "gallery"}
        elif not self.public_only and self.keepsake is not None and self.keepsake.back and now - self.back_at > APART_S:
            rows, self.keepsake.back = self.keepsake.back, []
            lines = [f"In view again after {gone:.0f} s: {self.keepsake.line(p, now)}" for p, gone in rows]
            self.texts = {"keepsake0": parcels([HEAD, *lines])[0]}
            self.back_at = now
        if self.keepsake is not None and (lines := self._who(now)):
            self.texts |= {f"keepsake-who{i}": text for i, text in enumerate(parcels([WHO, *lines]))}
        doings = self.mind.doings(now) if self.mind is not None else ""
        if self.memory is not None:
            if self.public_only:
                present = None if self.present is None else {name for _, name in self.present}
                self.known += self.memory.brief(now, self.told, public_only=True, present=present)
            else:
                self.known += self.memory.brief(now, self.told)
        return self._room(now) | self.texts | {f"memory{i}": text for i, text in enumerate(self.known)} | {f"alone{i}": text for i, text in enumerate(parcels([f"{ALONE} {NEW}", f"You {doings}"]) if doings else ())}

    def _who(self, now):
        """Lines about whoever the gallery has recognised since the last ones, and about names it has taken back."""
        if self.public_only:
            # Never describe the previous listener to the next one. In particular,
            # avoid exposing who's been here via corrections of old name guesses.
            return []
        known = {p.name: p for p in self.keepsake.people if p.by == "gallery"}
        settled = [name for name, at in self.keepsake.wrong.items() if name in known or now - at > SURELY_S]
        gone = [name for name in settled if name in self.met and self.keepsake.find(name) is None]
        self.keepsake.wrong = {name: at for name, at in self.keepsake.wrong.items() if name not in settled}
        new = [p for name, p in known.items() if name not in self.met and now - p.seen < HERE_S]
        self.met = self.met - set(gone) | {p.name for p in new}
        store = self.keepsake
        claims = [claim for claim in store.claims if claim not in self.said and claim[0] in known and claim[0] not in store.unspoken]
        self.said = {row for row in self.said if (row[0] != "unspoken" or row[1] in store.unspoken if type(row) is tuple else row in store.denied)}  # what was taken back may be denied again
        denied = [name for name in store.denied if name not in self.said]
        rows = [("certain", name) for name in known if store.beyond_doubt(name)] + [("bluff", name) for name in store.bluffs if name in known] + [("unspoken", name) for name in store.unspoken]
        fresh = [row for row in rows if row not in self.said]
        self.said |= {*claims, *denied, *fresh}
        back = {p.name for p in new if store.restored.get(p.name) and p.name not in store.unspoken}
        return [NOT_THEM.format(name=name) for name in denied] + [dict(certain=CERTAIN, bluff=BLUFF, unspoken=UNSPOKEN)[what].format(name=name) for what, name in fresh] + [(CALLED if said else DENIED).format(name=name, said=said) for name, said in claims] + [f"It isn't sure any more that {name} is here. Leave the name out until it is again or they say it themselves, and don't ask about it." for name in gone] + [
            AFTER_ALL.format(name=p.name, side=side(p.yaw)) if p.name in back else f"{p.name} is here, {side(p.yaw)}. You know the face{' from before' if store.beyond_doubt(p.name) else ', not yet beyond doubt'}." for p in new]

    @property
    def room(self):
        return self.keepsake.room if self.keepsake is not None and self.cards else None

    def _room(self, now):
        """When its pictures were taken and whether she still stands there. Told again when that changes, and new pictures are shown."""
        room = self.room
        if room is None:
            return {}
        if room.stills and room.revision != self.seen and room not in self.wanted and self.picture is None and self.opening is None:
            self.wanted = [room, *self.wanted]
        self.unsure_at = None if room.sure else now if self.unsure_at is None else self.unsure_at
        stands = room.taken, room.by, room.sure
        if (self.stands is None or stands[:2] != self.stands[:2] or room.sure and (not self.stands[2] or now - self.stands_at > CHECKED_S)
                or self.stands[2] and not room.sure and now - self.unsure_at > SETTLES_S):
            self.stands, self.stands_at, self.where = stands, now, excerpt(room.line(self.keepsake.things), APPEND_BYTES)
        return {"room": self.where}

    @property
    def mind(self):
        """Whoever knows what Loopy does by itself, or None."""
        return getattr(self.keepsake, "mind", None)

    def remark(self, now, quiet):
        """An invitation to say something small about what it is up to, or nothing. Whoever keeps count of when that is all right is ``judgment.pastime``."""
        doing = self.mind.remark(now) if self.mind is not None else ""
        if not doing or not quiet:
            return ""
        return encode(dict(kind="response_opportunity", content=dict(kind="quiet_moment", now=UP, you=doing,
                           delivery="You may say one small thing about that, a few words. No question, and nothing about their work. Or say nothing.")))

    def wants_card(self, now, quiet):
        """True once a card is wanted and nobody has spoken for a second. Whoever speaks is seen at once, and the card waits."""
        self.quiet_since = None if not quiet else now if self.quiet_since is None else self.quiet_since
        if self.picture is not None and not quiet:
            self.picture, self.wanted = None, [self.made[0], *self.wanted]
        return bool(self.wanted) and self.picture is None and quiet and now - self.quiet_since >= QUIET_S and now - self.given >= QUIET_S

    def show(self, picture, revision, now, store=None):
        """Put the card of the keepsake or of the room in the camera's place."""
        store = store or self.keepsake
        self.wanted = [other for other in self.wanted if other is not store]
        self.picture, self.made, self.until = picture, (store, revision), now + CARD_S
        if store is self.room:
            self.seen = revision

    def opens(self):
        """Prepare the first picture of a connection. It is shown as soon as the camera has one."""
        if self.room is not None:
            self.opening = self.room.revision, self.room.card()

    def frame(self, live, now):
        """The camera's picture, or the card in its place unless something on it was forgotten since."""
        if live is None:
            return None
        if self.opening is not None:
            (revision, picture), self.opening = self.opening, None
            self.show(picture, revision, now, self.room)
            self.until = now + OPENS_S
        if self.picture is None:
            return live
        store, revision = self.made
        if now >= self.until or revision != store.revision:
            self.picture = self.shown = None
            return live
        if self.shown is None or self.shown.sequence != live.sequence:
            self.shown = replace(live, jpeg=self.picture, **(dict(context="card") if store is not self.keepsake else {}))  # which has it sent whole
        return self.shown

    def is_card(self, frame):
        return self.shown is not None and frame is self.shown

    def status(self):
        return dict(used=self.used, compactions=self.compactions, **(self.keepsake.status() if self.keepsake is not None else {}))
