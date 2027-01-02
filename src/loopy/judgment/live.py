"""The moment, from Play's own senses: the record the gym makes of a simulated scene, made of what Loopy really sees and hears.

Feed a ``LiveScene`` as things arrive and ask it for ``at(now)``. Every time is the writer's clock and says when a
thing happened, not when it was noticed. Nothing here waits, moves anything, or knows what to do about any of it.

    scene.see(at, people)             everybody in one picture, as ``perception.watching.Person``
    scene.gesture(event)              a nod, shake or wave, as it begins and again while it goes on
    scene.hear(seen)                  a bang, clap, music_start, music_stop or drop from ``sound.room.RoomEars``
    scene.begin(at)                   something began to sound that stands out, and nobody knows what
    scene.name(at, what, sure)        what a sound turned out to be, once ``sound.names`` can tell
    scene.room(harks, speaking)       the level of the room, and whether somebody is speaking now
    scene.speaks(spans, known)        who the diarizer has heard lately, as (voice, from, until), and whose turns those were by the gallery of voices
    scene.toward(now, heading, flag, off, lean)    a fresh answer of the microphone array: a bearing in the room, ``off`` the head's own, and its pitch and roll
    scene.words(now, line, text)      all the words of somebody's line so far, from the conversation's transcript
    scene.write(line, began, text, ended)    the same from quicker ears, with when it was said
    scene.say(now, turn, words, ahead)    Loopy's own words that have sounded so far, and all that are on their way
    scene.pulse(now, beat, taps)      the beat of the music, and the latest run of taps
    scene.notice(now, at, chances)    what a model says is going on in the pictures up to the one taken ``at``
    scene.order(now, kind, ..)        what System 2 asked for. Whether Loopy must keep still now is for ``at(held=)`` to say
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher

import numpy as np

from loopy.contracts.sound_direction import HEARD_S, LATE_S, SAME_DEG
from loopy.judgment import whence
from loopy.judgment.decide import short_number
from loopy.judgment.facts import (
    HALF_VIEW,
    Heard,
    Orders,
    Perceived,
    Sight,
    Tune,
    Voice,
    attends,
    signs_of,
    steady,
    sways,
)
from loopy.judgment.looks import Noticed
from loopy.judgment.whom import MOVES
from loopy.motion.dance import SURE
from loopy.motion.mirror import Look
from loopy.motion.mirror import Voice as Vocal
from loopy.sound.names import BELIEVED

FORGET_S = 12.  # somebody gone for longer is no longer mentioned
WATCH_S = 1.6   # how far back movement is judged
LOOKS = 4       # sightings passed on with each view, more than arrive between two
GESTURE_S = 1.  # a nod that ended longer ago than this is over
LAST_WORDS = 2  # of its own when nothing is known to follow them, though a sentence may still
LINE_S = 20.    # a line this old is no longer mentioned
PAUSE_S = 1.2   # a voice that comes back after longer than this begins a new line
REST_S, SAYS_S = .5, .25  # and after this long it may go on to somebody else, if it goes on for more than a breath. Within a sentence people rest for less
FIRST_S = .8    # where a voice comes from is told at once, and once more when it has gone on for so long and that is sure
HINT, SURE_OF = .35, .5  # how likely a place has to be to be told of, and to be sure of it
SIDEWAYS_DEG = 9.  # what is heard farther than this from where the head points is to one side
AGREED = 3      # and so many answers have to say so before a voice is surely there. One wild one is nobody
EYES_S, EDGE_DEG = 1.5, 7.  # pictures no older than this show who is there, except so near their edge
FACE_S = 6.     # and a face that was seen so lately is still there
SETTLED_S = 1.2  # nothing new comes so long after a sound about where it was
KEEPS = 300     # answers about one line, half a minute of them or more. A television never pauses, and older ones count for little
PROMPT_S = .2   # an answer later than this after a noise is more and more likely about whatever sounded next
UNSEEN = .3     # how likely somebody out of view who has spoken is the one who speaks now, while nobody tells voices apart
LIKE_S = 15.    # a noise like one so shortly before comes from the same place more often than not
BEATLESS_S = 4.  # music without a beat for so long has ended, if nothing said so before
PLAINLY = 12    # ticks of the writer for which a beat has to have been sure before anybody believes in it, more than one look back of the ears
AGAIN_S = 8.    # and a song that comes back so soon after its last beat needs no second proof
SONG_S = 60.    # nor another look around for where it comes from
CERTAIN, CERTAIN_S = .97, 1.  # and with ears this certain for so long it is one, however its beat goes. A machine may come to .95, and not for a whole second
ENDS = re.compile(r"[.!?…][\"'”’]*$")
# What the names of ``sound.names`` are called here, so that ``watch`` files each under its kind. Music and voices have cues of their own.
WHAT = dict(bang="a sudden loud noise", clap="applause", laugh="laughter", alarm="alarm", animal="an animal", odd="an odd noise", background="door")
NO_NOISE = frozenset({"speech", "music", "tapping"})  # others tell of these
BY_PEOPLE = frozenset({"laughter", "applause"})
SOMETHING = "a sound"  # nobody can say what
LOUD = frozenset({"loud", "very loud"})
NAMELESS_S = .2  # the ears know a bang for one so long after they know that something began, and by then a word has begun to sound like one
WORDS_S = .5    # and what does is somebody's first syllable, if by so long after it a voice is known for one
APART_S = .5    # what is heard sooner after a sound than this is the same one
USED_S, USED, USED_DB = 900., 3, 3.  # a bang is no news when there were so many in so long that were as loud, or this much softer. Some machines have one every few minutes
PAUSES_S = 1.5  # people who laugh or clap pause for as long as this
FADED_DB, ENDED_S = 15., 1.  # a laugh so much quieter than at its loudest has ended, and so long after that nobody answers it
INSIDE, WITHIN = re.compile(r"[^\W_][^\s.,!?।…—-]*$"), re.compile(r"[^\s.,!?।…—-]")  # the beginning of a word, and what may go on with it
TOLD_LATE_S, TOLD_S = 1.4, .8  # the end of a word lies so long before it comes in the transcript, and at the most so long after its line. Measured in 14 talks with GPT-Live
DEAF_S = 5.     # music that nobody has heard for so long, because the ears are gone, is over


def written(text, known):
    """How much of ``text`` from its start, in characters, is in ``known`` already, up to the end of a sentence. No two
    recognisers agree on every word, so half of them are enough, but one word in common may be chance."""
    words, there = ([(re.sub(r"\W", "", m[0]).lower(), m.end()) for m in re.finditer(r"\S+", t)] for t in (text, known))
    found = end = 0
    for same in SequenceMatcher(None, [w for w, _ in words], [w for w, _ in there], False).get_matching_blocks():
        found, last = found + same.size, same.a + same.size
        if same.size and 2 * found >= last and (found > 1 or last == len(words)):
            end = last
    end = words[end - 1][1] if end else 0
    rest = re.search(r"[.!?…]+(?=\s|$)", text[end - 1:]) if end else None
    return end - 1 + rest.end() if rest else len(text) if end else 0


def sentences(text):
    return [x for x in re.split(r"(?<=[.!?…])[\"'”’]*\s+", text.strip()) if x]


@dataclass
class _Line:
    began: float
    key: object = None  # the transcript it belongs to, once there is one
    skip: int = 0  # characters of that transcript that belong to earlier lines
    words: str = ""
    voiced: float = -math.inf
    worded: float = -math.inf
    over_me: bool = False
    near: str | None = None  # who was alone in that direction as they began. They may be elsewhere by now, and somebody else there
    quick: bool = False  # its words come from quicker ears than the transcript's
    voice: str = ""  # whose it is by its sound
    name: str | None = ""  # and who that is, see ``facts.Voice``
    own_until: float = -math.inf  # when that voice was last heard in it, though the diarizer only tells of the last two seconds
    headings: list = field(default_factory=list)  # what the array answered about it
    place: whence.Place | None = None
    chances: np.ndarray | None = None  # and of every other place
    ears: float | None = None  # and where the array alone puts it
    rests: list = field(default_factory=list)  # (from, until, how many quick words came before it) of each pause in it

    @property
    def last(self):
        return max(self.voiced, self.worded, self.began)

    @property
    def voiced_until(self):
        """The end of its sound, or of its words if nobody has listened for a voice."""
        return self.voiced if math.isfinite(self.voiced) else self.last


@dataclass
class _Noise:
    at: float
    what: str = ""
    sure: float = 0.
    maybe: str = ""
    place: whence.Place | None = None
    chances: np.ndarray | None = None  # and of every other place
    loud: str = ""  # as last told, for when the sound itself has passed out of memory
    named: bool = False
    until: float = -math.inf  # when it was last heard
    known: float | None = None  # when the namer told that people laugh or clap, or never if that was no news
    told: bool = False  # it has no name and was loud enough to be told of all the same
    strange: bool = False  # and is worth a look
    hers: bool | None = None  # whether Loopy may have made it herself. The ears tell of no bang that she may have made

    @property
    def bearing(self):
        return self.place and self.place.bearing


def moves_of(rows, gestures, laughing=False) -> dict[str, float]:
    """How one person moved in their last moments, under the gym's names. What was too little seen to tell is missing.

    ``rows`` are ``watching.Person`` sightings. Nods, shakes and waves are taken from the events the eyes count, which
    are surer than turning points, and somebody who laughs does not nod.
    """
    last, out = rows[-1], {}
    span = last.seen_at - rows[0].seen_at
    if span > .5:
        third = max(2, len(rows) // 3)
        out["drift"] = (np.median([r.bearing for r in rows[-third:]]) - np.median([r.bearing for r in rows[:third]])) / span
        tall = [r.head[3] - r.head[1] for r in rows if r.whole]
        if len(tall) > 8:
            out["growth"] = np.median(tall[-len(tall) // 3:]) / np.median(tall[:len(tall) // 3])
        sides = [r.side for r in rows if r.whole and math.isfinite(r.side)]
        if len(sides) > 4:
            out["sway"] = np.ptp(steady(sides))
    if len(rows) > 3:  # a face that a mug hides for a moment has not turned away. One in profile is still read, if not surely
        read = [r for r in rows if r.facing or "angles" in r.known and r.known["angles"].at == r.seen_at]
        out["facing"] = attends([(r.seen_at, r.facing, not r.facing and abs(r.yaw + r.usual[2]) >= 40) for r in read])
    if last.contact is not None:
        out["contact"] = last.contact
    turned = [(r.seen_at, r.roll, r.pitch, r.yaw) for r in rows if r.roll is not None and r.pitch is not None and r.yaw is not None]
    if turned:
        out["roll"], out["pitch"], out["yaw"] = np.median([t[1:] for t in turned[-4:]], 0)
        out["aside"] = np.median([abs(r.yaw + r.usual[2]) for r in rows if r.yaw is not None][-4:])  # how far they have turned from Loopy, usual or not
    if last.mouth is not None:
        out["mouth"] = last.mouth
    if len(turned) > 4 and turned[-1][0] - turned[0][0] > .5:
        out["energy"] = sum(np.abs(np.diff(steady(x))).sum() for x in np.array(turned).T[1:]) / (turned[-1][0] - turned[0][0])
    done = {kind: sum(e.count for e in gestures if e.kind == kind) for kind in ("nod", "shake", "wave")}
    out["nods"], out["shakes"] = 0 if laughing else done["nod"], 2 * done["shake"]
    spots = [[palm for palm in r.palms if palm] for r in rows]
    up = [min(s, key=lambda p: p[1]) for s in spots if any(y < 1. for _, y in s)]
    far = float(np.median([math.hypot(*p) for p in up[-4:]])) if up else 1.
    if done["wave"]:
        out.update(raised=max(1., far), swings=2 * done["wave"])
    elif len(up) > 2 and np.mean([any(y < 1. for _, y in s) for s in spots[-4:]]) > .6:
        out.update(raised=far, swings=0)
    both = [math.hypot(s[0][0] - s[1][0], s[0][1] - s[1][1]) for s in spots if len(s) == 2]
    if len(both) > 6:
        out["claps"] = len(sways(steady(both), .18))
    reach = [_travel([r.palms[k] for r in rows if r.palms[k]]) for k in (0, 1)]
    if any(v is not None for v in reach):
        out["reach"] = max(v for v in reach if v is not None)
    return {k: round(float(v), 3) for k, v in out.items()}


def _travel(spots):
    """How far one hand got about. Each is followed by itself, because either may be missing from the next picture."""
    if len(spots) < 6:
        return None
    x, y = np.array(spots).T
    return np.ptp(steady(x)) + np.ptp(steady(y))


class LiveScene:
    def __init__(self, persona="at_home"):
        self.persona = persona
        self.wake(0.)

    def wake(self, now):
        """A new day: nothing from before this moment is remembered."""
        self.began, self.people, self.gestures = now, {}, {}
        self.noises, self.lines, self.own, self.voices, self.spans = [], [], [], [], ()
        self.bangs = {}  # when each was, and its level at the loudest
        self.used = {}  # characters of each transcript that quicker ears had written down
        self.told_of, self.pieces = {}, deque(maxlen=300)  # characters of each transcript so far, and (when it was said, words) of every piece
        self._mic_tail = None  # line, beginning of its audio, number of contiguous pieces
        self.local_revision = 0
        self.levels, self.vocal, self.headings, self.heard = deque(maxlen=150), Vocal(), deque(maxlen=64), None
        self.mine = deque(maxlen=150)  # how loud Loopy herself may have been at the times of ``levels``
        self.blows = deque(maxlen=150)  # and by how much a sound was louder than a bang has to be, and whether it may have been a key
        self.wordlike = -math.inf  # when it last sounded as if somebody spoke, whether or not they did
        self.tune, self.periods, self.beat_at, self.taps, self.waltz = None, deque(maxlen=25), -math.inf, (), False
        self.beats_from = self.sure_at = -math.inf  # when the first of these beats was heard, and the last that was sure
        self.sure = 0  # ticks for which it was, but for shorter doubts than ``AGAIN_S``
        self.doubted = now  # when the ears were last less than certain of music
        self.orders, self.laughed, self.noticed = None, -math.inf, Noticed()
        self.told = []  # the sounds in the last record, for whoever studies it later
        self.pictured = -math.inf  # the last picture

    # What arrives.

    def see(self, at, people):
        if at < self.began:
            return
        self.pictured = at
        for p in people:
            rows = self.people.setdefault(p.id, deque(maxlen=60)) if p.seen_at == at else None
            if rows is not None and not (rows and at <= rows[-1].seen_at):  # one picture is one sighting, however often it is shown
                rows.append(p)

    def gesture(self, event):
        if event.at >= self.began:
            self.gestures[event.who, event.kind, event.at] = event

    def hear(self, seen):
        if seen.at < self.began:
            return
        if seen.kind == "music_start":
            if self.tune is None or self.tune["quiet"] is not None:
                again = self.tune is not None and seen.at - self.tune["quiet"] < SONG_S  # it comes from where it came from before
                self.periods.extend(self.tune.get("periods", ()) if again else ())  # and goes on as it did, until its beat is heard to be another
                self.tune = dict(began=seen.at, quiet=None, place=self.tune["place"] if again else None, again=again, proven=again and self.tune["proven"])
            self.tune["thin"] = False
        elif seen.kind == "music_stop":
            if self.tune and self.tune["quiet"] is None:
                self.tune.update(quiet=seen.at, periods=tuple(self.periods))
                self.periods.clear()
        elif seen.kind == "drop" and self.tune:
            self.tune["dropped"] = seen.at
        elif seen.kind in WHAT:
            near = self._near(seen.at)
            if near is None or near.what == SOMETHING:
                self.noises = [n for n in self.noises if n is not near]
                self._noise(replace(near or _Noise(seen.at), hers=False), WHAT[seen.kind], .8)
            elif seen.kind == "bang" and not near.named:  # one clap may be anything, and a bang is a bang
                near.what, near.hers = WHAT["bang"], False

    def begin(self, at):
        """Something stands out that may never get a name. Nobody has one for a whistle, and half of all single claps are no bang to the ears."""
        if at >= self.began and self._near(at) is None:
            self.noises.append(_Noise(at, SOMETHING, .5))

    def name(self, at, what, sure, maybe=""):
        """What a sound was, by the names of ``sound.names`` or of ``sounds``. It may be one already heard, or one that nobody
        thought sudden. A name that is not likely enough says nothing."""
        if at < self.began or sure < BELIEVED:
            return
        near = self._near(at)
        if near is not None and near.what == SOMETHING and what == "background":
            return  # so that is all it was, and the next one is less of a surprise
        if what in ("bang", "clap") and self._feeble(at, what):
            return  # a key of a keyboard, or her own neck, has the sound of a bang and nothing of its force
        self.noises = [n for n in self.noises if n is not near]
        playing = self.tune is not None and self.tune["quiet"] is None
        if what in NO_NOISE or what == "clap" and playing or what == "odd" and self._spoken(at):  # then it is in the song, or somebody claps along, or it is a word
            return
        what, maybe = WHAT.get(what, what), WHAT.get(maybe, maybe)
        if what == "laughter":
            self.laughed = max(self.laughed, at)
        if near is not None or what != WHAT["background"]:
            if near is not None and near.named and near.what != what:
                near.known = -math.inf  # it had another name, and may have had its answer
            self._noise(near or _Noise(at), what, sure, maybe, True)

    def _near(self, at):
        near = min(self.noises, key=lambda n: abs(n.at - at), default=None)
        return near if near is not None and abs(near.at - at) < APART_S else None

    def _noise(self, noise, what, sure, maybe="", named=False):
        """One laugh or one applause stays one, however often somebody tells of it."""
        same = next((n for n in reversed(self.noises) if n.what == what and n.at - APART_S < noise.at < max(n.at, n.until) + PAUSES_S), None)
        if same is not None and what in BY_PEOPLE:
            same.until, same.named = max(same.until, noise.at), same.named or named
        else:
            self.noises.append(replace(noise, what=what, sure=sure, maybe=maybe, named=named))

    def room(self, harks, speaking):
        """``harks`` are ``sound.room.Hark`` rows. ``speaking`` is whether somebody other than Loopy speaks now."""
        for h in harks:
            self.heard = h.at
            self.levels.append((h.at, h.level))
            self.mine.append((h.at, h.mine))
            self.blows.append((h.at, h.over, h.key))
            self.wordlike = h.at if h.speech > .5 else self.wordlike
            self.vocal.hear(h.at, h.level, h.speech, h.rise)
            self.doubted = h.at if h.music < CERTAIN else self.doubted
        if harks and self.tune is not None and self.tune["quiet"] is None and self.heard - self.doubted > CERTAIN_S:
            self.tune["proven"] = True
        for a in self.headings if harks else ():
            if a.level is None and a.at < self.heard - .1:  # the array is sooner than the ears
                a.level = max((v for t, v in self.levels if abs(t - a.at) <= .1), default=None)
        if speaking and harks and harks[-1].at >= self.began:
            now, line = harks[-1].at, self.lines[-1] if self.lines else None
            if line is None or now - (line.last if line.quick else line.voiced_until) > PAUSE_S:  # words of the transcript come so late that they would bridge any pause
                self.lines.append(line := _Line(max(self.began, now - .2), over_me=self._speaking(now)))
                line.headings = [a for a in self.headings if a.at >= line.began]
            elif now - line.voiced_until > REST_S:
                line.rests.append((line.voiced_until, now, len(line.words.split()) if line.quick else 0))
            line.voiced = now

    def toward(self, at, heading, flag=True, off=None, lean=(0., 0.)):
        """Only what is fresh, by ``sound_direction.Fresh``. Without ``off`` the head looked straight ahead."""
        off = heading if off is None else off
        same = bool(self.headings) and abs(self.headings[-1].off - off) < 3
        self.headings.append(new := whence.Answer(at, off, heading - off, *lean, whence.AGAIN if same else 1.))
        if flag and self.lines and at - self.lines[-1].last < .5:
            self.lines[-1].headings.append(new)
            del self.lines[-1].headings[:-KEEPS]

    def speaks(self, spans, known=()):
        """The diarizer tells voices apart, half a second late, and one line may hold two of them. Then the second gets one of its own,
        with the words that come from then on. ``known`` are (voice, from, until, name) of whole turns, as ``perception.voice`` tells them."""
        self.spans = spans = [s for s in spans if s[1] >= self.began]
        self._name(known)
        x = self.lines[-1] if self.lines else None
        mine = x and self._voice(x)
        if not mine or not math.isfinite(last := max([x.own_until, *(until for voice, _, until in spans if voice == mine)])):
            return
        x.own_until = last
        others = [s for s in spans if s[0] != mine and s[1] > max(last - .1, x.began + .4)]
        other = [s for s in others if s[0] == others[0][0]]
        if sum(until - since for _, since, until in other) > .3:  # in all, since a short word leaves short pieces
            began = next((b for _, b, _ in x.rests if abs(b - other[0][1]) < REST_S / 2), other[0][1])  # after a pause it had been taken for a piece of this one
            self._breaks_in(_Line(began, x.key, x.skip + len(x.words), voiced=max(x.voiced, other[-1][2]), over_me=x.over_me, quick=x.quick, voice=other[0][0],
                                  rests=[r for r in x.rests if r[0] > began]))
            x.voiced, x.worded, x.rests = min(x.voiced, last), min(x.worded, last), [r for r in x.rests if r[1] < min(began, last)]

    def _name(self, known):
        """Whose lines those are by the gallery of voices. A turn may go on over several lines, and what was sure of one is not taken back."""
        for x in self.lines[-6:]:
            there = [(min(until, x.last + .2) - max(since, x.began - .3), name) for voice, since, until, name in known if voice == self._voice(x)]
            within, name = max(there, key=lambda t: t[0], default=(0., ""))
            if within > .1 and (name or not x.name):
                x.name = name

    def _breaks_in(self, line):
        """A line is known for one of its own only after it began. What the array has said since then is about this one, or since it
        went over to another side, because nobody knows quite when that was."""
        if self.lines and (x := self.lines[-1]).last > line.began:
            since = [a for a in x.headings if a.at >= line.began]
            cut = next((i for i in range(1, len(since)) if abs(since[i].heading - since[i - 1].heading) > SAME_DEG), 0)
            x.headings, line.headings = x.headings[:len(x.headings) - len(since) + cut], since[cut:]
        self.lines.append(line)

    def _voice(self, x):
        """Whose voice most of a line is, by its sound. Once told it stays."""
        if not x.voice:
            heard = {}
            for voice, since, until in self.spans:
                heard[voice] = heard.get(voice, 0.) + max(0., min(until, x.last + .2) - max(since, x.began - .3))
            voice = max(heard, key=heard.get, default="")
            x.voice = voice if heard.get(voice, 0.) > .25 else ""
        return x.voice

    def write(self, line, began, text, ended):
        """What quicker ears wrote down. It counts for more than a transcript, whichever came first."""
        x = next((x for x in reversed(self.lines) if x.quick and x.key == line), None)
        if x is None:
            if ended < self.began or not text.strip():
                return
            near = [x for x in self.lines if not x.quick and x.began - APART_S < ended and began < x.last + APART_S
                    and (x.key is None or abs(x.began - began) < 2)]  # a transcript is late, and its line may reach into the next one
            x = min(near, key=lambda x: abs(x.began - began), default=None)
            if x is None:
                self._breaks_in(x := _Line(max(self.began, began), over_me=self._speaking(began)))
                self.lines.sort(key=lambda x: x.began)
            elif x.key is not None:
                self._has_used(x.key, x.skip + len(x.words))
            x.key, x.quick, x.skip = line, True, 0
        if len(text) >= x.skip:
            x.words, x.worded = text[x.skip:].strip(), ended
            self.local_revision += 1

    def local_phrases(self, since):
        """Recent independent speech, including phrases split between quick lines."""
        start = last = None
        words = []
        for line in self.lines:
            if not line.quick or not line.words or line.worded < since:
                continue
            if last is None or line.began - last > APART_S:
                if words:
                    yield start, " ".join(words)
                start, words = line.began, []
            words.append(line.words)
            last = line.worded
        if words:
            yield start, " ".join(words)

    def _has_used(self, line, characters):
        """Only of the last lines, since nobody goes on with an older one."""
        self.used = {k: v for k, v in [*self.used.items()][-31:] if k != line} | {line: characters}

    def local_words(self, begin, end, *, dialogue=False):
        """The independent words of one line, or the whole exchange for a veto of an overheard request."""
        hits = [line for line in self.lines if line.quick and line.words and line.began < end and line.last > begin]
        if not hits or not dialogue and len(hits) != 1 or abs(hits[0].began - begin) > 1 or abs(hits[-1].last - end) > 1:
            return ""
        return " ".join(line.words for line in hits)

    def _caption_interval(self, start, end, text):
        """The cloud may caption only one voice in a burst, or include a cough in its timing.

        When the complete caption matches just one local line, keep all its words with
        that speaker. Otherwise keep the original timing of each piece.
        """
        lines = [x for x in self.lines if x.last > start and x.began < end]
        # The noise detector can still split a second line (often a
        # cough) *after* these word times have been stored. Use the
        # matching local utterance even if it's the only line so far.
        remote = re.findall(r"\w+", text.casefold())
        matches = []
        for i, line in enumerate(lines):
            local = re.findall(r"\w+", line.words.casefold())
            if not line.quick or not local or len(local) != len(remote):
                continue
            changes = [(a, b) for a, b in zip(local, remote, strict=True) if a != b]
            # One written number, e.g. "fifteen" and "15".
            if changes:
                if len(local) < 3 or len(changes) != 1:
                    continue
                heard, written = map(short_number, changes[0])
                if heard is None or heard != written:
                    continue
            matches.append(i)
        if len(matches) == 1:
            i = matches[0]
            since = max(start, lines[i].began + .1)
            until = min(end, lines[i].worded, lines[i + 1].began if i + 1 < len(lines) else end)
            if since < until:
                return since, until
        return None

    def _whole_exchange(self, start, end, text):
        """When both transcripts agree on every word, use the local speaker boundaries.

        A long caption may cover a conversation and a television at different rates
        of speech. A partial match cannot decide whose words they are.
        """
        lines = [x for x in self.lines if x.last > start and x.began < end]
        if len(lines) < 2 or any(a.worded > b.began for a, b in zip(lines, lines[1:], strict=False)):
            return None
        words = re.findall(r"\s*\S+\s*", text)
        if len(words) > self.pieces.maxlen:
            return None

        def word(token):
            return token.strip().strip(".,!?:;।…“”\"").casefold()

        parts = []
        for line in lines:
            local = line.words.split()
            since, until = max(start, line.began + .1), min(end, line.worded, line.voiced_until + TOLD_S - .01)
            if not line.quick or not local or since >= until:
                return None
            group = words[len(parts):len(parts) + len(local)]
            if len(group) != len(local) or any(not word(a) or word(a) != word(b) for a, b in zip(group, local, strict=True)):
                return None
            parts.extend((since + (until - since) * n / len(group), w) for n, w in enumerate(group, 1))
        return parts if len(parts) == len(words) else None

    def _caption_tail(self, line, text, told, interval):
        """A late caption can arrive in pieces after two speakers have finished.

        Only a unique match to the entire caption can revise earlier word
        times. Never move another caption or restore words that have expired.
        """
        if not told:
            self._mic_tail = line, interval[0], 0
        if self._mic_tail is None or self._mic_tail[0] != line:
            self._mic_tail = None
            return interval, told
        _, began, count = self._mic_tail
        if count > len(self.pieces):
            return interval, told
        matched = self._caption_interval(began, interval[1], text)
        if not matched and not (parts := self._whole_exchange(began, interval[1], text)):
            return interval, told
        for _ in range(count):
            self.pieces.pop()
        if matched:
            self._mic_tail = line, began, 0
            return matched, 0
        self.pieces.extend(parts)
        self._mic_tail = line, began, len(parts)
        return interval, len(text)

    def words(self, now, line, text, spare=False, *, mic_interval=None):
        """``spare`` is for a transcript that comes while quicker ears listen. It tells nothing, and goes on from there if they fail."""
        if piece := text[(told := self.told_of.get(line, 0)):]:
            self.told_of = dict([*self.told_of.items()][-7:]) | {line: len(text)}
            if mic_interval is not None:
                mic_interval, told = self._caption_tail(line, text, told, mic_interval)
                piece = text[told:]
            contiguous = mic_interval is None or self._mic_tail
            if contiguous and self.pieces and piece and told and (begun := INSIDE.search(text[:told])) and WITHIN.match(piece) and self.pieces[-1][1].endswith(begun[0]):
                at, words = self.pieces.pop()  # the rest of a word comes later than its beginning, and belongs to it
                self.pieces.append((at, words[:-len(begun[0])]))
                piece = begun[0] + piece
            if mic_interval is None:
                self._mic_tail = None
                self.pieces.append((now - TOLD_LATE_S, piece))
            elif piece:
                # A single delayed caption may contain several voices. Spread
                # it over the microphone interval so a late speaker doesn't
                # inherit an earlier request. Word times are estimates.
                start, end = mic_interval
                words = list(re.finditer(r"\s*\S+\s*|\s+$", piece))
                if self._mic_tail:
                    _, began, count = self._mic_tail
                    self._mic_tail = line, began, count + len(words)
                for word in words:
                    at = start + (end - start) * word.end() / len(piece)
                    self.pieces.append((at, word[0]))
        if spare:
            return self._has_used(line, len(text))
        mine, used = [x for x in self.lines if x.key == line and not x.quick], self.used.get(line, 0)
        if used and text[used - 1:used].isalnum():  # it had come to the middle of a word
            used += re.match(r"\w*[^\w\s]*", text[used:]).end()
        before = max(used, *(x.skip + len(x.words) for x in mine), 0)
        if n := written(text[before:], " ".join(x.words for x in self.lines if x.quick and now - x.last < 8)):
            used = before = before + n
            self._has_used(line, used)
        if mine and used > mine[-1].skip:  # quicker ears wrote down what came after it
            mine = []
        if not re.search(r"\w", text[before:]) and (not mine or self.lines and self.lines[-1].key is None):
            return  # a mark that comes after a sentence must not take the next line, which somebody has begun since
        said_at = mic_interval[1] if mic_interval else now - TOLD_LATE_S
        due = [x for x in self.lines if x.key is None and x.began + .1 <= said_at]  # these had begun when that was said
        last = due[-1] if due else self.lines[-1] if self.lines else None
        if last is not None and last.key is None and now - last.last < 4 and (due or not mine or now - mine[-1].voiced_until > TOLD_LATE_S + TOLD_S):
            if mine and (begun := INSIDE.search(text[mine[-1].skip:before])) and WITHIN.match(text[before:]):
                mine[-1].words, before = mine[-1].words.removesuffix(begun[0]), before - len(begun[0])
            last.key, last.skip = line, before  # a voice that was heard before its words
            mine.append(last)
        elif not mine and last is not None and last.rests and last.rests[-1][1] + .1 <= said_at and now - last.rests[-1][1] < 4:
            ended, began, _ = last.rests.pop()  # the transcript has begun anew after a pause that the ears had taken for one within a line
            mine.append(_Line(began, line, before, voiced=last.voiced, over_me=last.over_me, voice=last.voice))
            last.voiced = ended
            self._breaks_in(mine[0])
        elif not mine:
            mine.append(_Line(max(self.began, now - 1.), line, before, over_me=self._speaking(now - 1.)))
            self._breaks_in(mine[0])
        said = text[mine[-1].skip:]
        if said.strip() and said != mine[-1].words:
            mine[-1].words, mine[-1].worded = said, now

    def say(self, now, turn, words, ahead=""):
        """Every sentence is a line of its own. Its words are known before they sound, so what it is for can be known when it begins."""
        said, all_of_it = sentences(words), sentences(ahead)
        for k in range(max(0, len(said) - 2), len(said)):
            line = next((x for x in self.own if x["turn"] == (turn, k)), None)
            if line is None:
                self.own = [*self.own[-3:], line := dict(turn=(turn, k), began=now, last=now)]
            if k == len(said) - 1:
                line["last"] = now
            whole = all_of_it[k] if k < len(all_of_it) else ""
            line.update(words=said[k], whole=whole if k < len(all_of_it) - 1 or ENDS.search(whole) else "")
            line["closing"] = bool(line["whole"]) and k == len(all_of_it) - 1 and len(whole.split()) - len(said[k].split()) <= LAST_WORDS

    def pulse(self, now, beat, taps=()):
        self.taps = tuple(t for t in taps if t >= self.began)
        if beat is not None:
            tune = self.tune
            known = tune is not None and (not tune["thin"] if tune["quiet"] is None else tune["proven"] and now - tune["quiet"] < AGAIN_S)
            if beat.sure >= SURE or known:
                self.periods.append(beat.period)
            if beat.sure >= SURE:  # to the ear a machine can be music too, with a beat that is hardly ever as sure as this for more than one look
                self.sure, self.sure_at = self.sure + 1 if now - self.sure_at < AGAIN_S else 1, now
                if tune is not None and self.sure > PLAINLY:
                    tune["proven"] = True
            self.beats_from = now if now - self.beat_at > BEATLESS_S else self.beats_from
            self.beat_at, self.waltz = now, beat.bar is not None
            if (tune is None or tune["quiet"] is not None) and len(self.periods) > PLAINLY:  # thin music has a beat and no start, so without its beat nothing is left of it
                self.tune = dict(began=self.beats_from - 1., quiet=None, place=None, thin=True, proven=True)
        elif self.tune and self.tune["quiet"] is None and now - max(self.beat_at, self.tune["began"]) > BEATLESS_S and (self.periods or self.tune["thin"]):
            self.tune["quiet"] = self.beat_at
            self.periods.clear()
        elif self.periods and now - self.beat_at > BEATLESS_S:  # it was nothing, and does not count towards the next one
            self.periods.clear()
        elif self.tune and self.tune["quiet"] is None and self.heard is not None and now - self.heard > DEAF_S:
            self.tune["quiet"] = self.heard
            self.periods.clear()

    def notice(self, now, at, chances):
        if at >= self.began:
            self.noticed.land(now, chances)

    def order(self, now, kind, text="", steps=()):
        self.orders = kind, text, list(steps), now

    # The moment.

    def where(self, now, kind):
        """The bearing of the last voice or, as a ``sound``, of whatever was heard last, or None when nobody knows."""
        found = [(x.last, x.place) for x in self.lines if x.place and self._told(x.place, HINT) and now - x.last < 2]
        if kind == "sound":
            found = [(at, p) for at, p in ((x.last, x.place) for x in self.lines) if p] + [(n.at, n.place) for n in self.noises if n.place]
        return max(found, key=lambda f: f[0])[1].bearing if found else None

    def silent_for(self, now):
        """Seconds since anybody but Loopy last spoke."""
        return now - max((x.voiced for x in self.lines), default=-math.inf)

    def at(self, now, facing, modes, *, held=False) -> Perceived:
        """``facing`` is (yaw, pitch) of the head now, ``modes`` valence, arousal and exploration as System 2 set them."""
        sights = self._sights(now, facing)
        eyes = self._by_eye(now, sights, facing)
        sounds, voices, music, own = self._sounds(now, sights, facing, eyes), self._voices(now, sights, eyes), self._music(now, facing), self._own(now)
        orders = self.orders and Orders(*self.orders[:3], round(now - self.orders[3], 2))
        fresh = [s.known for s in sights if s.ago < 1] + [h.ago for h in sounds] + [v.quiet for v in voices]
        fresh += [m.ago if m.going else m.quiet for m in music] + [o["ended"] for o in own] + ([orders.ago] if orders else [])
        vocal = dict(energy=round(self.vocal.energy, 2), beats=self.vocal.beats) if self.vocal.times else None
        t = now - self.began
        return Perceived(round(t, 3), self.persona, tuple(modes), (round(facing[0], 1), round(facing[1], 1)), sights, sounds, voices, music, own,
                         orders, held, round(max(0., min([t, *fresh])), 2), vocal, self.noticed(now))

    def _sights(self, now, facing):
        out = []
        for ident, rows in list(self.people.items()):
            last, ago = rows[-1], now - rows[-1].seen_at
            if ago > FORGET_S:
                del self.people[ident]
                continue
            if len(rows) < 2:  # one picture may be mistaken
                continue
            off = (last.bearing - facing[0] + 180) % 360 - 180
            tall = last.head[3] - last.head[1]
            recent = [r for r in rows if r.seen_at > last.seen_at - WATCH_S]
            done = [e for e in self.gestures.values() if e.who == ident and last.seen_at - e.until < GESTURE_S]
            moves = moves_of(recent, done, now - self.laughed < 2) if ago < 1.4 else {}  # pictures alone take 0.4 s
            looks = [Look(p[0] - self.began, *p[1:]) for r in list(rows)[-LOOKS:] if (p := r.look)]
            out.append(Sight(ident, "person", "person", last.bearing, round(last.elevation, 2), last.distance,
                             "out of view" if abs(off) > HALF_VIEW else "left" if off > 14 else "right" if off < -14 else "middle",
                             round(now - last.born, 2), round(ago, 2), last.sure,
                             "tiny" if tall < .11 else "small" if tall < .23 else "medium" if tall < .5 else "large",
                             signs_of(moves), moves, last.head[1] < 0, looks))
        self.gestures = {k: e for k, e in self.gestures.items() if now - e.until < 10}
        return sorted(out, key=lambda s: (s.ago > 1., s.distance))[:10]

    def _by_eye(self, now, sights, facing):
        """How much likelier a voice is in each place, for who is in view and where nobody is."""
        faces = [(s.bearing, s.moves.get("mouth", 0) > MOVES) for s in sights if s.ago < FACE_S]
        return whence.by_eye(facing[0], HALF_VIEW - EDGE_DEG, faces, now - self.pictured < EYES_S)

    def _sounds(self, now, sights, facing, eyes):
        self.noises = [n for n in self.noises if now - n.at < 24]
        here = [s.bearing for s in sights if s.ago < 1.4]
        for n in self.noises:
            if n.chances is None or now < n.at + SETTLED_S:  # an answer may still come that says more
                self._find(n, now, eyes if n.what in BY_PEOPLE else 1., here)
            if n.known is None and n.what in BY_PEOPLE:
                n.known = now if n.named else -math.inf
        other = {n.at for n in self.noises if n.what != WHAT["bang"]}  # the namer knows better now
        self.bangs = {at: loud for at, loud in self.bangs.items() if now - at < USED_S and at not in other}
        out = [Heard(round(now - n.at, 2), n.what, round(n.sure, 2), n.maybe, n.bearing if n.what != SOMETHING or n.strange else None, self._loud(n), now - n.at < .5, self._like(n), self._known(now, n),
                     n.place.other if n.place and n.place.sides and (n.what != SOMETHING or n.strange) else None)
               for n in self.noises if now - n.at < 8 and not self._tapped(n) and not self._hers(n) and (n.what != SOMETHING or self._worth_an_ear(n, [facing[0], *here]))]
        self.told = sorted(out, key=lambda h: -h.ago)[-6:]
        return self.told

    def _like(self, noise):
        """How many like it there were just before, and of bangs in the last quarter of an hour, if she is used to them by now. A row of them is one,
        or it would pass for a machine at once, and the next single bang would be no news."""
        lately = sum((o.told or o.what != SOMETHING if noise.what == SOMETHING else o.what == noise.what) and not o.hers and 0 < noise.at - o.at < LIKE_S for o in self.noises)
        as_loud = sorted(at for at, loud in self.bangs.items() if noise.at - at > APART_S and loud > self.bangs[noise.at] - USED_DB) if noise.at in self.bangs else []
        times = sum(at - last > LIKE_S for last, at in zip([-math.inf, *as_loud], as_loud, strict=False))
        return max(lately, times if times >= USED else 0)

    def _worth_an_ear(self, noise, known):
        """Whether what has no name is told at all: when it is loud and no voice. It is told where it was, and so is worth a look, when it
        came from where Loopy neither looks nor sees anybody."""
        heard = bool(self.levels) and self.levels[-1][0] > noise.at + (WORDS_S if self.wordlike > noise.at - .1 else NAMELESS_S)
        noise.told = noise.told or heard and not self._spoken(noise.at) and self._loud(noise) in LOUD
        noise.strange = noise.strange or noise.told and noise.bearing is not None and all(abs(noise.bearing - b) > SAME_DEG for b in known)
        return noise.told

    def _hers(self, noise):
        """Whether it was no louder than Loopy's own motors and voice may have been. Nobody takes those for a laugh."""
        if noise.hers is None and self.levels and self.levels[0][0] <= noise.at < self.levels[-1][0] - NAMELESS_S:
            loud, mine = (max((v for t, v in rows if noise.at - .06 <= t <= noise.at + .3), default=-math.inf) for rows in (self.levels, self.mine))  # some sound may be missing
            noise.hers = loud < mine
        return noise.hers and noise.what not in BY_PEOPLE

    def _feeble(self, at, what):
        """Whether what sounded like a bang was too soft for one where it was loudest, or what sounded like a clap no more than a key."""
        loudest = max(((level, t) for t, level in self.levels if at - .06 <= t <= at + .16), default=(0., at))[1]  # what comes later may be another
        over, key = max(((over, key) for t, over, key in self.blows if loudest <= t <= loudest + .1), default=(math.inf, False))
        return over < 0 and (key or what == "bang")

    def _spoken(self, at):
        """Whether somebody was speaking then, or has begun to with that."""
        return any(x.began < at + .3 and x.voiced > at for x in self.lines)

    def _known(self, now, noise):
        """Seconds since the namer told that somebody laughs or claps, while they still do or have only just stopped."""
        since = [(t, v) for t, v in self.levels if t >= noise.at - .06]
        faded = max((v for _, v in since), default=0.) - FADED_DB
        heard = max((t for t, v in since if v > faded), default=now)
        return round(now - noise.known, 2) if noise.what in BY_PEOPLE and noise.known > 0 and now - heard < ENDED_S else None

    def _among_taps(self, noise):
        return self.taps[0] - APART_S < noise.at < self.taps[-1] + APART_S

    def _tapped(self, noise):
        """Whether what may have been applause is a rhythm that somebody taps. Then it is told as that alone."""
        return noise.what == "applause" and not noise.named and len(self.taps) > 2 and self._among_taps(noise)

    def _loud(self, noise):
        """How much louder than the moments before. What a microphone says of itself is no measure."""
        peak = max((v for t, v in self.levels if noise.at - .06 <= t <= noise.at + .3), default=None)
        usual = [v for t, v in self.levels if t < noise.at - .1]
        if peak is None or len(usual) < 10:  # it has passed out of memory, or there was nothing to compare with
            return noise.loud or ("loud" if noise.what == WHAT["bang"] else "ordinary")
        if noise.what == WHAT["bang"]:
            self.bangs[noise.at] = peak
        rise = peak - float(np.median(usual))
        noise.loud = "very loud" if rise > 40 else "loud" if rise > 26 or noise.what == WHAT["bang"] else "ordinary" if rise > 8 else "quiet"
        return noise.loud

    def _find(self, noise, now, eyes, here):
        """Where a noise came from. While somebody is speaking already, what the array says of where they are is about them and not
        about a noise. A laugh may be theirs."""
        found = [replace(a, counts=a.counts * math.exp(min(0., noise.at + PROMPT_S - a.at) / .1)) for a in self.headings if noise.at - .15 <= a.at <= noise.at + HEARD_S - LATE_S]
        for x in self.lines if noise.what != "laughter" else ():
            if x.began < noise.at - .3 and x.voiced > noise.at - .15:
                found = [a for a in found if whence.apart(a.heading, x.place.bearing if x.place else a.yaw) > SAME_DEG / 2]
        like = (o for o in reversed(self.noises) if o.what == noise.what or SOMETHING in (o.what, noise.what))  # which may turn out to be the same
        before = next((o.chances for o in like if 0 < noise.at - o.at < LIKE_S), None)  # a second clap adds to the first
        noise.chances = whence.chances(found, now, before, eyes)
        noise.place = self._told(whence.place(noise.chances))
        if noise.place is None and noise.what in BY_PEOPLE and len(here) == 1:
            noise.place = whence.Place(here[0], HINT, here[0], 0.)

    @staticmethod
    def _told(place, enough=SURE_OF):
        """A place that is likely enough, or that one of two is: this one, or the same angle behind."""
        return place if place.sure >= enough or place.sides else None

    def _voices(self, now, sights, eyes):
        self.lines = [x for x in self.lines if now - x.last < LINE_S]
        out = []
        for i, x in enumerate(self.lines):
            if x.headings and (now - x.last < SETTLED_S or x.place is None):
                known = self._voice(x)
                like = next((o.chances for o in reversed(self.lines[:i]) if o.near == "" and (not known or o.voice == known)), None)
                x.chances = whence.chances(x.headings, now, like, eyes, whence.STAYS if known else UNSEEN)
                x.place = whence.place(x.chances)
                alone = whence.place(whence.chances(x.headings, now)) if len(x.headings) > 1 else None
                x.ears = alone.bearing if alone and self._told(alone, HINT) else None
            bearing = x.place.bearing if x.place and len(x.headings) > 1 and self._told(x.place, HINT) else None
            sure = bearing is not None and x.place.sure >= SURE_OF and x.headings[-1].at - x.began > FIRST_S
            again = bearing if sure and whence.agree(x.headings, bearing) >= AGREED else None
            close = [s.id for s in sights if s.ago < 1.4 and bearing is not None and abs(s.bearing - bearing) < 16]
            going = now - x.voiced < .45 or now - x.worded < .75
            if bearing is not None and (x.near is None or now - x.began < FIRST_S + .5):
                x.near = close[0] if len(close) == 1 else ""
            whole = Voice(self._who(bearing), " ".join(x.words.split()), round(now - x.began, 2), 0. if going else round(now - x.last, 2), bearing,
                          x.near or "", "", x.over_me, again, self._voice(x), x.place.other if bearing is not None and x.place.sides else None,
                          told=self._transcript(x), silent=round(max(0., now - x.voiced), 2) if math.isfinite(x.voiced) else None, name=x.name, ears=x.ears,
                          ahead=x.ears is not None and float(np.median([abs(a.off) for a in x.headings])) < SIDEWAYS_DEG)
            rests = [r for r, until in zip(x.rests, [*(a for a, *_ in x.rests[1:]), x.voiced], strict=True) if until - r[1] > SAYS_S] if x.rests else ()
            out.append(replace(whole, parts=self._parts(now, x, whole, rests)) if rests else whole)
        return out[-6:]

    def _parts(self, now, x, whole, rests):
        """A line that was paused in, piece by piece. The words are known by when they came, to a third of a second, so the middle of a pause parts them."""
        begins, ends = [x.began, *(b for _, b, _ in rests)], [a for a, *_ in rests]
        middles, marks = [-math.inf, *((a + b) / 2 for a, b, _ in rests), math.inf], [0, *(n for *_, n in rests), None]
        out = []
        for k, began in enumerate(begins):
            over = dict(quiet=round(now - ends[k], 2), silent=round(now - ends[k], 2)) if k < len(ends) else {}
            out.append(replace(whole, ago=round(now - began, 2), words=" ".join(x.words.split()[marks[k]:marks[k + 1]]) if x.quick else "",
                               told=self._transcript(x, middles[k], middles[k + 1]), **over))
        return tuple(out)

    def _transcript(self, x, after=-math.inf, before=math.inf):
        """What the transcript has of this line, by when it was said. A word belongs to the last line that had begun a moment before it ended.
        ``after`` and ``before`` are for a piece of it."""
        begins = sorted(y.began + .1 for y in self.lines)
        since = max((b for b in begins if b <= x.began + .1), default=0.)
        until = min((b for b in begins if b > since), default=math.inf)
        first = since == begins[0]
        return " ".join("".join(words for at, words in self.pieces if max(after, since if not first else since - TOLD_S) <= at < min(before, until, x.voiced_until + TOLD_S)).split())

    def _who(self, bearing):
        """One name for each direction voices come from. It says where a voice is, not whose it is."""
        if bearing is None:
            return "voice 1"
        for i, known in enumerate(self.voices):
            if whence.apart(known, bearing) < SAME_DEG:
                self.voices[i] += .2 * ((bearing - known + 180) % 360 - 180)
                return f"voice {i + 1}"
        self.voices.append(bearing)
        return f"voice {len(self.voices)}"

    def _music(self, now, facing):
        out = []
        if self.tune and now - (self.tune["quiet"] or now) < 12:
            m = self.tune
            if now - m["began"] > .5 and (heard := [a for a in self.headings if m["began"] <= a.at <= (m["quiet"] or now)]):  # the longer the song, the surer
                m["place"] = self._told(whence.place(whence.chances(heard, now))) or m["place"]
            bearing = m["place"].bearing if m["place"] else facing[0] if now - m["began"] > 1. or m.get("again") else None
            bpm = round(60 / float(np.median(self.periods))) if m["proven"] and len(self.periods) > PLAINLY else None
            out.append(Tune("music", round(now - m["began"], 2), m["quiet"] is None, 0. if m["quiet"] is None else round(now - m["quiet"], 2), bearing, bpm,
                            dropped=round(now - m["dropped"], 2) if now - m.get("dropped", -math.inf) < 10 else None, waltz=self.waltz))
        if len(self.taps) > 2 and not any(n.named and n.what == "applause" and self._among_taps(n) for n in self.noises):
            over = max(0., now - self.taps[-1] - 1.6 * float(np.median(np.diff(self.taps))))
            if over < 12:
                heard = [a for a in self.headings if self.taps[0] <= a.at <= self.taps[-1]]
                where = heard and self._told(whence.place(whence.chances(heard, now)))
                out.append(Tune("tapping", round(now - self.taps[0], 2), not over, round(over, 2), where.bearing if where else facing[0], None, len(self.taps)))
        return out

    def _speaking(self, now):
        return bool(self.own) and now - self.own[-1]["last"] < .45

    def _own(self, now):
        out = []
        for x in self.own:
            ended = now - x["last"]
            if ended < LINE_S:
                speaking, words = ended < .45, x["words"]
                out.append(dict(words=words, whole=x["whole"], closing=x["closing"], ago=round(now - x["began"], 2), speaking=speaking, ended=0. if speaking else round(ended, 2),
                                cut=not speaking and bool(words) and words.rstrip()[-1:] not in ".!?\"'”’…"))
        return out
