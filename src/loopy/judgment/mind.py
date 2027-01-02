"""Loopy's own judgment in Play: what its senses tell, understood and answered every 80 ms by the rules the gym tests.

    mind = LiveMind(reader, looks)   a ``lines.LineReader`` and a ``looks.LookReader``. Without them it goes without the meaning
                                     of words, and without what only pictures tell
    mind.wake(now)
    mind.scene.see(..), .hear(..)    as things arrive, see ``live.LiveScene``
    said = mind.step(now, stream, facing=.., modes=.., held=.., asked=..)
    mind.took(now, said.reaction)    if the body really began it

``step`` moves nothing. It says what Loopy would do of its own accord, and whoever drives the body decides whether it may.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from loopy.judgment.decide import place
from loopy.judgment.facts import HALF_VIEW, Perceived
from loopy.judgment.live import LiveScene
from loopy.judgment.log import Log
from loopy.judgment.looks import spoken
from loopy.judgment.meaning import SILENT_S, Meanings, Reading, told
from loopy.judgment.meant import ENOUGH, LOOPY, NOT_OURS, TURNS_S, only_calls
from loopy.judgment.mood import loudspeaker
from loopy.judgment.reaction import Reaction
from loopy.judgment.reflexes import Reflexes
from loopy.judgment.watch import VOICED_S, Judge
from loopy.judgment.whom import ABOUT_S, from_left, pick
from loopy.judgment.with_whom import Company, Diary

LOG = logging.getLogger("loopy.mind")
SOUND_LATE_S = .45  # a sound is this old before anything here can know of it. The gym has the same in ``contract.DELAYS``
QUICK_SOUND_LATE_S = .24  # and by the quick way (``devices.quick_media``), as in its set there
GLANCES_S = 8.  # between two glances at people on a screen at the least
DANCING = frozenset({"groove", "headbang", "sway", "antenna_dance", "copy_rhythm", "bounce", "wiggle"})
KEPT = 400  # rows of the log, about half a minute
TALKS_S = 120.  # whoever was seen or heard so lately is still in the talk
LOOKS_S, LOOKS_DEG = 1.6, 16.  # so long a look takes, and so far off it is still at somebody
EVENTS = dict(music="a song begins", music_stop="the song ends")  # what the feeling asks about by itself. Cues of ``rules``, when they are sure
GONE_S, QUIET_S, AGAIN_S = 20., 60., 15.  # nobody has been in view for so long, or said anything, and the same kind of event is no news again so soon
AWAY_S = 15.  # whoever is out of view for less than that has not been away
EARLY_S = .6  # so much too early at the most the ears say that a line began
MINUTE_S = 75.  # so much of the talk her inner voice gets
CALLED_S = .6  # after her name and nothing else for so long somebody wants her eyes, and will not go on with what she is to do
WHOLE_S = .9  # words come one by one, and "Loopy, what do you" may still become "make of it"
WISHED_S = 6.  # what somebody has asked for so long ago is passed on by now
ASK_S = 4.  # what a line meant that ended longer ago than this nobody needs to know, and an answer would pass for news


class Said(NamedTuple):
    reaction: Reaction | None  # to start, revise or finish now
    reflex: tuple | None  # kind, bearing, size
    partner: str  # who Loopy keeps company with, "" for nobody
    strength: float  # how much of it, 0 to 1
    lead: bool  # whether it may try something of its own
    carriage: tuple | None  # the mood it rests in
    tracks: dict  # name: (seen at, yaw, pitch down), for the gaze
    scene: Perceived
    hush: bool = False  # whether it ends what it says, and keeps still for whoever is next


class LiveMind:
    def __init__(self, reader=None, looks=None, *, room=None, persona="at_home", picks=None, seed=0, quick=None, inner=None):
        """``room`` is whoever has ``curios``, what there is to look at in it, as ``perception.watching.Watching``, ``quick`` a ``decide.Quick``, and ``inner`` an ``inner.Inner``."""
        self.reader, self.looks, self.persona, self.picks, self.seed, self.quick, self.inner = reader, looks, persona, picks, seed, quick, inner
        self.room, self.thing_at = room, lambda yaw, pitch: ""  # and what a thing in that direction is called, for whoever has heard
        self.scene, self.late_s = LiveScene(persona), SOUND_LATE_S
        self.aloud, self.watches = None, False  # and whether she watches something for somebody (``motion.keeps_looking``), from which her own wishes do not call her away
        self.carried = False  # whether somebody has her in their hands
        self.wake(0.)

    def sounds(self, aloud):
        """What she does by herself can be heard. ``aloud`` is a ``motion.aloud.Aloud``, which knows when it may."""
        self.aloud = self.pastime.aloud = aloud

    def wake(self, now, modes=(.4, .4, .5)):
        """A new day. Moods, people and what was going on before are forgotten."""
        self.began = now
        self.scene.wake(now)
        self.meanings, self.log, self.company, self.diary = Meanings(), Log(), Company(), Diary()
        self.judge, self.reflexes = Judge(self.picks, self.late_s), Reflexes(self.late_s)
        self.judge.reset(SimpleNamespace(persona=self.persona, modes=tuple(modes), seed=self.seed), self.meanings)
        self.pastime.rng.seed(f"{self.seed} {now}")  # no two days are alike
        self.pastime.aloud = self.aloud
        self.starts, self.asked, self.mood = [], {}, "calm"
        self.newest = "", -np.inf  # the words of the newest line, and since when it has had no more
        self.kept = -np.inf, ""  # when she promised a look, and what became of it
        self.on_screen, self.greeted, self.glanced = 0, None, -np.inf  # how many people on a screen she is shown to, their last line that got a glance, and when that was
        if self.reader is not None:
            self.reader.forget()
        if self.looks is not None:
            self.looks.forget(now)
        if self.quick is not None:
            self.quick.wake()
            self.quick.called = lambda who: self.judge.read.watcher.names.called(who)
            self.told_of, self.seen_at, self.away, self.spoke_at, self.hushed = {}, None, False, 0., -np.inf  # when the feeling was told of each kind of event, when somebody was last in view, whether they have gone, when anybody last spoke, and the silence that it was told of
            if self.quick.second is not None:
                self.judge.read.watcher.feel.second = self.quick.second
            self.near, self.company_then, self.quick.heard = {}, deque([(-np.inf, frozenset())], maxlen=100), self._heard  # who is there or was a moment ago, and who was there from when on
            if self.inner is not None:
                self.inner.wake()
                self.inner.heard = self._heard
            if self.quick.mode == "on":
                self.judge.read.watcher.listener.second, self.judge.read.watcher.listener.pending = self.quick.meant, self.quick.pending

    def step(self, now, stream, *, facing, modes, held=False, asked=False, about="") -> Said:
        """``facing`` is the head's yaw and pitch, ``held`` whether it must keep still, ``asked`` whether a request has the body,
        and ``about`` where that request has turned it, so that Loopy knows it has to come back."""
        t = self.log.now = now - self.began
        self.diary(self.log, stream, now, about if asked else self.company.about, asked, began=self.began)
        for at, chances in self.looks.answers() if self.looks is not None else ():
            self.scene.notice(now, at, chances)
        scene = self.scene.at(now, facing, modes, held=held)
        if (curios := getattr(self.room, "curios", None)) is not None:
            scene.light, scene.window = curios.light, curios.window
            scene.spots = tuple(replace(s, news=s.news - self.began, name=self.thing_at(s.bearing, -s.elevation)) for s in curios.spots)
        if self.looks is not None:
            self.looks.know(*spoken(scene))
        self._read(scene, now)
        self.pastime.carried = self.carried
        decided = self.judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=scene), log=self.log, mirror=stream.mirror, now=t))
        if self.quick is not None:
            self._ask_quickly(t, scene, held, asked)
        if self.inner is not None and self.quick is not None:
            self._wonder(t, scene, held, asked)
        reflex = self.reflexes(t, None, scene)
        partner = self.company.partner(scene, self.judge.read.watcher.names, self.judge.whom)
        share = 0. if held or asked else self.judge.mirror
        tracks = {name: (self.began + at, yaw, pitch) for name, (at, yaw, pitch) in self.judge.tracks.items()}
        self._trim()
        return Said(decided[0][1] if decided else None, reflex, partner, share, self.company.at_ease(share, self.mood),
                    None if held or asked else self._carriage(t), tracks, scene, self.judge.hush and not (held or asked))

    def _carriage(self, t):
        second = self.judge.read.watcher.feel.second
        return self.judge.carriage if second is None or not self.quick.decider.up else second.carriage(t, self.judge.carriage)

    def _tell_events(self, t, scene):
        """What no line tells, for the feeling. What the body's rules know for certain is not asked about: a bang, and whether anybody has laughed at her joke."""
        quick, feel = self.quick, self.judge.read.watcher.feel
        for c in self.judge.cues:
            if c.kind in (*EVENTS, "bang") and c.sure >= .5:
                known, self.told_of[c.kind] = self.told_of.get(c.kind, -np.inf), t
                if t - known < AGAIN_S:  # it goes on
                    continue
                if c.kind == "bang":
                    quick.mood.touch(t, None, dict(fright=1.))
                else:
                    quick.event(t, EVENTS[c.kind])
        if feel.show and feel.show[0].landed is not None and self.told_of.get("show") != feel.show[1]:
            self.told_of["show"] = feel.show[1]
            quick.mood.touch(t, None, dict(she_won=.9) if feel.show[0].landed else dict(she_failed=.6))
        quick.mood.carried = self.carried
        if self.carried:  # whoever holds her is there, seen or not, and says nothing for as long as they like
            self.seen_at, self.away, self.hushed = t, False, self.spoke_at
        elif self.here():
            if self.away:
                quick.event(t, "somebody comes in")
            self.seen_at, self.away = t, False
        elif self.seen_at is not None and not self.away and t - self.seen_at > GONE_S:
            self.away = True
            quick.event(t, "everybody has gone")
        if self.spoke_at > self.hushed and t - self.spoke_at > QUIET_S:  # once, until somebody speaks again
            self.hushed = self.spoke_at
            quick.event(t, "nobody has said anything for a minute")

    def _wonder(self, t, scene, held, asked):
        """What she would like and does not say. Whatever goes wrong there ends it and nothing else."""
        try:
            music = any(m.kind == "music" and m.going for m in scene.music)
            self.inner.step(t, self.spoke_at, not (held or asked or music or self.downcast), lambda: self._minute(t, scene), lambda words: self.quick.happened.note("she", words, t))
        except Exception as wrong:
            LOG.error("Her inner voice failed (%s). She goes on without it", type(wrong).__name__)
            self.inner = None

    def somebody_since(self, now):
        """Whether somebody has begun to speak after that, or just as it was. The ears date a line a little too early."""
        return any(x.began > now - EARLY_S for x in self.scene.lines[-3:])

    def _note_company(self, t):
        """Who can hear her now: whoever is in view or was a moment ago, and a voice from where she sees nobody."""
        lines, here = self.judge.read.watcher.listener.lines, {name: t for name, *_ in self.here()}
        last = max((x for x in lines.values() if not loudspeaker(x)), key=lambda x: x.ended, default=None)
        if spoke := last is not None and t - last.ended < AWAY_S and (last.hidden or not here):
            here.setdefault(last.who or last.voice or "somebody", last.ended)
        self.near = {who: at for who, at in (self.near | here).items() if t - at < AWAY_S}
        if (now := frozenset(self.near)) != self.company_then[-1][1]:
            self.company_then.append((min(t, last.began) if spoke else t, now))

    def _heard(self, at):
        """Whether everybody who is here now was here then, too, by their names if they have got one since."""
        names, voices = self.judge.read.watcher.names, self.quick.voices if self.quick is not None else {}
        now, then = self.company_then[-1][1], next((who for since, who in reversed(self.company_then) if since <= at), frozenset())
        now, then = ({names.called(voices.get(w, w)) or voices.get(w, w) for w in who} for who in (now, then))
        return now <= then

    def _minute(self, t, scene):
        """The last minute as she knows it, and {place: where it is, her left positive, or "up" or "down"}. It goes where the talk goes, names and all."""
        names, quick = self.judge.read.watcher.names, self.quick
        listener = self.judge.read.watcher.listener
        rows = [(x.ended, f"{names.called(quick._who(x)) or 'somebody'}: {x.words}") for x in listener.lines.values() if x.words] + [(ended, f"Loopy: {words}") for _, ended, words in listener.own if words]
        said = [at for at, _ in rows if t - at < MINUTE_S]
        rests = [at for at in said if self._heard(at)]
        rows = [row for row in rows if row[0] in rests]  # what one of them has told her while another was away stays out of what she wishes now
        rows += [(n.at, f"{n.who}: {n.what}") for n in tuple(quick.happened.notes) if n.who in ("ears", "body")]
        rows = [(at, what) for at, what in sorted(rows) if t - at < MINUTE_S][-14:]
        if not rows:
            return None, {}
        here, places = self.here(), {}
        for words, (_, _, bearing, _) in zip(from_left([known for _, known, *_ in here]), here, strict=True):
            places[words] = bearing
        for who in {*self.judge.read.watcher.seen, *self.judge.read.watcher.unseen} - {name for name, *_ in here}:
            if (known := names.called(who)) and (at := self.judge.read.watcher.lost(who)) and t - at[0] < TALKS_S:
                places[f"where {known} was"] = at[1]
        places |= {s.name: s.bearing for s in scene.spots if s.name and abs(s.bearing) < 66} | {"to her left": scene.facing[0] + 35., "to her right": scene.facing[0] - 35., "up": "up", "down at the desk": "down"}
        now = dict(silent_for=f"{t - self.spoke_at:.0f} s", here=[f"{words}, {place(places[words] - scene.facing[0])}" for words in list(places)[:len(here)]] or "nobody is in view", lately_she_wished=list(self.inner.lately) if rests == said else [])
        if quick.feel != "off":
            now["she_feels"] = quick.why(t).removeprefix("feels ")
        return dict(minute=[f"{t - at:.0f} s ago: {what}" if t - at >= 1 else f"just now: {what}" for at, what in rows], now=now, places=list(places)), places, rests

    def _ask_quickly(self, t, scene, held=False, asked=False):
        """Beside the rules, which know nothing of it unless it is on. Whatever goes wrong there ends it and nothing else."""
        listener, doing = self.judge.read.watcher.listener, self.log.doing[-1]["skill"] if self.log.doing else ""
        try:
            song = "music plays" if any(m.kind == "music" and m.going for m in scene.music) else "no music any more" if self.quick.happened.state.get("ears", ("",))[-1] else ""
            view = {0: "nobody is in view", 1: "one person is in view"}.get(n := len(self.here()), f"{n} people are in view")
            self.quick.happened.now("ears", song, t)
            self.quick.happened.now("eyes", view, t)
            if self.quick.feel != "off" or self.inner is not None:
                self._note_company(t)
            self.quick.step(t, listener, scene.own, facing=scene.facing[0], people=len(self.here()), held=held, asked=asked, song=song == "music plays",
                            doing="holding still" if doing in ("freeze", "still") else "dancing" if doing in DANCING else "looking around" if doing in ("scan", "look_around") else "resting")
            if (self.quick.feel != "off" or self.inner is not None) and (any(v.quiet < 1. for v in scene.voices) or any(o["ended"] < 1. for o in scene.own)):
                self.spoke_at = t
            if self.quick.feel != "off":
                self._tell_events(t, scene)
        except Exception as wrong:
            LOG.error("The quick decision failed (%s). The rules go on without it", type(wrong).__name__)
            self.quick = self.inner = listener.second = self.judge.read.watcher.feel.second = None
            listener.pending = lambda line: False

    def hears_after(self, late_s):
        """The ears get their sound another way, and it is so old by now when anything here can know of it."""
        self.late_s = self.reflexes.late_s = self.judge.late_s = self.judge.read.watcher.late_s = late_s

    def sees_again(self, now):
        """The eyes were shut until now, so whoever is not to be seen has not been looked for in vain."""
        self.judge.read.watcher.names.t = now - self.began

    def here(self):
        """[(name, what they are called or "", bearing, distance)] of everybody who is there now, from the left."""
        names = self.judge.read.watcher.names
        return [(names[s.id], names.called(names[s.id]), s.bearing, s.distance) for s in self.judge.read.watcher.here()]

    def choose(self, now, kind, name="", for_s=None, track=None):
        """Somebody says whom Loopy should be with (``whom.PICKS``). Returns whether that is now so, and what to tell them. ``track``
        is whoever goes by that name, where somebody else has found them."""
        here, whom, t = self.here(), self.judge.whom, now - self.began
        if kind in ("by_itself", "talking", "each"):
            if kind == "each" and len(here) < 2:
                return False, "Only one person is in view" if here else "Nobody is in view"
            whom.choose(kind, "", t, for_s)
            return True, dict(by_itself="Loopy chooses for herself again", talking="She turns to whoever is talking", each=f"She looks at each of the {len(here)} in turn")[kind]
        who, why = self.judge.read.watcher.names.get(track), ""
        if who is None:
            who, why = pick(kind, here, whom, t, name)
        if not who:
            return False, why
        whom.choose("one", who, t, for_s)
        return True, f"She is with {self._call(who, here)}, and stays with them"

    @staticmethod
    def _call(who, here):
        return next((words for (name, *_), words in zip(here, from_left([known for _, known, *_ in here]), strict=True) if name == who), "")

    def company_for_system_2(self):
        """Who is there and whom Loopy is with, in a few plain words, or None before it has seen anybody."""
        whom, here = self.judge.whom, self.here()
        who = whom.who or self.judge.read.watcher.near
        if not here and not who:
            return None
        found, kind = self._call(who, here), whom.asked.kind if whom.asked else ""
        screen = dict(on_a_screen=self.on_screen) if self.on_screen else {}
        if whom.chosen and (whom.missing or not found):
            found = (self.judge.read.watcher.names.called(who) or "whoever was chosen") + ", out of sight. Waiting where they were"
        elif not found and len(here) == 1:  # the same one, by another track
            found = self._call(here[0][0], here)
        return dict(from_left=from_left([known for _, known, *_ in here]), following=found or "nobody",
                    because=dict(one="asked to", each="asked to take turns", talking="asked to follow whoever talks").get(kind, "own choice"), **screen)

    def called(self, track):
        """What whoever is on this track is called, or "" if nobody has met them."""
        names = self.judge.read.watcher.names
        return names.called(names.get(track))

    def floor(self, now, done=-np.inf, waited=False, kept=0):
        """Whether the voice may speak now, by ``meant.Listener.floor``."""
        return self.judge.read.watcher.listener.floor(now - self.began, done - self.began, waited, kept)

    def shown(self, now):
        """Whether Loopy is being shown to people, by ``meant.Listener.shown``."""
        return self.judge.read.watcher.listener.shown(now - self.began, bool(self.on_screen))

    def sees_on_screen(self, now, faces):
        """People on a screen to whom Loopy is shown. Returns whether they are worth a glance now: when they turn up, and again when one of
        them has said something to it."""
        new, line = self.glanced < self.began, self.judge.read.watcher.from_a_screen()
        self.on_screen = faces
        if not faces or not new and (line is None or line == self.greeted or now - self.glanced < GLANCES_S):
            return False
        self.greeted, self.glanced = line, now
        return True

    def breaks_in(self, now):
        """When the line began with which somebody now interrupts Loopy, or None."""
        line = self.judge.read.watcher.listener.breaks_in(now - self.began)
        return None if line is None else round(self.began + line, 1)

    def question(self, now):
        """When somebody last asked Loopy something, by ``meant.Listener.question``, or None."""
        ended = self.judge.read.watcher.listener.question(now - self.began)
        return None if ended is None else round(self.began + ended, 1)

    def ours(self, begin, end):
        """Whether anything that was said between two moments may have been meant for Loopy."""
        return self.judge.read.watcher.listener.ours(begin - self.began, end - self.began)

    def alone(self, begin, end):
        """Whether all that was said between two moments was for Loopy, with nobody else there."""
        return self.judge.read.watcher.listener.alone(begin - self.began, end - self.began)

    def addressed(self, begin, end, *, matches=None, alone=False, require_direct=False):
        """Attribute one combined audio turn. Keep an explicit call across other voices.

        For an implicit opening, use the last speaker. An uncertain greeting
        followed by the other person's answer often belongs to them both.
        """
        lines = [line for line in self.judge.read.watcher.listener.lines.values()
                 if line.words and line.ended > begin - self.began and line.began < end - self.began]
        # The count of visible people misses a phone or TV, and a person
        # thinking aloud. Look for evidence within this interval. Gaze
        # alone says little when somebody asks her to find something.
        if not lines:
            return alone and not require_direct
        last = max(lines, key=lambda line: line.ended)

        def elsewhere(line):
            why = set(line.meant.why)
            # Quick.meant keeps a strong negative as UNCLEAR at -ENOUGH.
            # "whom" means she was with this person. It doesn't say who
            # they meant, and she may have turned away before they spoke.
            declined = "decided" in why and line.meant.points <= -ENOUGH
            return line.meant.kind != LOOPY and (declined or bool({"phone", "on_phone"} & why) or line.loud and "among" in why)

        if alone and not any(elsewhere(line) for line in lines):
            # Even a single request can have several pieces ("turn to",
            # "the easel on the right") and the last can be an echo.
            if not require_direct or all(line.meant.kind == LOOPY and not line.loud for line in lines):
                return True
        if not matches and elsewhere(last):
            return False
        addressed = [line for line in lines if line.meant.kind == LOOPY and not line.loud
                     and ("called" in line.meant.why or line is last or line.by(last) is True)]
        if not addressed:
            return False
        # A call by name authorizes that speaker's request. A different
        # person's side question in the same caption can be about a
        # completely different action. Never borrow the first permission.
        if matches and len(addressed) != len(lines):
            return any(matches(line.words) for line in addressed)
        return True

    def most(self, begin, end):
        """How much speaks for it that anything said between two moments was meant for Loopy, in points, or None if nothing was said."""
        return self.judge.read.watcher.listener.most(begin - self.began, end - self.began)

    def nameless(self):
        """Nobody has a name any more until it is told again, neither by their face nor by their voice."""
        watcher = self.judge.read.watcher
        watcher.names.nameless()
        watcher.ballots, watcher.unseen = {}, {}
        for line in self.scene.lines:
            line.name = ""

    def know(self, track, face):
        """The face of somebody in view has been met before."""
        self.judge.read.watcher.names.recognise(track, face)

    def dressed(self, track, number):
        """Whose clothes somebody in view wears."""
        self.judge.read.watcher.names.dressed(track, number)

    def introduce(self, track, word):
        """Somebody has said what they are called."""
        self.judge.read.watcher.names.call(track, word)

    def enough(self, dancing):
        """Whether somebody has had enough of its dancing to this song."""
        self.judge.read.watcher.enough = dancing

    @property
    def downcast(self):
        """Whether somebody here is sad, or has just scolded Loopy: no time for anything jolly."""
        feel = self.judge.read.watcher.feel
        return feel.grief_until > feel.t or feel.hurt_until > feel.t

    def halt(self):
        """The body has been stopped. An answer that was waiting for its moment has lost it."""
        self.judge.later = None

    def took(self, now, reaction):
        """The body has begun, changed or ended this."""
        self.log.now = now - self.began
        self.log.issue(reaction, self.log.now)
        self.log.admit(reaction.skill)
        self.mood, self.company.about = reaction.mood, reaction.about

    # What it does by itself, for ``perception.keepsake``, which tells the voice.

    @property
    def pastime(self):
        return self.judge.read.watcher.pastime

    def doings(self, now):
        """What it has been up to, in words that change seldom."""
        return self.pastime.account(now - self.began)

    def lately(self, now):
        return self.pastime.lately(now - self.began)

    def remark(self, now):
        """What it might say something about just now, once, or nothing."""
        remark, self.pastime.remark = self.pastime.remark, None
        return remark[1] if remark and now - self.began - remark[0] < 1. else ""

    def _read(self, scene, now):
        """Take in what the reader has understood, and ask about every line that has a new word or has ended. What it could not take is asked again."""
        t = scene.t
        if self.reader is not None:
            self.meanings.land([Reading(begun, own, chances) for (own, begun), chances in self.reader.answers()], t)
        hush = self.scene.silent_for(now) > self.late_s + SILENT_S  # the newest sound is that old while somebody still speaks
        lines = [(False, v.ago, v.quiet, v.words, told(v.words, v.quiet, hush), "") for v in scene.voices]
        lines += [(True, o["ago"], o["ended"], o["words"], o is scene.own[-1] and told(o["words"], o["ended"], o["ended"] > SILENT_S), o["whole"]) for o in scene.own]
        for own, ago, quiet, words, over, whole in lines:
            begun = self._start(own, t - ago)
            self.meanings.hear(begun, own, over, t, words)
            words, over = (whole, True) if whole else (words, over)  # its own sentence can be read before it has been said
            if self.reader is None or not words or quiet > ASK_S or own and not over:  # and not sooner: nearly half of its beginnings read like something else
                continue
            question = words, over, self.reader.era
            if self.asked.get((own, begun)) != question and self.reader.ask((own, begun), own=own, words=words, over=over):
                self.asked[own, begun] = question
        if len(self.asked) > 64:
            self.asked = dict([*self.asked.items()][-32:])

    def _start(self, own, begun):
        """Ages are rounded, so a line would seem to begin a little differently each time."""
        known = next((b for o, b in self.starts if o == own and abs(b - begun) < .03), None)
        if known is None:
            self.starts = [*self.starts[-31:], (own, begun)]
        return begun if known is None else known

    def _trim(self):
        """The log would grow all day."""
        body, log = self.judge.read.watcher.body, self.log
        if (extra := len(log.doing) - 2 * KEPT) > 0 and body.shown > extra + KEPT:
            del log.doing[:extra + KEPT]
            body.shown -= extra + KEPT
        if (extra := len(log.issued) - 2 * KEPT) > 0 and body.used > extra + KEPT:
            del log.issued[:extra + KEPT]
            body.used -= extra + KEPT
            oldest = log.issued[0]["t"] if log.issued else np.inf
            log.admissions = [a for a in log.admissions if a["t"] >= oldest]

    def unseen(self, now):
        """(when, where, who by their voice, whether that was a call) of the newest line, if somebody whom Loopy does not see said it to her,
        or None. Whoever says "over here" calls her as much as whoever says her name."""
        watcher, t = self.judge.read.watcher, now - self.began
        line = next(iter(reversed(watcher.listener.lately(t))), None)
        call = line is not None and ("called" in line.meant.why or line.act == "call" and line.meant.kind not in NOT_OURS)
        here = [s for s in watcher.here() if s.ago < 1.]
        if line is None or not line.hidden or line.bearing is None or line.meant.kind != LOOPY and not call:
            return None
        ballot = next((v for k, v in watcher.ballots.items() if abs(k - line.began) < .05), None)
        if ballot is None and watcher.enrolled and t - line.ended < VOICED_S or ballot is not None and ballot["by"] != "out of view":
            return None  # whose voice that was is about to be known, or she sees them and they have only said that they are somewhere
        there = line.bearing if ballot is not None or not here else watcher.beyond(line.bearing)
        return round(self.began + line.began, 1), there, ballot and ballot["voice"] or "", call

    def calls_her(self, now, since, about=None):
        """Whether the newest line is somebody's who has said nothing but her name since then, such as "Hey Loopy". With ``about``, which knows a question about what
        she watches for them, it may also be her name with anything else: "Loopy, come and dance"."""
        t = now - self.began
        line = next(iter(reversed(self.judge.read.watcher.listener.lately(t))), None)
        if about is not None and line is not None and line.words != self.newest[0]:
            self.newest = line.words, t
        return line is not None and self.began + line.began > since and t - line.ended > CALLED_S and line.meant.kind not in NOT_OURS and (
            only_calls(line.words) or about is not None and "called" in line.meant.why and t - self.newest[1] > WHOLE_S and not about(line.words))

    def aside(self, now):
        """[(when, where, name)] of those whose voices were heard from where she sees nobody. Nobody who is before her by now, nor who is with somebody else."""
        call, here = self.unseen(now), {who for who, *_ in self.here()}
        rows = [(self.began + at, bearing, name) for who, (at, bearing), name in self._heard_aside() if who not in here and not self._elsewhere(who)]
        return rows + ([call[:3]] if call is not None else [])

    def telephoning(self):
        """[(where, name)] of those who were heard from out of view and are with nobody who is here."""
        return [(bearing, name) for who, (_, bearing), name in self._heard_aside() if self._elsewhere(who)]

    def _heard_aside(self):
        """[(who, (when, where) they were heard or seen last, what they are called)] of those whose voices were heard from there."""
        watcher = self.judge.read.watcher
        known = {watcher.names.goes_by(voice) or voice: at for voice, at in watcher.unseen.items()}
        return [(who, max(at, watcher.lost(who) or at), watcher.names.called(who) or who) for who, at in known.items()]

    def _elsewhere(self, who):
        """Whether somebody whose voice is known is on the telephone: since they last spoke to her they have said so, or talk on and on and nobody answers them."""
        watcher, alone = self.judge.read.watcher, 0
        voices = {began: watcher.names.goes_by(row["voice"]) or row["voice"] for began, row in watcher.ballots.items() if row["voice"]}
        rows = [(line, voice == who) for k, line in watcher.listener.lines.items() if (voice := next((v for began, v in voices.items() if abs(k - began) < .05), line.who))]  # the rest may be theirs, too
        for line in sorted((line for line, theirs in rows if theirs), key=lambda x: -x.ended):
            if line.meant.kind == LOOPY:
                return False
            if {"phone", "on_phone"} & set(line.meant.why):
                return True
            if any(not theirs and "called" not in o.meant.why and max(o.began - line.ended, line.began - o.ended) < TURNS_S for o, theirs in rows):
                return False
            alone += 1
        return alone > 1

    def asked_from(self, now, wish):
        """(where whoever has just asked for something is, in view or not, or None, and their words). The words fit ``wish``, or else they are the newest that were for her.
        Others may have talked on since, and nobody asks her who is on the telephone."""
        watcher, t, call = self.judge.read.watcher, now - self.began, self.unseen(now)

        def rank(words, ended, line):
            return t - ended < WISHED_S and bool(wish.search(words)), line is not None and line.meant.kind == LOOPY, ended
        rows = [(rank(words, last, next((x for k, x in watcher.listener.lines.items() if abs(k - began) < .05), None)), who, None, words)
                for began, (who, last, words, _) in self.judge.whom.lines.items() if t - last < self.judge.whom.ASKED_S and not self._elsewhere(watcher.names.goes_by(who) or who)]
        if call is not None:  # and nobody may know whose voice that is
            line = watcher.listener.lately(t)[-1]
            rows.append((rank(line.words, line.ended, line), "", call[1], line.words))
        _, who, where, words = max(rows, key=lambda row: row[0], default=(None, "", None, ""))
        there = next((bearing for name, _, bearing, _ in self.here() if name == who), where)
        return there if there is not None or not who else (watcher.lost(who) or (0., None))[1], words

    def sees(self, yaw, half):
        """How many people her eyes see just now within so many degrees of this direction, also by the back of their heads."""
        return sum(s.ago < 1. and abs(s.bearing - yaw) < half for s in self.judge.read.watcher.here())

    def in_company(self, now):
        """Whether more than one person has been seen or heard lately."""
        watcher, t = self.judge.read.watcher, now - self.began
        return len({watcher.names.called(who) or who for who in {*watcher.seen, *watcher.unseen} if (at := watcher.lost(who)) and t - at[0] < TALKS_S}) > 1

    def speaker(self, now):
        """Who says the newest line, in words for the voice, or "" while only one person is about or nobody knows. The voice hears no difference
        between two people, and takes whoever is in its picture for whoever speaks. What they say to each other needs no word of it."""
        watcher, t = self.judge.read.watcher, now - self.began
        line = next(reversed(watcher.ballots.values()), None)
        about = {watcher.names.called(who) or who for who in {*watcher.seen, *watcher.unseen} if (at := watcher.lost(who)) and t - at[0] < TALKS_S and (watcher.names.called(who) or who in watcher.unseen)}
        if line is None or not line["voice"] or t - line["at"] > TALKS_S or len(about | {line["voice"]}) < 2:
            return ""
        if any(x.meant.kind in NOT_OURS for k, x in watcher.listener.lines.items() if abs(k - line["at"]) < .05):
            return ""
        if any(k > line["at"] + .05 for k in watcher.listener.lines):  # somebody else has begun meanwhile, whom nobody knows by the voice yet, and would be taken for them
            return ""
        return f"That is {line['voice']} speaking now, by the voice{line['side'] and ', out of your view, to your ' + line['side']}."

    def promised(self, now):
        """What has become of her promise to look at somebody, for the voice, as soon as the head has had time for it, or ""."""
        (line, who, since), t = self.judge.read.watcher.promised, now - self.began
        if who and self.kept[0] != line and t - since > LOOKS_S:
            self.kept = line, self._looks_at(who) if t - since < ASK_S else ""
        return self.kept[1] if self.kept[0] == line else ""

    def _looks_at(self, who):
        watcher, here = self.judge.read.watcher, self.here()
        yaw, them = watcher.facing[0], self._call(who, here) or watcher.names.called(who) or "whoever you said that to"
        near = min(here, key=lambda h: abs(h[2] - yaw), default=None)
        near = near if near and abs(near[2] - yaw) < LOOKS_DEG else None
        if near and near[0] == who:
            return f"You're looking at {them} now, as you said."
        aside = f", and {them} is to your {'left' if where[1] > yaw else 'right'}" if (where := watcher.lost(who)) else ""
        return f"You said that you're looking at {them}, and you aren't. You're looking at {self._call(near[0], here) if near else 'nobody'}{aside}. Turn there, or own up."

    def out_of_view(self, now, kind, name=""):
        """(when, where, name) of the one who is meant by ``whom.PICKS`` and is not to be seen: whoever has just asked, "the other one" while only
        one is here, or somebody by name. None if nobody like that is known to be about."""
        watcher, t, here = self.judge.read.watcher, now - self.began, {who for who, *_ in self.here()}
        about = {who: at for who in {*watcher.seen, *watcher.unseen} - here if (at := watcher.lost(who)) and t - at[0] < ABOUT_S}
        if kind == "other" and len(here) == 1 and about:
            who = max(about, key=lambda w: about[w][0])
        else:
            who = self.judge.whom.asker(t) if kind == "speaker" else watcher.names.goes_by(name) or name if kind == "named" else ""
        return (round(self.began + about[who][0], 1), about[who][1], watcher.names.called(who) or (who if who in watcher.unseen else "")) if who in about else None

    def comes_in(self, now, yaw, known):
        """Whether somebody beside those who are ``known`` is to be seen near this direction now. Then it is with them."""
        watcher = self.judge.read.watcher
        found = [s for s in watcher.here() if s.ago < 1. and abs(s.bearing - yaw) < HALF_VIEW and watcher.names[s.id] not in known]
        if found:
            watcher.listener.found()
            self.judge.whom.go(watcher.names[min(found, key=lambda s: abs(s.bearing - yaw)).id], now - self.began)
        return bool(found)

    def meant(self):
        """The newest line and whom it was meant for, without its words: (when it began, kind, points, why, when it ended)."""
        lines = self.judge.read.watcher.listener.lately(self.log.now, 60.)
        return (round(self.began + lines[-1].began, 2), lines[-1].meant.kind, lines[-1].meant.points, lines[-1].meant.why, round(self.began + lines[-1].ended, 2)) if lines else None

    def status(self):
        feel = self.judge.read.watcher.feel
        return dict(persona=self.persona, mood=[round(float(m), 2) for m in feel.mood], partner=self.company.who, meant=self.meant(),
                    votes=[dict(row, at=round(self.began + row["at"], 2), toward=row["toward"] and round(row["toward"])) for row in [*self.judge.read.watcher.ballots.values()][-6:]], people=len(self.here()), tracks=len(self.scene.people), pastime=self.pastime.kind or "rest", room=getattr(self.room, "curios", None) and self.room.curios.status(), reader=self.reader and self.reader.status(), looks=self.looks and self.looks.status(), **(dict(quick=self.quick.status()) if self.quick is not None else {}), **(dict(inner=self.inner.status()) if self.inner is not None else {}),
                    heard=[dict(what=h.what, ago=h.ago, bearing=h.bearing and float(h.bearing), loud=h.loud, like_before=h.like_before) for h in self.scene.told])
