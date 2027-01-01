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
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from loopy.judgment.facts import HALF_VIEW, Perceived
from loopy.judgment.live import LiveScene
from loopy.judgment.log import Log
from loopy.judgment.looks import spoken
from loopy.judgment.meaning import SILENT_S, Meanings, Reading, told
from loopy.judgment.meant import LOOPY, NOT_OURS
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
    def __init__(self, reader=None, looks=None, *, room=None, persona="at_home", picks=None, seed=0, quick=None):
        """``room`` is whoever has ``curios``, what there is to look at in it, as ``perception.watching.Watching``, and ``quick`` a ``decide.Quick``."""
        self.reader, self.looks, self.persona, self.picks, self.seed, self.quick = reader, looks, persona, picks, seed, quick
        self.room, self.thing_at = room, lambda yaw, pitch: ""  # and what a thing in that direction is called, for whoever has heard
        self.scene, self.late_s = LiveScene(persona), SOUND_LATE_S
        self.wake(0.)

    def wake(self, now, modes=(.4, .4, .5)):
        """A new day. Moods, people and what was going on before are forgotten."""
        self.began = now
        self.scene.wake(now)
        self.meanings, self.log, self.company, self.diary = Meanings(), Log(), Company(), Diary()
        self.judge, self.reflexes = Judge(self.picks, self.late_s), Reflexes(self.late_s)
        self.judge.reset(SimpleNamespace(persona=self.persona, modes=tuple(modes), seed=self.seed), self.meanings)
        self.pastime.rng.seed(f"{self.seed} {now}")  # no two days are alike
        self.starts, self.asked, self.mood = [], {}, "calm"
        self.kept = -np.inf, ""  # when she promised a look, and what became of it
        self.on_screen, self.greeted, self.glanced = 0, None, -np.inf  # how many people on a screen she is shown to, their last line that got a glance, and when that was
        if self.reader is not None:
            self.reader.forget()
        if self.looks is not None:
            self.looks.forget(now)
        if self.quick is not None:
            self.quick.wake()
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
        decided = self.judge.decide(SimpleNamespace(quick=SimpleNamespace(seen_at=t, scene=scene), log=self.log, mirror=stream.mirror, now=t))
        if self.quick is not None:
            self._ask_quickly(t, scene, held, asked)
        reflex = self.reflexes(t, None, scene)
        partner = self.company.partner(scene, self.judge.read.watcher.names, self.judge.whom)
        share = 0. if held or asked else self.judge.mirror
        tracks = {name: (self.began + at, yaw, pitch) for name, (at, yaw, pitch) in self.judge.tracks.items()}
        self._trim()
        return Said(decided[0][1] if decided else None, reflex, partner, share, self.company.at_ease(share, self.mood),
                    None if held or asked else self.judge.carriage, tracks, scene, self.judge.hush and not (held or asked))

    def _ask_quickly(self, t, scene, held=False, asked=False):
        """Beside the rules, which know nothing of it unless it is on. Whatever goes wrong there ends it and nothing else."""
        listener, doing = self.judge.read.watcher.listener, self.log.doing[-1]["skill"] if self.log.doing else ""
        try:
            song = "music plays" if any(m.kind == "music" and m.going for m in scene.music) else "no music any more" if self.quick.happened.state.get("ears", ("",))[-1] else ""
            view = {0: "nobody is in view", 1: "one person is in view"}.get(n := len(self.here()), f"{n} people are in view")
            self.quick.happened.now("ears", song, t)
            self.quick.happened.now("eyes", view, t)
            self.quick.step(t, listener, scene.own, facing=scene.facing[0], people=len(self.here()), held=held, asked=asked, song=song == "music plays",
                            doing="holding still" if doing in ("freeze", "still") else "dancing" if doing in DANCING else "looking around" if doing in ("scan", "look_around") else "resting")
        except Exception as wrong:
            LOG.error("The quick decision failed (%s). The rules go on without it", type(wrong).__name__)
            self.quick = listener.second = None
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
        return self.judge.read.watcher.listener.shown(now - self.began)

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
            self.meanings.hear(begun, own, over, t)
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
                    votes=[dict(row, at=round(self.began + row["at"], 2), toward=row["toward"] and round(row["toward"])) for row in [*self.judge.read.watcher.ballots.values()][-6:]], people=len(self.here()), tracks=len(self.scene.people), pastime=self.pastime.kind or "rest", room=getattr(self.room, "curios", None) and self.room.curios.status(), reader=self.reader and self.reader.status(), looks=self.looks and self.looks.status(), **(dict(quick=self.quick.status()) if self.quick is not None else {}),
                    heard=[dict(what=h.what, ago=h.ago, bearing=h.bearing and float(h.bearing), loud=h.loud, like_before=h.like_before) for h in self.scene.told])
