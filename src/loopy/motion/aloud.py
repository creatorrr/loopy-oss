"""Gives the movements of a ``StreamBody`` their noise, on the movement's own clock. ``--body-sounds on``. The noises are ``sound.body_sounds``.

    aloud = Aloud(body, "marin")
    aloud.lacks                           what is missing of the noises, in a few words. They are not supplied, and without them nobody is to use this
    aloud.step(now)                       on every tick, after the body has decided what it does
    aloud.thought(reaction, idea)         a movement of her own has been taken up, with the noise that ``judgment.pastime`` had in mind for it, if any
    aloud.may(noise)                      whether she may make this one now, of her own accord
    aloud.cut()                           a stop: whatever is heard ends within one frame, and nothing that waited comes

What somebody has asked for (``body.run``) has its noise as soon as nobody speaks. Everything else has it only if ``Seldom`` and the moment allow it, and
loses it to the first word that anybody says.
"""

from __future__ import annotations

import logging
import random
from collections import deque
from typing import NamedTuple

from loopy.sound.body_sounds import RATE, WITH, Seldom, Shelf, laid

LOG = logging.getLogger("loopy.aloud")
BEHIND_S = .2  # the head trails what it is told by this much, measured on the robot on 25 December 2026
SOONEST_S = .25  # a noise has to be on its way this long before the loudspeaker is to have it
AHEAD_S = .9  # and is given to it no sooner than this before, so that little is on its way when somebody begins to speak
SAME_S = .3  # a clip whose beginning seems to move by less than this is the same one
BREATHS = 1, 2  # of a snore after the first, before she sleeps on in silence
TOLD = dict(sneeze="You sneezed just now, with all of your body", yawn="You yawned just now", snore="You are snoring a little as you doze", hiccup="You had a hiccup just now", sigh="You sighed just now",
            ahem="You cleared your throat just now, to be looked at", whistle="You whistled a few notes to yourself just now. They are no tune")
KNOWN = ". Everybody heard it, so there is nothing to add."


class Going(NamedTuple):
    """The movement that she goes along with."""

    clip: object
    skill: str
    begun: float  # when second 0 of the clip was, at the pace at which it plays
    noise: str
    asked: bool  # by somebody


class Aloud:
    def __init__(self, body, voice):
        """``voice`` is the name of the one she speaks with."""
        self.body, self.shelf, self.seldom = body, Shelf.of(voice, body.seed), Seldom(body.cheers)
        self.rng = random.Random(f"aloud {body.seed}")
        self.lacks = self.shelf.lacks  # which reads them all, so that nothing has to be read while she moves
        self.wake()

    def wake(self):
        self.going, self.breaths = None, 0  # and how many more breaths she snores
        self.cues = deque()  # (cue, when its second 0 is, rate) of what is still to be heard
        self.idea = "", ""  # (skill, noise) of the last movement of her own, until it begins
        self.sent, self.serial, self.counted = None, None, False  # (cue, when, rate) that the mixer has from here, and whether this movement has been heard
        self.seldom.wake()

    # What the body tells.

    def thought(self, reaction, idea):
        """``idea`` is (``pastime.Idea``, ``pastime.Beat``, since when), or None."""
        if reaction.phase == "start":
            self.idea = reaction.skill, idea[1].noise if idea is not None and idea[1].option.skill == reaction.skill else ""

    def may(self, noise):
        now = self.body.stepped
        return self.body.player is not None and self.body.aloud is self and self.seldom.may(now, noise) and self._peaceful(now)

    def cut(self):
        self.cues.clear()
        self.breaths = 0
        if self.sent is not None and (mixer := self.body.player.mixer).serial == self.serial and (was := mixer.snapshot()[0]) != "idle":
            mixer.fade()
            if was == "wait":
                self._ears(0., 0.)  # and what is sharp just then is somebody else's

    def step(self, now):
        body = self.body
        if body.player is None:
            return
        self._own_up(now)
        self.seldom.stopped = max(self.seldom.stopped, body.stopped_at)
        act, second, rate = body.stream.playing(now)
        if body._held(now) or body.stream.stopped or body.doubt or self.going is not None and act.skill != self.going.skill:
            self.cut()
            self.going = None
        if body._held(now) or body.stream.stopped or body.doubt:
            return
        if act.stage == "play" and act.clip is not None and rate > .05:
            begun = now - second / rate
            if self.going is None or self.going.clip is not act.clip or abs(begun - self.going.begun) > SAME_S:
                self._begin(now, act, begun, rate)
        elif act.stage == "held" and self.breaths and not self.cues:
            self._breathe(now, act)
        if self.cues:
            self._offer(now)

    # What becomes of a movement.

    def _peaceful(self, now):
        """No song, no talk of hers and nobody sad."""
        return not (self.body.music or self.body.beat is not None or self.body._sober(now))

    def _idle(self):
        """Whether nobody speaks."""
        return self.body.policy.host.audio.sound_idle()

    def _noise(self, now, act):
        """(what goes with this movement, whether somebody has asked for it)"""
        run = self.body.run
        if run is not None and run.cue is not None and run.cue.step.skill == act.skill:
            return run.cue.step.noise or WITH.get(act.skill, ""), True
        (skill, noise), self.idea = self.idea, ("", "")  # which is used up by that. A daydream that goes on for long comes round again, and she whistles once
        return (noise or WITH.get(act.skill, "")) if skill == act.skill else "", False

    def _begin(self, now, act, begun, rate):
        again = self.going is not None and self.breaths > 0  # she snores on while the same doze comes round
        noise, asked = self._noise(now, act)
        self.cut()
        self.going, self.counted = Going(act.clip, act.skill, begun, noise, asked), self.counted and again
        if noise and (asked or again or self._idle() and self.may(noise)):
            self.cues.extend((cue, begun, rate) for cue in self.shelf.cues(noise, act.clip))
            self.breaths = self.rng.choice(BREATHS) if noise == "snore" and self.cues else 0

    def _breathe(self, now, act):
        """She snores on where her head has come to rest, with the breath that she has there."""
        since, lasts = self.body.stream.breathes(now)
        if since + .9 * lasts > act.until:
            self.breaths = 0
        elif since - now < AHEAD_S:
            self.breaths -= 1
            self.cues.append((self.shelf.breath(lasts), since, 1.))

    def _offer(self, now):
        """Give the mixer what is due next. The last piece that can still be heard in time decides whether there is anything left of it."""
        behind, player = getattr(self.body.ears, "speaker_s", 0.), self.body.player
        cue, begun, rate = self.cues[0]
        if (row := laid(cue, begun + BEHIND_S, rate, now + SOONEST_S + behind)) is None:
            self.cues.popleft()
            return
        samples, at = row
        if at - now > AHEAD_S + behind:
            return
        if not player.free or not self._idle():
            if self.sent is None and not self._asked:
                self.cut()
            return
        self.cues.popleft()
        if self.body.policy.host.outputs.noise(player, cue.noise, at - behind, samples):
            self.sent, self.serial = (cue, begun, rate), player.mixer.serial
            self._ears(at - behind, len(samples) / RATE)

    def _ears(self, at, seconds):
        """A cough can be as sudden as a clap, and her own ears are not to take it for one."""
        if hasattr(self.body.ears, "snaps"):
            self.body.ears.snaps(at, seconds)

    def _own_up(self, now):
        """It counts once it is heard, and System 2 has to know of it, or it would not know what anybody means who says "bless you"."""
        if self.sent is None:
            return
        mixer, cue = self.body.player.mixer, self.sent[0]
        mine, state = mixer.serial == self.serial, mixer.snapshot()[0]
        if mine and mixer.admitted and not self.counted:
            self.counted = True
            self._tell(now, cue)
        if mine and state == "wait" and not self._idle() and not self._asked:
            self.cut()  # nobody is to hear it right behind their last word
        if not mine or state == "idle":
            if mine and not mixer.admitted and self._asked and mixer.last_outcome == "missed_its_beat":
                self.cues.appendleft(self.sent)  # what is left of it may still come
            self.sent = None

    @property
    def _asked(self):
        return self.going is not None and self.going.asked

    def _tell(self, now, cue):
        asked, policy = self._asked, self.body.policy
        LOG.info("She makes a noise: %s (%s)%s", cue.noise, cue.take, ", as somebody has asked for" * asked)
        self.seldom.made(now, cue.noise, asked)
        if policy.lookout is not None:
            policy.lookout.tell(dict(kind="noise_of_your_own", note=TOLD[cue.noise] + KNOWN), policy.host.runtime.snapshot.scope, response=False)
