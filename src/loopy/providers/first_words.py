"""The first words of a reply wait until whoever speaks has finished (``--patience``). ``judgment.patience`` knows how long, this does it.

GPT-Live hears everything and yields by itself, but what it began in a pause is half a second old when it is here, and then people have often gone
on: "So the walrus is —". So between the wire and the loudspeaker

- a beginning is kept back while somebody speaks, and until the quiet after their last word is as long as those words ask for, ``MOST_S`` at the most;
- if they go on it is dropped, all of it, and the voice hears that nobody has heard it, or it would go on from there;
- and so it is for as long as the loudspeaker has it and hasn't sounded it yet.

A reply that has waited stays so much behind the wire, less whatever silence there is in it. So when they break in she can end with the word that she is
in, which nobody can do with a reply that hasn't waited: its last words are in the loudspeaker already. Whatever answers nobody's words, such as a result that comes later, finds a long quiet and does not wait.
"""

from __future__ import annotations

import logging
import re
from collections import deque

import numpy as np

from loopy.judgment.meant import NOT_OURS
from loopy.judgment.orders import found
from loopy.judgment.patience import OPEN_S, Him, goes_on, how_open, pause, spaced
from loopy.providers.her_will import HUSHES
from loopy.runtime.runtime import Source

LOG = logging.getLogger("loopy.voice")
LOUD = 16  # and less than that is the silence between two replies
MOST_S = 2.5  # the longest she waits
HASTY = .9, .6  # what comes sooner than this after their last word was no answer to it, and in so long the voice mostly finds out
GAP_S, PAUSE_S = .3, .6  # what comes after so long a silence is no more of what was dropped, if a sentence of it had ended or not
BACK_S = .45  # words are here so long before their sound
SAME_S = 12.  # an older line says nothing about this pause
ECHOES_S = 1.  # so long after a piece of her voice came here it has sounded and died away
WORDLESS_S = .45  # a voice that goes on for so long after the last word is saying something else
DASH_S = .25  # her words come in pieces of .2 s
TELL_S = .3  # after her last word
OWES_S = 2.6  # of quiet after which somebody has finished and waits, if nobody has answered. It is longer than she ever needs by herself
TIME_S = 240.  # between two times that she tells somebody to take their time
FEW = 5  # words. Whatever is as short as that gives time itself
LISTENS = re.compile(r"\W*(?:mm+(?:-hmm?)?|mhm|hmm+|oh|uh-huh|right|yeah|okay)[.…]\W*", re.I)  # alone it is said into other people's sentences
AHEAD_S, REST_S, DIP = .06, .16, .22  # the loudspeaker gets a late reply this much ahead of its time, a silence in it is no longer than this, and between two words it is so much less loud
SAID = re.compile(r"[.!?…][\"'”’)\]]*\s*$")
UNHEARD = ("Nobody heard you say this: “{}” They hadn't finished, and to them you've said nothing yet. Hear them out. Then answer all of what they said, as if for the first time.")
OWED = "They've finished: “{}” Nobody has heard an answer from you. Give it now, as if for the first time."
TIME = ("Nobody heard you say this: “{}” They've stopped in the middle of a sentence and are looking for words. Give them time, in two to four words of your own, and then hear the rest.")


def seconds(pcm):
    return len(pcm) / 48000


class Late:
    """A reply that has waited, on its way out in its own time."""

    def __init__(self, pieces, now):
        self.pieces, self.since, self.handed, self.silent = deque(), now, 0., 0.
        for pcm in pieces:
            self.add(pcm)

    def add(self, pcm):
        loud = float(np.sqrt(np.mean(np.frombuffer(pcm, "<i2").astype(np.float32) ** 2)))
        self.silent = 0. if loud > LOUD else self.silent + seconds(pcm)
        if self.silent <= REST_S:
            self.pieces.append((loud, pcm))

    def due(self, now):
        out = []
        while self.pieces and self.handed < now - self.since + AHEAD_S:
            out.append(self.pieces.popleft()[1])
            self.handed += seconds(out[-1])
        return tuple(out)

    def end_with_this_word(self):
        """Whether there is an end of a word in what is left. Nothing after it will sound."""
        loud = np.array([level for level, _ in self.pieces])
        for k in range(len(loud)):
            if loud[k] < DIP * max(loud[max(0, k - 15):k + 16]):
                self.pieces = deque(list(self.pieces)[:k + 1])
                return True
        return False


class FirstWords:
    def __init__(self, voice, mode="on", tune=None, reserve_s=.4):
        self.voice, self.mode, self.tune = voice, mode, tune
        self.reserve_s = reserve_s - .05  # so long after it is given to the loudspeaker nobody has heard any of it
        self.state = "runs"  # or "waits" and "dropped"
        self.began, self.loud, self.since, self.given = None, -1e9, 0., -1e9  # her beginning by the voice's own clock, the last loud piece, and when it came and went on
        self.stash, self.before, self.late = [], [], None  # ``late`` is the ``Late`` that is on its way
        self.captions = deque(maxlen=60)  # (when, piece of her words)
        self.unheard = ""  # the words that nobody has heard
        self.owes = self.untold = None  # since when somebody waits, and the note that the voice still has to get
        self.gave_time, self.least, self.hers = -1e9, 0., -1e9  # ``hers`` is until when a voice in the room may be her own
        self.counts = dict(beginnings=0, waited=0, waited_s=0., dropped=0, taken_back=0, reminded=0, gave_time=0)

    # What is known of whoever speaks.

    def _lines(self):
        """The last lines that may be for her, or None while nobody can say anything about them."""
        mind = self.voice.judging()
        scene = getattr(mind, "scene", None)
        if scene is None or not scene.lines:
            return None
        music, newest = scene.tune, mind.meant()
        if music is not None and music["quiet"] is None and music["proven"] or newest is not None and newest[1] in NOT_OURS:
            return None  # a song is full of words, and what others say to each other is ``_has_floor``'s
        return scene.lines[-4:]

    def him(self, now):
        lines = self._lines() or ()
        said = max((x for x in lines if x.words.strip() and x.quick), key=lambda x: x.worded, default=None)
        voiced = max((x.voiced for x in lines), default=-1e9)
        if said is None or now - said.worded > SAME_S:
            return Him(voiced=voiced) if now - voiced < SAME_S else None
        return Him(said.words, said.worded, voiced, self.tune and self.tune.of(said.worded))

    def _more(self):
        """What has been said since she began to come in, but for an "um" and a "yeah"."""
        return [w for x in self._lines() or () if x.quick and x.worded > self.since - 1. for w in goes_on(next((words for line, words in self.before if line is x), ""), x.words)]

    def _torn(self, now):
        """The voice breaks off when they go on, and its words say so with a dash, half a second before the sound ends. In "By night, yes—though" more comes at once."""
        return self.voice._reply.rstrip().endswith("—") and bool(self.captions) and now - self.captions[-1][0] > DASH_S  # there are none here of a reply that began without the floor

    def quiet(self, him, now):
        """For how long, by the last word or by a voice whose words nobody knows yet, unless that may have been her own."""
        return now - (him.voiced if him.voiced > max(him.ended + WORDLESS_S, self.hers) else him.ended)

    # What the voice gives.

    def take(self, pcm, peak):
        """The pieces that go to the loudspeaker now."""
        now = self.voice.clock()
        if peak > LOUD:
            new, before = self._is_new(now), self.loud
            self.loud = now
            self.hers = before + ECHOES_S if new else self.hers
            if new:
                self._begins(now)
        if self.state == "dropped":
            return ()
        if self.state == "waits":
            self.stash.append(pcm)
            return self._look(now)
        if self.late is None:
            return (pcm,)
        self.late.add(pcm)
        if len(self._more()) > 1 and self.late.end_with_this_word():
            rest, self.state, self.late = self.late, "dropped", None  # she was heard, so the voice needs no word of it
            return tuple(pcm for _, pcm in rest.pieces)
        pieces, self.late = self.late.due(now), self.late if self.late.pieces else None
        return pieces

    def _is_new(self, now):
        """Whether this is another reply, or another sentence after a pause, and not the rest of one. The words come before their sound and are no help with that."""
        rested, dropped = now - self.loud, self.state == "dropped"
        if not dropped and self.voice._began_at != self.began or dropped and rested > PAUSE_S:
            return True
        if rested <= (GAP_S if dropped else PAUSE_S):
            return False
        said = "".join(value["delta"] for at, value in self.captions if at <= now - BACK_S).rstrip()
        cut_in = any(x.quick and x.worded > self.loud for x in self._lines() or ())  # who breaks off because of somebody does not go on with that sentence
        return cut_in or bool(SAID.search(said)) or said.endswith("—")

    def _begins(self, now):
        its_own = self.voice._began_at if self.voice._began_at != self.began else now - BACK_S  # another reply by the words has them all, however long before their sound they came
        self.began, self.since, self.stash, self.late = self.voice._began_at, now, [], None
        self.counts["beginnings"] += 1
        back, self.owes = [value for at, value in self.captions if self.state == "dropped" and at >= its_own], None
        self.untold = None  # she has found something else to say, and a note about the last would only have her say that as well
        self.state, him = "runs", self.him(now)
        if back:  # those were the first words of this one
            self.voice._reply = ""
            for _ in back:
                self.captions.pop()
            self.unheard = self.unheard.removesuffix("".join(value["delta"] for value in back))
            for value in back:
                self.voice._delta("model", value)
        if him is None or now < self.voice._due or LISTENS.fullmatch(self.voice._reply):
            self.given = -1e9
            return
        self.before = [(x, x.words) for x in self._lines() or ()]
        self.state, self.least = "waits", HASTY[1] if self.quiet(him, now) < HASTY[0] else 0.

    def _look(self, now):
        voice, him = self.voice, self.him(now)
        if self._more():
            self._drop(now)
            return ()
        waits = him is not None and (self.quiet(him, now) < pause(him, self.mode) and now - self.since < MOST_S or now - self.since < self.least)
        if self._torn(now) or waits and now - self.loud > GAP_S and voice._reply.strip() and not SAID.search(voice._reply):
            self._drop(now)  # she has thought better of it herself
            return ()
        if waits:
            return ()
        if self._gives_time(him, now):
            self._drop(now, TIME)
            return ()
        self.state, self.given, pieces, self.stash = "runs", now, tuple(self.stash), []
        if now - self.since < AHEAD_S:
            return pieces
        self.counts["waited"] += 1
        self.counts["waited_s"] = round(self.counts["waited_s"] + now - self.since, 2)
        self.late = Late(pieces, now)
        return self.late.due(now)

    def _gives_time(self, him, now):
        """Where somebody is plainly stuck, once in a while, and not with an answer to half a sentence."""
        if (self.mode != "on" or him is None or him.tune is None or him.tune > .2 or how_open(him.words) < 2 or now - self.gave_time < TIME_S
                or not OPEN_S <= self.quiet(him, now) < 2 * OPEN_S or him.voiced > him.ended + WORDLESS_S or len(spaced(self.voice._reply)) < FEW):
            return False
        self.gave_time = now
        self.counts["gave_time"] += 1
        return True

    def _drop(self, now, note=UNHEARD):
        voice, back = self.voice, self.state == "runs"
        self.state, self.stash, self.late, self.owes = "dropped", [], None, now
        self.counts["taken_back" if back else "dropped"] += 1
        LOG.info("They are looking for words, so she leaves them the time" if note is TIME else "They go on, so nobody hears what she had begun to say")
        if back:
            effect = voice._speech_effect
            voice._revoke_pcm()
            if effect is not None:
                voice.supervisor.revoke_effect(effect.id)
        self.unheard, self.untold = f"{self.unheard} {voice._reply}" if self.untold else voice._reply, note
        voice.interaction_status, voice._last_remote_voice = "IDLE", -float("inf")
        voice.supervisor.note_speaking(voice.supervisor.snapshot.scope, Source.PRIMARY, False)
        if reply := voice.captions.pop("model", None):
            voice._source("transcript_final", role="model", utterance=reply.ident, status="interrupted")
            voice._utterance_number += 1

    def revoked(self):
        """The app has cut her short."""
        self.stash, self.late, self.state = [], None, "runs" if self.state == "waits" else self.state

    def swallows(self, value, now):
        """Every piece of her words comes by here. Whether this one belongs to what nobody hears."""
        self.captions.append((now, value))
        if self.state != "dropped":
            return False
        self.unheard += value["delta"]
        return True

    def tick(self, now):
        """Beside the sound, some forty times a second. Nobody who has told her to stop or to be quiet is owed an answer."""
        voice, him = self.voice, self.him(now)
        if self.tune is not None and him is not None and him.words and .65 < now - him.ended < 4.:
            self.tune.ask(max(him.ended - 8., self._from(him)), him.ended)
        if self.state == "runs" and now - self.given < self.reserve_s and (self._more() or self._torn(now)):
            self._drop(now)
        if self.untold is not None and now - max(voice._replied_at, self.loud) > TELL_S:
            voice._append("instructions", self.untold.format(" ".join(self.unheard.split())[-300:] or "…"))
            self.untold = None
        if self.owes is not None and him is not None and him.words and now - self.owes > OWES_S and voice.silent:
            if self.quiet(him, now) >= (OWES_S if how_open(him.words) < 2 else 2 * OWES_S) and voice._current():
                self.owes, said = None, him.words[-200:]
                if not HUSHES.search(said) and "stop" not in found(said)[0] and not any(r.pending or r.created > him.ended for r in voice.functions.requests.values()):
                    self.counts["reminded"] += 1
                    voice._bring_up(OWED.format(him.words.strip()[-200:]))

    def _from(self, him):
        return next((x.began for x in self._lines() or () if x.worded == him.ended), him.ended - 8.)

    def status(self):
        return dict(self.counts, mode=self.mode, tune=None if self.tune is None else self.tune.fault or "ready")
