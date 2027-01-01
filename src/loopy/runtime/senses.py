"""The live senses of the stream body: ears for the room and for words, eyes for the people in it, and the judgment they feed.

Each runs in a process of its own and only tells. Play does not wait for them and goes on without either: a missing
one is logged and tried again, the face tracker still says who is there, and dancing waits for a beat that never comes.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack, asynccontextmanager

LOG = logging.getLogger("loopy.senses")
SIMULATED = dict(late_s=.02, loop_s=.05)  # sound in the simulator does not cross a network. Estimates, never measured


def share(sense, name, also):
    """Whatever this sense is given, another gets too, until it fails at it once."""
    first = getattr(sense, name)

    def both(*given, **about):
        first(*given, **about)
        try:
            also(*given, **about)
        except Exception as exc:
            LOG.error("The look reader cannot take what %s gets (%s) and goes without it", name, type(exc).__name__)
            setattr(sense, name, first)
    setattr(sense, name, both)


@asynccontextmanager
async def open_senses(*, simulated=False, calibration=None, camera=True, lines=None, words=None, looks=None, sound=None, decide=None, feel="off", inner=None):
    """``dict(eyes=..., ears=..., words=..., mind=...)`` for ``StreamBody``, closed at the end whatever became of the body.

    ``calibration`` is the simulator's rendered camera, which moves with the head. Without one it uses the webcam of
    the desk, which does not. ``lines`` is the folder of the line reader and the Python that runs it. Without them
    Loopy judges by what it sees and hears, and only listens to what is said. ``words`` is the Python that runs the quick
    recogniser. Without it words come from the conversation, a second later.
    ``looks`` is the folder of the look reader and its Python. Without it nobody can pet Loopy or point at anything and be noticed.
    ``sound`` is a ``quick_media.BodySound``. All that listens gets its sound from there, sooner, and without it from the
    conversation's microphone.
    ``decide`` is ("shadow" or "on", who decides), see ``judgment.decide``: the key for Gemini Decision, or the folder of her own model and the
    Python that runs it. ``feel`` is the mood that comes with it (``judgment.mood``, only with Gemini), and ``inner`` ("write" or "look", the key
    for it) her inner voice (``judgment.inner``), which needs ``decide``.
    """
    from loopy.judgment.lines import LineReader
    from loopy.judgment.looks import LookReader
    from loopy.judgment.mind import QUICK_SOUND_LATE_S, SOUND_LATE_S, LiveMind
    from loopy.perception.watching import Watching
    from loopy.sound.names import fetched
    from loopy.sound.room import WEIGHTS, NamerWorker, RoomEars
    from loopy.sound.room_worker import QUICK_LATE_S, QUICK_LOOP_S
    from loopy.sound.words import QuickWords

    async with AsyncExitStack() as owned:
        delays = SIMULATED if simulated else dict(late_s=QUICK_LATE_S, loop_s=QUICK_LOOP_S) if sound is not None else {}
        encoder = await asyncio.to_thread(fetched)
        if encoder is None:
            LOG.warning("Loopy cannot tell what a sound was: run python -m loopy.sound.names fetch")
        if not (WEIGHTS / "stop.npz").is_file():
            LOG.warning("Loopy has no ear of its own for a stop, because assets/sound/stop.npz is not in this copy. She stops once the words are written down")
        ears, eyes = RoomEars(**delays, **(dict(speaker_s=0.) if simulated else {}), namer=encoder and NamerWorker(encoder)), None
        owned.push_async_callback(ears.close)
        await ears.start()
        quick = None
        if words:
            # If the ears fail nobody can say whether that is a voice, and it reads everything.
            quick = QuickWords(words, speaking=lambda now: ears.fault is not None or ears.speaking(now) is not None, **delays)
            owned.push_async_callback(quick.close)
            await quick.start()
        if camera:
            # The robot's camera rolls a tenth further than its telemetry says. The simulator's does not.
            eyes = Watching(calibration, roll_gain=1., fixed=calibration is None, curious=True) if simulated else Watching(curious=True)
            owned.push_async_callback(asyncio.to_thread, eyes.close)
            eyes.start()
        reader = LineReader(*lines) if lines else None
        if reader is not None:
            owned.push_async_callback(reader.close)
            await reader.start()
        sight = LookReader(*looks, roll_gain=eyes.crowd.roll_gain, **delays) if looks and camera else None
        if sight is not None:
            share(eyes, "offer_frame", lambda frame, *, taken_at, pose, **_: sight.see(frame, taken_at, (0.,) * 9 if eyes.fixed else tuple(pose)))
            for name in ("hear", "played", "hush"):
                if name != "hear" or sound is None:
                    share(ears, name, getattr(sight, name))
            owned.push_async_callback(sight.close)
            await sight.start()
        quickly = wishes = None
        if decide and camera:
            from loopy.judgment.decide import ABOUT, Quick
            from loopy.providers.decide import DecideClient, Decider
            from loopy.providers.decide_own import OwnDecider
            quickly = Quick(OwnDecider(*decide[1]) if isinstance(decide[1], tuple) else Decider(DecideClient(decide[1]), context=ABOUT, apart=True), decide[0], feel)
            owned.push_async_callback(quickly.decider.close)
            if isinstance(quickly.decider, OwnDecider):
                await quickly.decider.start()
            if inner:
                from loopy.judgment import inner as wish
                from loopy.providers.thinker import ThinkClient
                wishes = wish.Inner(Decider(ThinkClient(inner[1]), context=wish.ABOUT, usd=1., apart=True, price=1., what="Her inner voice"), inner[0])
                owned.push_async_callback(wishes.thinker.close)
        mind = LiveMind(reader, sight, room=eyes, quick=quickly, inner=wishes) if camera else None
        if sound is not None:
            listening = dict(ears=ears, words=quick, looks=sight)
            sound.hearers = {name: sense.hear for name, sense in listening.items() if sense is not None}
            sound.lags = {name: sense.lag for name, sense in (listening | dict(names=ears.namer)).items() if sense is not None}
            ears.hear = sound.ordinary
            if quick is not None:
                quick.hear = sound.ordinary
            if mind is not None:
                sound.changed = lambda way: mind.hears_after(QUICK_SOUND_LATE_S if way == "quick" else SOUND_LATE_S)
            owned.push_async_callback(sound.close)
            await sound.start()
        yield dict(eyes=eyes, ears=ears, words=quick, mind=mind)
