"""Sound and pictures for the body, without the wait that the conversation needs.

Play holds every packet from the robot for 200 ms, so that a voice model hears speech without holes when Wi-Fi is
uneven. A body that keeps somebody company would rather have it at once.

``QuickSound`` listens to a copy of the sound packets as they arrive. The conversation's own path is not touched.
``BodySound`` gives the body's ears that sound, and the conversation's wherever some of it is missing.
``quicken_pictures`` lets pictures through as soon as they are complete. A late packet then costs a picture instead of time.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import struct
import time
from collections import deque

import numpy as np

from loopy.sound.room_worker import MIC_LATE_S, QUICK_LATE_S

LOG = logging.getLogger("loopy.quick_media")
PICTURE_WAIT_MS = 40
RATE, FRAME = 16000, 320
FRAME_S = FRAME / RATE
PACKET = 960  # samples in one, as the robot counts them, at 48 kHz


def _gst():
    import gi

    gi.require_version("Gst", "1.0")
    gi.require_version("GstApp", "1.0")
    from gi.repository import Gst, GstApp

    Gst.init(None)
    return Gst, GstApp


def carried(buffer):
    """The caps of what a jitter buffer holds. In a WebRTC receiver only the pads behind it say whether that is sound or pictures."""
    peer = buffer.get_static_pad("src").get_peer()
    for pad in (buffer.get_static_pad("sink"), *(peer.get_parent_element().pads if peer else ())):
        caps = pad.get_current_caps()
        if caps is not None and caps.get_structure(0).has_field("media"):
            return caps
    return None


def jitter_buffers(pipeline, media):
    """The elements that hold back ``media``, "audio" or "video", in a receiving pipeline, the newest first."""
    Gst, _ = _gst()
    found, elements = [], pipeline.iterate_recurse()
    while True:
        status, element = elements.next()
        if status == Gst.IteratorResult.RESYNC:
            found = []
            elements.resync()
        elif status != Gst.IteratorResult.OK:
            return found
        elif (factory := element.get_factory()) is not None and factory.get_name() == "rtpjitterbuffer":
            caps = carried(element)
            if caps is not None and caps.get_structure(0).get_string("media") == media:
                found.append(element)


def quicken_pictures(pipeline, sink, wait_ms=PICTURE_WAIT_MS):
    """Returns how many streams were quickened. ``sink`` is the appsink that Play reads pictures from."""
    buffers = jitter_buffers(pipeline, "video")
    for element in buffers:
        element.set_property("latency", wait_ms)
    if buffers:
        sink.set_property("sync", False)  # or it would wait for the sound's sake
    return len(buffers)


async def quicken(media, seconds=5.):
    """``quicken_pictures`` for Play, as soon as there are any."""
    until, done = time.monotonic() + seconds, 0
    try:
        while not (done := quicken_pictures(media.audio._pipeline_record, media.camera._appsink_video)) and time.monotonic() < until:
            await asyncio.sleep(.1)
    except Exception as exc:
        LOG.warning("Pictures cannot be quickened: %s", type(exc).__name__)
    LOG.info("Pictures are %s", f"held back for {PICTURE_WAIT_MS} ms only" if done else "held back as before")
    return done


class QuickSound:
    """Mono 16 kHz frames of 20 ms, each given to ``hear(pcm, at, place)`` from a thread of GStreamer's as it is decoded.

    ``at`` is ``time.monotonic()`` when the frame was complete. ``place`` is the number of its first sample by the robot's
    own count, which goes on over whatever is missing. The robot may repeat the gist of a packet in the next one, so the
    decoder keeps each until then and makes up for one that is lost. More than one in a row leaves a hole.
    """

    def __init__(self, pipeline, hear):
        self.Gst, GstApp = _gst()
        self.hear, self.fault, self.frames = hear, None, 0
        self.count, self.sent, self.lost = None, 0, 0  # the robot's at the newest packet, how many went to the decoder, and how many never came or came too late
        self.places = deque()  # where those belong that the decoder still has
        self.rest = np.zeros(0, np.int16)
        buffers = jitter_buffers(pipeline, "audio") if pipeline is not None else ()
        if not buffers:
            raise RuntimeError("no sound arrives from a robot")
        caps, self.tapped = carried(buffers[0]), buffers[0].get_static_pad("sink")
        self.kind = caps.get_structure(0).get_value("payload")
        self.own = self.Gst.parse_launch(
            "appsrc name=in is-live=true format=time ! rtpopusdepay ! opusdec plc=true use-inband-fec=true ! audioconvert ! audioresample "
            f"! appsink name=out caps=audio/x-raw,format=S16LE,rate={RATE},channels=1,layout=interleaved sync=false emit-signals=true")
        self.source = self.own.get_by_name("in")
        self.source.set_property("caps", caps)
        self.own.get_by_name("out").connect("new-sample", self._decoded)
        self.own.set_state(self.Gst.State.PLAYING)
        self.probe = self.tapped.add_probe(self.Gst.PadProbeType.BUFFER | self.Gst.PadProbeType.BUFFER_LIST, self._arrived)

    def _arrived(self, _pad, info):
        """Runs in the conversation's own network thread, so it only copies and hands over."""
        try:
            if self.fault is not None:
                return self.Gst.PadProbeReturn.OK  # until somebody closes this
            packets = info.get_buffer_list() if info.type & self.Gst.PadProbeType.BUFFER_LIST else None
            for packet in [packets.get(i) for i in range(packets.length())] if packets else [info.get_buffer()]:
                self._take(packet.extract_dup(0, packet.get_size()))
        except Exception as exc:  # never let the conversation suffer for it
            self.fault = f"{type(exc).__name__}: {exc}"
        return self.Gst.PadProbeReturn.OK

    def _take(self, packet):
        """One copy. The decoder is told that it follows the last, because it begins anew after a hole and then loses count."""
        kind, _, count = struct.unpack(">xBHI", packet[:8])
        if self.kind not in (None, kind & 127):
            return
        ahead = PACKET if self.count is None else (count - self.count + 2**31) % 2**32 - 2**31
        if abs(ahead) > 500 * PACKET or len(self.places) > 100:
            raise RuntimeError("the robot counts anew" if abs(ahead) > 500 * PACKET else "the decoder has stopped")
        if ahead <= 0:  # it comes too late, or twice
            return
        if ahead == 2 * PACKET:
            self.source.send_event(self.Gst.Event.new_gap(*self._next(count - PACKET)))
        self.count, self.lost = count, self.lost + ahead // PACKET - 1
        copy = self.Gst.Buffer.new_wrapped(packet[:2] + struct.pack(">H", self.sent % 2**16) + packet[4:])
        copy.pts, copy.duration = self._next(count)
        self.source.emit("push-buffer", copy)

    def _next(self, count):
        self.places.append(count * RATE // 48000)
        self.sent += 1
        return (self.sent - 1) * 20 * self.Gst.MSECOND, 20 * self.Gst.MSECOND

    def _decoded(self, out):
        try:
            sample, now = out.emit("pull-sample"), time.monotonic()
            buffer = sample.get_buffer()
            self.rest = np.concatenate([self.rest, np.frombuffer(buffer.extract_dup(0, buffer.get_size()), np.int16)])
            for later in range(len(self.rest) // FRAME)[::-1]:
                frame, self.rest = self.rest[:FRAME], self.rest[FRAME:]
                self.frames += 1
                self.hear(frame.tobytes(), now - later * FRAME_S, self.places.popleft())
        except Exception as exc:
            self.fault = f"{type(exc).__name__}: {exc}"
        return self.Gst.FlowReturn.OK

    def close(self):
        if self.own is not None:
            self.tapped.remove_probe(self.probe)
            self.own.set_state(self.Gst.State.NULL)
            self.own = None


class BodySound:
    """The room for the body's ears: every moment of it once, by whichever way brings it first.

        sound = BodySound(lambda: media.audio._pipeline_record)
        sound.hearers = dict(ears=ears.hear, words=words.hear)    each gets (pcm, stamp), in Play's event loop and in this order
        await sound.start()                                       does not wait for the quick way
        sound.ordinary(pcm, captured_at)                          every frame of the conversation's microphone while Loopy is awake
        sound.status()                                            which way is heard, how late, why not the other, and when each sense knew

    The same packets come by both ways, the conversation's a quarter of a second later. Its frames may be dated wrongly by
    0.07 s, and by as much as the network stood still for a second after it did, so their place is found by the sound itself.
    From then on whatever the quick way has missed is filled in from them, to the sample, and if nothing more comes the quick
    way they are all there is. Who listens only notices that it hears later: a stamp is always as late as ``QUICK_LATE_S``
    says. While Loopy sleeps no frame comes, and nothing is heard.
    """

    LONG = 5 * RATE // 2  # so much sound is kept to fill in from. A nap is longer, and a network that stands still for longer has broken off
    SETTLED_S, SPREAD_S, WINDOW = 1., .1, 500  # dates are believed after so long, once half of the frames agree so well. They follow the last ten seconds
    AWAKE_S = .3  # without a frame of the conversation's for so long Loopy sleeps
    PATIENCE = 15  # so many of its frames wait for their place to be found
    ALIKE, QUIET = .95, 3.  # above this two pieces are the same sound, and below this there is too little of it to tell
    WRONG = 3 * RATE // 10  # by no more than this are its dates off
    SILENT_S = 2.  # and then the quick way has broken off

    def __init__(self, pipeline, *, clock=time.monotonic, tap=QuickSound):
        self.pipeline, self.clock, self.tap = pipeline, clock, tap
        self.hearers, self.changed = {}, lambda way: None  # and who wants to know of another way
        self.lags = {}  # for every sense its own list of how late it knew what it heard, in seconds
        self.task, self.why, self.said, self.falls = None, "it has not started yet", False, 0
        self.way, self.by = "ordinary", deque(maxlen=100)  # and whether each of the last frames came the quick way
        self.ages = {way: deque(maxlen=self.WINDOW) for way in ("quick", "ordinary")}  # how long ago each of the last frames had sounded when it came
        self.awake = self.came = -math.inf  # when either way last brought something
        self.due, self.until = -math.inf, None  # by the conversation's dates, when its next frame begins, and up to when everything has been heard since Loopy woke
        self.last, self.place, self.checked = None, None, 0  # its last frame, where the next one belongs, and how many came since that was found
        self.maybe = None  # or where it belongs if nothing is missing, while that is being found out
        self.follows = False  # whether nothing after its last frame has been heard, so that the next is new however it is dated
        self._anew()

    def _anew(self):
        """The robot counts from somewhere else, so that nothing here has a place any more."""
        self._lose_place()
        self.pcm, self.there = np.zeros(self.LONG, np.int16), np.full(self.LONG, -1)  # the last of what came, and which sample each is
        self.sure = np.zeros(self.LONG, bool)  # and whether it came the quick way, which alone knows its place
        self.delays, self.zero, self.newest = deque(maxlen=self.WINDOW), None, 0  # when the robot's count was 0 by this clock, and where the quick way has come to
        self.heard = None  # what is to be heard next
        self.held, self.tail = [], deque(maxlen=10)  # the conversation's frames that wait, and its last ones

    # What comes.

    def quick(self, pcm, at, place):
        """A frame that was here at ``at``."""
        try:
            self._note(pcm, at, place)
        except Exception as exc:
            self._go_without(exc)

    def _note(self, pcm, at, place):
        if self.newest and abs(place - self.newest) > 60 * RATE:
            self._anew()
        self.delays.append(at - place / RATE)
        self.came, self.newest = at, max(self.newest, place + FRAME)
        if self.zero is None or place // FRAME % 10 == 0:
            low, middle, high = np.percentile(self.delays, (25, 50, 75))
            if self.zero is not None or high - low < self.SPREAD_S and len(self.delays) * FRAME_S >= self.SETTLED_S:
                self.zero = float(middle)
        self._lay(place, np.frombuffer(pcm, np.int16), sure=True)
        if self.zero is not None:
            self.ages["quick"].append(self._age(place))
            if self.clock() - self.awake < self.AWAKE_S:
                self._tell("quick")

    def ordinary(self, pcm, at):
        """A frame of the conversation's microphone with the date that its reader gave it."""
        if pcm is self.last:  # whoever listens gets it from here, and may bring it as well
            return
        self.last = pcm
        try:
            self._fill(pcm, at)
        except Exception as exc:  # the microphone calls this, so it must not fail it
            self._go_without(exc)
            self._give(pcm, self._dated(at), "ordinary")

    def _go_without(self, exc):
        """A mistake in here is one more reason to hear with the conversation."""
        self.why = f"{type(exc).__name__}: {exc}"
        self._anew()

    def _fill(self, pcm, at):
        """Lay the frame where it belongs, and give whatever has not been heard."""
        now, lost = self.clock(), at - self.due
        ready = self.zero is not None and now - self.came < self.AWAKE_S
        if min(lost, now - self.awake) > self.LONG / RATE:  # Loopy has slept, or the network did, and what was before is no longer wanted
            self.place = self.maybe = self.heard = self.until = None
            self.held, self.follows = [], False
        if abs(lost) > FRAME_S / 4:  # some sound is missing, or its reader has other dates: far too late ones after the network stood still
            if (known := self._next_place()) is None or lost > 0 and not ready:
                self._lose_place()
                self._go_by_dates()
                self.until = at if self.follows else self.until
            elif ready:
                self.place, self.maybe = None, known
            self.tail.clear()
            self.checked = 0
        self.awake, self.due, self.checked = now, at + FRAME_S, self.checked + 1
        self.held.append((pcm, at))
        self.tail.append(pcm)
        self.place, self.maybe = (None if x is None else x + FRAME for x in (self.place, self.maybe))
        early = self.checked <= self.PATIENCE
        if ready and (self.checked in (1, 10) or self.checked % 50 == 0 or self.place is None and (early or self.checked % 10 == 0)):
            found = self._find(at)
            if found is None and not early:
                found = self.maybe  # nobody can tell, and it is rare that any is missing
            if found is not None:
                self.held = self.held if found == self.maybe else self.held[-self.checked:]  # from before the jump only if there was none
                self.place, self.maybe = found, None
        if self.place is None:
            if not ready:
                self._lose_place()
            if not ready or not early and self.maybe is None:
                self._go_by_dates()
            return
        self._lay(self.place - FRAME * len(self.held), np.frombuffer(b"".join(some for some, _ in self.held), np.int16))
        self.held = []
        self.ages["ordinary"].append(self._age(self.place - FRAME))
        if self.heard is None:  # it has just woken and hears from now on, or it goes on from where the dates say
            self.heard = self._whole(self.newest if self.until is None else self.place - round(min(self.due - self.until, 1.) * RATE))
        self._tell("ordinary")
        while self.place >= self.heard + FRAME:  # some of this came by neither way
            self.heard = self._whole(self.heard + int(np.flatnonzero(~self._has(self.heard))[-1]) + 1)
            self._tell("ordinary")

    def _go_by_dates(self):
        """Give what waits as it is, except what has been heard."""
        for pcm, at in self.held:
            if self.follows or self.until is None or at > self.until - FRAME_S / 2:
                self.until, self.heard, self.follows = at + FRAME_S, None, True
                self._give(pcm, self._dated(at), "ordinary")
        self.held = []

    def _lose_place(self):
        """What has been heard is only known by its date from now on."""
        place = self._next_place()
        if place is not None and self.heard is not None:
            self.until, self.follows = self.due - (place - self.heard) / RATE, self.heard <= place - FRAME * len(self.held)
        if place is not None:
            self.place, self.maybe, self.checked = None, None, 0

    def _next_place(self):
        return self.maybe if self.place is None else self.place

    # Where it belongs.

    def _has(self, begin):
        """Which samples of the frame from there have come."""
        want = np.arange(begin, begin + FRAME)
        return self.there[want % self.LONG] == want

    def _lay(self, begin, pcm, sure=False):
        """Put it where nothing newer is, and nothing of the same moment unless this is ``sure``."""
        want = np.arange(begin, begin + len(pcm))
        want, pcm = (x[self.there[want % self.LONG] < want + sure] for x in (want, pcm))
        self.there[want % self.LONG], self.pcm[want % self.LONG], self.sure[want % self.LONG] = want, pcm, sure

    def _whole(self, place):
        """Where the quick way's next frame begins, so that none of them has to wait for the one after it."""
        return place + (self.newest - place) % FRAME

    def _find(self, at):
        """Where the conversation's newest frame ends by the quick way's count, or None if that cannot be told. It is dated ``at``."""
        want = np.frombuffer(b"".join(self.tail), np.int16).astype(float)
        much = float(want @ want)
        if much < self.QUIET**2 * len(want):
            return None
        there, guess = self._next_place(), round((self._dated(at) - self.zero) * RATE) + FRAME
        if there is not None:
            have, came = self._came(np.arange(there - len(want), there))
            both = float(came @ want**2)  # how much of it is there to compare with
            if both > much / 2 and have @ want > .98 * math.sqrt(both * (have @ have)):
                return there
            if there <= self.newest and both <= much / 2 and (self.place is not None or self.checked <= self.PATIENCE):
                return None
        near = guess if there is None or abs(there - guess) > self.LONG else there
        first, last = min(near, guess) - self.WRONG, max(near, guess) + self.WRONG
        ends, (have, came) = np.arange(first, last + 1), self._came(np.arange(first - len(want), last))
        if there is None and not came[self.WRONG - RATE // 10:][:len(want) + RATE // 5].all():  # this sound may be missing, and another like it here
            return None
        n = 1 << math.ceil(math.log2(len(have)))
        match, both = (np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(y, n).conj(), n)[:len(ends)] for x, y in ((have, want), (came, want**2)))
        power = np.concatenate([[0.], np.cumsum(have**2)])
        power = power[len(want):] - power[:-len(want)]
        alike = np.where(both > much / 2, match / np.sqrt(np.maximum(power, both / 2) * both.clip(0) + 1), 0.)
        if alike.max() < self.ALIKE:
            return None
        near = ends[alike > alike.max() - 1e-3]  # a tone is alike everywhere
        return int(near[np.abs(near - guess).argmin()])

    def _came(self, place):
        """What came the quick way of these samples, with 0 for all others, and which of them did."""
        came = (self.there[place % self.LONG] == place) & self.sure[place % self.LONG]
        return np.where(came, self.pcm[place % self.LONG], 0).astype(float), came

    @staticmethod
    def _dated(at):
        """The conversation's date as the quick way would have given it."""
        return at - MIC_LATE_S + QUICK_LATE_S

    def _age(self, place):
        return self.clock() - self.zero - place / RATE + QUICK_LATE_S - FRAME_S / 2

    # What is heard.

    def _tell(self, way):
        """Give whatever follows on from what has been heard."""
        while self.heard is not None and self._has(self.heard).all():
            place, self.heard = self.heard, self.heard + FRAME
            self._give(self.pcm[np.arange(place, place + FRAME) % self.LONG].tobytes(), self.zero + place / RATE, way)

    def _give(self, pcm, stamp, way):
        for name, hear in [*self.hearers.items()]:
            try:
                hear(pcm, stamp)
            except Exception as exc:
                LOG.error("The body's %s cannot take sound (%s) and go without it", name, type(exc).__name__)
                del self.hearers[name]
        self.by.append(way == "quick")
        share = sum(self.by) / len(self.by)
        way = "quick" if share > .8 else "ordinary" if share < .5 else self.way
        if way != self.way:
            self.way = way
            if way == "ordinary":
                self.falls += 1
                self._say()
            elif not self.falls:
                LOG.info("The body hears %.2f s before the conversation does", MIC_LATE_S - QUICK_LATE_S)
            self.changed(way)

    @property
    def reason(self):
        """Why the quick way is not the one that is heard."""
        return self.why or ("too much is missing on the quick way" if self.by else "nothing has been heard yet")

    def _say(self):
        if not self.said:
            LOG.warning("The body hears with the conversation for now, %.2f s later: %s", MIC_LATE_S - QUICK_LATE_S, self.reason)
            self.said = True  # once is enough. The status goes on telling

    def status(self):
        def ms(ages):
            return dict(zip(("p50", "p95"), (round(1000 * float(x)) for x in np.percentile(ages, (50, 95))), strict=True)) if ages else None
        return dict(way=self.way, why=None if self.way == "quick" else self.reason, falls=self.falls,
                    late_ms=ms(self.ages[self.way]), conversation_late_ms=ms(self.ages["ordinary"]), hearers=[*self.hearers],
                    known_after_ms={name: ms(lag) for name, lag in self.lags.items()})

    # The quick way itself.

    async def start(self):
        self.task = asyncio.create_task(self._keep(), name="body-sound")

    async def close(self):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.task = None

    async def _keep(self):
        """Open the quick way, and open it again when it has broken off. In threads, because the writer cannot wait for either."""
        loop, wait = asyncio.get_running_loop(), 1.

        def hear(*frame):
            with contextlib.suppress(RuntimeError):  # the loop has gone
                loop.call_soon_threadsafe(self.quick, *frame)

        while True:
            began, opening = self.clock(), asyncio.ensure_future(asyncio.to_thread(lambda: self.tap(self.pipeline(), hear)))
            try:
                tap = await asyncio.shield(opening)
                self.why = None
                while tap.fault is None and self.clock() - max(began, self.came) < self.SILENT_S:
                    await asyncio.sleep(.25)
                self.why = tap.fault or "nothing comes the quick way"
            except Exception as exc:
                self.why = f"{type(exc).__name__}: {exc}"
            finally:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread((await opening).close)
            self._say()
            wait = 1. if self.clock() - began > 60 else min(60., 2 * wait)
            await asyncio.sleep(wait)
