"""The body hears and sees sooner than the conversation, from the same packets, over a network that delivers unevenly, and hears on when that fails."""

import asyncio
import logging
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.devices.audio import AudioBridge
from loopy.devices.quick_media import (
    FRAME,
    RATE,
    BodySound,
    QuickSound,
    jitter_buffers,
    quicken_pictures,
)
from loopy.sound.room import RoomEars
from loopy.sound.room_worker import MIC_LATE_S, QUICK_LATE_S, QUICK_LOOP_S
from tests.test_room_ears import NETS, Inline, add, bang, hiss, needs_nets, talk


def gst(*needed):
    gi = pytest.importorskip("gi")
    gi.require_version("Gst", "1.0")
    gi.require_version("GstApp", "1.0")
    from gi.repository import Gst, GstApp  # noqa: F401

    Gst.init(None)
    if missing := [n for n in needed if not Gst.ElementFactory.find(n)]:
        pytest.skip(f"GStreamer has no {', '.join(missing)}")
    return Gst


# ----- one ear out of two ways, by a clock of its own ----------------------------------------------


def noise(seconds, seed=0, level=300):
    return np.random.default_rng(seed).normal(0, level, round(seconds * RATE)).astype(np.int16)


class Two:
    """Both ways of the same sound, played against a clock that jumps from one arrival to the next."""

    COUNT, BEGAN, WAY, HELD = 4_000_123, 100., .15, .402  # the robot's own count, when the sound began, and how old the middle of a frame is when it is here

    def __init__(self, x, *, grid=77, dated=.337, waits=lambda k: 0., still=()):
        """``grid`` is by how many samples the conversation's frames begin elsewhere, ``dated`` how late they say that they are, always or at a moment.
        ``still`` has (when, for how long) the network stands still. If that is for longer than the conversation has in store, its sound
        goes on as much later for .35 s, comes in a heap until it has caught up, and is dated as if it had only just been made."""
        self.x, self.now, self.sleeps, self.told, self.ways = x, self.BEGAN, [], [], []
        self.sound = BodySound(None, clock=lambda: self.now)
        self.sound.hearers["ears"] = lambda pcm, at: self.told.append((np.frombuffer(pcm, np.int16), at, self.now))
        self.sound.changed = self.ways.append
        end = 0.
        self.quick = []
        for k in range(len(x) // FRAME):
            wait = waits(k) + sum(t + d - k * .02 for t, d in still if t <= k * .02 < t + d)
            end = max(end, self.BEGAN + k * .02 + .01 + self.WAY + wait)  # nothing overtakes
            self.quick.append((end, k * FRAME))
        self.behind = lambda t: sum(min(d, a + .35 + d - t) for a, d in still if d > .2 and a <= t < a + .35 + d)
        self.slow = [(self.BEGAN + k * .02 + .01 + grid / RATE + self.HELD + self.behind(k * .02 + grid / RATE) + k * 1e-6, k * FRAME + grid) for k in range(len(x) // FRAME - 1)]
        self.dated = lambda t: (dated(t) if callable(dated) else dated) + self.behind(t)

    def run(self, *, quick=lambda t: True, slow=lambda t: True, asleep=(), move=0, also=()):
        """``quick`` and ``slow`` say of a moment of the sound whether it came that way. ``move`` is where the robot's count
        goes after 5 s, and ``also`` has more to do: (when, what)."""
        rows = [(at, "quick", i) for at, i in self.quick if quick(i / RATE)] + [(at, "slow", i) for at, i in self.slow if slow(i / RATE)]
        rows += [(self.BEGAN + t, "", do) for t, do in also]
        for self.now, way, i in sorted(rows, key=lambda row: row[0]):
            if not way:
                i()
                continue
            pcm = bytes(self.x[i:i + FRAME].tobytes())
            if way == "quick":
                self.sound.quick(pcm, self.now, self.COUNT + i + (move if i >= 5 * RATE else 0))
            elif not any(a < self.now - self.BEGAN < b for a, b in asleep):
                self.sound.ordinary(pcm, self.BEGAN + i / RATE + self.dated(i / RATE))
        return self

    def heard(self):
        """(where each frame that was heard belongs, how far its stamp is off, how long after its middle it came)."""
        places = []
        for pcm, _, _ in self.told:
            places.append(next(i for i in np.flatnonzero(self.x[:len(self.x) - FRAME + 1] == pcm[0]) if (self.x[i:i + FRAME] == pcm).all()))
        at, now = (np.array([row[k] for row in self.told]) for k in (1, 2))
        begun = self.BEGAN + np.array(places) / RATE
        return np.array(places), at - begun - QUICK_LATE_S, now - begun - .01


def whole(places, start=0):
    """Nothing is missing and nothing comes twice after the frame number ``start``."""
    return (np.diff(places[start:]) == FRAME).all()


def test_every_moment_is_heard_once_and_by_the_quick_way():
    two = Two(noise(12)).run()
    places, off, late = two.heard()
    skipped, = np.flatnonzero(np.diff(places) != FRAME)  # to where its frames begin, once and never again
    assert skipped < 45 and np.diff(places)[skipped] < 2 * FRAME
    assert np.abs(off[skipped + 1:]).max() < 1e-3 and np.abs(off[:skipped]).max() < .05
    assert late[60:].max() < .16 and (late[:skipped] > .38).all()
    told = two.sound.status()
    assert two.ways == ["quick"] and told["way"] == "quick" and told["why"] is None and told["falls"] == 0
    assert told["late_ms"]["p50"] == pytest.approx(150, abs=1) and told["conversation_late_ms"]["p50"] == pytest.approx(402, abs=1)


@pytest.mark.parametrize("dated", [.337, .16, .40])
@pytest.mark.parametrize("grid", [0, 1, 200, 319])
def test_what_the_quick_way_loses_is_filled_in_to_the_sample_however_the_conversations_frames_are_dated(dated, grid):
    lost = lambda t: not (6 < t < 6.2 or 7 < t < 7.02 or 8 < t < 8.5)  # noqa: E731
    places, off, late = Two(noise(10), grid=grid, dated=dated).run(quick=lost).heard()
    first = int(np.argmax(late < .2))
    assert whole(places, first) and np.abs(off[first:]).max() < 1e-3
    missed = np.isin(places // FRAME, np.flatnonzero([not lost(k * .02) for k in range(500)]))
    assert late[missed].min() > .37 and late[-1] < .16 and np.mean(late[first:] > .2) < .3


@pytest.mark.parametrize("seed", range(20))
def test_whatever_goes_wrong_no_moment_is_heard_twice_and_none_is_lost_that_came(seed):
    """Holes on both ways, heaps, and a reader that finds out in the middle that it has dated everything wrongly."""
    rng = np.random.default_rng(seed)
    apart = 2.5 + 2.2 * np.arange(5)
    holes = dict(quick=[(t, t + d) for t, d in zip(rng.uniform(2.5, 13, 5), rng.choice((.02, .06, .25, 1.2), 5), strict=True)],
                 slow=[(t, t + d) for t, d in zip(apart + rng.uniform(0, 1.6, 5), rng.choice((.02, .06, .25), 5), strict=True)])
    here = {way: lambda t, way=way: not any(a <= t < b for a, b in holes[way]) for way in holes}
    heaps, turn = rng.uniform(.05, .3, 700) * (rng.random(700) < .03), rng.choice(apart[1:]) - .1
    two = Two(noise(14, seed), grid=int(rng.integers(320)), waits=lambda k: heaps[k], dated=lambda t: .337 + .066 * (t < turn))
    places, off, _ = two.run(**here).heard()
    first = int(np.argmax(places > 2.2 * RATE))
    step = np.diff(places[first:])
    assert (step >= FRAME).all() and np.abs(off[first:]).max() < .04
    for a, more in zip(places[first:-1][step > FRAME] + FRAME, step[step > FRAME] - FRAME, strict=True):  # what was passed over came by neither way
        t = np.arange(a, a + more) / RATE
        gone = [not (here["quick"](x // .02 * .02 + 1e-6) or here["slow"]((x - two.slow[0][1] / RATE) // .02 * .02 + 1e-6 + two.slow[0][1] / RATE)) for x in t]
        assert more < 1.3 * RATE and np.sum(gone) > more - 2 * FRAME, (a / RATE, more, holes)


def test_when_the_quick_way_ends_the_other_goes_on_from_the_same_sample_and_says_so_once(caplog):
    with caplog.at_level(logging.WARNING):
        two = Two(noise(14)).run(quick=lambda t: t < 5 or 9 < t < 11)
    places, off, late = two.heard()
    first = int(np.argmax(late < .2))
    assert whole(places, first) and np.abs(off[first:]).max() < 1e-3
    assert two.ways == ["quick", "ordinary", "quick", "ordinary"] and two.sound.falls == 2 and len(caplog.records) == 1
    t = places / RATE
    assert (late[(t > 5.1) & (t < 8.9)] > .38).all() and (late[(t > 9.5) & (t < 10.9)] < .16).all()
    assert two.sound.status()["way"] == "ordinary" and two.sound.status()["why"]


def test_a_network_that_delivers_in_heaps_does_not_shake_the_dates():
    """On the robot one frame in 24 kept the next ones waiting for over 60 ms. The ears would take such stamps for lost sound."""
    rng = np.random.default_rng(3)
    late = np.where(rng.random(700) < .04, rng.uniform(.06, .12, 700), rng.uniform(0, .02, 700))
    two = Two(noise(14), waits=lambda k: late[k]).run()
    places, off, late = two.heard()
    first = int(np.argmax(late < .2))
    assert whole(places, first) and np.ptp(off[first + 100:]) < .012 and np.abs(np.diff(off[first:])).max() < .01
    assert np.percentile(late[first:], 99) > np.median(late[first:]) + .05  # though the frames came as they did


@pytest.mark.parametrize("quiet", [False, True], ids=["noise", "a clock that ticks"])
@pytest.mark.parametrize("still", [.14, .28, .42, .72, 1.3])
def test_nothing_is_heard_twice_or_lost_when_the_network_stands_still(still, quiet):
    """As it did for .14 s now and then, and once for .72. The conversation then pauses as well, and dates a second of sound far too late."""
    x = noise(12, level=20).astype(int) if quiet else noise(12)
    for k in range(5, 32) if quiet else ():
        x[round(.37 * k * RATE):][:160] += (12000 * np.sin(np.arange(160) / 1.3) * np.hanning(160)).astype(int)
    two = Two(x.astype(np.int16), still=[(6, still)]).run()
    places, off, late = two.heard()
    first = int(np.argmax(late < .2))
    assert whole(places, first) and np.abs(off[first:]).max() < 1e-3 and late[-1] < .16 and late[first:].max() < still + .45


def test_after_an_outage_all_there_is_is_heard_in_order_and_soon_by_the_quick_way_again():
    places, off, late = Two(noise(16), still=[(6, 2.4)]).run().heard()
    first = int(np.argmax(late < .2))
    assert (np.diff(places[first:]) >= FRAME).all() and np.diff(places[first:]).max() < 1.2 * RATE
    assert np.abs(off[places > 9.5 * RATE]).max() < 1e-3 and late[places > 9.5 * RATE].max() < .16


def test_without_a_quick_way_the_conversations_frames_are_heard_as_they_come_also_when_it_dates_them_wrongly():
    two = Two(noise(12), still=[(6, .72)]).run(quick=lambda t: False)
    assert len(two.told) == len(two.slow) and whole(two.heard()[0])


def test_a_quick_way_that_loses_every_fifth_frame_is_not_worth_having():
    two = Two(noise(12)).run(quick=lambda t: t < 5 or round(t * 50) % 5)
    places, _, late = two.heard()
    first = int(np.argmax(late < .2))
    assert whole(places, first) and two.ways == ["quick", "ordinary"] and np.median(late[places > 6 * RATE]) > .2


def test_the_same_click_again_and_again_misleads_nobody():
    """A drum machine, or a ringing phone. Everything but the noise around it is the same each time."""
    x = noise(12, level=20).astype(int)
    for k in range(5, 70):
        x[round(.17 * k * RATE):][:160] += (12000 * np.sin(np.arange(160) / 1.3) * np.hanning(160)).astype(int)
    places, off, late = Two(x.astype(np.int16)).run(quick=lambda t: not (6 < t < 6.4 or 8 < t < 8.1)).heard()
    first = int(np.argmax(late < .2))
    assert whole(places, first) and np.abs(off[first:]).max() < 1e-3


def test_what_comes_by_neither_way_is_passed_over():
    gone = lambda t: not 6 < t < 6.3  # noqa: E731
    places, _, late = Two(noise(10)).run(quick=gone, slow=gone).heard()
    first = int(np.argmax(late < .2))
    step = np.diff(places[first:])
    assert (step >= FRAME).all() and (step != FRAME).sum() == 1 and .3 * RATE <= step.max() < .35 * RATE and late[-1] < .16


def test_nothing_is_heard_while_loopy_sleeps_and_nothing_old_when_it_wakes():
    two = Two(noise(14)).run(asleep=[(6, 9)])
    places, _, late = two.heard()
    when = np.array([now for *_, now in two.told]) - Two.BEGAN
    assert not ((when > 6 + BodySound.AWAKE_S) & (when < 9)).any()
    after = places[when >= 9]
    assert after[0] > (9 - .2) * RATE and whole(after) and late[when >= 9].max() < .18 and when[when >= 9][0] < 9.05


def test_a_robot_that_counts_from_somewhere_else_is_followed():
    two = Two(noise(12)).run(move=-3_000_000)
    places, off, late = two.heard()
    first, again = int(np.argmax(late < .2)), int(np.argmax(places >= 6.5 * RATE))
    assert (np.diff(places[first:]) > 0).all() and np.diff(places[first:]).max() < 2 * FRAME and late[-1] < .16 and whole(places, again)


def test_silence_has_no_place_and_a_hum_has_a_likely_one():
    x = noise(12)
    x[:6 * RATE] = 0
    two = Two(x).run()
    assert len(two.told) > 590 and two.sound.way == "quick" and max(np.diff([now for *_, now in two.told])) < .06
    hum = (1000 * np.sin(2 * np.pi * 100 * np.arange(12 * RATE) / RATE) + noise(12, level=5)).astype(np.int16)
    two = Two(hum).run(quick=lambda t: not 8 < t < 8.3)
    assert abs(len(two.told) - 598) < 4 and two.sound.way == "quick" and np.abs(np.diff(np.concatenate([pcm for pcm, *_ in two.told[60:]]).astype(int))).max() < 100


def test_one_that_cannot_take_sound_leaves_the_others_theirs_and_a_mistake_here_leaves_all_of_them_the_conversations(monkeypatch):
    two = Two(noise(8))
    two.sound.hearers = dict(words=lambda *_: 1 / 0, **two.sound.hearers)
    two.run()
    assert [*two.sound.hearers] == ["ears"] and len(two.told) > 380
    two = Two(noise(8))
    monkeypatch.setattr(two.sound, "_find", lambda at: 1 / 0)
    two.run()
    assert len(two.told) == len(two.slow) and two.sound.way == "ordinary" and "ZeroDivisionError" in two.sound.status()["why"]
    assert two.told[-1][1] == pytest.approx(Two.BEGAN + two.slow[-1][1] / RATE + .337 - MIC_LATE_S + QUICK_LATE_S)


MOUTH = .307  # how long after the time that the SDK gives Loopy's speaker plays


@needs_nets
@pytest.mark.parametrize("quick", [lambda t: True, lambda t: t < 6.0, lambda t: t < 6.12, lambda t: False, lambda t: not (5.9 < t < 6.3 or 7.5 < t < 7.6)],
                         ids=["quick", "breaks off before a bang", "breaks off within it", "never there", "loses some"])
def test_the_ears_hear_every_bang_once_and_never_loopy_itself_whichever_way_they_hear(quick):
    """Loopy talks from 4.5 s to 9 s, and is back at the microphone 26 dB quieter. Two doors slam meanwhile and one before."""
    own = add(np.zeros(12 * RATE), talk(4.5), 4.5)
    x = add(hiss(12, -60), .05 * own, MOUTH)
    for at in (3., 6.05, 8.):
        add(x, bang(int(at)), at)
    two, seen, voices = Two(x.clip(-32767, 32767).astype(np.int16)), [], []
    ears = RoomEars(NETS, late_s=QUICK_LATE_S, loop_s=QUICK_LOOP_S)
    ears.process = Inline(ears)

    def hear(pcm, at):
        ears.hear(pcm, at)
        seen.extend(ears.heard(at))
        voices.extend(filter(None, [ears.voice]))

    two.sound.hearers = dict(ears=hear)
    two.run(quick=quick, also=[(i * .02 - .4, lambda i=i: ears.played(own[i * FRAME:(i + 1) * FRAME] / 32767, Two.BEGAN + i * .02, RATE)) for i in range(600)])
    assert [round(e.at - Two.BEGAN, 1) for e in seen if e.kind == "bang"] == pytest.approx([3., 6., 8.], abs=.11)
    assert {e.kind for e in seen} <= {"bang", "silence"} and not voices


# ----- the quick way that never starts, breaks off and comes back -----------------------------------


class Tap:
    """What ``BodySound`` opens. The first two fail, the third breaks off."""

    made = []

    def __init__(self, pipeline, hear):
        self.pipeline, self.hear, self.fault, self.closed = pipeline, hear, None, False
        self.made.append(self)
        if len(self.made) == 1:
            raise RuntimeError("no sound arrives from a robot")

    def close(self):
        self.closed = True


async def test_it_is_opened_beside_play_and_again_when_it_breaks_off(caplog, monkeypatch):
    monkeypatch.setattr(Tap, "made", [])
    pause = asyncio.sleep
    monkeypatch.setattr("loopy.devices.quick_media.asyncio.sleep", lambda s: pause(min(s, .02)))
    sound = BodySound(lambda: "the pipeline", tap=Tap)
    sound.SILENT_S = .3
    with caplog.at_level(logging.WARNING):
        await sound.start()
        assert not Tap.made and sound.status()["way"] == "ordinary" and "not started" in sound.status()["why"]
        async with asyncio.timeout(5):
            while len(Tap.made) < 2:
                await pause(.01)
            Tap.made[1].fault = "ValueError: something"
            while len(Tap.made) < 3:  # nobody brings this one any sound
                await pause(.01)
            assert Tap.made[1].closed and Tap.made[2].pipeline == "the pipeline"
            while len(Tap.made) < 4:
                await pause(.01)
        await sound.close()
    assert all(tap.closed for tap in Tap.made[1:]) and len(caplog.records) == 1 and "no sound arrives from a robot" in caplog.text


# ----- recorded packets, through the elements that Play has -----------------------------------------


NEEDED = "rtpjitterbuffer rtpopuspay rtpopusdepay opusenc opusdec appsrc appsink audioconvert audioresample".split()


def recorded(x):
    """What the robot would send for this sound: (packets, their caps). It repeats the gist of each in the next."""
    from scipy.signal import resample_poly

    Gst = gst(*NEEDED)
    pipe = Gst.parse_launch("appsrc name=mic format=time caps=audio/x-raw,format=S16LE,rate=48000,channels=1,layout=interleaved ! audioconvert "
                            "! opusenc frame-size=20 inband-fec=true packet-loss-percentage=20 ! rtpopuspay pt=96 ! appsink name=out sync=false")
    pipe.set_state(Gst.State.PLAYING)
    buffer = Gst.Buffer.new_wrapped(np.clip(resample_poly(x.astype(float), 3, 1), -32767, 32767).astype("<i2").tobytes())
    buffer.pts, buffer.duration = 0, len(x) * Gst.SECOND // RATE
    pipe.get_by_name("mic").emit("push-buffer", buffer)
    pipe.get_by_name("mic").emit("end-of-stream")
    packets, caps = [], None
    while (sample := pipe.get_by_name("out").emit("pull-sample")) is not None:
        packet, caps = sample.get_buffer(), sample.get_caps()
        packets.append(packet.extract_dup(0, packet.get_size()))
    pipe.set_state(Gst.State.NULL)
    return packets, caps


class Link:
    """These packets on their way to Play's own microphone reader, behind a jitter buffer like the SDK's."""

    def __init__(self, packets, caps, waits=lambda k: 0.):
        """``waits`` says how much longer than .01 s each packet takes, or None if it is lost."""
        self.Gst, self.packets, self.waits = gst(*NEEDED), packets, waits
        self.pipe = self.Gst.parse_launch(
            "appsrc name=net is-live=true format=time do-timestamp=true ! rtpjitterbuffer latency=200 ! rtpopusdepay ! opusdec plc=true use-inband-fec=true "
            "! audioconvert ! audioresample ! appsink name=mic drop=true max-buffers=500 caps=audio/x-raw,format=F32LE,rate=16000,channels=2,layout=interleaved")
        self.pipe.get_by_name("net").set_property("caps", caps)
        self.conversation, self.over = [], threading.Event()
        media = SimpleNamespace(get_input_audio_samplerate=lambda: RATE, get_output_audio_samplerate=lambda: RATE,
                                audio=SimpleNamespace(_appsink_audio=self.pipe.get_by_name("mic"), _pipeline_record=self.pipe))
        self.bridge = AudioBridge(media, SimpleNamespace(energy=0.))
        self.listener = lambda *_: None
        self.bridge.capture_listener = self._captured

    def _captured(self, pcm, at, _sequence):
        self.conversation.append((pcm, at))
        self.listener(pcm, at)

    def _carry(self):
        for due, k in sorted((k * .02 + .01 + wait, k) for k in range(len(self.packets)) if (wait := self.waits(k)) is not None):
            if self.over.wait(max(0., self.began + due - time.monotonic())):
                return
            self.pipe.get_by_name("net").emit("push-buffer", self.Gst.Buffer.new_wrapped(self.packets[k]))

    async def play(self, during=None):
        self.pipe.set_state(self.Gst.State.PLAYING)
        self.began = time.monotonic()
        carrying, capturing = asyncio.create_task(asyncio.to_thread(self._carry)), asyncio.create_task(self.bridge.capture())
        try:
            await (during or asyncio.sleep(0))
            await carrying
            await asyncio.sleep(.35)
        finally:
            self.over.set()
            capturing.cancel()
            await asyncio.gather(carrying, capturing, return_exceptions=True)
            self.pipe.set_state(self.Gst.State.NULL)


def clicks(seconds, at):
    x = noise(seconds, level=30).astype(float)
    for t in at:
        x[round(t * RATE):round(t * RATE) + 160] += 12000 * np.sin(np.arange(160) / 1.3) * np.hanning(160)
    return x


def loud(frames):
    """When each click in these (pcm, stamp) is said to have been."""
    x, at = np.concatenate([np.frombuffer(pcm, "<i2") for pcm, _ in frames]).astype(float), np.repeat([at for _, at in frames], FRAME)
    there = np.flatnonzero(np.abs(x) > 4000)
    there = there[np.diff(there, prepend=-RATE) > 800]
    return at[there] + there % FRAME / RATE


CLICKS = 2.5, 3.1, 3.9, 4.4, 5.2, 5.8


def both(packets, caps, waits):
    """These packets once with the body's ears and once without them."""
    out = SimpleNamespace(heard=[], status=None)

    async def with_ears():
        link = Link(packets, caps, waits)
        sound = BodySound(lambda: link.pipe)
        sound.hearers["ears"] = lambda pcm, at: out.heard.append((pcm, at, time.monotonic()))
        link.listener = sound.ordinary

        async def begin():
            await asyncio.sleep(.5)
            await sound.start()

        await link.play(begin())
        out.status = sound.status()
        await sound.close()
        return link

    out.link = asyncio.run(with_ears())
    out.alone = Link(packets, caps, waits)
    asyncio.run(out.alone.play())
    return out


@pytest.fixture(scope="module")
def session():
    """Six seconds with clicks, once with the body's ears and once without them. Between 4.3 and 4.5 s four packets in a row are lost on the quick way, which waits for none."""
    packets, caps = recorded(clicks(6.6, CLICKS))
    rng = np.random.default_rng(1)
    waits = [float(w) for w in np.where(rng.random(len(packets)) < .04, .05, rng.uniform(0, .015, len(packets)))]
    for k in range(217, 221):
        waits[k] = .12  # late, and overtaken by the next
    waits[150] = None  # one is lost
    return both(packets, caps, waits.__getitem__)


def test_the_conversation_gets_the_same_bits_with_and_without_the_bodys_ears(session):
    here, there = (b"".join(pcm for pcm, _ in link.conversation) for link in (session.link, session.alone))
    much = min(len(here), len(there))
    assert much > 6 * 2 * RATE and here[:much] == there[:much]
    assert session.link.bridge.capture_ingress.discontinuities == session.alone.bridge.capture_ingress.discontinuities


def test_the_body_hears_the_packets_well_before_the_conversation_and_each_click_once(session):
    began = session.link.began
    said, told = loud(session.link.conversation), loud([(pcm, at) for pcm, at, _ in session.heard])
    assert len(said) == len(told) == len(CLICKS)
    x = np.concatenate([np.frombuffer(pcm, "<i2") for pcm, *_ in session.heard]).astype(float)
    known = np.repeat([now for *_, now in session.heard], FRAME)[np.flatnonzero(np.abs(x) > 4000)]
    waits = np.array([known[known > began + t].min() - began - t for t in CLICKS])
    status = session.status
    apart = (status["conversation_late_ms"]["p50"] - status["late_ms"]["p50"]) / 1000
    assert apart > .15 and (np.delete(waits, 3) < .15).all() and waits[3] == pytest.approx(waits[0] + apart, abs=.06), waits  # the fourth had to come from the conversation
    assert np.ptp(told - np.array(CLICKS)) < .012  # and each is dated the same
    assert status["way"] == "quick" and status["falls"] == 0 and status["hearers"] == ["ears"]


def test_every_sound_is_heard_once_when_the_network_stands_still_and_the_conversation_still_gets_the_same_bits():
    """For .72 s, as on 25 December. The jitter buffer then begins anew and the conversation dates the next second of sound up to .7 s too late."""
    at = 2.2, 2.55, 3.1, 3.35, 3.62, 3.9, 4.6
    out = both(*recorded(clicks(5.5, at)), lambda k: 3.72 - k * .02 if 3 <= k * .02 < 3.72 else 0.)
    here, there = (b"".join(pcm for pcm, _ in link.conversation) for link in (out.link, out.alone))
    much = min(len(here), len(there))
    assert much > 5 * 2 * RATE and here[:much] == there[:much]
    told = loud([(pcm, stamp) for pcm, stamp, _ in out.heard]) - out.link.began - np.array(at)
    assert np.ptp(told) < .012 and out.status["way"] == "quick" and out.status["falls"] == 0
    assert np.ptp(loud(out.link.conversation) - out.link.began - np.array(at)) > .3


def test_a_probe_that_fails_is_told_of_and_the_conversation_goes_on(monkeypatch):
    packets, caps = recorded(clicks(3, ()))
    link, heard = Link(packets, caps), []

    async def during():
        await asyncio.sleep(.5)
        tap = QuickSound(link.pipe, lambda *frame: heard.append(frame))
        await asyncio.sleep(.5)
        places = [place for *_, place in heard]
        assert tap.fault is None and len(heard) > 15 and (np.diff(places) == FRAME).all() and all(len(pcm) == 2 * FRAME for pcm, *_ in heard)
        tap.count += 1000 * 960
        await asyncio.sleep(.3)
        assert "counts anew" in tap.fault
        before = len(link.conversation)
        await asyncio.sleep(.3)
        assert len(link.conversation) > before + 10
        tap.close()
        tap.close()

    asyncio.run(link.play(during()))
    assert len(link.conversation) > 120


def test_a_lost_packet_is_made_up_for_from_the_next_and_two_leave_a_hole():
    packets, caps = recorded(sum(3000 / k * np.sin(2 * np.pi * 130 * k * np.arange(4 * RATE) / RATE) for k in range(1, 12)) + noise(4, level=60))
    base = struct.unpack(">4xI", packets[60][:8])[0] // 3

    def through(lost):
        link, heard = Link(packets, caps, lambda k: None if k in lost else 0.), []

        async def during():
            await asyncio.sleep(.5)
            tap = QuickSound(link.pipe, lambda *frame: heard.append(frame))
            await asyncio.sleep(2.8)
            assert tap.fault is None
            tap.close()

        asyncio.run(link.play(during()))
        return {place - base: np.frombuffer(pcm, "<i2").astype(float) for pcm, _, place in heard}

    all_, some = through(()), through((60, 100, 101))
    missing = sorted(set(all_) - set(some))
    assert missing == [40 * FRAME, 41 * FRAME]
    alike = {place: float(x @ all_[place] / np.sqrt((x @ x) * (all_[place] @ all_[place]))) for place, x in some.items() if place in all_}
    loud = [np.sqrt(np.mean(x[0] ** 2)) for x in (some, all_)]
    assert .5 < loud[0] / loud[1] < 1.5 and np.median([*alike.values()]) > .999 and np.percentile([*alike.values()], 5) > .99


# ----- pictures -----------------------------------------------------------------------------------


def test_pictures_come_through_as_soon_as_they_are_whole():
    Gst = gst("rtpjitterbuffer", "rtpvp8pay", "rtpvp8depay", "vp8enc", "vp8dec", "netsim")
    pipe = Gst.parse_launch(
        "appsrc name=cam is-live=true format=time do-timestamp=true caps=video/x-raw,format=I420,width=160,height=96,framerate=30/1 "
        "! vp8enc deadline=1 ! rtpvp8pay pt=97 ! netsim min-delay=2 max-delay=25 ! rtpjitterbuffer latency=200 ! rtpvp8depay ! vp8dec "
        "! appsink name=out drop=true max-buffers=1 emit-signals=true")
    out, cam, seen = pipe.get_by_name("out"), pipe.get_by_name("cam"), []

    def arrived(sink):
        buffer = sink.emit("pull-sample").get_buffer()
        seen.append((time.monotonic(), buffer.extract_dup(0, 1)[0]))
        return Gst.FlowReturn.OK

    out.connect("new-sample", arrived)
    pipe.set_state(Gst.State.PLAYING)
    begin, white = time.monotonic(), {}
    try:
        for k in range(150):
            bright = k in range(40, 50) or k in range(100, 110)
            if bright and not (k - 1 in range(40, 50) or k - 1 in range(100, 110)):
                white[k] = time.monotonic()
            cam.emit("push-buffer", Gst.Buffer.new_wrapped(bytes([235 if bright else 16]) * (160 * 96) + bytes([128]) * (160 * 96 // 2)))
            if k == 70:
                assert quicken_pictures(pipe, out) == 1
            time.sleep(max(0., begin + (k + 1) / 30 - time.monotonic()))
        waits = [next(t for t, y in seen if t > at and y > 150) - at for at in white.values()]
        assert waits[1] < .12 < .19 < waits[0], waits
    finally:
        pipe.set_state(Gst.State.NULL)


def test_of_two_streams_of_sound_the_newer_is_heard():
    """A robot that begins to send anew gets a jitter buffer of its own, and the old one stays and is silent."""
    Gst = gst("rtpjitterbuffer")
    caps = "application/x-rtp,media=audio,clock-rate=48000,encoding-name=OPUS,payload=96"
    pipe = Gst.parse_launch(" ".join(f"appsrc name={name} caps={caps} format=time do-timestamp=true ! rtpjitterbuffer name={name}-buffer ! appsink async=false" for name in ("old", "new")))
    pipe.set_state(Gst.State.PLAYING)
    try:
        for name in ("old", "new"):
            pipe.get_by_name(name).emit("push-buffer", Gst.Buffer.new_wrapped(struct.pack(">BBHII", 128, 96, 1, 0, 1) + b"x"))
        until = time.monotonic() + 3
        while len(jitter_buffers(pipe, "audio")) < 2 and time.monotonic() < until:
            time.sleep(.01)
        tap = QuickSound(pipe, lambda *_: None)
        assert tap.tapped.get_parent_element().get_name() == "new-buffer"
        tap.close()
    finally:
        pipe.set_state(Gst.State.NULL)


def test_nothing_is_touched_when_nothing_arrives():
    Gst = gst("rtpjitterbuffer")
    pipe = Gst.parse_launch("appsrc name=a ! rtpjitterbuffer latency=200 ! appsink name=out")
    assert quicken_pictures(pipe, pipe.get_by_name("out")) == 0 and pipe.get_by_name("out").get_property("sync")
    assert not jitter_buffers(pipe, "audio")
    with pytest.raises(RuntimeError, match="no sound"):
        QuickSound(pipe, lambda *_: None)
