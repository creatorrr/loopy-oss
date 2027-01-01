"""SDK media adapters; kept separate from robot motion and voice policy."""

import asyncio
import logging
import time
from collections import deque

import numpy as np

LOG = logging.getLogger("loopy.media")
MAX_SCHEDULED_AHEAD_MS = 2500
PLAYBACK_QUEUE_NS = 3_000_000_000  # Retain the accepted horizon plus margin.


class PlaybackRevoked(Exception):
    """An obsolete generation must not enter the speaker, even after a wait."""


class SpeakerBacklog(RuntimeError):
    def __init__(self, lead, duration, limit):
        self.lead, self.duration, self.limit = lead, duration, limit
        super().__init__(
            f"Speaker backlog exceeds the {limit / 1e9:g}-second scheduling budget "
            f"(lead={lead / 1e6:.1f}ms, buffer={duration / 1e6:.1f}ms)"
        )


async def wait_speaker_stream(audio, *, timeout=8, sample_period=1):
    """Require paced RTP output before speech, not just SDK construction flags.

    The pinned sender emits one Opus packet per 10 ms, including silence. A
    constructed send chain can stall, then release historical audio in a burst.
    Two consecutive paced windows reject both conditions. This is a local
    transport check; it cannot establish that the robot speaker is audible.
    """
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    pay = audio._pipeline_record.get_by_name("send_rtppay")
    encoder = audio._pipeline_record.get_by_name("send_opusenc")
    if pay is None or encoder is None:
        raise RuntimeError("Speaker RTP sender is unavailable")
    if int(encoder.get_property("frame-size")) != 10:
        raise RuntimeError("Speaker readiness requires the pinned 10 ms Opus frames")
    pad = pay.get_static_pad("src")
    packets = 0
    arrivals = deque(maxlen=1024)

    def count_packet(_pad, _info):
        nonlocal packets
        packets += 1
        arrivals.append(time.monotonic())
        return Gst.PadProbeReturn.OK

    probe = pad.add_probe(Gst.PadProbeType.BUFFER, count_packet)
    stable = 0
    rate = 0.0
    try:
        async with asyncio.timeout(timeout):
            previous, started = packets, time.monotonic()
            while stable < 2:
                await asyncio.sleep(sample_period)
                current, now = packets, time.monotonic()
                rate = (current - previous) / (now - started)
                window = [
                    started,
                    *(t for t in tuple(arrivals) if started < t <= now),
                    now,
                ]
                longest_gap = max(
                    b - a for a, b in zip(window, window[1:], strict=False)
                )
                stable = stable + 1 if 70 <= rate <= 130 and longest_gap <= 0.25 else 0
                previous, started = current, now
        return rate
    except TimeoutError as exc:
        raise RuntimeError(
            f"Speaker stream did not become steady ({rate:.0f} packets/s); "
            "reconnect before starting conversation"
        ) from exc
    finally:
        pad.remove_probe(probe)


def configure_receive_audio(audio):
    """Allow Wi-Fi jitter and recover missing Opus frames in SDK 1.10.

    The SDK selects 10 ms latency, less than the observed LAN jitter. Buffers
    declared lost there never reach our application queue/drop counters.
    """
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    audio._webrtcbin.set_property("latency", 200)
    decoder = None
    # At media readiness these elements already exist. Set existing jitter
    # buffers as well as the bin default, which governs any later streams.
    elements = audio._pipeline_record.iterate_recurse()
    while True:
        status, element = elements.next()
        if status == Gst.IteratorResult.RESYNC:
            elements.resync()
            continue
        if status == Gst.IteratorResult.DONE:
            break
        if status != Gst.IteratorResult.OK:
            raise RuntimeError("Could not inspect robot audio pipeline")
        factory = element.get_factory()
        kind = factory.get_name() if factory is not None else ""
        if kind in ("rtpbin", "rtpjitterbuffer") and element.find_property("max-ts-offset-adjustment"):
            # Let RTCP clock corrections converge over successive packets.
            # An instantaneous offset can make consecutive 20 ms microphone
            # frames jump back in time or simulate a large capture hole.
            # RTP loss, discontinuity flags and sequence gaps still propagate.
            element.set_property("max-ts-offset-adjustment", 2 * Gst.MSECOND)
        if kind == "rtpjitterbuffer":
            element.set_property("latency", 200)
        elif kind == "opusdec":
            element.set_property("plc", True)
            element.set_property("use-inband-fec", True)
            decoder = element
    audio._pipeline_record.recalculate_latency()
    if decoder is None:
        raise RuntimeError("Robot microphone Opus decoder is unavailable")
    return decoder


LEAD_GROWS_MS, LEAD_MOST_MS = 200, 800  # by so much after a gap in a word, up to a reserve that had no such gap in trials


class BufferedPlayback:
    """Timestamp every PCM buffer ahead of the live mixer's playback cursor.

    SDK 1.10 anchors a cue at 'now' and leaves following buffers untimestamped.
    Its continuously running silence mixer can reach those samples before a
    delayed network packet arrives. Queue capacity alone doesn't prevent that.
    The pipeline clock still paces playback; there is no Python audio timer.
    """

    def __init__(self, media, lead_ms=400, max_ahead_ms=MAX_SCHEDULED_AHEAD_MS):
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        self.gst = Gst
        self.appsrc = media.audio._appsrc
        self.rate = media.get_output_audio_samplerate()
        self.channels = media.get_output_channels()
        self.lead_ns = int(lead_ms * 1_000_000)
        self.max_ahead_ns = int(max_ahead_ms * 1_000_000)
        if not 0 < self.lead_ns < self.max_ahead_ns:
            raise ValueError("Playback reserve must fit inside its scheduling budget")
        if hasattr(self.appsrc, "get_property"):
            if not self.max_ahead_ns < self.appsrc.get_property("max-time"):
                raise RuntimeError("Speaker queue must exceed its scheduling budget")
        self.max_scheduled_ahead_ns = 0
        self.next_pts = None
        self.reserve_ns = self.lead_ns  # what the last buffer was given with
        self.rebuffers = 0
        self.max_late_ns = 0
        self.min_lead_ns = None
        self.speech_rebuffers = 0
        self.previous_peak = 0.0
        self.silence_ns = 0
        self.silence_refills = 0
        self.capacity_waits = 0
        self.max_capacity_wait_s = 0.0
        self.blocked_lead_ns = self.blocked_duration_ns = 0

    def ahead(self, reserve_s=None):
        """Seconds until a buffer given now, with so much in reserve, would be heard."""
        now = self.appsrc.get_current_running_time()
        reserve = self.lead_ns if reserve_s is None else int(reserve_s * 1e9)
        if self.next_pts is None or self.next_pts < now or reserve > self.reserve_ns:
            return max((self.next_pts or 0) - now, reserve) / 1e9
        return (self.next_pts - now) / 1e9

    async def push_when_ready(self, mono, *, timeout=1.0, valid=None, reserve_s=None):
        """Wait only for capacity, consulting the media clock on every retry.

        Keep the same resampled buffer until admitted. A stalled clock remains
        fatal; this neither adds a playback timer nor extends the audio horizon.
        """
        started = None
        blocked = None
        try:
            async with asyncio.timeout(timeout):
                while True:
                    if valid is not None and not valid():
                        raise PlaybackRevoked
                    try:
                        return self.push(mono, reserve_s)
                    except SpeakerBacklog as exc:
                        blocked = exc
                        if started is None:
                            started = time.monotonic()
                            self.capacity_waits += 1
                        self.blocked_lead_ns = exc.lead
                        self.blocked_duration_ns = exc.duration
                        wait_s = (exc.lead + exc.duration - exc.limit) / 1e9
                        await asyncio.sleep(min(wait_s, 0.05))
        except TimeoutError as exc:
            raise RuntimeError(
                f"Speaker capacity did not recover within {timeout:g}s: {blocked}"
            ) from exc
        finally:
            if started is not None:
                self.max_capacity_wait_s = max(
                    self.max_capacity_wait_s, time.monotonic() - started
                )

    def push(self, mono, reserve_s=None):
        """``reserve_s`` is less for a sound of the app's own, which no network can delay and which has to end at once when it is cut."""
        reserve = self.lead_ns if reserve_s is None else int(reserve_s * 1e9)
        peak = float(np.max(np.abs(mono)))
        duration = len(mono) * self.gst.SECOND // self.rate
        silence_ns = self.silence_ns + duration if peak < 0.002 else 0
        now = self.appsrc.get_current_running_time()
        if now == self.gst.CLOCK_TIME_NONE:
            raise RuntimeError("Speaker media clock is unavailable")
        new_cue = self.next_pts is None or self.next_pts < now
        next_pts = self.next_pts
        refill = False
        ran_dry = next_pts is not None and new_cue and self.previous_peak > 0.01 and peak > 0.01
        if ran_dry and reserve_s is None:  # in the middle of a word, so there is too little of it for this network
            reserve = max(reserve, min(reserve + LEAD_GROWS_MS * 1_000_000, LEAD_MOST_MS * 1_000_000))
        if new_cue:
            next_pts = now + reserve
        elif reserve > self.reserve_ns:  # speech after such a sound gets all of its own again
            next_pts, new_cue = max(next_pts, now + reserve), True
        elif (
            silence_ns >= 200_000_000
            and next_pts < now + reserve - 20_000_000
        ):
            # Live sends silence continuously. Its timing can consume the
            # initial reserve before the next utterance begins. Add only quiet
            # time here so speech starts with a replenished reserve; never move
            # the timeline backwards or skip speech samples.
            next_pts = now + reserve
            refill = True
            new_cue = True
        lead = next_pts - now
        if lead + duration > self.max_ahead_ns:
            # Re-anchoring after an underrun plus returning network backlog can
            # leave audio seconds ahead. It must fit inside BOTH SDK queues;
            # otherwise their drop-oldest policy evicts every buffer before due.
            raise SpeakerBacklog(lead, duration, self.max_ahead_ns)
        data = np.repeat(mono[:, None], self.channels, axis=1)
        buf = self.gst.Buffer.new_wrapped(data.astype(np.float32).tobytes())
        buf.pts = buf.dts = next_pts
        buf.duration = duration
        if new_cue:
            buf.set_flags(self.gst.BufferFlags.DISCONT)
        result = self.appsrc.emit("push-buffer", buf)
        if result != self.gst.FlowReturn.OK:
            raise RuntimeError(f"Speaker rejected audio: {result.value_nick}")
        # Commit scheduling and expression-related state exactly once, only
        # after admission. Capacity retries must not count quiet audio twice.
        if self.next_pts is not None and self.next_pts < now:
            self.rebuffers += 1
            self.max_late_ns = max(self.max_late_ns, now - self.next_pts)
            self.speech_rebuffers += int(ran_dry)
        if reserve_s is None and reserve > self.lead_ns:
            LOG.info("The voice ran dry in the middle of a word, so %d ms of it are kept ahead from now on", reserve // 1_000_000)
            self.lead_ns = reserve
        self.silence_refills += int(refill)
        self.silence_ns = silence_ns
        self.max_scheduled_ahead_ns = max(self.max_scheduled_ahead_ns, lead + duration)
        self.min_lead_ns = (
            lead if self.min_lead_ns is None else min(self.min_lead_ns, lead)
        )
        self.next_pts = next_pts + buf.duration
        self.reserve_ns = reserve
        self.previous_peak = peak
        # Duration, not PTS origin: monotonic and Gst clocks may slew apart.
        return lead / self.gst.SECOND

    def stats(self):
        now = self.appsrc.get_current_running_time()
        return {
            "playback_rebuffers": self.rebuffers,
            "speech_rebuffers": self.speech_rebuffers,
            "playback_reserve_ms": self.lead_ns // 1_000_000,
            "silence_refills": self.silence_refills,
            "playback_capacity_waits": self.capacity_waits,
            "playback_max_capacity_wait_ms": round(self.max_capacity_wait_s * 1000, 1),
            "playback_blocked_lead_ms": round(self.blocked_lead_ns / 1e6, 1),
            "playback_blocked_buffer_ms": round(self.blocked_duration_ns / 1e6, 1),
            "playback_current_lead_ms": (
                round(max(0, self.next_pts - now) / 1_000_000, 1)
                if self.next_pts is not None and now != self.gst.CLOCK_TIME_NONE
                else None
            ),
            "playback_max_lead_ms": round(self.max_scheduled_ahead_ns / 1_000_000, 1),
            "playback_max_late_ms": round(self.max_late_ns / 1_000_000, 1),
            "playback_min_lead_ms": (
                round(self.min_lead_ns / 1_000_000, 1)
                if self.min_lead_ns is not None
                else None
            ),
        }


def install_steady_clock(pipeline):
    """Use an unslewed media clock without touching the OS or other pipelines.

    This WSL host's adjusted monotonic clock can run ~8% slow while correcting
    system time. Audio hardware and RTP sample clocks keep running at real speed.
    Preserve the current clock origin so switching a running pipeline does not
    jump its timestamps, then advance using CLOCK_MONOTONIC_RAW on Linux.
    """
    import gi

    gi.require_version("Gst", "1.0")
    gi.require_version("GstAudio", "1.0")
    from gi.repository import Gst, GstAudio

    if hasattr(time, "CLOCK_MONOTONIC_RAW"):

        def raw_ns():
            return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    else:
        raw_ns = time.monotonic_ns

    previous = pipeline.get_clock() or Gst.SystemClock.obtain()
    origin = previous.get_time()
    raw_origin = raw_ns()
    clock = GstAudio.AudioClock.new(
        "reachy-steady-media",
        lambda *_: origin + raw_ns() - raw_origin,
        None,
    )
    pipeline.use_clock(clock)
    if not pipeline.set_clock(clock):
        raise RuntimeError("Could not install Reachy's steady media clock")
    return clock
