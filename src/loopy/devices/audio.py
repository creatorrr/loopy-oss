"""Robot audio bridge with bounded capture and playback jitter queues."""

import asyncio
import logging
import math
import time
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
import soxr

from loopy.devices.media import BufferedPlayback, PlaybackRevoked
from loopy.runtime.runtime import Effect

RATE = 24000
CAPTURE_RATE = 16000
SAMPLES = 480
FRAME_BYTES = SAMPLES * 2
OUTPUT_FRAMES = 25  # 500 ms capacity for bursty network delivery; not a fixed delay
SOUND_RESERVE_S = .15  # a sound of the app's own is given to the speaker so much ahead. No network holds it up, and so little of it goes on after a stop


@dataclass(frozen=True, slots=True)
class PCMFrame:
    pcm: bytes
    generation: int
    effect: Effect | None = None
    utterance: str = ""
    sound_serial: int | None = None


@dataclass(frozen=True, slots=True)
class CaptureFrame:
    pcm: bytes
    captured_at: float
    sequence: int


@dataclass(frozen=True, slots=True)
class MicrophonePacket:
    samples: np.ndarray
    source_at: float | None = None
    discontinuity: bool = False


def read_microphone(media):
    """One appsink reader, preserving timestamps discarded by the SDK helper."""
    sink = getattr(getattr(media, "audio", None), "_appsink_audio", None)
    if sink is None:
        samples = media.get_audio_sample()
        return None if samples is None else MicrophonePacket(samples)
    from gi.repository import Gst

    sample = sink.try_pull_sample(20_000_000)
    if sample is None:
        return None
    buffer = sample.get_buffer()
    if buffer is None:
        return None
    samples = np.frombuffer(buffer.extract_dup(0, buffer.get_size()), dtype=np.float32).reshape(-1, 2)
    source_at = None if buffer.pts == Gst.CLOCK_TIME_NONE else buffer.pts / Gst.SECOND
    return MicrophonePacket(samples, source_at, buffer.has_flags(Gst.BufferFlags.DISCONT))


class MicrophoneIngress:
    """Normalize one SDK stream into 20 ms PCM16 frames.

    Stream timestamps distinguish transport jitter from missing audio. Without
    stream metadata, receipt timing remains the fallback. A stream gap exceeding
    80 ms or an explicit discontinuity discards partial DSP state and skips a
    sequence number. Timestamps are local estimates, not sensor exposure.
    """

    def __init__(self, input_rate, output_rate=CAPTURE_RATE, *, sequence=0):
        if input_rate <= 0 or output_rate not in (CAPTURE_RATE, RATE):
            raise ValueError("Positive input and 16 or 24 kHz output required")
        self.input_rate, self.output_rate = input_rate, output_rate
        self.frame_samples = output_rate // 50
        self.frame_bytes = self.frame_samples * 2
        self.resampler = (
            soxr.ResampleStream(input_rate, output_rate, 1, dtype="float32", quality="LQ")
            if input_rate != output_rate else None
        )
        self.sequence = sequence
        self.discontinuities = 0
        self.discontinuity_reasons = Counter()
        self.last_discontinuity = None
        self._pending = b""
        self._last_received = self._last_frame_at = None
        self._source_start = self._source_end = self._source_offset = None

    def reset(self, reason="reset", *, at=None, source_at=None, duration=0):
        """Preserve monotonic sequence; mark lost continuity, never flush a tail."""
        # A backwards stream clock and a hole in the timeline both break
        # continuity. Neither proves that any audio packets were dropped.
        backwards = (reason == "source_gap" and source_at is not None
                     and self._source_start is not None and source_at < self._source_start)
        self.discontinuity_reasons["source_backwards" if backwards else reason] += 1
        self.last_discontinuity = {
            "reason": reason, "at": at, "after_sequence": self.sequence,
            "source_gap_ms": (round((source_at - self._source_end) * 1000, 1)
                              if source_at is not None and self._source_end is not None else None),
            "receipt_gap_ms": (round((at - self._last_received - duration) * 1000, 1)
                               if at is not None and self._last_received is not None else None),
        }
        if self.resampler is not None:
            self.resampler.clear()
        self._pending = b""
        self._last_received = self._last_frame_at = None
        self._source_start = self._source_end = self._source_offset = None
        self.sequence += 1
        self.discontinuities += 1

    def feed(self, sample, received_at, *, source_at=None, discontinuity=False):
        data = np.asarray(sample)
        if data.ndim not in (1, 2) or (data.ndim == 2 and not data.shape[1]):
            raise ValueError("Microphone samples require mono or channel-last audio")
        if not math.isfinite(received_at):
            raise ValueError("Finite microphone receipt timestamp required")
        if source_at is not None and not math.isfinite(source_at):
            raise ValueError("Finite microphone source timestamp required")
        if not len(data):
            return ()
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768
        else:
            data = data.astype(np.float32)
        if not np.all(np.isfinite(data)):
            raise ValueError("Finite microphone samples required")
        mono = data.mean(axis=1) if data.ndim == 2 else data
        duration = len(mono) / self.input_rate
        source_changed = (self._last_received is not None
                          and (source_at is None) != (self._source_end is None))
        source_gap = (source_at is not None and self._source_end is not None
                      # Clock corrections can make consecutive buffers overlap
                      # without reordering them or losing any PCM samples.
                      and (source_at < self._source_start
                           or source_at - self._source_end > 0.08))
        receipt_gap = (source_at is None and self._last_received is not None
                       and received_at - self._last_received - duration > 0.08)
        if (discontinuity or source_changed or source_gap or receipt_gap
                or (self._last_received is not None and received_at < self._last_received)):
            reason = ("stream_flag" if discontinuity else "timestamp_source_changed" if source_changed
                      else "source_gap" if source_gap else "receipt_gap" if receipt_gap else "clock_reversed")
            self.reset(reason, at=received_at, source_at=source_at, duration=duration)
        self._last_received = received_at
        frame_end = received_at
        if source_at is not None:
            offset = received_at - source_at - duration
            # Earliest receipt bounds the clock offset. A delayed first packet
            # must not make subsequent burst packets look captured in future.
            self._source_offset = (offset if self._source_offset is None
                                   else min(offset, self._source_offset))
            self._source_start = source_at
            self._source_end = source_at + duration
            frame_end = min(received_at, self._source_offset + self._source_end)
        normalized = self.resampler.resample_chunk(mono) if self.resampler is not None else mono
        self._pending += (np.clip(normalized, -1, 1) * 32767).astype("<i2").tobytes()
        delay = self.resampler.delay() if self.resampler is not None else 0
        frames = []
        while len(self._pending) >= self.frame_bytes:
            estimated_at = frame_end - (len(self._pending) / 2 + delay) / self.output_rate
            # Packet bursts can carry old samples whose source timestamps the
            # SDK does not expose. Keep receipt estimates ordered, never future.
            if self._last_frame_at is not None:
                estimated_at = max(estimated_at, self._last_frame_at)
            self._last_frame_at = estimated_at
            self.sequence += 1
            frames.append(CaptureFrame(self._pending[:self.frame_bytes], estimated_at, self.sequence))
            self._pending = self._pending[self.frame_bytes:]
        return tuple(frames)


def voiced(mono):
    # Match Expression.hear_playback's speech envelope threshold.
    return bool(mono.size and np.sqrt(np.mean(mono * mono)) > 0.02)


def put_latest(queue, item):
    dropped = queue.full()
    if dropped:
        queue.get_nowait()
    queue.put_nowait(item)
    return int(dropped)


class AudioBridge:
    def __init__(self, media, motion, *, playback_lead_ms=400):
        self.media = media
        self.motion = motion
        self.incoming = asyncio.Queue(maxsize=10)
        self.outgoing = asyncio.Queue(maxsize=OUTPUT_FRAMES)
        self.input_rate = media.get_input_audio_samplerate()
        self.capture_ingress = None
        self.mic_decoder = None
        self.out_rate = media.get_output_audio_samplerate()
        self.play_resampler = soxr.ResampleStream(
            RATE, self.out_rate, 1, quality="HQ"
        )
        self._play_pending = deque()
        self.pending_speech_frames = 0
        self.last_voice_at = -1e9
        self.pending = b""
        self.effect_permitted = None
        self._generation = 0
        self._revoked = asyncio.Event()
        self._ready = asyncio.Event()
        self._ready.set()
        self._output_lock = asyncio.Lock()
        self._pending_puts = set()
        self._player = self._reset_task = None
        self._reset_error = None
        self._playing = False
        self._speech_effect = None
        self.capture_listener = None
        self.player_clear = None
        # Optional robot-outage policies (loopy_host, --robot-outage wait). None
        # keeps the fail-closed defaults: a 5 s stall or failed clear is fatal.
        self.stall_policy = None
        self.flush_policy = None
        self.mic_stalled = False
        self.clear_pending = False
        self.deferred_clears = 0
        self.sidecar = None
        self.sounded = -math.inf, -math.inf  # the latest stretch in which a sound of the app's own is heard, and nobody's voice
        self.sound_permitted = None
        self.sound_idle = None
        self._play_ready = asyncio.Event()
        self.utterance = ""
        self._played_utterance = ""
        self.onset_delay = 0.0
        self.playback_listener = None
        self.speech_listener = self.interrupt_listener = None
        self.room_listener = None  # (samples, audible_at, rate) of all that is played, sound effects included
        self.body_sound = None  # what the body's own ears hear by, if that is not this
        self.marked_chunk_listener = None
        self._sound_serial = None
        self._sound_admitted_serial = None
        self._sound_resampler = soxr.ResampleStream(RATE, self.out_rate, 1, quality="HQ")

        self.mic_voiced = False
        self._mic_voiced_until = 0.0
        self._speaker_voiced_until = 0.0
        self.capture_sequence = 0
        self.interruptions = 0
        self.captured = self.played = self.received = self.dropped_in = (
            self.dropped_out
        ) = 0
        self.last_capture = time.monotonic()
        self.peak = 0.0
        self.speaker_peak = 0.0
        self.nonzero_samples = 0
        self.silence_warned = False
        self.max_output_chunk = 0
        self.last_output_at = None
        self.max_packet_gap = 0.0
        self.sdk_output_overruns = 0
        self.sound_admitted_samples = 0
        self.sound_peak = 0.0
        self.playback_buffer = (
            BufferedPlayback(media, lead_ms=playback_lead_ms)
            if getattr(getattr(media, "audio", None), "_appsrc", None) is not None
            else None
        )
        pipeline = getattr(getattr(media, "audio", None), "_pipeline_record", None)
        self.sdk_send_queue = pipeline.get_by_name("send_queue") if pipeline else None
        self._overrun_handler = None
        if self.sdk_send_queue is not None:
            self._overrun_handler = self.sdk_send_queue.connect(
                "overrun", self._output_overrun
            )

    def close(self):
        if self._overrun_handler is not None:
            self.sdk_send_queue.disconnect(self._overrun_handler)
            self._overrun_handler = None

    def _output_overrun(self, _queue):
        self.sdk_output_overruns += 1

    def _valid(self, generation, effect):
        return generation == self._generation and (
            self.effect_permitted(effect) if self.effect_permitted else effect is None
        )

    async def output(self, pcm, *, effect=None):
        """Bounded PCM admission. A revoked producer returns without replaying."""
        if len(pcm) % 2:
            raise ValueError("Invalid odd-length PCM from GPT-Live")
        generation = self._generation
        await self._ready.wait()
        if self._reset_error:
            raise RuntimeError("Speaker flush failed") from self._reset_error
        async with self._output_lock:
            if not self._valid(generation, effect):
                return False
            return await self._output(pcm, generation, effect)

    async def _output(self, pcm, generation, effect):
        # A stream's partial PCM/HQ state cannot be shared across leases. The
        # adapter uses one speech Effect per generation, not per packet. Changing
        # a lease requires explicit revocation, never an implicit audio cutoff.
        if effect != self._speech_effect:
            if self._speech_effect is not None:
                return False
            self._speech_effect = effect
        now = time.monotonic()
        if self.last_output_at is not None:
            self.max_packet_gap = max(self.max_packet_gap, now - self.last_output_at)
        self.last_output_at = now
        self.received += len(pcm) // 2
        self.max_output_chunk = max(self.max_output_chunk, len(pcm) // 2)
        data = self.pending + pcm
        complete = len(data) // FRAME_BYTES * FRAME_BYTES
        frames = [data[i : i + FRAME_BYTES] for i in range(0, complete, FRAME_BYTES)]
        speech_frames = sum(
            voiced(np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768)
            for frame in frames
        )
        self.pending_speech_frames += speech_frames
        self.pending = data[complete:]
        if self.has_pending_speech:
            self.last_voice_at = now
        for frame in frames:
            # Propagate capacity pressure to the bounded WebSocket receiver.
            # Speech is never evicted to make room for a returning burst.
            if not self._valid(generation, effect):
                return False
            item = PCMFrame(frame, generation, effect, self.utterance)
            if not self.outgoing.full():
                self.outgoing.put_nowait(item)
                continue
            revoked = self._revoked
            put = asyncio.create_task(self.outgoing.put(item))
            self._pending_puts.add(put)
            stop = asyncio.create_task(revoked.wait())
            try:
                await asyncio.wait((put, stop), return_when=asyncio.FIRST_COMPLETED)
                if revoked.is_set() or not self._valid(generation, effect):
                    return False
                put.result()
            finally:
                put.cancel()
                stop.cancel()
                await asyncio.gather(put, stop, return_exceptions=True)
                self._pending_puts.discard(put)
        return self._valid(generation, effect)

    def request_interrupt(self):
        """Revoke synchronously; owned flushing survives a cancelled waiter."""
        sidecar = self.sidecar
        if sidecar is not None:
            sidecar.cancel()
        self._speaker_voiced_until = 0.0
        if self.interrupt_listener is not None:
            self.interrupt_listener()
        self._generation += 1
        self._played_utterance = self._announced_utterance = ""
        self._revoked.set()
        self._revoked = asyncio.Event()
        self._ready.clear()
        if self._player is not None:
            self._player.cancel()
        for put in self._pending_puts:
            put.cancel()
        self.motion.energy = 0
        expr = getattr(self.motion, "expression", None)
        if expr is not None:
            expr.interrupt()
            expr.clear_playback()
        if self._reset_task is None or self._reset_task.done():
            self._reset_task = asyncio.create_task(self._reset(), name="speaker-flush")
            # The reset error is retained and raised by consumers/finish_flush.
            # Retrieve it here too so asyncio never dumps a raw background traceback.
            self._reset_task.add_done_callback(lambda task: None if task.cancelled() else task.exception())
        return self._reset_task

    async def interrupt(self):
        await asyncio.shield(self.request_interrupt())

    def revoke_invalid_effects(self):
        """Cancel only revoked speech; cancelling a nod must not cut a reply."""
        if self._speech_effect is not None and not self._valid(
            self._generation, self._speech_effect
        ):
            self.request_interrupt()

    async def _reset(self):
        try:
            if self._player is not None:
                await asyncio.gather(self._player, return_exceptions=True)
            await asyncio.gather(*self._pending_puts, return_exceptions=True)
            while not self.outgoing.empty():
                self.outgoing.get_nowait()
            self.pending = b""
            self.pending_speech_frames = 0
            self._play_pending.clear()
            self.play_resampler.clear()
            self.last_voice_at = -1e9
            self._speech_effect = None
            if self.playback_buffer is not None:
                self.playback_buffer.next_pts = None
                self.playback_buffer.previous_peak = 0
                self.playback_buffer.silence_ns = 0
            try:
                await asyncio.to_thread(self.player_clear or self.media.audio.clear_player)
            except Exception as exc:
                # Local output state is already flushed. Only a robot queue that
                # could not be reached during a known outage may be deferred; it
                # is cleared again before the wake listener re-arms.
                if self.flush_policy is None or not self.flush_policy(exc):
                    raise
                self.clear_pending = True
                self.deferred_clears += 1
            else:
                self.clear_pending = False
            self.interruptions += 1
            self._reset_error = None
        except Exception as exc:
            self._reset_error = exc
            raise
        finally:
            self._ready.set()

    async def finish_flush(self):
        """The host must join an owned flush before disposing the SDK media."""
        if self._reset_task is not None:
            await asyncio.shield(self._reset_task)

    @property
    def speaker_clock(self):
        """What knows how soon a sound would be heard: the buffer, or a pretended loudspeaker that lays its sounds as far ahead."""
        pretended = getattr(self.media, "audio", None)
        return self.playback_buffer or (pretended if hasattr(pretended, "ahead") else None)

    def sound_ahead(self):
        """Seconds until a piece of a sound given to the speaker now would be heard."""
        return 0.0 if self.speaker_clock is None else self.speaker_clock.ahead(SOUND_RESERVE_S)

    def sounding(self, now):
        """Whether a sound of the app's own is heard now."""
        return self.sounded[0] <= now < self.sounded[1]

    @property
    def speaker_voiced(self):
        return time.monotonic() < self._speaker_voiced_until

    @property
    def has_pending_speech(self):
        return self.pending_speech_frames > 0 or voiced(
            np.frombuffer(self.pending, dtype="<i2").astype(np.float32) / 32768
        )

    async def capture(self):
        while True:
            packet = await asyncio.to_thread(read_microphone, self.media)
            if packet is None:
                now = time.monotonic()
                if now - self.last_capture > 5:
                    verdict = ("fail" if self.stall_policy is None
                               else self.stall_policy(self.last_capture, now))
                    if verdict == "fail":
                        raise RuntimeError(
                            "Robot microphone stream stopped for five seconds"
                        )
                    # Robot known unreachable (or still being classified):
                    # keep this sole reader alive; the wake listener is paused.
                    self.mic_stalled = True
                    await asyncio.sleep(0.05 if verdict == "tolerate" else 0.005)
                    continue
                await asyncio.sleep(0.005)
                continue
            sample = packet.samples
            self.mic_stalled = False
            self.last_capture = time.monotonic()
            if not sample.size:
                continue
            self.peak = max(self.peak, float(np.max(np.abs(sample))))
            self.nonzero_samples += int(np.count_nonzero(sample))
            if (
                self.captured > RATE * 10
                and self.peak < 0.0001
                and not self.silence_warned
            ):
                logging.getLogger("reachy.audio").warning(
                    "Robot microphone is near digital silence; check capture hardware and routing"
                )
                self.silence_warned = True
            mono = sample.mean(axis=1) if sample.ndim == 2 else sample
            now = time.monotonic()
            if voiced(np.asarray(mono, dtype=np.float32).reshape(-1)):
                self._mic_voiced_until = now + 0.08
            self.mic_voiced = now < self._mic_voiced_until
            expr = getattr(self.motion, "expression", None)
            if expr is not None and now >= self._speaker_voiced_until:
                expr.hear_mic(
                    time.monotonic(), float(np.sqrt(np.mean(mono.astype(np.float32) ** 2)))
                )
            listener = self.capture_listener
            rate = CAPTURE_RATE if listener is not None else RATE
            if self.capture_ingress is None or self.capture_ingress.output_rate != rate:
                previous = self.capture_ingress
                self.capture_ingress = MicrophoneIngress(self.input_rate, rate, sequence=self.capture_sequence)
                if previous is not None:
                    self.capture_ingress.reset("capture_rate_changed", at=self.last_capture)
            for frame in self.capture_ingress.feed(sample, self.last_capture,
                                                  source_at=packet.source_at,
                                                  discontinuity=packet.discontinuity):
                self.capture_sequence = frame.sequence
                if listener is None:
                    self.dropped_in += put_latest(self.incoming, frame.pcm)
                else:
                    # The canonical 16 kHz fanout replaces the legacy 24 kHz
                    # queue; no second SDK reader or round-trip resampling.
                    listener(frame.pcm, frame.captured_at, frame.sequence)
                self.captured += SAMPLES

    async def playback(self):
        if self._playing:
            raise RuntimeError("Only one playback consumer is allowed")
        self._playing = True
        try:
            while True:
                await self._ready.wait()
                if self._reset_error:
                    raise RuntimeError("Speaker flush failed") from self._reset_error
                self._player = asyncio.create_task(self._play_frames())
                generation = self._generation
                try:
                    await asyncio.shield(self._player)
                except PlaybackRevoked:
                    await self.interrupt()
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling() or generation == self._generation:
                        raise
                    # The flush owns this cancellation; await its barrier.
        finally:
            if self._player is not None:
                self._player.cancel()
                await asyncio.gather(self._player, return_exceptions=True)
            self._playing = False

    def wake_playback(self):
        self._play_ready.set()

    async def _next_play_item(self):
        if self.sidecar is None:
            return await self.outgoing.get()
        while True:
            if not self.outgoing.empty():
                return self.outgoing.get_nowait()
            sidecar = self.sidecar
            self._play_ready.clear()
            wants = sidecar is not None and sidecar.wants_idle()
            get = asyncio.create_task(self.outgoing.get())
            wake = asyncio.create_task(self._play_ready.wait())
            try:
                # The media clock and this one drift apart. A long sound must neither run dry nor get so far ahead that it goes on after a stop.
                due = .02 if self.speaker_clock is None else min(.02, max(0., self.sound_ahead() - SOUND_RESERVE_S))
                done, _ = await asyncio.wait((get, wake), timeout=due if wants else .1,
                                             return_when=asyncio.FIRST_COMPLETED)
                if get in done:
                    return get.result()
                if wants and not done:
                    effect = sidecar.effect
                    # Unscoped legacy mixers keep their old test-only behavior.
                    return PCMFrame(bytes(FRAME_BYTES), self._generation,
                                    effect if effect is not None else self._speech_effect,
                                    sound_serial=sidecar.serial if effect is not None else None)
            finally:
                get.cancel()
                wake.cancel()
                await asyncio.gather(get, wake, return_exceptions=True)

    async def _push_playback(self, sample, valid, reserve_s=None):
        if self.speaker_clock is not None:
            return await self.speaker_clock.push_when_ready(sample, valid=valid, reserve_s=reserve_s)
        clocked = getattr(getattr(self.media, "audio", None), "push_when_ready", None)
        if clocked is not None:
            return await clocked(sample, valid=valid)
        if not valid():
            raise PlaybackRevoked
        self.media.push_audio_sample(sample)
        return 0.0

    async def _play_frames(self):
        while True:
            frame = await self._next_play_item()

            def valid(frame=frame):
                if frame.sound_serial is not None:
                    return (frame.generation == self._generation and self.sidecar is not None
                            and frame.sound_serial == self.sidecar.serial
                            and self.sound_permitted is not None and self.sound_permitted(frame.effect)
                            and (frame.effect.start_before is None or self._sound_admitted_serial == frame.sound_serial
                                 or time.monotonic() < frame.effect.start_before)
                            and (self.sound_idle is None or self.sound_idle() or self.sidecar.snapshot()[0] == "fade"))
                return self._valid(frame.generation, frame.effect)

            if not valid():
                if frame.sound_serial is not None:
                    # A short loss of idle before playback starts need not
                    # destroy a still-current queued request.
                    if (frame.generation == self._generation
                            and self.sidecar is not None
                            and frame.sound_serial == self.sidecar.serial
                            and self.sidecar.snapshot()[0] == "wait"
                            and self.sound_permitted is not None
                            and self.sound_permitted(frame.effect)
                            and (frame.effect.start_before is None
                                 or time.monotonic() < frame.effect.start_before)):
                        continue
                    if self.sidecar is not None:
                        self.sidecar.cancel()
                    continue
                raise PlaybackRevoked
            if frame.utterance and frame.utterance != self._played_utterance:
                self._played_utterance = frame.utterance
                # Explicit utterance boundary only, independent of PCM pauses.
                if self.onset_delay:
                    await asyncio.sleep(min(.3, max(0., self.onset_delay)))
                    if not valid():
                        raise PlaybackRevoked
            pcm = frame.pcm
            # The SDK's nonblocking appsrc and mixer own the playback clock.
            # Re-pacing on asyncio's wall clock drifts against the media clocks.
            source = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            sidecar = self.sidecar
            # Scoped clips only occupy conversation idle time. In particular a
            # comma/RMS dip inside queued speech is not an opportunity. Keeping
            # their DSP separate lets a blocked clip be revoked without losing
            # or reordering any speech already in the HQ resampler.
            scoped = sidecar is not None and sidecar.effect is not None
            if scoped and frame.sound_serial is None and sidecar.snapshot()[0] == "play":
                # Speech takes over permanently; never resume the tail later.
                sidecar.cancel()
            mono = sidecar.mix(source) if sidecar is not None and (not scoped or frame.sound_serial is not None) else source
            if frame.sound_serial is not None:
                if self._sound_serial != frame.sound_serial:
                    self._sound_resampler.clear()
                    self._sound_serial = frame.sound_serial
                sample = self._sound_resampler.resample_chunk(mono, last=sidecar.snapshot()[0] == "idle")
                if sample.size:
                    if not valid():
                        continue
                    try:
                        lead = await self._push_playback(sample, valid, SOUND_RESERVE_S)
                        audible_at = time.monotonic() + lead
                        if self.room_listener is not None:
                            self.room_listener(sample, audible_at, self.out_rate)
                        peak = float(np.max(np.abs(sample)))
                        if peak > 1e-6:
                            self.sounded = self.sounded[0] if audible_at < self.sounded[1] + .1 else audible_at, audible_at + sample.size / self.out_rate
                            self._sound_admitted_serial = frame.sound_serial
                            sidecar.mark_admitted(frame.sound_serial, time.monotonic())
                            self._speaker_voiced_until = audible_at + sample.size / self.out_rate
                        self.sound_admitted_samples += sample.size
                        self.sound_peak = max(self.sound_peak, peak)
                    except PlaybackRevoked:
                        if sidecar.serial == frame.sound_serial:
                            sidecar.cancel()
                continue
            rms = float(np.sqrt(np.mean(mono * mono)))
            self.motion.energy = rms
            self.speaker_peak = max(self.speaker_peak, float(np.max(np.abs(mono))))
            now = time.monotonic()
            if voiced(mono):
                self._speaker_voiced_until = now + 0.08
            self._play_pending.append((mono.copy(), voiced(source), source if self.speech_listener else None,
                                       frame.utterance))
            sample = self.play_resampler.resample_chunk(mono)
            lead_s = 0.0
            if sample.size:
                lead_s = await self._push_playback(sample, valid)
                if not valid():
                    raise PlaybackRevoked
                audible_at = time.monotonic() + lead_s
                if self.room_listener is not None:
                    self.room_listener(sample, audible_at, self.out_rate)
                if frame.utterance and frame.utterance != getattr(self, "_announced_utterance", ""):
                    self._announced_utterance = frame.utterance
                    if self.playback_listener is not None:
                        self.playback_listener(frame.utterance, audible_at, sample.size / self.out_rate)
                self.motion.energy_at = audible_at
                expr = getattr(self.motion, "expression", None)
                if expr is not None or self.speech_listener is not None:
                    span = sample.size / max(self.out_rate, 1)
                    n = len(self._play_pending)
                    slice_s = span / n if n else 0.02
                    for i, (chunk, _, speech, utterance) in enumerate(self._play_pending):
                        stamp = audible_at + i * slice_s
                        if expr is not None:
                            expr.hear_playback(chunk, stamp)
                        if self.speech_listener is not None and speech is not None:
                            self.speech_listener(speech, stamp)
                            if self.marked_chunk_listener is not None:
                                self.marked_chunk_listener(utterance, stamp, len(speech))
                self.pending_speech_frames -= sum(
                    flag for _, flag, _, _ in self._play_pending
                )
                self._play_pending.clear()
            self.played += SAMPLES

    def stats(self):
        media_stats = {}
        try:
            if self.playback_buffer:
                media_stats.update(self.playback_buffer.stats())
            media_stats["sdk_output_queued_buffers"] = (
                self.sdk_send_queue.get_property("current-level-buffers")
                if self.sdk_send_queue is not None else 0)
            media_stats["sdk_output_queue_ms"] = (
                round(self.sdk_send_queue.get_property("current-level-time") / 1_000_000, 1)
                if self.sdk_send_queue is not None else 0)
            # Decoder concealment, source clock jumps and queue drops are
            # distinct. A 20 ms PCM buffer can contain synthesized samples.
            if self.mic_decoder is not None:
                counters = self.mic_decoder.get_property("stats")
                if counters is not None:
                    media_stats["mic_opus"] = {
                        key: int(counters.get_value(key))
                        for key in ("num-pushed", "num-gap", "plc-num-samples", "plc-duration")
                        if counters.has_field(key)
                    }
        except Exception as exc:
            # Device teardown must not hide local counters or break status.
            media_stats["sdk_stats_error"] = type(exc).__name__
        if self.body_sound is not None:
            media_stats["body_sound"] = self.body_sound.status()
        return {
            "sound_admitted_seconds": round(self.sound_admitted_samples / self.out_rate, 3),
            "sound_peak": round(self.sound_peak, 5),
            **media_stats,
            "mic_peak": round(self.peak, 5),
            "speaker_peak": round(self.speaker_peak, 5),
            "mic_seconds": round(self.captured / RATE, 1),
            "received_seconds": round(self.received / RATE, 1),
            "speaker_seconds": round(self.played / RATE, 1),
            "mic_dropped_frames": self.dropped_in,
            "mic_discontinuities": self.capture_ingress.discontinuities if self.capture_ingress else 0,
            "mic_discontinuity_reasons": dict(self.capture_ingress.discontinuity_reasons) if self.capture_ingress else {},
            "mic_last_discontinuity": self.capture_ingress.last_discontinuity if self.capture_ingress else None,
            "speaker_dropped_frames": self.dropped_out,
            "speaker_queue_ms": self.outgoing.qsize() * 20,
            "largest_output_chunk_ms": round(self.max_output_chunk / RATE * 1000),
            "largest_output_packet_gap_ms": round(self.max_packet_gap * 1000, 1),
            "sdk_output_overruns": self.sdk_output_overruns,
            "mic_stalled": self.mic_stalled,
            "speaker_clear_pending": self.clear_pending,
            "deferred_speaker_clears": self.deferred_clears,
        }
