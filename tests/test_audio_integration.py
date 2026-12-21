"""Canonical microphone capture and optional sidecar playback integration."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.devices.audio import AudioBridge
from loopy.motion.motion import Motion
from loopy.runtime.host import LoopyHost
from loopy.sound.mix import SidecarMixer

pytestmark = pytest.mark.asyncio


class CaptureFinished(Exception):
    pass


class Media:
    def __init__(self, source=()):
        self.source = iter(source)
        self.samples = []
        self.reads = self.clears = 0
        self.audio = SimpleNamespace(clear_player=self.clear)

    def get_input_audio_samplerate(self):
        return 16000

    def get_output_audio_samplerate(self):
        return 16000

    def get_audio_sample(self):
        self.reads += 1
        try:
            return next(self.source)
        except StopIteration:
            raise CaptureFinished from None

    def push_audio_sample(self, samples):
        self.samples.append(samples.copy())

    def clear(self):
        self.clears += 1
        self.samples.clear()


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(.001)


async def test_canonical_host_capture_preserves_sidecar_and_mic_voicing():
    # Ten canonical frames from one stereo packet, with a non-frame-aligned
    # packet boundary. Unequal channels expose mono/copy/resample regressions.
    mono = np.linspace(-.35, .35, 3200, dtype=np.float32)
    source = np.column_stack((mono * .5, mono * 1.5))
    media = Media([source[:137], source[137:]])
    audio = AudioBridge(media, Motion(track=False))

    def no_provider(_host):
        raise AssertionError("This capture check must never open a provider")

    host = LoopyHost(audio, audio.motion, no_provider)
    audio.capture_listener = host.capture
    mixer = SidecarMixer()
    audio.sidecar = mixer
    mixer.offer(np.ones(4800, np.float32) * .1, name="probe", delay_s=0.)
    observations = []
    publish = host.hub.publish_audio

    def observe(*args, **kwargs):
        frame = publish(*args, **kwargs)
        observations.append(frame)
        return frame

    host.hub.publish_audio = observe
    try:
        with pytest.raises(CaptureFinished):
            await audio.capture()
        assert media.reads == 3
        assert len(observations) == 10
        assert all(frame.sample_rate == 16000 and len(frame.pcm) == 640 for frame in observations)
        expected = (source.mean(axis=1) * 32767).astype("<i2").tobytes()
        assert b"".join(frame.pcm for frame in observations) == expected
        assert [frame.sequence for frame in observations] == list(range(1, 11))
        assert audio.incoming.empty()
        assert audio.capture_ingress.resampler is None
        assert audio.sidecar is mixer and mixer.snapshot()[0] == "wait"
        assert audio.mic_voiced  # Primary's voice-status hunk survived capture replacement.
        assert audio.stats()["mic_discontinuities"] == 0
    finally:
        audio.close()


async def test_sidecar_only_playback_does_not_spend_speech_count_and_flush_revokes_it():
    media = Media()
    audio = AudioBridge(media, SimpleNamespace(expression=None))
    mixer = SidecarMixer()
    audio.sidecar = mixer
    mixer.offer(np.full(480 * 30, .15, np.float32), name="probe", delay_s=0.)
    # All eight source frames are silent. The mixed sidecar is voiced and must
    # not decrement source-speech accounting below zero during HQ output.
    await audio.output(bytes(480 * 8 * 2))
    task = asyncio.create_task(audio.playback())
    try:
        await until(lambda: audio.played >= 480 * 8)
        assert audio.pending_speech_frames == 0
        assert audio.speaker_peak > .1
        assert mixer.snapshot()[0] == "play"
        old_generation = audio._generation
        await audio.interrupt()
        assert audio._generation == old_generation + 1
        assert mixer.snapshot()[0] == "idle"
        assert not audio._play_pending and audio.outgoing.empty()
        assert audio.pending_speech_frames == 0 and media.clears == 1
        before = audio.played
        await audio.output(np.full(480 * 8, -6000, dtype="<i2").tobytes())
        await until(lambda: audio.played >= before + 480 * 8)
        assert media.samples
        assert np.max(np.concatenate(media.samples)) < .01
        assert 0 <= audio.pending_speech_frames <= len(audio._play_pending)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await audio.finish_flush()
        audio.close()
