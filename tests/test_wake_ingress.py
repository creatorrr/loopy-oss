"""Canonical microphone fanout with real resampling; no device or cloud I/O."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import soxr

from loopy.behavior.wake import LivekitDetector, WakeService
from loopy.contracts.observations import ObservationHub
from loopy.devices.audio import (
    CAPTURE_RATE,
    FRAME_BYTES,
    RATE,
    AudioBridge,
    MicrophoneIngress,
    read_microphone,
)
from tests.test_loopy_host import rig, until, wake


def pcm(samples):
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


def signal(rate, seconds=1):
    times = np.arange(int(rate * seconds), dtype=np.float32) / rate
    return (0.3 * np.sin(2 * np.pi * 713 * times)).astype(np.float32)


def packets(data, sizes):
    start = 0
    for size in sizes:
        if start >= len(data):
            break
        yield data[start:start + size]
        start += size
    if start < len(data):
        yield data[start:]


@pytest.mark.parametrize("rate", [16000, 24000, 48000])
@pytest.mark.parametrize("stereo", [False, True])
def test_canonical_native_rates_arbitrary_packets_and_receipt_times(rate, stereo):
    source = signal(rate)
    sample = np.column_stack((source * 0.5, source * 1.5)) if stereo else source
    normalizer = MicrophoneIngress(rate)
    emitted, received = [], 10.0
    for chunk in packets(sample, [1, 7, 300, 991, 81, 719, 31, 1511] * 50):
        received += len(chunk) / rate
        frames = normalizer.feed(chunk, received)
        assert all(frame.captured_at <= received for frame in frames)
        emitted.extend(frames)
    mono = sample.mean(axis=1) if stereo else source
    reference = mono if rate == CAPTURE_RATE else soxr.ResampleStream(
        rate, CAPTURE_RATE, 1, dtype="float32", quality="LQ"
    ).resample_chunk(mono)
    expected = pcm(reference)
    actual = b"".join(frame.pcm for frame in emitted)
    assert actual == expected[:len(actual)]
    assert len(expected) - len(actual) < 640
    assert all(len(frame.pcm) == 640 for frame in emitted)
    assert [frame.sequence for frame in emitted] == list(range(1, len(emitted) + 1))
    assert normalizer.discontinuities == 0
    stamps = [frame.captured_at for frame in emitted]
    assert stamps == sorted(stamps)
    # Estimated starts follow the sample timeline, including DSP latency.
    assert np.diff(stamps) == pytest.approx(np.full(len(stamps) - 1, .02), abs=1e-6)


def test_native_16k_has_no_resampler_and_is_not_requantized_by_host():
    normalizer = MicrophoneIngress(16000)
    assert normalizer.resampler is None
    source = np.array([-1, -.5, 0, .5, 1], dtype=np.float32).repeat(64)
    frame, = normalizer.feed(source, 1)
    assert frame.pcm == pcm(source)
    assert frame.captured_at == pytest.approx(.98)


@pytest.mark.parametrize("rate", [16000, 24000, 48000])
def test_receipt_gap_resets_filter_partial_frame_and_marks_sequence(rate):
    normalizer = MicrophoneIngress(rate)
    first = normalizer.feed(signal(rate, .13), 1.0)
    assert first
    later = signal(rate, .2) * -.5
    following = normalizer.feed(later, 1.5)
    fresh = MicrophoneIngress(rate).feed(later, 1.5)
    assert b"".join(frame.pcm for frame in following) == b"".join(frame.pcm for frame in fresh)
    assert following[0].sequence == first[-1].sequence + 2
    assert normalizer.discontinuities == 1
    assert following[0].captured_at == pytest.approx(fresh[0].captured_at)


def test_packets_delivered_in_burst_have_ordered_nonfuture_estimates():
    normalizer = MicrophoneIngress(16000)
    first = normalizer.feed(signal(16000, .02), 4.0)
    burst = normalizer.feed(signal(16000, .3), 4.001)
    frames = first + burst
    stamps = [frame.captured_at for frame in frames]
    assert stamps == sorted(stamps)
    assert max(stamps) <= 4.001
    assert normalizer.discontinuities == 0
    assert len(b"".join(frame.pcm for frame in frames)) == int(.32 * 32000)


def test_source_timestamps_preserve_wake_window_across_receipt_jitter():
    ingress = MicrophoneIngress(16000)
    frames = []
    for index in range(150):
        source_at = index * .02
        # A 300 ms network delay followed by a burst, repeated every second.
        received = 10 + (index // 50) + max(.32, (index % 50 + 1) * .02)
        frames.extend(ingress.feed(signal(16000, .02), received, source_at=source_at))
    assert ingress.discontinuities == 0
    assert [f.sequence for f in frames] == list(range(1, 151))
    steps = np.diff([f.captured_at for f in frames])
    assert np.all(steps >= 0)
    assert np.all(steps <= .020001)
    assert steps[50:] == pytest.approx(np.full(99, .02))


def test_overlapping_forward_source_timestamps_preserve_all_pcm():
    ingress = MicrophoneIngress(16000)
    source = signal(16000, 3)
    frames = []
    for index, chunk in enumerate(packets(source, [320] * 150)):
        # Forward PTS with alternating overlaps and gaps, as observed during
        # WebRTC clock correction; each packet still contains 20 ms of PCM.
        source_at = index * .02 + (.006 if index % 2 else 0)
        frames.extend(ingress.feed(chunk, 10 + index * .02, source_at=source_at))
    assert ingress.discontinuities == 0
    assert [f.sequence for f in frames] == list(range(1, 151))
    assert b''.join(f.pcm for f in frames) == pcm(source)


def test_backwards_source_timestamp_resets_even_when_overlap_is_small():
    ingress = MicrophoneIngress(16000)
    first = ingress.feed(signal(16000, .02), 10., source_at=1.)
    after = ingress.feed(signal(16000, .02), 10.02, source_at=.9995)
    assert ingress.discontinuities == 1
    assert ingress.last_discontinuity['reason'] == 'source_gap'
    assert ingress.discontinuity_reasons == {'source_backwards': 1}
    assert after[0].sequence == first[-1].sequence + 2


@pytest.mark.parametrize('explicit', [False, True])
def test_source_gap_or_discontinuity_resets_even_with_regular_receipts(explicit):
    ingress = MicrophoneIngress(16000)
    first = ingress.feed(signal(16000, .03), 10., source_at=1.)
    after = ingress.feed(signal(16000, .02), 10.02,
                         source_at=1.03 if explicit else 1.5, discontinuity=explicit)
    assert ingress.discontinuities == 1
    assert ingress.last_discontinuity['reason'] == ('stream_flag' if explicit else 'source_gap')
    assert ingress.discontinuity_reasons == {('stream_flag' if explicit else 'source_gap'): 1}
    assert ingress.last_discontinuity['source_gap_ms'] == (0 if explicit else 470)
    assert after[0].sequence == first[-1].sequence + 2
    assert after[0].pcm == pcm(signal(16000, .02))


def test_gstreamer_reader_preserves_samples_pts_and_discontinuity():
    from gi.repository import Gst
    Gst.init(None)
    data = np.column_stack((signal(16000, .02), signal(16000, .02) * .5))
    buffer = Gst.Buffer.new_wrapped(data.tobytes())
    buffer.pts = 3 * Gst.SECOND
    buffer.set_flags(Gst.BufferFlags.DISCONT)
    sample = Gst.Sample.new(buffer, None, None, None)
    reads = []
    def pull(timeout):
        reads.append(timeout)
        return sample
    media = SimpleNamespace(audio=SimpleNamespace(_appsink_audio=SimpleNamespace(try_pull_sample=pull)))
    packet = read_microphone(media)
    assert len(reads) == 1
    np.testing.assert_array_equal(packet.samples, data)
    assert packet.source_at == 3
    assert packet.discontinuity is True


class CaptureComplete(Exception):
    pass


class Media:
    def __init__(self, rate, source):
        self.rate = rate
        self.source = iter(source)
        self.reads = 0

    def get_input_audio_samplerate(self):
        return self.rate

    def get_output_audio_samplerate(self):
        return RATE

    def get_audio_sample(self):
        self.reads += 1
        try:
            return next(self.source)
        except StopIteration:
            raise CaptureComplete from None


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", [False, True])
@pytest.mark.parametrize("rate", [16000, 24000, 48000])
async def test_one_sdk_reader_with_legacy24k_or_canonical16k_output(rate, listener):
    data = signal(rate, .1)
    chunks = list(packets(data, [17, 113, 409, 9]))
    media = Media(rate, chunks)
    audio = AudioBridge(media, SimpleNamespace())
    captured = []
    if listener:
        audio.capture_listener = lambda *frame: captured.append(frame)
    with pytest.raises(CaptureComplete):
        await audio.capture()
    assert media.reads == len(chunks) + 1
    output_rate = 16000 if listener else RATE
    expected = MicrophoneIngress(rate, output_rate).feed(data, 10)
    if listener:
        assert audio.incoming.empty()
        assert b"".join(frame[0] for frame in captured) == b"".join(frame.pcm for frame in expected)
        assert all(len(frame[0]) == 640 for frame in captured)
    else:
        legacy = []
        while not audio.incoming.empty():
            legacy.append(audio.incoming.get_nowait())
        assert b"".join(legacy) == b"".join(frame.pcm for frame in expected)
        assert all(len(frame) == FRAME_BYTES for frame in legacy)
    assert audio.capture_ingress.output_rate == output_rate
    assert audio.dropped_in == 0
    audio.close()


@pytest.mark.asyncio
async def test_host_preserves_canonical_pcm_sequence_and_gap_for_all_consumers():
    async with rig() as (host, audio, _motion, created):
        await wake(host)
        # These exact bytes must reach the provider without a second resample
        # or PCM quantization. Gaps must remain visible in wake retention too.
        data = np.arange(-160, 160, dtype="<i2").tobytes()
        now = host.clock()
        audio.capture_listener(data, now - .04, 1)
        audio.capture_listener(data, now - .02, 3)
        await until(lambda: len(created[0].audio) == 2)
        assert [item.pcm for item in created[0].audio] == [data, data]
        assert [item.sequence for item in created[0].audio] == [1, 3]
        assert all(item.sample_rate == 16000 for item in created[0].audio)
        assert host.wake.discontinuities == 1


def test_observation_hub_preserves_gaps_and_rejects_reordered_frames():
    hub = ObservationHub(clock=lambda: 10.)
    data = bytes(640)
    assert hub.publish_audio(data, sequence=1).sequence == 1
    assert hub.publish_audio(data, sequence=4).sequence == 4
    for invalid in (4, 3, -1, True, 4.5):
        with pytest.raises(ValueError, match="sequence must increase"):
            hub.publish_audio(data, sequence=invalid)
    assert hub.publish_audio(data).sequence == 5


def test_normalizer_rejects_nonfinite_and_invalid_channels_without_state_change():
    normalizer = MicrophoneIngress(16000)
    for invalid in (np.array([np.nan]), np.array([np.inf]), np.zeros((2, 0)), np.zeros((2, 2, 2))):
        with pytest.raises(ValueError):
            normalizer.feed(invalid, 1.)
    assert normalizer.sequence == 0
    assert normalizer.feed(np.array([], dtype=np.float32), 1.) == ()


def warmup_detector():
    """Real streaming buffering/readiness with deterministic tiny ONNX seams."""
    detector = LivekitDetector.__new__(LivekitDetector)

    def predict(raw):
        assert raw.shape == (32000,)
        return {"hey_loopy": .2}

    class Classifier:
        def run(self, _outputs, inputs):
            assert inputs["input"].shape == (1, 16, 96)
            return [np.array([[.2]], np.float32)]

    detector.model = SimpleNamespace(
        _mel_frontend=lambda raw: np.zeros((76, 32), np.float32),
        _speech_embedding=lambda mel: np.zeros((1, 96), np.float32),
        _classifiers={"hey_loopy": (Classifier(), "input")},
        predict=predict,
    )
    detector.threshold = .8
    detector.reset()
    return detector


async def drain_wake(service):
    async with asyncio.timeout(2):
        while not service.queue.empty() or service.status()["worker_pending"]:
            await asyncio.sleep(.001)


@pytest.mark.asyncio
async def test_source_timed_jitter_reaches_wake_readiness_without_reset():
    service = WakeService(warmup_detector(), lambda event: None)
    ingress = MicrophoneIngress(16000)
    await service.start()
    service.set_listening(True)
    try:
        for index in range(150):
            received = 10 + index // 50 + max(.32, (index % 50 + 1) * .02)
            for frame in ingress.feed(np.zeros(320, np.float32), received, source_at=index * .02):
                service.offer(np.frombuffer(frame.pcm, dtype='<i2'), frame.captured_at, frame.sequence)
            await drain_wake(service)
        assert service.status()['ready']
        assert service.discontinuities == service.overruns == 0
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_overlapping_forward_pts_reaches_wake_readiness():
    service = WakeService(warmup_detector(), lambda event: None)
    ingress = MicrophoneIngress(16000)
    await service.start()
    service.set_listening(True)
    try:
        for index in range(150):
            source_at = index * .02 + (.006 if index % 2 else 0)
            for frame in ingress.feed(np.zeros(320, np.float32), 10 + index * .02,
                                      source_at=source_at):
                service.offer(np.frombuffer(frame.pcm, dtype='<i2'),
                              frame.captured_at, frame.sequence)
            await drain_wake(service)
        assert service.status()['ready']
        assert ingress.discontinuities == service.discontinuities == service.overruns == 0
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_canonical_200ms_bursts_warm_detector_without_packetization_loss():
    detector = warmup_detector()
    events = []

    async def hit(event):
        events.append(event)

    service = WakeService(detector, hit)
    await service.start()
    service.set_listening(True)
    ingress = MicrophoneIngress(16000)
    try:
        assert not service.status()["ready"]
        for index in range(20):
            frames = ingress.feed(np.zeros(3200, np.float32), 10 + (index + 1) * .2)
            assert len(frames) == 10
            for frame in frames:
                service.offer(np.frombuffer(frame.pcm, dtype="<i2"), frame.captured_at, frame.sequence)
            assert service.status()["queued_ms"] == 200
            await drain_wake(service)
            assert service.status()["queued_ms"] == 0
            assert service.status()["ready"] == (index >= 9)
        assert detector.consumed_samples == 64000
        assert service.overruns == service.discontinuities == 0
        assert events == []
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_wake_sample_budget_invalidates_ready_and_accounts_for_dequeue_and_reset():
    service = WakeService(warmup_detector(), lambda event: None)
    await service.start()
    service.set_listening(True)
    try:
        # Warm using legal 200ms offers rather than canonical 20ms frames.
        for index in range(10):
            service.offer(np.zeros(3200), 10 + index * .2, index + 1)
            await drain_wake(service)
        assert service.status()["ready"]
        before = service._generation
        for index in range(3):
            service.offer(np.zeros(3200), 12 + index * .2, index + 11)
        assert service.status()["queued_ms"] == 600
        assert service.queue.qsize() == 3  # Far below the 32-item count bound.
        # A fourth packet exceeds the audio budget, revoking the prior window.
        service.offer(np.zeros(3200), 12.6, 14)
        assert service.overruns == 1 and service._generation == before + 1
        assert not service.status()["ready"]
        assert service.status()["queued_ms"] == 200
        assert service.status()["max_queued_ms"] == 640
        await drain_wake(service)
        assert service.status()["queued_ms"] == 0
        assert not service.status()["ready"]
        service.offer(np.zeros(3200), 12.8, 15)
        assert service.status()["queued_ms"] == 200
        service.set_listening(False)
        assert service.status()["queued_ms"] == 0
        assert service.queue.empty()
    finally:
        await service.close()
    assert service.status()["queued_ms"] == 0
