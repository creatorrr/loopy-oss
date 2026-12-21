import asyncio
import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.devices.sim_audio import SimAudio
from loopy.runtime.arguments import parser, validate_args


def test_file_backed_audio_routes_only_finished_files_and_preserves_speaker_output(tmp_path, monkeypatch):
    now = [8.0]
    monkeypatch.setattr("loopy.devices.sim_audio.time.monotonic", lambda: now[0])
    device = SimAudio(tmp_path)
    source = tmp_path / "mic" / "01.part"
    with wave.open(str(source), "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", ""))
        writer.writeframes(np.full(400, 8192, "<i2").tobytes())
    device.start_recording()
    device.start_playing()
    assert not device.get_audio_sample().any()
    assert device.get_audio_sample() is None
    source.rename(source.with_suffix(".wav"))
    now[0] += .2
    assert np.all(device.get_audio_sample() == .25)
    now[0] += .025
    last = device.get_audio_sample()
    assert np.all(last[:80] == .25) and not last[80:].any()
    now[0] += .2
    assert not device.get_audio_sample().any()
    device.push_audio_sample(np.array([.5, -.5], dtype=np.float32))
    device.clear_player()
    device.cleanup()
    with wave.open(str(tmp_path / "speaker.wav")) as reply:
        assert (reply.getframerate(), reply.getnchannels()) == (24000, 1)
        assert np.frombuffer(reply.readframes(2), dtype="<i2").tolist() == [16384, -16384]
    with pytest.raises(FileExistsError):
        device.start_playing()


def test_private_audio_requires_the_mockup_and_a_private_camera_configuration(tmp_path):
    arguments = ["--sim-audio-dir", str(tmp_path)]
    with pytest.raises(ValueError, match="--sim-audio-dir"):
        validate_args(parser().parse_args(arguments))
    with pytest.raises(ValueError, match="--sim-audio-dir"):
        validate_args(parser().parse_args(["--mode", "simulator", *arguments]))
    private = parser().parse_args(["--mode", "simulator", "--no-camera", *arguments])
    validate_args(private)
    assert not private.no_er_direction
    disabled = parser().parse_args(["--mode", "simulator", "--no-camera", "--no-er-direction", *arguments])
    validate_args(disabled)
    assert disabled.no_er_direction


def test_located_microphone_follows_measured_pose_and_expires(tmp_path, monkeypatch):
    from loopy.perception.fusion import doa_bearing

    clock = [10.]
    monkeypatch.setattr("loopy.devices.sim_audio.time.monotonic", lambda: clock[0])
    device = SimAudio(tmp_path)
    head = np.eye(4)
    # A translated and rotated room placement maps this world point to (1, 1, 0).
    placement = np.array([[0., -1., 0., 3.], [1., 0., 0., 2.], [0., 0., 1., 1.], [0., 0., 0., 1.]])
    (device.inbox / "1.json").write_text(json.dumps({"frame": "room", "speaker_position_m": [2, 3, 1]}))
    with wave.open(str(device.inbox / "1.wav"), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(np.r_[np.zeros(320, dtype="<i2"), np.full(400, 5000, dtype="<i2")].tobytes())
    device.get_audio_sample()
    assert device.get_doa(lambda: head) is None
    first = device.get_doa(lambda: head, placement)
    assert doa_bearing(first["angle"]) == pytest.approx(45.)
    assert first["speech_detected"] is False
    clock[0] += .025
    device.get_audio_sample()
    head[0, 3] = 2.  # Source behind and to the left now has the same reported bearing.
    assert doa_bearing(device.get_doa(lambda: head, placement)["angle"]) == pytest.approx(45.)
    head[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    head[:3, 3] = [0, 1, 0]
    reading = device.get_doa(lambda: head, placement)
    assert reading["speech_detected"] is True and doa_bearing(reading["angle"]) == pytest.approx(-90.)
    clock[0] += .025
    device.get_audio_sample()
    assert device.get_doa(lambda: head, placement)["speech_detected"] is True
    clock[0] += .13
    assert device.get_doa(lambda: head, placement) is None
    device.get_audio_sample()
    assert device.direction_packet is None


@pytest.mark.parametrize("metadata", [None, "{", '{"speaker_position_m":[1,true,0]}'])
def test_missing_or_invalid_location_preserves_audio(tmp_path, metadata):
    device = SimAudio(tmp_path)
    if metadata is not None:
        (device.inbox / "0.json").write_text(metadata)
    with wave.open(str(device.inbox / "0.wav"), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(np.full(320, 8192, "<i2").tobytes())
    assert np.all(device.get_audio_sample() == .25)
    assert device.get_doa(lambda: pytest.fail("unlocated input read the head pose")) is None
    device.cleanup()


def test_elevated_speaker_tracks_head_roll_and_pitch_and_clears_on_next_file(tmp_path, monkeypatch):
    from scipy.spatial.transform import Rotation

    from loopy.perception.fusion import doa_bearing

    now = [0.]
    monkeypatch.setattr("loopy.devices.sim_audio.time.monotonic", lambda: now[0])
    device = SimAudio(tmp_path)
    for name in ("1", "2"):
        with wave.open(str(device.inbox / f"{name}.wav"), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", ""))
            w.writeframes(np.full(200, 8192, "<i2").tobytes())
    point = [1., 0., 1.]
    (device.inbox / "1.json").write_text(json.dumps({"speaker_position_m": point}))
    head = np.eye(4)
    device.get_audio_sample()
    assert doa_bearing(device.get_doa(lambda: head)["angle"]) == pytest.approx(0.)
    head[:3, :3] = Rotation.from_euler("x", 30, degrees=True).as_matrix()
    assert doa_bearing(device.get_doa(lambda: head)["angle"]) == pytest.approx(np.degrees(np.arctan(.5)))
    # Pitch the head until the source is directly overhead. Horizontal bearing is undefined.
    head[:3, :3] = Rotation.from_euler("y", 45, degrees=True).as_matrix()
    assert device.get_doa(lambda: head) is None
    now[0] += .11
    assert device.get_audio_sample()[0] == .25
    assert device.get_doa(lambda: head) is None


@pytest.mark.asyncio
async def test_simulated_direction_reaches_consumers_without_opening_hardware(monkeypatch):
    from loopy.runtime.app import direction_watch

    monkeypatch.setattr("loopy.devices.health.RobotHealth", lambda *_: pytest.fail("opened hardware"))
    received, emitted, hud = [], [], []
    host = SimpleNamespace(
        body_policy=SimpleNamespace(worker=SimpleNamespace(uses_direction=True),
                                    offer_direction=lambda *args: received.append(args)),
        embodied=SimpleNamespace(running=True, on_direction=lambda *args, **kw: emitted.append((args, kw))),
        perception=SimpleNamespace(on_direction=lambda *args: hud.append(args)),
    )
    readings = iter([{"angle": np.pi, "speech_detected": True}])
    task = asyncio.create_task(direction_watch(host, "unused", interval=.001, sim_read=lambda: next(readings, None)))
    try:
        async with asyncio.timeout(2):
            while len(received) < 2:
                await asyncio.sleep(.002)
        assert received[:2] == [(-90., True), (None, False)]
        assert emitted == [((-90., True), {"source": "sim_room_audio"})] and hud == [(-90., True)]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_bursty_speaker_writes_have_an_audible_clock_and_can_be_revoked(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from loopy.contracts.playback_words import MarkedPlayback
    from loopy.devices import sim_audio
    from loopy.devices.audio import AudioBridge
    from loopy.devices.media import PlaybackRevoked

    clock = [10.0]
    valid = [True]

    async def wait(delay):
        clock[0] += delay

    monkeypatch.setattr(sim_audio, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(sim_audio, "asyncio", SimpleNamespace(sleep=wait))
    device = SimAudio(tmp_path)
    device.start_playing()
    bridge = AudioBridge.__new__(AudioBridge)
    bridge.media = SimpleNamespace(audio=device)
    bridge.playback_buffer = None
    words = MarkedPlayback(phrases=True)
    words.words("voice", "That's wonderful.")
    pcm = np.full(480, .3, np.float32)
    starts = []
    for _ in range(50):
        lead = await bridge._push_playback(pcm, lambda: valid[0])
        starts.append(clock[0] + lead)
        words.schedule("voice", starts[-1], len(pcm))
    np.testing.assert_allclose(np.diff(starts), .02, atol=1e-9)
    assert .95 < clock[0] - 10 < 1.
    for t in (10.12, 10.37, 10.62, 10.87):
        assert words.observation(t)["playback_words"] == "That's wonderful."
    valid[0] = False
    with pytest.raises(PlaybackRevoked):
        await bridge._push_playback(pcm, lambda: valid[0])
    device.clear_player()
    assert await bridge._push_playback(pcm, lambda: True) == 0
    device.cleanup()
    with wave.open(str(tmp_path / "speaker.wav")) as reply:
        assert reply.getnframes() == 51 * len(pcm)
