"""The live senses in the app: opened without waiting, told of what is cut, closed whatever happens, and never in the way."""

import asyncio
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.devices.audio import FRAME_BYTES, AudioBridge, PCMFrame
from loopy.motion.bank import Bank
from loopy.motion.body import Pose
from loopy.motion.body_policy import BodyPolicy
from loopy.motion.motion import Motion
from loopy.motion.stream_body import StreamBody
from loopy.runtime import app, arguments
from loopy.sound.room import RoomEars
from tests.test_stream_body import STARTER
from tests.test_watching import fake

WORDS = "import sys; print('{\"ready\": true}', flush=True); sys.stdin.buffer.read()"  # a recogniser that never says a word
PLAY = "--mode simulator --body-controller gemma --body-motion stream --body-stub --er off --no-motion-recovery"


class Mini:
    def __init__(self, **options):
        self.client = SimpleNamespace(get_status=lambda: SimpleNamespace(model_dump=dict))
        self.media = SimpleNamespace(audio=SimpleNamespace(), start_recording=lambda: None, start_playing=lambda: None,
                                     get_input_audio_samplerate=lambda: 16000, get_output_audio_samplerate=lambda: 24000)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


@pytest.fixture
def run(monkeypatch):
    """Sets Play up as the app does, up to where its services would start, without a robot, a camera or a microphone."""
    import reachy_mini

    from loopy.devices import devices, health
    from loopy.motion import motion
    from loopy.perception import watching

    async def prepared(*_, **__):
        pass

    for where, name, value in (
            (app, "verify_mockup", lambda *_: None), (app, "health_snapshot", lambda *_, **__: dict(control_mode="enabled")),
            (app, "provider_credentials", lambda *_: (None, None)), (app, "play_memstore_token", lambda *_, **__: None),
            (app, "provider_factory", lambda *_, **__: None), (app, "history_selector", lambda *_: None),
            (reachy_mini, "ReachyMini", Mini), (devices, "robot_owner", lambda *_: nullcontext()), (devices, "prepare_media", prepared),
            (health, "RobotHealth", lambda *_: nullcontext(SimpleNamespace(reset_connection=lambda: None))),
            (motion, "initial_pose", lambda *_: Pose()), (watching, "best_engine", fake)):
        monkeypatch.setattr(where, name, value)

    def play(serve, *extra):
        async def served(host, *_, **__):
            await serve(host)

        monkeypatch.setattr(app, "serve", served)
        args = arguments.parser().parse_args([*PLAY.split(), *extra])
        arguments.validate_args(args)
        asyncio.run(app._run_connected(args, body_worker=SimpleNamespace(uses_direction=False, uses_conversation=False, checkpoint=None)))

    return play


@pytest.fixture
def opened(monkeypatch):
    """Every pair of ears made and every process they had."""
    made, launch = [], asyncio.create_subprocess_exec

    async def launched(*command, **options):
        made.append(await launch(*command, **options))
        return made[-1]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launched)
    return made


def left_over(processes):
    return [t for t in threading.enumerate() if t.name == "watching"] + [p for p in processes if p.returncode is None]


def test_the_webcam_of_the_simulator_is_no_robot(run, opened):
    async def serve(host):
        body = host.body_policy.stream
        assert body.ears.delays == (.02, .05) and body.eyes.fixed and body.eyes.crowd.roll_gain == 1.
        assert not body.watching  # Play did not wait for it
        async with asyncio.timeout(10):
            while body.ears.fault:
                await asyncio.sleep(.02)
        assert len(left_over(opened)) == 2 + (body.ears.namer is not None)

    run(serve)
    assert opened and not left_over(opened)


def test_the_app_names_the_lock_that_it_gives_back_last(run, opened):
    from loopy.devices import devices

    async def serve(host):
        assert host.lifecycle_status()["owner_lock"] == str(devices.robot_locks(app.ROOT, devices.SIMULATED, mode="simulator")[0])

    run(serve)
    assert opened


@pytest.mark.parametrize("enrolled", [True, False])
def test_a_gallery_of_voices_is_used_as_soon_as_it_is_there_though_no_setting_names_it(run, opened, monkeypatch, tmp_path, enrolled):
    """Nobody has to set ``voice_gallery`` after tools/dev/voices.py, or whoever it has put in would never be named."""
    import json

    from loopy.perception import voice

    path = tmp_path / "voices.json"
    if enrolled:
        row = dict(name="Ada", consent="yes, 1 May 2026", embeddings=[[1., *[0.] * 255]] * 3)
        path.write_text(json.dumps(dict(version=2, model_sha256=voice.MODEL_SHA, profiles=[row])))
    monkeypatch.setattr(voice, "place", lambda: path)

    async def serve(host):
        names = host.diarization.voice
        assert (list(names.gallery.profiles) if names else None) == (["Ada"] if enrolled else None)

    run(serve, *"--mode network --host 127.0.0.2 --hardware-id nobody --diarization on --body-checkpoint".split(), str(tmp_path))
    assert opened


def test_quick_words_are_off_unless_asked_for_and_hear_what_the_ears_hear_while_loopy_is_awake(run, opened, monkeypatch, tmp_path):
    from loopy.sound.words import QuickWords

    made = []

    class Words(QuickWords):
        def __init__(self, python, **options):
            super().__init__(python, **options, command=[sys.executable, "-c", WORDS])
            made.append(self)

    monkeypatch.setattr("loopy.sound.words.QuickWords", Words)

    async def without(host):
        assert host.body_policy.stream.words is None

    run(without)

    async def serve(host):
        policy, told = host.body_policy, []
        words, ears = policy.stream.words, policy.stream.ears
        assert words is made[0] and (words.late_s, words.loop_s) == ears.delays and not words.over_me
        async with asyncio.timeout(20):
            while words.fault or ears.fault:
                await asyncio.sleep(.02)
        assert not words.speaking(1.)
        ears.process, process = None, ears.process
        assert words.speaking(1.)  # nobody can say, so everything is read
        ears.process = process
        for name in ("hear", "played", "hush", "forget"):
            monkeypatch.setattr(ears, name, lambda *a, name=name: told.append(("ears", name, *a)))
            monkeypatch.setattr(words, name, lambda *a, name=name: told.append(("words", name, *a)))
        frame = SimpleNamespace(sequence=1, captured_at=1., pcm=bytes(640))
        policy.offer_audio(frame)
        assert not told  # Loopy sleeps
        monkeypatch.setattr(policy, "ready", lambda: True)
        policy.offer_audio(frame)
        policy.offer_room(np.zeros(480), 1.1, 24000)
        policy.interrupt_playback()
        policy.stream.wake(2.)
        heard, read = ([x[1:] for x in told if x[0] == who] for who in ("ears", "words"))
        assert [x[0] for x in heard] == ["hear", "played", "hush", "forget"]
        assert str(heard) == str(read) and [x[0] for x in told[::2]] == ["ears"] * 4

    run(serve, "--quick-words", sys.executable)
    assert not left_over(opened)
    with pytest.raises(ValueError, match="--quick-words needs --body-motion stream"):
        arguments.validate_args(arguments.parser().parse_args(["--quick-words", "python"]))


class Tap:
    """A quick way for sound that a test feeds."""

    fault = None

    def __init__(self, pipeline, hear):
        self.pipeline = pipeline

    def close(self):
        pass


@pytest.mark.parametrize("asked", [(), ("--quick-ears", "off")])
def test_on_the_robot_every_sense_hears_by_the_quick_way_and_the_conversation_as_before(run, opened, monkeypatch, tmp_path, asked):
    from loopy.devices import quick_media
    from loopy.judgment import looks
    from loopy.judgment.mind import QUICK_SOUND_LATE_S, SOUND_LATE_S
    from loopy.sound.room_worker import (
        LOOP_S,
        MIC_LATE_S,
        QUICK_LATE_S,
        QUICK_LOOP_S,
    )
    from loopy.sound.words import QuickWords

    (tmp_path / "reader.json").write_text("{}")
    monkeypatch.setattr(looks, "WORKER", tmp_path / "missing.py")
    monkeypatch.setattr("loopy.sound.words.QuickWords", lambda python, **options: QuickWords(python, **options, command=[sys.executable, "-c", WORDS]))
    monkeypatch.setattr(quick_media.BodySound.__init__, "__kwdefaults__", quick_media.BodySound.__init__.__kwdefaults__ | dict(tap=Tap))
    delays = (MIC_LATE_S, LOOP_S) if asked else (QUICK_LATE_S, QUICK_LOOP_S)

    async def serve(host):
        policy, body, sound, heard = host.body_policy, host.body_policy.stream, host.audio.body_sound, []
        mind, words = body.mind, body.words
        assert body.ears.delays == (words.late_s, words.loop_s) == (mind.looks.late_s, mind.looks.loop_s) == delays
        assert mind.late_s == mind.judge.read.watcher.late_s == SOUND_LATE_S and (sound is None) == bool(asked) == ("body_sound" not in host.audio.stats())
        if asked:
            return
        assert [*sound.hearers] == ["ears", "words", "looks"]
        sound.hearers = {name: lambda pcm, at, name=name: heard.append((name, pcm, at)) for name in sound.hearers}
        monkeypatch.setattr(policy, "ready", lambda: True)
        frame = SimpleNamespace(sequence=1, captured_at=50., pcm=bytes(640))
        policy.offer_audio(frame)  # which gives it to the ears and to the words
        assert heard == [(name, frame.pcm, pytest.approx(50. - MIC_LATE_S + QUICK_LATE_S)) for name in ("ears", "words", "looks")]
        for way, late in ("quick", QUICK_SOUND_LATE_S), ("ordinary", SOUND_LATE_S):
            sound.by.clear()
            sound._give(frame.pcm, 50., way)
            assert sound.way == way and mind.late_s == mind.reflexes.late_s == mind.judge.read.watcher.late_s == late
            mind.wake(1.)
            assert mind.judge.late_s == late
        assert host.audio.stats()["body_sound"]["falls"] == 1 and set(host.audio.stats()["body_sound"]["known_after_ms"]) >= {"ears", "words", "looks"}

    run(serve, "--mode", "network", "--host", "127.0.0.1", "--body-checkpoint", str(tmp_path), "--quick-words", sys.executable, "--look-reader", str(tmp_path), "--look-reader-python", sys.executable, *asked)
    assert not left_over(opened)


def test_there_is_no_quick_way_in_the_simulator_nor_for_plans(run, tmp_path):
    async def serve(host):
        assert host.audio.body_sound is None and "body_sound" not in host.audio.stats()

    run(serve)
    run(serve, "--body-motion", "plans", "--mode", "network", "--host", "127.0.0.1", "--body-checkpoint", str(tmp_path))
    with pytest.raises(ValueError, match="--quick-pictures needs --body-motion stream"):
        arguments.validate_args(arguments.parser().parse_args(["--quick-pictures"]))


def test_ears_that_are_told_what_plays_are_told_what_was_cut(run):
    """This body worker holds no conversation, and its Play has sound effects all the same."""
    async def serve(host):
        told, ears = [], host.body_policy.stream.ears
        ears.played, ears.hush = lambda *_: told.append("played"), lambda _: told.append("hush")
        host.audio.player_clear = lambda: None
        host.audio.room_listener(np.zeros(480), 1., 24000)
        host.audio.request_interrupt()
        await host.audio.finish_flush()
        assert told == ["played", "hush"]

    run(serve)


def test_the_look_reader_gets_what_the_eyes_and_ears_get_and_its_failure_stays_its_own(run, opened, tmp_path):
    import sys

    from loopy.judgment import looks

    (tmp_path / "reader.json").write_text("{}")

    async def serve(host):
        body, sight = host.body_policy.stream, host.body_policy.stream.mind.looks
        assert sight.late_s == .02 and sight.fault  # Play did not wait for it
        body.eyes.offer_frame(np.zeros((720, 1280, 3), np.uint8), received_at=1e9, taken_at=1e9, pose=np.ones(9))
        body.ears.hear(bytes(640), 1e9)
        body.ears.played(np.ones(480), 1e9, 24000)
        assert [(at, pose) for at, _, pose in sight.pictures] == [(1e9, (0., 0., 0.))] and sight.room.end == round((1e9 - .02) * 16000) + 320 and sight.own.end > sight.room.end
        body.eyes.offer_frame("no picture", received_at=1e9 + 1, taken_at=1e9 + 1, pose=np.ones(9))
        body.eyes.offer_frame(np.zeros((720, 1280, 3), np.uint8), received_at=1e9 + 2, taken_at=1e9 + 2, pose=np.ones(9))
        assert len(sight.pictures) == 1  # the eyes go on without it

    old, looks.WORKER = looks.WORKER, tmp_path / "missing.py"
    try:
        run(serve, "--look-reader", str(tmp_path), "--look-reader-python", sys.executable)
    finally:
        looks.WORKER = old
    assert not left_over(opened)


def test_senses_are_closed_when_the_setup_fails_and_when_the_body_has_lost_them(run, opened, tmp_path):
    async def serve(host):
        async with asyncio.timeout(10):
            while host.body_policy.stream.ears.fault:
                await asyncio.sleep(.02)
        host.body_policy.stream.ears = host.body_policy.stream.eyes = None
        raise RuntimeError("Local service failed")

    with pytest.raises(FileNotFoundError):
        run(serve, "--motion-bank", str(tmp_path / "missing.npz"))
    assert not left_over(opened)
    with pytest.raises(RuntimeError, match="Local service failed"):
        run(serve)
    assert opened and not left_over(opened)


async def test_broken_ears_stop_neither_microphone_nor_speaker_nor_an_interruption():
    class Broken:
        def write(self, _):
            raise BrokenPipeError

        def get_write_buffer_size(self):
            return 0

    pushed, motion = [], Motion(track=True)
    media = SimpleNamespace(get_input_audio_samplerate=lambda: 16000, get_output_audio_samplerate=lambda: 24000,
                            push_audio_sample=pushed.append, audio=SimpleNamespace(clear_player=lambda: None))
    audio = AudioBridge(media, motion)
    host = SimpleNamespace(outputs=SimpleNamespace(motion_ready=True), motion=motion, clock=lambda: 100., audio=audio)
    policy, ears = BodyPolicy(host, SimpleNamespace(uses_conversation=True), lambda: motion.pose), RoomEars(Path())
    policy.stream = StreamBody(policy, motion, Bank(STARTER), ears=ears)
    audio.room_listener, audio.interrupt_listener = policy.offer_room, policy.interrupt_playback
    ears.process = SimpleNamespace(stdin=SimpleNamespace(write=Broken().write, transport=Broken()))
    broken = ears.process

    policy.offer_audio(SimpleNamespace(sequence=1, captured_at=100., pcm=bytes(640)))
    assert ears.fault and policy.last_seq == 1
    ears.process = broken
    generation = audio._generation
    audio.request_interrupt()
    await audio.finish_flush()
    assert audio._generation == generation + 1 and audio.interruptions == 1 and ears.fault
    ears.process = broken
    for _ in range(20):
        await audio.outgoing.put(PCMFrame(np.full(FRAME_BYTES // 2, 3000, "<i2").tobytes(), audio._generation))
        if audio.outgoing.full():
            break
    playing = asyncio.create_task(audio.playback())
    try:
        async with asyncio.timeout(3):
            while not audio.outgoing.empty() or len(pushed) < 3:
                await asyncio.sleep(.01)
        assert not playing.done() and ears.fault
    finally:
        playing.cancel()
        await asyncio.gather(playing, return_exceptions=True)
