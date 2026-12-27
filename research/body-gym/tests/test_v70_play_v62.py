"""v62 in the new scenes has to be v62 in Play: Play's own code, given what the robot would give it, as late as it would."""

import asyncio
import copy
import io
import json
import os
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.v70 import play_v62
from body_gym.v70.arena import run
from body_gym.v70.contract import (
    HZ,
    MIC_LAG_S,
    RATE,
    Directive,
    Situation,
    Speech,
)
from body_gym.v70.plant import Plant
from body_gym.v70.play_v62 import BEGIN, Installed, asked
from body_gym.v70.situation import CATALOG, generate

from loopy.contracts.embodiment import valid_body_args
from loopy.motion.body import FIELDS, Pose
from loopy.motion.body_policy import ATTEND, DEMEANOR, PLAYFUL, empty_plan
from loopy.motion.reach import WriterCheck
from loopy.perception import dashboard, loopy_model
from loopy.providers import gpt_tools
from loopy.providers.gpt_live import GPTConfig

recorded = pytest.mark.skipif(not CATALOG.exists(), reason="needs the recorded voices, sounds and people")
HEADS = """head.pt adapter/adapter_config.json playback-words.json visual-interest.pt listener-tone.pt impact-temporal.pt speech-celebration.npz
           spoken-control.npz social-gestures.npz timed-wave.joblib"""
FACE = (0.436, 0.424, 0.12, 0.22)  # straight ahead of the camera, so that following it leaves the head where it is


class Heads:
    """Stands in for the worker. A room onset gets the recoil that v62 gave to breaking glass, anything else nothing."""

    first = b"READY\n"

    def __init__(self):
        self.seen = []

    def ask(self, message):
        with np.load(io.BytesIO(message[4:])) as data:
            obs = json.loads(str(data["metadata"])) | {k: data[k] for k in data.files if k != "metadata"}
        self.seen.append(obs)
        a, loud = empty_plan(9), "room_onset_age" in obs and not obs["system2_directed"]
        if loud:
            a.update(count=2, room_impact=True)
            a["axes"][:2] = [[0, 0, 1, 0, 1, 1, 0, 1, 1]] * 2
            a["target"][:2] = [0, 0, -0.14, 0, 0.11, 0.03, 0, -0.23, -0.06], [0, 0, 0, 0, 0.03, -0.1, 0, 0, 0]
            a["seconds"][:2] = [0.24, 0.12], [0.4, 0.0]
        ran = dict(look=int(not loud), read=0, texts=[obs.get("system", "")])
        result = a if "microphone_transcript" not in obs else dict(spoken_control="none")
        return json.dumps(dict(body_request_id=obs["body_request_id"], result=result, ran=ran)).encode() + b"\n"


class Faces:
    """Finds one face, always in the same place of the picture."""

    SIZE = (320, 240)

    async def start(self):
        pass

    close = start

    async def detect(self, frame, received_at):
        assert frame.shape == (720, 1280, 3) and frame.dtype == np.uint8
        x, y, w, h = FACE
        return [(x * 320, y * 240, w * 320, h * 240, 0.9)]


@pytest.fixture
def play(monkeypatch, tmp_path):
    folder = tmp_path / "trial-v62-wave-visibility"
    for name in HEADS.split():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).touch()
    (folder / "backbone.json").write_text(json.dumps(dict(conversation=True, speech_phrases=True)))
    monkeypatch.setattr(play_v62, "CHECKPOINT", folder)
    play_v62.robot_model()  # which finds the robot's drawings from a linked worktree too
    monkeypatch.setattr(dashboard, "CHECKOUT_ROOT", loopy_model.URDF.parents[7])
    monkeypatch.setattr(play_v62, "SDKFaceDetector", Faces)
    monkeypatch.setattr(play_v62, "kept", lambda *command: SimpleNamespace(first=b"READY\n", ask=lambda message: b"[-24.0, false, false]\n"))
    heads = Heads()

    def go(situation, **options):
        body = Installed(heads, **options)
        heads.seen.clear()
        return run(situation, body, plant=Plant(situation.seed), lanes={}), body, heads.seen
    return go


@recorded
def test_the_hand_reader_never_takes_a_scene_for_one_that_another_body_played(play, monkeypatch):
    """Two ``Installed`` in one process share it. When each counted its own scenes, the second one's hands were read with the memory of the first's."""
    asked = []
    monkeypatch.setattr(play_v62, "kept", lambda *command: SimpleNamespace(first=b"READY\n", ask=lambda message: asked.append((command, message)) or b"[-24.0, false, false]\n"))
    s, sound = banged(at=1.0, seconds=2.0)
    for _ in range(3):
        play(s, sound=sound)
        asked.append(None)
    scenes = [set()]
    for row in asked:
        if row is None:
            scenes.append(set())
        elif any("live_timed_wave" in str(c) for c in row[0]):
            scenes[-1].add(struct.unpack("<III", row[1][:12])[0])
    assert all(scenes[:3]) and not scenes[0] & scenes[1] and not scenes[1] & scenes[2] and not scenes[0] & scenes[2]


def banged(quiet=0.002, loud=0.4, at=4.0, seconds=8.0, **rest):
    """An empty room with one bang, and its sound as the microphone would have it."""
    s = Situation("dev-1-0", "dev", "test", seconds, "library", "room", "at_home", 7, modes=(0.4, 0.6, 0.3), **rest)
    n = round(seconds * RATE)
    room = np.random.default_rng(0).normal(0, quiet, n)
    begin = round(at * RATE)
    room[begin : begin + RATE // 4] += np.random.default_rng(1).normal(0, loud, RATE // 4)
    levels = np.sqrt(np.mean(room.reshape(1, -1, RATE // HZ) ** 2, 2))
    return s, SimpleNamespace(room=np.int16(np.clip(room, -1, 1) * 32767), own=np.zeros(n, np.int16), levels=levels, bearings=np.full_like(levels, 40.0), speech=np.array([False]))


@recorded
def test_the_worker_gets_what_play_sends(play):
    s, sound = banged()
    trace, body, seen = play(s, sound=sound)
    assert body.status["speech_gestures"] == "playful" and body.status["camera_fps"] == 4 and body.status["fault"] is None
    late = [obs for obs in seen if obs["time"][0] > BEGIN + 6.5]
    assert len(late) >= 4
    for obs in late:
        now = obs["time"][0]
        # Six pictures: the last four of those kept every quarter of a second, and two from up to five seconds back.
        assert obs["rgb"].shape == (6, 180, 320, 3) and obs["rgb"].dtype == np.uint8 and obs["rgb"].std() > 10
        assert np.allclose(np.diff(obs["exposure"][-4:]), 0.25, atol=0.06) and 3 < now - obs["exposure"][0] < 5.6 and 0 <= now - obs["exposure"][-1] < 0.4
        # Two seconds of room at the level of the microphone. Play stamps a packet with its beginning, so it seems 20 ms older than it is.
        end = round((now - BEGIN - MIC_LAG_S) * RATE)
        heard = obs["audio"]
        assert heard.shape == (32000,) and heard.dtype == np.float32
        fits = [np.corrcoef(heard[8000:24000], sound.room[end - 32000 + 8000 + d : end - 32000 + 24000 + d])[0, 1] for d in range(-400, 800)]
        assert max(fits) > 0.99 and -80 <= np.argmax(fits) - 400 <= 480
        assert np.abs(heard).max() == pytest.approx(np.abs(sound.room[end - 32000 : end]).max() / 32768, rel=0.02)
        assert obs["instruction"] == ATTEND and obs["system"] == PLAYFUL and obs["modes"] == list(DEMEANOR["calm"])  # and not the scene's
        assert obs["wave_command_origin"] and obs["tracking_face"] and "hud_jpeg" in obs and obs["hud_age"] < 1.5
        assert 20 < now - obs["issued"][0] < 130
        assert obs["sound_direction"][1] == 0  # a bang is no speech, so nothing says where it was
        # The pose of a picture is the one measured as it came in, not as it was taken.
        for stamp, pose in zip(obs["exposure"], obs["poses"], strict=True):
            tick = (stamp - BEGIN) * HZ
            assert np.abs(np.array(pose) - trace.poses[int(tick) : int(tick) + 2]).max(1).min() < 1e-3


@recorded
def test_a_bang_wakes_the_body_at_once_and_its_pose_reaches_the_robot_unchanged(play, monkeypatch):
    sent, step = [], Installed.step
    monkeypatch.setattr(Installed, "step", lambda self, tick, obs: sent.append(step(self, tick, obs)) or sent[-1])
    s, sound = banged()
    trace, body, seen = play(s, sound=sound)
    assert np.array_equal(trace.command, np.array(sent, np.float32))
    assert body.status["room_onsets"] == 1 and body.status["room_sound_plans"] == 1, body.status
    woken = next(obs for obs in seen if "room_onset_age" in obs)
    assert 0 <= woken["time"][0] - BEGIN - 4.0 - MIC_LAG_S < 0.45  # at once, or as soon as the pass before is over
    assert [round(x["t"], 1) for x in trace.labels if x["skill"] == "room_sound"] == [pytest.approx(4.6, abs=0.25)]
    calm, after = trace.command[180:215, 6], trace.command[215:260, 6]
    assert np.ptp(calm) < 0.0005 and after.min() < calm.mean() - 0.0025  # millimetres back, and home again
    assert abs(trace.command[280, 6] - calm.mean()) < 0.0005


@recorded
def test_a_path_close_to_the_shell_is_not_bent_a_second_time(play, monkeypatch):
    goal, tick = dict(roll=16.0, pitch=8.0, yaw=35.0, body=0.0, x=-0.006, y=0.0, z=0.0), Installed._tick

    def close(self, now):
        tick(self, now)
        share = min(1.0, max(0.0, now - BEGIN) / 2)
        return Pose(right=-10.0, left=10.0, **{k: v * share for k, v in goal.items()})
    monkeypatch.setattr(Installed, "_tick", close)
    s, sound = banged(at=2.0, seconds=3.0)
    assert np.allclose(play(s, sound=sound)[0].command[-1], [goal[k] if k in goal else dict(right=-10, left=10)[k] for k in FIELDS])
    assert not WriterCheck("refined").goal_clear(goal)  # which the arena's writer would not let pass


@recorded
def test_the_same_scene_gives_the_same_movement_and_a_noise_changes_nothing_before_it(play):
    s, sound = banged()
    one, two = play(s, sound=sound)[0], play(s, sound=sound)[0]
    assert np.array_equal(one.measured, two.measured)
    without = play(s, sound=banged(loud=0.0)[1])[0]
    first = np.argmax(np.abs(one.command - without.command).max(1) > 0)
    assert 4.0 + MIC_LAG_S < first / HZ < 5.0


@recorded
def test_a_stop_is_obeyed_until_it_is_taken_back(play):
    s, sound = banged(at=5.0, seconds=9.0, directives=[Directive(3.0, "Don't move.", kind="hold"), Directive(6.5, "Carry on.", kind="release")])
    trace, body, _ = play(s, sound=sound)
    assert np.ptp(trace.command[round(3.6 * HZ) : round(6.4 * HZ)], axis=0).max() < 1e-6
    assert np.ptp(trace.command[round(6.6 * HZ) :], axis=0).max() > 1 and body.status["room_sound_plans"] == 0


@recorded
def test_loopys_own_words_reach_the_body_as_they_are_spoken(play):
    catalog, library = play_v62.assets()
    s = next(s for seed in range(20000, 20100) for s in generate("dev", seed, catalog) if any(x.who == "loopy" and x.t > 2 and len(x.words) > 5 for x in s.speech))
    line = next(x for x in s.speech if x.who == "loopy" and x.t > 2 and len(x.words) > 5)
    _, body, seen = play(s)
    during = [obs for obs in seen if line.t + 0.4 < obs["time"][0] - BEGIN < line.t + line.words[-1][2] - 0.2 and "playback_turn" in obs]
    assert during and all(obs["preview"] == pytest.approx(0.3) and np.abs(obs["own_audio"]).max() > 0.02 for obs in during)
    said = " ".join(w for w, *_ in line.words)
    assert any(obs["playback_words"] for obs in during) and all(obs["playback_prior_words"] + obs["playback_words"] in said for obs in during)


@recorded
def test_what_people_say_colours_the_mood_and_is_never_read_for_an_order(play):
    """The voice model has routed the transcript already. Loopy once froze here because somebody told another person to hold still."""
    words = [("hold", 0.0, 0.3), ("still", 0.3, 0.7), ("I", 0.8, 0.9), ("am", 0.9, 1.0), ("excited", 1.1, 1.7)]
    s, sound = banged(at=7.0, seconds=8.0, speech=[Speech(1.0, "p0", "hold still I am excited", "", words)])
    _, body, seen = play(s, sound=sound)
    assert body.status["last_spoken_control"] is None and not any("microphone_transcript" in obs for obs in seen)
    assert any(obs["modes"] == list(DEMEANOR["joyful"]) for obs in seen)  # which a mood that Loopy was told beforehand would have kept out


@pytest.mark.parametrize("d,wanted", [
    (Directive(1, "Nod three times.", [dict(skill="nod", count=3)]), dict(movement="nod", cycles=3, endpoint="return")),
    (Directive(1, "Look to your right.", [dict(skill="look", target="direction", name="right")]), dict(movement="look_right")),
    (Directive(1, "Tilt right, a lot.", [dict(skill="tilt", target="direction", name="right", size="large")]), dict(movement="tilt_right", size="large")),
    (Directive(1, "Act shy.", [dict(skill="shy")]), dict(instruction="Act shy.")),
    (Directive(1, "On the word 'boo', nod.", [dict(skill="nod", when="word", word="boo")]), dict(instruction="On the word 'boo', nod.")),
    (Directive(1, "Nod, then look up.", [dict(skill="nod"), dict(skill="look", target="direction", name="up")]), dict(instruction="Nod, then look up.")),
    (Directive(1, "Stop moving.", kind="stop"), dict(hold_across_interruptions=True)),
    (Directive(1, "Carry on.", kind="release"), dict(purpose="release")),
    (Directive(1, "You're delighted.", kind="state", modes=(0.9, 0.7, 0.6)), dict(affect="joyful")),
])
def test_an_order_reaches_play_as_its_voice_model_would_give_it(d, wanted):
    name, args = asked(d)
    assert valid_body_args(name, args) and wanted.items() <= args.items()
    assert ("movement" in args) == ("movement" in wanted)


@pytest.mark.parametrize("modes", [(0.1, 0.1, 0.2), (0.4, 0.2, 0.3), (-0.5, 0.3, 0.2), (0.7, 0.9, 0.7), (0.2, 0.5, 0.9), (1, 1, 1), (-1, 0, 0)])
def test_a_mood_is_one_that_the_voice_model_has_a_name_for(modes):
    config = GPTConfig(motion_available=True, gemma_body=True, conversational_body=True)
    tool = next(t["parameters"] for t in gpt_tools.catalog(config, set()) if t["name"] == "set_body_state")
    name, args = asked(Directive(1, "Now you feel different.", kind="state", modes=modes))
    assert name == "set_body_state" and set(args) == set(tool["required"]) == set(tool["properties"])
    assert args["affect"] in tool["properties"]["affect"]["enum"]
    assert all(play_v62.mood(m) == k for k, m in DEMEANOR.items())


def test_faces_are_placed_with_the_focal_lengths_of_the_sdk_as_in_play():
    view = play_v62.calibration()
    assert np.allclose([view.K[0, 0], view.K[1, 1]], [667, 556], atol=1) and view.D.any() and (view.width, view.height) == play_v62.PICTURE


def test_a_flag_that_flickers_is_on_as_often_as_was_measured_and_the_same_until_the_sounds_differ():
    def rows(voice_from):
        out = np.zeros((20000, 4), np.float32)
        out[:, 0], out[:, 2], out[:, 3] = 1, np.arange(20000) >= voice_from, np.arange(20000) % 5 / HZ
        return out
    one, two = (play_v62.flickering(rows(at), 7, 0.4, 0.2)[::5, 2] for at in (5000, 10000))
    assert one[1000:].mean() == pytest.approx(0.4, abs=0.04) and two[:2000].mean() == pytest.approx(0.2, abs=0.04)
    assert np.array_equal(one[:1000], two[:1000]) and not np.array_equal(one, two)
    lasts = np.diff(np.flatnonzero(np.diff(np.r_[0, one[1000:], 0])))[::2]
    assert 2 < lasts.mean() < 3
    stale = rows(0)
    stale[:, 3] = 1.0  # a reading from a second ago is no speech now
    assert not play_v62.flickering(stale, 7, 0.4, 0.2)[:, 2].any()


def test_plays_clock_and_helpers_are_put_back():
    kept = time.monotonic, asyncio.to_thread, asyncio.create_subprocess_exec
    loop = play_v62.Clock()
    with pytest.raises(ValueError), play_v62.simulated(loop, None):
        loop.until(BEGIN + 5)
        assert time.monotonic() == BEGIN + 5
        raise ValueError
    loop.close()
    assert (time.monotonic, asyncio.to_thread, asyncio.create_subprocess_exec) == kept


def test_an_answer_takes_its_time_after_the_one_that_was_called_off():
    loop, helper = play_v62.Clock(), SimpleNamespace(first=b"READY\n", ask=lambda message: message + b"!\n")
    with play_v62.simulated(loop, None):
        async def ask():
            pipe = play_v62.Piped(helper, lambda message, line: 0.3)
            assert await pipe.readline() == b"READY\n" and time.monotonic() == loop.now
            began = time.monotonic()
            pipe.write(b"one")
            first = asyncio.create_task(pipe.readline())
            await asyncio.sleep(0.1)
            first.cancel()
            pipe.write(b"two")
            assert await pipe.readline() == b"two!\n"
            return time.monotonic() - began
        assert loop.run_until_complete(ask()) == pytest.approx(0.6)
    loop.close()


def test_scenes_that_run_side_by_side_share_workers_but_each_keeps_its_own(monkeypatch):
    made = iter("abc")

    def brain(checkpoint):
        name = next(made)
        return SimpleNamespace(first=b"READY\n", ask=lambda message: name)
    monkeypatch.setattr(play_v62, "brain", brain)
    shared = play_v62.Brains(3)
    guests = [copy.copy(shared) for _ in range(6)]  # as six forked processes would have it
    assert [g.ask(b"") for g in guests] == list("abcabc") == [g.ask(b"") for g in guests]


@pytest.mark.skipif(not (play_v62.CHECKPOINT / "visual-interest.pt").is_file(), reason="needs the checkpoint")
def test_the_glance_head_sees_the_same_in_memory_that_was_used_before():
    """On the GPU box it did not, before ``watched`` turned oneDNN off."""
    torch = pytest.importorskip("torch")
    from body_gym.visual_interest import InterestMap

    saved = torch.load(play_v62.CHECKPOINT / "visual-interest.pt", weights_only=True, map_location="cpu")["weights"]
    head, exact = InterestMap().eval(), InterestMap().double().eval()
    head.load_state_dict(saved)
    exact.load_state_dict({k: v.double() for k, v in saved.items()})
    pair, kept = torch.randint(0, 255, (1, 6, 96, 160), dtype=torch.uint8), torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        with torch.inference_mode():
            old, new = (pair.double() / 255).chunk(2, dim=1)
            wanted = exact.layers(torch.cat((new, (new - old) * 4, (new - old).abs().amax(dim=1, keepdim=True) * 4), dim=1))[:, 0]
            for size in range(1000, 400000, 8000):
                used = torch.full((size,), float("nan"))
                del used
                assert torch.allclose(head(pair).double(), wanted, atol=1e-4)
    finally:
        torch.backends.mkldnn.enabled = kept


@pytest.mark.skipif(not (play_v62.CHECKPOINT / "adapter").is_dir() or "REACHY_FACE_PYTHON" not in os.environ, reason="needs the checkpoint, a GPU and MediaPipe")
def test_the_real_heads_recoil_from_glass_and_an_untouched_worker_says_the_same():
    from body_gym.v70.surprises import instead

    from loopy.paths import CHECKOUT_ROOT

    catalog, library = play_v62.assets()
    s = instead(generate("dev", 20051, catalog)[1], library, "glass")  # its gaze is level there. Looking up at a face, v62 finds no room to recoil

    class Tape:
        def __init__(self):
            self.own, self.rows = play_v62.brain(), []
            self.first = self.own.first

        def ask(self, message):
            self.rows.append((message, self.own.ask(message)))
            return self.rows[-1][1]
    tape = Tape()
    body = Installed(tape)
    trace = run(s, body, plant=Plant(s.seed), lanes={})
    assert body.status["faces"] > 0 and any(r["skill"] == "room_sound" and 0.4 < r["t"] - 10.02 < 1.0 for r in trace.labels)
    # The worker of Play with nothing of ours in it, except that this processor has to do its convolutions the plain way.
    script = Path(CHECKOUT_ROOT, "research/body-gym/body_gym/live_worker.py")
    start = f"import runpy, sys, torch; torch.backends.mkldnn.enabled = False; sys.argv = sys.argv[1:]; runpy.run_path({str(script)!r}, run_name='__main__')"
    tape.own.process.stdin.close()
    assert tape.own.process.wait() == 0
    plain = play_v62.Helper([os.environ["LOOPY_BODY_PYTHON"], "-u", "-c", start, script, play_v62.CHECKPOINT])
    assert plain.first == b"READY\n"
    for message, line in tape.rows:
        ours = json.loads(line)
        ours.pop("ran")
        assert ours == json.loads(plain.ask(message))
