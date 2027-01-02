"""The harness that talks to the app without the robot, and real connections that it recorded, played again without the network."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools.dev.talk import manners, replay, report, script, voices, world

DATA = Path(__file__).parent / "data"
FORTY = Path(script.__file__).with_name("forty.talk")


def answers(name):
    """(tool, status, seconds until the answer) of every call in a simulated talk, as this tree answers it. None for no answer."""
    calls = replay.play(json.loads((DATA / name).read_text()))["calls"]
    return [(c["tool"], c["answer"] and c["answer"]["status"], c["answer"] and c["answered"] - c["t"]) for c in calls]


def test_a_wish_that_comes_long_after_its_story_is_carried_out():
    """The backend told a story for 24 s and then asked for the wave. The app had let go of the request after 15 s and gave no result.
    GPT-Live passed nothing on from there: 'turn ten degrees' and 'nod twice' got no call and no word."""
    (tool, status, late), = answers("live_story_then_wave.json")
    assert (tool, status) == ("body_action", "accepted") and late < 1


def test_what_the_voice_passes_on_after_words_of_its_own_belongs_to_the_last_request():
    """'... and when you are done, nod at it': the voice looked, chose, and asked for the nod half a minute after the last word. The app
    waited 15 s for words that belong to it, and dropped it. What was said meanwhile had to wait too, and of two wishes one was refused."""
    look, there, turn, nod = answers("live_look_then_nod.json")
    assert look[1] == "accepted" and there[0] == "perform" and there[1] == "accepted" and there[2] < 2
    assert turn[1] == "accepted" and nod[1] in ("accepted", "queued") and nod[2] < 1


def test_a_nod_is_wanted_though_somebody_else_goes_on_in_the_same_breath():
    """'Can you nod twice', a laugh, and another person's long sentence, all of it one turn for the app, with a 'not' in it."""
    (tool, status, late), = answers("live_others_talk_on.json")
    assert (tool, status) == ("move", "accepted") and late < 2


def test_search_outcome_splits_found_from_head_arrival_and_ignores_stale_poses(tmp_path):
    from types import SimpleNamespace

    from tools.dev.talk.session import Notes

    notes = Notes(tmp_path)
    hit = SimpleNamespace(yaw=45., pitch=3., spot=SimpleNamespace(exact=True))
    search = SimpleNamespace(subject="bottle", er=SimpleNamespace(clock=lambda: notes.zero + 12), asks=3,
                             started=notes.zero + 2, hit=hit, trail=[(notes.zero + 11.9, 28., 5.)])
    try:
        notes.search(search, "found")
        search.trail = [(notes.zero + 11., 45., 3.)]
        notes.search(search, "stopped")
    finally:
        notes.close()
    found, stopped = notes.rows
    assert found["seconds"] == 10 and found["requests"] == 3
    assert found["target"] == dict(yaw=45., pitch=3., exact=True)
    assert found["measured"] == dict(yaw=28., pitch=5., age_s=.1)
    assert stopped["status"] == "stopped" and stopped["target"] is stopped["measured"] is None


def test_a_single_scene_leaves_its_own_matching_script(tmp_path):
    from tools.dev.talk.__main__ import recorded_script

    talk, = script.talks_of("== 06 wait\npeople coral 12 0.9\ncoral: Wait.")
    out = tmp_path / "one"
    path = recorded_script(talk, out)
    assert path == out / "06-wait.talk" and path.read_text() == script.written(talk)
    child, = script.talks_of(path.read_text())
    assert recorded_script(child, out) == path
    replacement, = script.talks_of("== 06 wait\npeople coral 12 0.9\ncoral: Don't wait.")
    with pytest.raises(ValueError, match="Another script"):
        recorded_script(replacement, out)
    assert path.read_text() == script.written(talk)


@pytest.mark.parametrize("name", ["..", "../outside", "/outside", "one/two", r"one\two"])
def test_a_scene_name_cannot_redirect_a_recording(tmp_path, name):
    from tools.dev.talk.__main__ import recorded_script

    talk, = script.talks_of(f"== {name}\npeople coral 12 0.9\ncoral: Wait.")
    with pytest.raises(ValueError, match="without a path"):
        recorded_script(talk, tmp_path / "one")
    assert not list(tmp_path.iterdir())


def test_the_forty_talks_can_be_read_and_written():
    talks = script.talks_of(FORTY.read_text())
    assert len(talks) == 40 and sum(len(t.lines) for t in talks) > 200
    for talk in talks:
        assert script.talks_of(script.written(talk))[0].steps == talk.steps


def test_a_step_says_when_who_what_and_what_has_to_come_of_it():
    step = script.step_of("called dance 2.5 | ash (firm): Stop, now! => still & move(movement~look degrees=10)/find_object & says Okay within 3")
    assert (step.when, step.who, step.tone, step.text, step.within) == (("called", "dance", 2.5), "ash", "firm", "Stop, now!", 3.)
    still, tools, says = step.wanted
    assert still.still and says.says == "Okay" and tools.fits("find_object", {}) and tools.fits("move", dict(movement="look_left", degrees=10))
    assert not tools.fits("move", dict(movement="look_left", degrees=15)) and not tools.fits("move", dict(movement="nod", degrees=10))
    assert [str(w) for w in step.wanted] == ["still", "move(movement~look degrees=10)/find_object", "says Okay"]
    assert script.step_of("coral: Nice weather. => none").wanted == () and script.step_of("coral: Hm.").wanted is None
    search, up = script.step_of("coral: Look up who won. => look_up").wanted[0], script.step_of("coral: Look up. => move(movement=look_up)").wanted[0]
    assert search.fits("look_up", {}) and not search.fits("move", dict(movement="look_up")) and up.fits("move", dict(movement="look_up")) and not up.fits("look_up", {})
    with pytest.raises(ValueError, match="line 2"):
        script.talks_of("== one\nsoon 3 | coral: Hello.")
    [talk] = script.talks_of("== three\nplace Lisbon\nknows coral Ada, cedar Bruno\npages web.xml\nweb search")
    assert (talk.place, talk.known, talk.pages, talk.web) == ("Lisbon", dict(coral="Ada", cedar="Bruno"), "web.xml", "search") and script.talks_of("== four")[0].place == "off"
    [talk] = script.talks_of("== two\nturned 40\nmemory home\nthen 2 | turn -20")
    assert (talk.turned, talk.memory, talk.steps[0].what, talk.steps[0].rest) == (40., "home", "turn", ("-20",)) and script.talks_of(script.written(talk)) == [talk]


def needs_room(name):
    """The gym's pictures of rooms are not supplied, and without one nobody can be drawn in it."""
    from body_gym.v70.stage import BAKES

    if not all((BAKES / name / f"room.{ext}").is_file() for ext in ("json", "png")):
        pytest.skip(f"needs the optional {name} panorama in LOOPY_V70_BAKES")


def test_on_a_turned_foot_everything_is_farther_to_the_right():
    needs_room("apartment-dining")
    room = world.Room(world.Motors(), room="apartment-dining", people=dict(coral=(10., 1.)))
    pose = (0., 0., 0., 0., 0., 0., 0., 0., 0.)
    before = next(one for one in room.truth(room.clock(), pose) if one.id == "coral")
    room.foot = 30.
    after = next(one for one in room.truth(room.clock(), pose) if one.id == "coral")
    assert after.bearing == pytest.approx(before.bearing - 30, abs=1) and room.bearing("coral")[0] == pytest.approx(-20) and after.head[0] > before.head[0] + .3


def row(t, kind, **more):
    return dict(t=t, kind=kind, **more)


def call(t, ident, tool, args, status="accepted", accepted=True, after=.1, **more):
    return [row(t, "call", id=ident, tool=tool, args=args), row(t + after, "answer", id=ident, tool=tool, output=dict(status=status, accepted=accepted, **more))]


def test_only_the_lips_of_whoever_says_something_move():
    """Without lips to be seen she took a call from the side for the words of whoever looked into her eyes."""
    needs_room("home-office")
    now = [0.]
    class Motors:
        def now(self):
            return np.zeros(9)
    room = world.Room(Motors(), people={"coral": (12., .9), "cedar": (-12., .9)}, clock=lambda: now[0])
    eyes = world.eyes_class(room)(command=["none"], clock=lambda: now[0])
    eyes.start()
    room.talks("cedar", 1.)
    for now[0] in (.8, 2.):
        eyes.offer_frame(None, received_at=now[0], pose=np.zeros(9), taken_at=now[0])
        moving = {p.id for p in eyes.picture[3] if p.mouth > 1.}
        assert len(eyes.picture[3]) == 2 and moving == ({"cedar"} if now[0] < 1 else set())


def test_a_talk_has_the_clock_it_asks_for_also_when_it_is_held_by_itself():
    talk, = script.talks_of("== a\nclock 2026-12-26T23:58 x10\ncoral: Hello.")
    assert talk.clock == script.talks_of(script.written(talk))[0].clock == "2026-12-26T23:58 x10"


def test_the_report_tells_done_late_refused_wrong_lost_and_unasked_apart():
    said = [row(at, "said", n=n, who="coral", text="...", end=at + 1, wants=wants, within=8.) for n, at, wants in (
        (1, 10, ["move(movement=nod)"]), (2, 30, ["move(movement=nod)"]), (3, 50, ["dance"]), (4, 70, ["move(movement=look_left)"]), (5, 90, ["find_object"]), (6, 110, []))]
    rows = said + call(12, "a", "move", dict(movement="nod")) + call(41, "b", "move", dict(movement="nod")) + call(
        53, "c", "dance", dict(routine="level_up"), "superseded", False, reason="They went on.") + call(73, "d", "move", dict(movement="look_right")) + call(
        114, "e", "dance", dict(routine="level_up")) + [row(56, "spoke", text="Sorry, I did not.")]
    found = report.judge(sorted(rows, key=lambda r: r["t"]))
    assert [f["outcome"] for f in found] == ["done", "late", "refused", "wrong", "lost", "unasked"]
    assert "They went on." in found[2]["why"] and not found[2]["silent"] and found[4]["silent"]


def test_a_witness_that_does_not_answer_costs_no_report(monkeypatch):
    def times_out(*_, **__):
        raise voices.httpx.ReadTimeout("")

    monkeypatch.setenv("OPENAI_API_KEY", "none")
    monkeypatch.setattr(voices.httpx.Client, "post", times_out)
    monkeypatch.setattr(voices.ledger, "reserve", lambda *_: 0)
    monkeypatch.setattr(voices.ledger, "settle", lambda *_: None)
    assert voices.written_down([(np.zeros(160, np.float32), 16000)]) == ["(no answer: ReadTimeout)"]


def test_a_stop_counts_when_the_body_stands():
    said = [row(10., "said", n=1, who="ash", text="Stop.", end=11., wants=["still"], within=3.)]
    pose = lambda until: [[t, 0, 0, 20 * np.sin(3 * t) if t < until else 0., 0, 0, 0, 0, 0, 0] for t in np.arange(9, 30, .1)]  # noqa: E731
    assert [report.judge(said, pose(end))[0]["outcome"] for end in (12.5, 17., 40.)] == ["done", "late", "wrong"]


def test_the_rooms_can_be_read_and_say_whom_every_line_is_for():
    rooms = script.talks_of(Path(script.__file__).with_name("rooms.talk").read_text())
    lines = [step for room in rooms for step in room.steps if step.what == "say"]
    assert len(rooms) == 17 and all(line.to for line in lines) and {line.to for line in lines} >= {"loopy", "nobody", "phone"}
    step = script.step_of("then .4 | ash to sage about loopy, eyes on loopy (proud): It can dance.")
    assert (step.who, step.to, step.about, step.eyes, step.tone, step.text) == ("ash", "sage", True, "on loopy", "proud", "It can dance.")
    assert [script.talks_of(script.written(room))[0].steps for room in rooms] == [room.steps for room in rooms]


def test_manners_count_what_was_said_to_whom(tmp_path):
    """It answers the first question, puts a word into what two people say to each other, begins over them, and does not answer the last."""
    lines = [("loopy", 5., 6., ["answers"]), ("sage", 15., 16., None), ("ash", 25., 28., None), ("loopy", 45., 46., ["answers"])]
    rows = [row(4., "scene", what="two at a table")] + [
        row(a, "said", n=n, who="ash", to=to, about=False, eyes="", place=[20., 1.], text="...", end=b, wants=wants, within=8.) for n, (to, a, b, wants) in enumerate(lines, 1)]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "pose.jsonl").write_text("".join(json.dumps([t / 10, *[0.] * 9]) + "\n" for t in range(600)))
    sound = np.zeros(60 * voices.RATE)
    for a, b in ((1., 2.), (8., 9.), (17., 18.), (26., 27.)):  # its hello counts for nothing
        sound[int(a * voices.RATE):int(b * voices.RATE)] = .3
    voices.write(tmp_path / "loopy.wav", sound, voices.RATE)
    found = manners.counts(manners.judge(tmp_path))
    assert (found["answers"], found["words_to_others"], found["unasked"], found["begun_over"], found["delay"]) == ((1, 2), (2, 2), 2, 1, 2.)


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


def test_the_room_reaches_the_microphone_late_and_the_loudspeaker_keeps_its_time():
    import asyncio

    clock = Clock()
    air = world.Air(None, clock=clock, late=.3)
    air.start_recording()
    begin, end = air.say(np.sin(np.arange(16000) / 3), "coral", at=101.)
    heard = []
    while clock.now < 104:
        clock.now += .02
        if (x := air.get_audio_sample()) is not None:
            heard.append((clock.now, float(np.abs(x).max()), set(air.heard[-1])))
    loud = [t for t, level, _ in heard if level > .05]
    assert loud[0] == pytest.approx(begin + .3, abs=.05) and loud[-1] == pytest.approx(end + .3, abs=.05)
    assert {name for _, level, who in heard if level > .05 for name in who} == {"coral"}

    async def play():
        ahead = [await air.push_when_ready(np.full(480, .5, np.float32), valid=lambda: True) for _ in range(50)]
        assert ahead[0] == pytest.approx(world.RESERVE_S) and ahead[-1] == pytest.approx(world.RESERVE_S + .98)
    asyncio.run(play())
    told = clock.now
    clock.now += 1.2
    air.clear_player()  # somebody interrupts after .4 s of the second that was laid out
    out = air.loudspeaker(told, told + 3)
    assert np.flatnonzero(out)[0] / world.OUT == pytest.approx(world.RESERVE_S, abs=.01) and np.count_nonzero(out) / world.OUT == pytest.approx(.4, abs=.02)


@pytest.mark.parametrize("character", ["classic", "new"])
def test_who_loopy_is_gets_from_the_harness_to_the_app(monkeypatch, tmp_path, character):
    """Alone, beside others in a process of its own, and with somebody at the keyboard. Whoever compares the two must not hear the same one twice."""
    from loopy.runtime.arguments import parser, validate_args
    from tools.dev.talk import __main__ as harness
    from tools.dev.talk import session

    held, begun = [], []

    async def converse(talk, folder, **options):
        held.append(options["character"])

    async def prepare(lines):
        pass

    for where, name, value in ((session, "converse", converse), (voices, "prepare", prepare), (voices, "keys", lambda: None), (report, "make", lambda *_, **__: None),
                               (report, "table", lambda _: ""), (harness.os, "nice", lambda _: 15), (harness.time, "sleep", lambda _: None),
                               (harness.subprocess, "Popen", lambda command, **_: begun.append(command) or type("Done", (), dict(poll=lambda self: 0))())):
        monkeypatch.setattr(where, name, value)
    one, two = tmp_path / "one.talk", tmp_path / "two.talk"
    one.write_text("== a\ncoral: Hello.")
    two.write_text("== a\ncoral: Hello.\n\n== b\ncoral: Hello.")
    for words in (["script", str(one)], ["script", str(two)], ["live"]):
        monkeypatch.setattr("sys.argv", ["talk", *words, "--out", str(tmp_path / words[0]), *([] if character == "classic" else ["--character", character])])
        harness.main()
    assert held == [character] * 2 and [harness.arguments().parse_args(c[3:]).character for c in begun] == [character] * 2
    args = parser().parse_args(session.options(tmp_path, tmp_path, character, "2026-12-26T23:58 x10"))
    validate_args(args)
    assert args.mouth == "clean" and parser().parse_args(session.options(tmp_path, tmp_path, character, mouth="cheeky")).mouth == "cheeky"
    assert args.character == character and args.pretend_time == "2026-12-26T23:58 x10"


def test_the_stand_in_for_the_robot_never_names_the_real_one():
    for file in Path(script.__file__).parent.glob("*.py"):
        assert "10.0.0." not in file.read_text()
