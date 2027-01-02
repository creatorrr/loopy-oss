"""What she wants without saying it: when she is asked, what becomes of a wish, and that it moves nothing but a look. All of it is made up, and nothing here asks anybody."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from loopy.judgment import inner as I
from loopy.judgment import mood as M
from loopy.judgment.decide import Quick
from loopy.prompts.character import SCRAPS, on_her_mind
from loopy.providers import gpt_tools
from loopy.providers.decide import Decider
from loopy.providers.gpt_context import APPEND_BYTES, encode
from loopy.providers.gpt_live import FINE, HERS, TODAY, GPTConfig
from loopy.providers.thinker import ThinkClient
from tests.test_decide import Answers
from tests.test_gemini_runtime import until
from tests.test_gpt_live import patient_rig
from tests.test_live_mind import Room
from tests.test_live_visits import Crowd, visit
from tests.test_stream_body import bank, virtual  # noqa: F401

HARP = dict(open="The harp went by too fast.", much=2, to_myself="I want another look at that harp.", verb="look", where="to her left")


class Thinker:
    """Wishes the same each time, at the next look."""

    def __init__(self, wish=HARP):
        self.wish, self.asked, self.found = wish, [], []

    def ask(self, key, words, state, form):
        self.asked.append((key[1], state, form))
        self.found.append((key, words, self.wish, 2000.))
        return True

    def answers(self):
        found, self.found = self.found, []
        return found

    def status(self):
        return dict(asked=len(self.asked))


def lived(inner, seconds, *, talks=(0.,), quiet=lambda t: True, notes=None):
    for k in range(round(seconds / .5)):
        t = k * .5
        spoke = max(at for at in talks if at <= t)
        inner.step(t, spoke, quiet(t), lambda: (dict(minute=["x"]), {"to her left": 35., "up": "up"}), (notes if notes is not None else []).append)
    return [at for at, *_ in inner.thinker.asked]


def test_a_wish_is_read_or_there_is_none():
    assert I.read(HARP, 3., {"to her left"}) == I.Wish(3., "I want another look at that harp.", "The harp went by too fast.", "look", "to her left", 2)
    assert I.read(HARP, 3.).where == "" and I.read(HARP | dict(verb="say_later"), 3., {"to her left"}).where == ""
    for no in (dict(much=1), dict(much=None), dict(to_myself=" "), dict(to_myself="x" * 200), dict(verb="nothing"), dict(verb="nod")):
        assert I.read(HARP | no, 3., {"to her left"}) is None
    assert set(I.form(["up"])["required"]) == set(HARP) and I.form(["up"])["properties"]["where"]["enum"] == ["up", "nothing"]


def test_she_is_asked_once_when_a_pause_begins_and_once_when_it_is_long():
    assert lived(I.Inner(Thinker()), 200) == [6.5, 45.5]
    assert lived(I.Inner(Thinker()), 60, talks=(0., 10., 20., 30.)) == [6.5, 27., 47.5]  # never two in twenty seconds
    assert lived(I.Inner(Thinker()), 60, quiet=lambda t: t > 12) == [12.5, 45.5] and lived(I.Inner(Thinker()), 60, quiet=lambda t: False) == []


def test_a_wish_is_noted_and_gone_after_a_minute():
    inner, notes = I.Inner(Thinker()), []
    lived(inner, 60, notes=notes)
    assert notes == ["wants, and has not said it: I want another look at that harp."] * 2 and inner.now(60.) and inner.status()["wish"]["words"] == HARP["to_myself"] and inner.now(110.) is None and list(inner.lately) == [HARP["to_myself"]] * 2


def test_she_looks_only_in_the_quiet_and_seldom():
    inner = I.Inner(Thinker())
    lived(inner, 7.5)
    assert inner.look(7., 0.) is None  # it is only written down
    inner = I.Inner(Thinker(), "look")
    lived(inner, 7.5)
    assert inner.look(9., 0.) is None  # by then somebody may have asked for something
    assert inner.look(7., 0.) == (35., inner.wish._replace(where="to her left")) and inner.look(7., 0.) is None and not inner.wish.where
    inner.wish = inner.wish._replace(where="up")
    assert inner.look(7., 0.) is None and inner.wish.where == "up"  # nor so soon again
    inner.looked_at = -1e9
    assert inner.look(7., 0.)[0] == "up"
    inner.looked_at, inner.wish = -1e9, inner.wish._replace(where="to her left")
    assert inner.look(7., 32.) is None and inner.looked_at < 0  # she is looking there


def test_the_minute_has_the_talk_her_mood_and_the_places_and_no_order():
    room = Room(quick=Quick(Answers({"Look at this harp": dict(because="kind_to_her", strong=2)}), "shadow", "on"), inner=I.Inner(Thinker()))
    room.run(3.)
    room.say("Look at this harp")
    room.run(12.)
    [(_, state, form)] = room.mind.inner.thinker.asked
    assert state["minute"][-1].endswith("somebody: Look at this harp") and "s ago" in state["minute"][-1]
    assert state["now"]["here"] == ["the only one there, in front of her"] and state["now"]["she_feels"].startswith("glad") and state["places"] == ["the only one there", "to her left", "to her right", "up", "down at the desk"]
    assert form["properties"]["where"]["enum"][:-1] == state["places"]
    assert [n.what for n in room.mind.quick.happened.notes if "wants" in n.what] == ["wants, and has not said it: I want another look at that harp."]
    assert all("harp" not in what for _, what in room.mind.quick.happened.lately(room.now - 5000.))  # and her wishes do not go to the other house


def test_what_goes_wrong_in_her_ends_her_inner_voice_and_nothing_else():
    room = Room(quick=Quick(Answers(), "shadow"), inner=I.Inner(SimpleNamespace(answers=lambda: 1 / 0, status=dict)))
    room.run(1.)
    assert room.mind.inner is None and room.mind.quick is not None and "inner" not in room.mind.status()


NEWS = "I have lost my lighthouse"
TOLD = {NEWS: dict(because=("their_sorrow", .9), strong=2), "I like it here": dict(because="nothing", strong=0)}


def test_a_wish_and_the_news_behind_her_mood_are_only_for_those_who_were_there():
    """A wish may rest on a surprise that Ada has told her of in confidence."""
    room = Room(quick=Quick(Answers(TOLD), "shadow", "shadow"), inner=I.Inner(Thinker()))
    mind, quick, inner = room.mind, room.mind.quick, room.mind.inner
    now = lambda: room.now - mind.began  # noqa: E731
    mind.here = lambda: [("p1", "", 8., .9)]
    room.run(3.)
    room.say(NEWS)
    room.run(12.)
    assert inner.now(now()) and "something sad" in quick.why(now())
    mind.here = list
    room.run(16.)
    mind.here = lambda: [("p3", "", 8., .9)]
    room.run(1.)
    assert not inner.now(now()) and quick.why(now()) == "feels tender"  # somebody else, or Ada before she is known again
    mind.judge.read.watcher.names.called = lambda who: "Ada" if who in ("p1", "p3") else ""
    assert inner.now(now()) and "something sad" in quick.why(now())
    mind.here = lambda: [("p3", "Ada", 8., .9), ("p2", "", -30., .9)]
    room.run(1.)
    assert not inner.now(now()) and quick.why(now()) == "feels tender" and inner.status()["wish"]  # the recording still has it
    quick.mood.touch(now(), None, dict(mean_to_her=1.), 3., "Ada", now() - 25.)
    assert "Ada was mean to her" in quick.why(now())  # which is hers to tell


def test_what_was_said_before_somebody_came_in_is_not_in_the_minute_for_the_next_wish():
    room = Room(quick=Quick(Answers(TOLD), "shadow", "shadow"), inner=I.Inner(Thinker()))
    room.mind.here = lambda: [("p1", "", 8., .9)]
    room.run(3.)
    room.say(NEWS)
    room.run(12.)
    room.mind.here = lambda: [("p1", "", 8., .9), ("p2", "", -30., .9)]
    room.run(2.)
    room.say("I like it here")
    room.run(24.)
    (_, first, _), (_, last, _), *_ = room.mind.inner.thinker.asked
    assert NEWS in json.dumps(first) and "something sad" in json.dumps(first)
    assert NEWS not in json.dumps(last) and "I like it here" in json.dumps(last) and "something sad" not in json.dumps(last) and last["now"]["lately_she_wished"] == []
    assert room.mind.inner.now(room.now - room.mind.began)  # and that wish is for both


def test_only_noted_it_moves_nothing():
    def lived_(inner):
        room = Room(seed=2, quick=Quick(Answers(), "shadow"), inner=inner)
        room.run(3.)
        room.say("Look at this harp")
        room.run(14.)
        return room.rows, room.done
    assert lived_(I.Inner(Thinker())) == lived_(I.Inner(Thinker(), "look")) == lived_(None)  # the look goes through the voice's own way to the body


async def test_the_model_is_asked_for_a_form_and_an_answer_that_is_none_is_a_fault():
    seen = []

    def answer(request):
        seen.append(json.loads(request.content))
        text = json.dumps(HARP) if len(seen) == 1 else "no form"
        return httpx.Response(200, json=dict(output=[dict(type="reasoning"), dict(type="message", content=[dict(type="output_text", text=text)])], usage=dict(input_tokens=1000, input_tokens_details=dict(cached_tokens=500), output_tokens=100)))
    d = Decider(ThinkClient("no key", transport=httpx.MockTransport(answer)), context=I.ABOUT, price=1., what="Her inner voice")
    for k in range(2):
        d.ask(("wish", k), "", dict(minute=["x"]), I.form(["up"]))
        await until(lambda k=k: d.asked == k + 1 and not d.going)
    assert [a for _, _, a, _ in d.answers()] == [HARP] and d.faults == 1 and d.usd == pytest.approx(2 * (500 * 8e-6 + 500 * .4e-6 + 100 * 40e-6))
    assert seen[0]["store"] is False and seen[0]["text"]["format"]["schema"] == I.form(["up"]) and seen[0]["instructions"] == I.ABOUT
    await d.close()


# In the app


class Judging:
    began, watches = 0., False

    def __init__(self, inner, feel="on"):
        self.inner, self.quick = inner, Quick(Answers(), "shadow", feel)

    def __getattr__(self, name):
        return dict(floor=lambda *_, **__: True, ours=lambda *_: True)[name] if name in ("floor", "ours") else lambda *_, **__: None


@pytest.mark.parametrize("mode", ["look", "write"])
async def test_a_look_of_her_own_goes_the_way_of_one_that_was_asked_for_and_the_voice_hears_nothing_of_it(mode):
    now, moved = [100.], []
    inner = I.Inner(Thinker(), mode)
    mind = Judging(inner)
    async with patient_rig(clock=lambda: now[0], judging=lambda: mind, own_mind="all") as (provider, peer, outputs):
        outputs.body_tool = lambda effect, args, **_: moved.append(args) or dict(status="queued", result="Queued.")
        now[0] += 10
        inner.places = {"to her left": 35.}
        inner.wish, inner.quiet_at = I.read(HARP, now[0], inner.places), now[0]
        before = len(peer.sent)
        await asyncio.sleep(.15)
        if mode == "write":
            assert not moved
            return
        [args] = moved
        assert (args["movement"], args["degrees"], args["endpoint"]) == ("look_left", 35., "return") and not args["hold_across_interruptions"]
        provider.offer_movement(dict(id=1, movement="look left", phase="start", source="request"), now[0] + 5)
        await asyncio.sleep(.1)
        assert not [e for e in peer.sent[before:] if "look" in json.dumps(e)]  # everything that is pushed can make her talk
        assert [n.what for n in mind.quick.happened.notes][0] == "looks left of its own accord" and "harp" not in json.dumps(mind.quick.happened.lately(now[0]))  # that goes to the other house


@pytest.mark.parametrize("ago, looks", [(30., False), (90., True)])
async def test_a_silent_look_waits_a_while_after_something_that_she_has_just_done_because_she_wanted_to(ago, looks):
    now, moved = [100.], []
    inner = I.Inner(Thinker(), "look")
    mind = Judging(inner)
    async with patient_rig(clock=lambda: now[0], judging=lambda: mind, own_mind="all") as (provider, _, outputs):
        outputs.body_tool = lambda effect, args, **_: moved.append(args) or dict(status="queued", result="Queued.")
        now[0] += 100
        provider.will = SimpleNamespace(moved=now[0] - ago, offer=lambda _: None)
        inner.places = {"to her left": 35.}
        inner.wish, inner.quiet_at = I.read(HARP, now[0], inner.places), now[0]
        await asyncio.sleep(.15)
        assert bool(moved) == looks


async def test_no_look_of_her_own_while_somebody_talks_or_has_asked_for_something():
    for busy in ("voice", "call", "movement"):
        now, moved = [100.], []
        inner = I.Inner(Thinker(), "look")
        mind = Judging(inner)
        async with patient_rig(clock=lambda: now[0], judging=lambda: mind, own_mind="all") as (provider, peer, outputs):  # noqa: B023
            outputs.body_tool = lambda effect, args, **_: moved.append(args) or dict(status="queued", result="Queued.")  # noqa: B023
            now[0] += 10
            if busy == "voice":
                provider._last_sent_voice = now[0] - 1
            elif busy == "call":
                peer.delegate("something", 100)
                await until(lambda: provider.functions.requests)  # noqa: B023
            else:
                provider._moved_at = now[0] - 1
            inner.places = {"to her left": 35.}
            inner.wish, inner.quiet_at = I.read(HARP, now[0], inner.places), now[0]
            await asyncio.sleep(.1)
            assert not moved and inner.wish.where, busy


async def test_asked_what_she_is_thinking_she_can_tell_the_truth():
    mind = Judging(I.Inner(Thinker()))
    async with patient_rig(judging=lambda: mind, own_mind="all") as (provider, peer, _):
        assert "own_mind" in provider.functions.validators and "What goes on in you" in peer.session["instructions"]
        now = provider.clock()
        mind.quick.mood.touch(now, None, dict(mean_to_her=.9), 3., "Ada")
        mind.inner.wish = I.read(HARP, now)
        peer.user("Loopy, what are you thinking?", 100, 700)
        await until(lambda: provider._decided_user)
        peer.function("own_mind", 720)
        await until(lambda: peer.results, timeout=2)
        assert peer.results[0]["mood"] == "Loopy feels hurt, because Ada was mean to her and meant it" and peer.results[0]["thought"] == HARP["to_myself"] and peer.results[0]["accepted"]
        mind.inner.wish = I.read(HARP, now - 100)
        mind.quick.mood.wake()
        provider.config = replace(provider.config, talk=("run", 1))  # as in Play, where a new connection finds the same on her mind
        today = "; ".join(on_her_mind(("run", 1))[:3])
        assert provider._own_mind() == dict(mood="Loopy feels fine", thought=today, tell="Asked how she feels, only the mood. " + TODAY)
        mind.quick.happened.note("she", "feels tender, because something sad has happened to Ada", now)
        mind.quick.happened.note("she", "feels fine", now)
        assert provider._own_mind() == dict(mood="Loopy feels fine, and a moment ago she felt tender, because something sad has happened to Ada", tell=HERS)  # and no daydream beside that
        mind.quick.feel, known, mind = "shadow", mind, None
        assert provider._own_mind() == dict(thought=today, tell=TODAY)  # and never "nothing in particular"
        known.inner.wish = I.read(HARP, provider.clock())  # while her body recovers nobody judges, and she still knows what she wants
        assert provider._own_mind() == dict(thought=HARP["to_myself"], tell=HERS)
        provider._knew = None
        assert provider._own_mind() == dict(mood="She can't tell just now.", tell=HERS)
        provider.config = replace(provider.config, own_mind="wishes")
        assert provider._own_mind() == dict(thought=today, tell=TODAY)
    async with patient_rig() as (provider, peer, _):
        assert "own_mind" not in provider.functions.validators and "What goes on in you" not in peer.session["instructions"]


def test_what_is_on_her_mind_fits_into_one_message_to_her():
    """Her own helper gives it to her as it is, and GPT-Live takes 500 bytes at a time."""
    longest = "; ".join(sorted(SCRAPS, key=lambda scrap: -len(scrap.encode()))[:3])
    assert len(encode(dict(kind="response_opportunity", content=dict(status="found", mood=FINE, thought=longest, tell="Asked how she feels, only the mood. " + TODAY))).encode()) <= APPEND_BYTES


async def test_she_looks_back_when_somebody_begins_to_speak_and_nobody_was_answered_by_it():
    now, moved, spoke = [100.], [], []
    mind = Judging(I.Inner(Thinker(), "look"))
    mind.somebody_since = lambda at: any(t > at for t in spoke)
    async with patient_rig(clock=lambda: now[0], judging=lambda: mind, own_mind="all") as (provider, peer, outputs):
        outputs.body_tool = lambda effect, args, **_: moved.append(args) or dict(status="released" if args["purpose"] == "release" else "queued", result="Done.")
        now[0] += 10
        mind.inner.places = {"to her left": 35.}
        mind.inner.wish, mind.inner.quiet_at = I.read(HARP, now[0], mind.inner.places), now[0]
        await until(lambda: moved)
        assert provider._moved_at < 100.  # whoever still waits for an answer has not got it with that
        now[0] += 1.
        await asyncio.sleep(.1)
        assert len(moved) == 1
        spoke.append(now[0])
        await until(lambda: len(moved) > 1)
        before = len(peer.sent)
        provider.offer_movement(dict(id=1, movement="look left", phase="cancelled", source="request"), now[0] + 5)
        await asyncio.sleep(.1)
        assert [a["purpose"] for a in moved] == ["request", "release"] and not [e for e in peer.sent[before:] if "look" in json.dumps(e)]


async def test_without_the_quick_decision_she_has_no_wishes_and_still_a_voice():
    mind = Judging(I.Inner(Thinker(), "look"))
    async with patient_rig(judging=lambda: mind, own_mind="all") as (provider, peer, _):
        mind.quick = None
        await asyncio.sleep(.1)
        assert provider.ready
    room = Room(quick=Quick(Answers(), "shadow", "on"), inner=I.Inner(Thinker(), "look"))
    room.run(1.)
    room.mind.quick.step = lambda *a, **k: 1 / 0
    room.run(1.)
    assert room.mind.quick is None and room.mind.inner is None


async def test_in_its_shadow_nobody_asks_her_helper_how_she_feels():
    """It could only say "nothing in particular", also right after an insult."""
    for kind, asked in (("wishes", False), ("all", True)):
        async with patient_rig(own_mind=kind) as (_, peer, _):
            text = " ".join(peer.session["instructions"].split())
            assert "What goes on in you" in text and ("how do you feel?" in text) == asked and "‘How are you?’ in a hello is only a hello" in text
            tool = next(t for t in gpt_tools.catalog(GPTConfig(own_mind=kind), ()) if t["name"] == "own_mind")
            assert ("how do you feel?" in tool["description"]) == asked


def test_a_look_of_her_own_does_not_keep_her_from_whoever_speaks(bank, virtual):  # noqa: F811
    async def go():
        async with visit(bank, Crowd(p1=0.)) as (p, v):
            await asyncio.sleep(3)
            looked = p.host.clock()
            p.ask(movement="look_left", degrees=45, endpoint="return", speed="slow")
            await asyncio.sleep(1.2)
            assert p.motion.pose.yaw > 15 and not v.mind.somebody_since(looked)
            began, saying = p.host.clock(), asyncio.create_task(v.say("My oldest goose died this morning."))
            while not v.mind.somebody_since(looked) and p.host.clock() - began < 3.:
                await asyncio.sleep(.02)
            assert p.host.clock() - began < 1.
            p.ask("Resume autonomous attention.", purpose="release")
            await asyncio.sleep(1.5)
            assert abs(p.motion.pose.yaw) < 12
            await saying
    virtual(go())


def test_a_look_of_her_own_ends_by_itself(bank, virtual):  # noqa: F811
    async def go():
        async with visit(bank, Crowd(p1=0.)) as (p, v):
            await asyncio.sleep(3)
            assert p.ask(movement="look_left", degrees=35, endpoint="return", speed="slow")["status"] in ("accepted", "queued")
            yaws = []
            for _ in range(90):
                await asyncio.sleep(.1)
                yaws.append(p.motion.pose.yaw)
            assert 28 < max(yaws) < 42 and abs(yaws[-1]) < 8, [round(y) for y in yaws[::5]]
    virtual(go())


def test_the_causes_are_told_apart():
    assert set(M.WORTH) - {"fright"} == set(M.CAUSES) - {"nothing"} == set(M.WHY) - {"fright"}
