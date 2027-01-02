"""What Loopy wants herself (``--will on``): it is done now and then, never during a hold or while people talk, and nobody's request waits for it."""

import asyncio
import json
import math
from types import SimpleNamespace

import pytest

from loopy.judgment.meant import LOOPY, OTHERS
from loopy.providers import gpt_tools, her_will
from loopy.providers.errands import Errands
from loopy.providers.her_will import Will
from tests.test_gemini_runtime import until
from tests.test_gpt_live import late_call, patient_rig
from tests.test_meant_for_the_voice import Mind as Judging


class Mind(Judging):
    began, downcast, quick = 0., False, None

    def __init__(self, line=None, people=1):
        super().__init__()
        self.newest, self.people = line, people

    def here(self):
        return [("a", "", 0., 1.)] * self.people

    def most(self, begin, end):
        return None


class willing:
    """The provider with a will of her own, and what the body says of itself."""

    def __init__(self, body="attending", **options):
        self.body, self.mind = dict(body=body), Mind()
        self.rig = patient_rig(judging=lambda: self.mind, body_context=lambda now: self.body, **options)

    async def __aenter__(self):
        provider, self.peer, self.outputs = await self.rig.__aenter__()
        provider.functions.will = provider.will = Will(provider, 0)
        self.provider = provider
        return self

    async def __aexit__(self, *wrong):
        await self.rig.__aexit__(*wrong)

    async def wants(self, name, offset=60000, n=1, **args):
        """She passes something on when nobody has asked for anything."""
        self.peer.function(name, offset, **args)
        await until(lambda: len(self.peer.results) == n, timeout=3)
        return self.peer.results[-1]


async def test_what_she_wants_herself_is_done_and_then_not_again_for_a_while():
    async with willing() as her:
        first = await her.wants("move", movement="nod")
        assert first["accepted"] and len(her.outputs.effects) == 1
        again = await her.wants("move", 62000, 2, movement="shake")
        assert not again["accepted"] and "only just moved" in again["reason"] and "Stay quiet" in again["reason"] and len(her.outputs.effects) == 1


@pytest.mark.parametrize("body, line, sad, why", [
    ("still requested", None, False, "keep still"), ("performing", None, False, "moving already"), ("attending", OTHERS, False, "people are talking"), ("attending", None, True, "the moment"), ("attending", LOOPY, False, "")])
async def test_it_is_never_done_during_a_hold_or_while_people_talk_or_in_a_sad_hour(body, line, sad, why):
    async with willing(body) as her:
        her.mind.downcast = sad
        her.mind.newest = line and (0., line, 3., (), her.provider.clock() - 1)
        told = await her.wants("move", movement="nod")
        assert told["accepted"] == (not why) and why in told.get("reason", "") and len(her.outputs.effects) == (not why)


@pytest.mark.parametrize("name, args", [("runtime_sleep", {}), ("keep_in_mind", dict(action="forget", called="everything")), ("body_action", dict(action="release")), ("body_action", dict(action="stop_tracking")), ("feedback", dict(note="They are nice."))])
def test_some_things_are_for_people_to_say(name, args):
    will = Will(SimpleNamespace(judging=lambda: None, body_context=None, captions={}, _last_sent_voice=-math.inf))
    assert will.why_not(gpt_tools.normalize(name, args), 100.) == "that is for people to say"


async def test_a_stop_is_never_weighed():
    async with willing("still requested") as her:
        assert (await her.wants("body_action", action="stop"))["accepted"]


async def test_what_somebody_asks_for_does_not_wait_for_her_moods():
    """Not even when she tells a long story first, and has only just moved herself."""
    async with willing() as her:
        assert (await her.wants("move", 20000, movement="wiggle"))["accepted"]
        her.peer.user("Tell me a story and then nod.", 60000, 62000)
        await until(lambda: her.provider._decided_user, timeout=3)
        her.peer.function("move", 95000, movement="nod")
        await until(lambda: len(her.peer.results) == 2, timeout=3)
        assert her.peer.results[-1]["accepted"] and len(her.outputs.effects) == 2


async def test_what_she_says_she_will_do_is_an_answer_to_whoever_spoke():
    """So nobody counts how lately she moved, and people who speak to each other still get nothing of it."""
    async with willing() as her:
        assert (await her.wants("move", 20000, movement="wiggle"))["accepted"]
        her.peer.user("Somebody has dropped a tuba into the harbour.", 60000, 62000)
        her.peer.emit("output_transcript.delta", delta="Let me look over there.", start_ms=63500, end_ms=65000)
        await until(lambda: her.provider._decided_user, timeout=3)
        her.peer.function("move", 65500, movement="look_left")
        await until(lambda: len(her.peer.results) == 2, timeout=3)
        assert her.peer.results[-1]["accepted"]
        her.provider.functions.ours = lambda begin, end: False
        her.peer.user("Did you see that?", 90000, 91000)
        her.peer.function("move", 92000, movement="look_left")
        await until(lambda: len(her.peer.results) == 3, timeout=3)
        assert not her.peer.results[-1]["accepted"] and "to each other" in her.peer.results[-1]["reason"]


async def test_her_own_words_end_no_hold_that_somebody_asked_for():
    async with willing("still requested") as her:
        her.peer.user("Do you ever wonder who steers the moon?", 1000, 3000)
        her.peer.emit("output_transcript.delta", delta="All the time. I will just look.", start_ms=4000, end_ms=5000)
        await until(lambda: her.provider._decided_user, timeout=3)
        her.peer.function("look_around", 5200) if "look_around" in her.provider.functions.validators else her.peer.function("move", 5200, movement="look_left")
        await until(lambda: her.peer.results, timeout=3)
        assert "keep still" in her.peer.results[0]["reason"] and not her.outputs.effects
        her.peer.user("Now turn to the left.", 9000, 10000)
        her.peer.function("move", 10200, movement="look_left")
        await until(lambda: len(her.peer.results) == 2, timeout=3)
        assert her.peer.results[1]["accepted"]


@pytest.mark.parametrize("line, points, people, words, says, moves", [
    (OTHERS, -2., 2, "The goose has stolen your hat again. After her, you lazy pirate.", "Geese have no manners.", False),
    ("unclear", .5, 2, "The goose has stolen your hat again. After her, you lazy pirate.", "Is anyone-", False),
    ("unclear", -1.5, 2, "The goose has stolen your hat again. After her.", "", False), ("unclear", -1.5, 2, "Turn the wheel, would you?", "", False),  # where the quick decision has made it less sure
    (LOOPY, 3., 2, "That barrel on your side is humming, and I can't tell why.", "Let me see.", True),  # said to her
    ("unclear", .5, 2, "Loopy, would you turn round to the harp?", "Hm.", True),  # asked for, however unclear her judgment is
    ("unclear", .5, 2, "And a bit further.", "", True),  # and she has said nothing, so it can't be her own idea
    ("unclear", .5, 1, "The goose has stolen your hat again.", "I'll look.", True)])  # nobody else is there
async def test_in_company_her_own_word_in_a_talk_of_others_moves_nothing(line, points, people, words, says, moves):
    async with willing() as her:
        her.mind.people = people
        her.peer.user(words, 1000, 5000)
        if says:
            her.peer.emit("output_transcript.delta", delta=says, start_ms=3000, end_ms=3600)
        await until(lambda: her.provider._decided_user, timeout=3)
        her.mind.newest = (0., line, points, (), her.provider.clock())
        her.peer.function("move", 5200, movement="look_left")
        await until(lambda: her.peer.results, timeout=3)
        told, = her.peer.results
        assert told["accepted"] == moves and len(her.outputs.effects) == moves and ("to each other" in told.get("reason", "")) != moves


@pytest.mark.parametrize("name, args, steps", [
    ("move", dict(movement="look_left"), [("look", 3., None)]), ("move", dict(movement="tilt_right", endpoint="hold"), [("tilt", 3., None)]), ("dance", dict(routine="freestyle"), [("groove", 0., 9.)]),
    ("perform", dict(steps=[dict(skill="sway", until="stop")]), [("sway", 0., 9.)]),
    ("find_object", dict(subject="rusty oar", side="right", degrees=44), [("look", 3., None)]), ("find_object", dict(subject="rusty oar"), [("inspect", 0., None)])])
def test_nothing_of_it_goes_on_until_somebody_ends_it(name, args, steps):
    plan = Will.tame(gpt_tools.normalize(name, args))[1]["perform"]
    assert [(s["skill"], s.get("hold_s", 0.), s.get("for_s")) for s in plan["steps"]] == steps


async def test_a_quiet_moment_is_hers_now_and_then_and_only_a_quiet_one(monkeypatch):
    clock = [1000.]
    async with willing(clock=lambda: clock[0]) as her:
        offers = lambda: [e["content"] for e in her.peer.sent if e["type"] == "session.commentary.append" and "this moment is yours" in e["content"]]  # noqa: E731
        began, times = clock[0], []
        for _ in range(1200):  # ten minutes, half a second at a time
            clock[0] += .5
            if (text := her.provider.will.offer(clock[0])):
                times.append(clock[0] - began)
                assert "elegate it to your helper" in text
        gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
        assert 2 <= len(times) <= 4 and times[0] >= her_will.FIRST_S and all(g >= her_will.APART_S[0] for g in gaps)
        for spoils in (dict(downcast=True), dict(newest=(0., OTHERS, -3., (), math.inf)), dict(people=0)):
            before = {k: getattr(her.mind, k) for k in spoils}
            for k, v in spoils.items():
                setattr(her.mind, k, v)
            her.provider.will.next = clock[0]
            assert not her.provider.will.offer(clock[0] + 1)
            for k, v in before.items():
                setattr(her.mind, k, v)
            her.provider.will.rests = -math.inf
        her.body["body"] = "still requested"
        assert not her.provider.will.offer(clock[0] + 1)
        her.body["body"] = "attending"
        her.provider._last_sent_voice = clock[0]
        assert not her.provider.will.offer(clock[0] + 1) and her.provider.will.offer(clock[0] + her_will.QUIET_S + 1)
        assert not offers()


async def test_her_last_wishes_are_not_offered_again():
    async with willing() as her:
        her.peer.emit("output_transcript.delta", delta="Tiny victory wiggle.", start_ms=59000, end_ms=60000)
        await until(lambda: her.provider.will.lines, timeout=3)
        assert (await her.wants("move", 60100, movement="wiggle"))["accepted"]
        her.provider.will.next = 0.
        her.provider._last_sent_voice = her.provider._last_remote_voice = -math.inf
        assert "nothing like “Tiny victory wiggle.” again" in her.provider.will.offer(her.provider.clock())


async def test_without_it_nobody_has_asked_for_what_nobody_asked_for():
    async with patient_rig() as (provider, peer, outputs):
        assert provider.will is None
        peer.function("move", 60000, movement="nod")
        await until(lambda: peer.results, timeout=3)
        assert "nobody has asked for it" in peer.results[0]["reason"] and not outputs.effects


async def test_a_wish_of_hers_that_is_put_right_is_still_hers():
    async with willing() as her:
        her.peer.function("perform", 60000, ident="one", steps=[dict(skill="no such thing")])
        await until(lambda: her.peer.results, timeout=3)
        assert not her.peer.results[0]["accepted"]
        late_call(her.peer, "one", "move", call_id="two", movement="nod")
        await until(lambda: len(her.peer.results) == 2, timeout=3)
        assert her.peer.results[1]["accepted"]
        await asyncio.sleep(0)
        json.dumps(her.peer.results)


class Outside:
    kinds, era = ("look_up", "whereabouts"), 0

    def __init__(self, status="found", private=()):
        self.status, self.private = status, private

    def private_in(self, args, said=""):
        return self.private

    async def woke(self, wake):
        pass

    async def run(self, name, args):
        return dict(status=self.status, text="It was a bell buoy.", tell="Tell them the one thing that matters.")


@pytest.mark.parametrize("status, private, hears", [("found", (), 1), ("no_answer", (), 0), ("found", ("Ada",), 0)])
async def test_what_she_finds_out_for_herself_is_no_announcement(status, private, hears):
    async with willing(outside=Outside(status, private)) as her:
        told = await her.wants("look_up", question="Which bell rings in the fog?")
        assert told["accepted"] == (not private) and ("reason" not in told or "let it go" in told["reason"])
        await asyncio.sleep(.3)
        heard = [e["content"] for e in her.peer.sent if e["type"] == "session.commentary.append" and "bell buoy" in e["content"]]
        assert len(heard) == hears and all(her_will.FOR_HERSELF in h and "matters" not in h for h in heard)


def evening(errands=None, seed=("run", 1), mind=None, **more):
    provider = SimpleNamespace(judging=lambda: mind, body_context=lambda now: dict(body="attending"), captions={}, errands=errands, silent=True, _started_at=0., _last_sent_voice=0., _last_remote_voice=0.,
                               _busy=lambda now: False, functions=SimpleNamespace(requests={}, turns=[]), config=SimpleNamespace(talk=seed), **more)
    return Will(provider, seed)


def moments(will, since, until):
    return [t / 2 for t in range(2 * since, 2 * until) if will.offer(t / 2)]


@pytest.mark.parametrize("words, hushes", [
    ("Loopy, this knot is a tricky one and I need to focus. Keep very quiet, please.", True), ("Shh, the goat's asleep.", True), ("Don't talk until the tide turns, okay?", True), ("Please leave me alone with my trombone.", True),
    ("The sail has a hole again, so I'll be quiet for a bit. Keep an eye on the geese.", False), ("Fine, I'll be quiet now, like a clam.", False), ("I'm going to count buttons for a bit. Good to have a drummer here.", False)])
def test_whoever_has_asked_for_quiet_gets_it(words, hushes):
    will = evening(mind=Mind())
    will.heard(SimpleNamespace(text=words, at=10.))
    first, *_ = moments(will, 11, 2400)
    assert (first >= 10 + her_will.HUSHED_S) == hushes


@pytest.mark.parametrize("words", ["ये राज़ है।", "ये राज़ है।", "Ye raaz hai."])
def test_a_confidence_is_recognized_in_either_spelling(words):
    will = evening(mind=Mind())
    assert not will.confided
    will.heard(SimpleNamespace(text=words, at=10.))
    assert will.confided


def test_a_sad_hour_is_longer_than_the_grief_in_the_rules():
    """They count it for 18 seconds after the last word about it, and a moment of her own must not come so soon."""
    will = evening(mind=(mind := Mind()))
    mind.downcast = True
    assert not moments(will, 0, 60)
    mind.downcast = False
    first, *_ = moments(will, 60, 1800)
    assert first >= 59 + her_will.SAD_S


@pytest.mark.parametrize("words, sad", [
    ("Loopy, my oldest goose died in the storm.", True), ("They didn't take me. The circus sent a clown to say so.", True), ("Hey, Loopy. It wasn't a good day for my balloon.", True), ("I don't want to talk. I just want to watch the fog.", True),
    ("I found this old foghorn in the shipwreck.", False), ("What a day! The goat was on our windmill all afternoon.", False)])
def test_sad_words_count_also_where_no_reader_of_lines_has_found_them(words, sad):
    will = evening(mind=Mind())
    will.heard(SimpleNamespace(text=words, at=10.))
    first, *_ = moments(will, 11, 2400)
    assert (first >= 10 + her_will.SAD_S) == sad


def test_a_pause_in_what_others_say_to_each_other_is_no_quiet_moment():
    will = evening(mind=(mind := Mind(people=2)))
    will.next, mind.newest = 0., (195., OTHERS, -3., (), 200.)
    first, *_ = moments(will, 201, 400)
    assert first >= 200 + her_will.AMONG_S


def test_how_the_evening_went_outlives_a_lost_connection():
    errands = Errands()
    will = evening(errands)
    will.done(("direct_body", {}), SimpleNamespace(hers="That stubborn little tune."), 100.)
    will.heard(SimpleNamespace(text="Loopy, stop it.", at=104.))
    will.heard(SimpleNamespace(text="Shh.", at=110.))
    again = evening(errands)
    assert again.patience == 2 and again.next == will.next and again.rests == 110. + her_will.HUSHED_S and list(again.did) == ["That stubborn little tune."] and again.moved == 100.
    assert evening(errands, seed=("run", 2)).next is None and evening(None).patience == 1


@pytest.mark.parametrize("words", ["Loopy, I'm trying to count geese.", "Not again.", "Please don't.", "Can you not?", "Cut it out!", "Leave me alone, Loopy."])
def test_people_have_many_ways_to_mind(words):
    will = evening()
    will.done(("direct_body", {}), SimpleNamespace(hers="One little sway."), 100.)
    will.heard(SimpleNamespace(text=words, at=105.))
    assert will.patience == 2


@pytest.mark.parametrize("name, args", [("whereabouts", dict(town="Lisbon")), ("runtime_sleep", {}), ("keep_in_mind", dict(action="forget", called="the pigeon"))])
def test_no_daydream_of_hers_changes_what_she_knows(name, args):
    will = evening()
    assert will.why_not(gpt_tools.normalize(name, args), 100.) == "that is for people to say" and not will.why_not(("whereabouts", {}), 100.)


@pytest.mark.parametrize("steps, tamed", [
    ([dict(skill="doze", for_s=300)], [("doze", 9., None, "normal")]), ([dict(skill="nod", count=16, size="maximum")], [("nod", None, 4, "normal")]),
    ([dict(skill="sway", size="small", for_s=4)], [("sway", 4, None, "small")])])
def test_whatever_she_wants_is_small_and_short(steps, tamed):
    plan = Will.tame(gpt_tools.normalize("perform", dict(steps=steps)))[1]["perform"]
    assert [(s["skill"], s.get("for_s"), s.get("count"), s.get("size", "normal")) for s in plan["steps"]] == tamed


@pytest.mark.parametrize("points", [8., 2.2])
async def test_what_was_said_to_her_is_done_though_somebody_else_has_spoken_since(points):
    """"Loopy, give Bruno your best lighthouse!" and then a word for somebody else. The pattern for a request knows no lighthouses, and the newest line was not for her."""
    async with willing() as her:
        her.mind.people, her.mind.most = 2, lambda begin, end: points
        her.peer.user("Loopy, give Bruno your best lighthouse!", 1000, 3000)
        her.peer.emit("output_transcript.delta", delta="Blink, blink.", start_ms=3400, end_ms=3800)
        await until(lambda: her.provider._decided_user, timeout=3)
        her.mind.newest = (0., OTHERS, -3., (), her.provider.clock())
        her.peer.function("move", 4000, movement="shake")
        await until(lambda: her.peer.results, timeout=3)
        assert her.peer.results[0]["accepted"] and len(her.outputs.effects) == 1


async def test_a_long_story_that_somebody_asked_for_keeps_its_movements():
    async with willing() as her:
        her.peer.user("Loopy, tell us a long story and act it out as you go along.", 1000, 5000)
        await until(lambda: her.provider._decided_user, timeout=3)
        for n in range(30):
            her.provider.will.said(6000 + 4000 * n, 8500 + 4000 * n, f"Sentence {n}.")
        her.provider.functions.requests["d"] = request = gpt_tools.Delegation(124000, 0., None, "", called=True)
        assert her.provider.will.turn(request) is None


async def test_nothing_told_in_confidence_becomes_an_errand():
    errands = Errands()
    async with willing(outside=Outside("no_answer"), errands=errands) as her:
        her.peer.user("Don't tell Bruno, but I'm painting his canoe.", 1000, 3000)
        await until(lambda: her.provider._decided_user, timeout=3)
        await her.wants("look_up", question="Which paint floats best?")
        await asyncio.sleep(.2)
        assert not errands.open
        her.provider.will.next = her.provider._last_sent_voice = her.provider._last_remote_voice = -math.inf
        offers = [her.provider.will.offer(her.provider.clock()) for _ in range(40) if not setattr(her.provider.will, "next", -math.inf)]
        assert all(offers) and not any(her_will.MENTIONED in o for o in offers)
