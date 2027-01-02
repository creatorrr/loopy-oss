"""The pictures that she takes because she wants them herself: that everybody hears of it first, that any no ends it, and how often. Everybody here is made up."""
import asyncio
import json
import math
import time
from types import SimpleNamespace

import pytest

from loopy.motion.stream_body import People
from loopy.perception.watching import Watching
from loopy.prompts.play import play_instructions
from loopy.providers import gpt_tools
from loopy.providers.gpt_live import GPTConfig
from loopy.providers.talk_notes import LOOPY
from loopy.runtime import album as taking
from loopy.runtime import snaps as s
from loopy.runtime.album import Photographer
from loopy.runtime.arguments import parser
from loopy.runtime.runtime import State
from tests.test_album import HOME, album, camera, settled, there  # noqa: F401
from tests.test_gemini_runtime import until
from tests.test_gpt_live import rig
from tests.test_live_scene import person
from tests.test_play_tools import composing


@pytest.fixture
def own(there, monkeypatch):  # noqa: F811
    """As ``there``, with a will of her own for pictures. Times are short."""
    for name in ("BEGINS_S", "STRANGER_S"):
        monkeypatch.setattr(s, name, .05)
    there.photographer = Photographer(there.host, there.album, exposure=lambda at: (at, (0.,) * 9), finder=there.finder, known=lambda: HOME, own=True)
    there.snaps, there.carla = there.photographer.snaps, SimpleNamespace(name="", by="", seen=math.inf, unkept=False, met=True, own=False)
    return there


def says(there, words, who=LOOPY):  # noqa: F811
    there.talk.hear(time.monotonic(), f"t{there.talk.count}", who, words)


def wants(there, *, said="Hold on. I want this one.", about="", called_off=lambda: False, of="people", then=lambda: None, seconds=2.5):  # noqa: F811
    asked, there.photographer.work = [], None

    async def go():
        filming = asyncio.create_task(camera(there.photographer, seconds))
        if said:
            says(there, said)
        answer = there.photographer.wish("hers", of, body=lambda how, request: asked.append(how), called_off=lambda by=None: called_off(), about=about)
        if there.photographer.work is not None:
            await asyncio.sleep(.02)
            then()
            done, _ = await asyncio.wait([there.photographer.work], timeout=seconds)
            there.photographer.work.cancel()
            await asyncio.gather(there.photographer.work, return_exceptions=True)
        await settled(there.photographer)
        filming.cancel()
        return answer
    return asyncio.run(go()), asked


def told(there):  # noqa: F811
    return [(c.get("content", c), response) for c, response in there.host.provider.told]


def test_she_says_so_and_takes_it_and_nobody_has_to_say_yes(own):
    answer, asked = wants(own, about="walrus hat")
    assert answer["accepted"] and asked == ["still", "goes_on"] and len(list(own.album)) == 1
    first, response = told(own)[0]
    assert not response and first["now"] == s.OWN and "?" not in json.dumps(told(own))  # they know, so she isn't made to speak once more
    assert len(own.snaps.taken) == 1 and own.snaps.had == ["walrus", "hat"]


def test_whoever_was_told_nothing_is_in_no_picture(own):
    answer, asked = wants(own, said="")
    assert answer["accepted"] and not list(own.album) and told(own)[0] == (dict(kind="your_camera", now=s.OWN, delivery=s.SAY_IT), True)
    assert told(own)[-1] == (s.TOLD_NOBODY, False) and asked == ["still", "goes_on"] and own.photographer.counts["clicked"] == 0
    assert own.snaps.rests == -math.inf  # and nobody has said no


def test_she_may_say_it_only_once_she_stands_there(own):
    wants(own, said="", then=lambda: says(own, "Everybody, I'm taking this one."))
    assert len(list(own.album)) == 1


def test_a_stranger_hears_that_it_is_a_picture(own):
    own.keepsake.people.append(own.carla)
    wants(own)
    assert told(own)[0][0]["delivery"] == s.STRANGER and not list(own.album)  # "I want this one" says nothing to somebody who has never seen her
    wants(own, then=lambda: says(own, "You don't know me yet, so: I'm about to take a picture, for my album."))
    assert len(list(own.album)) == 1
    own.snaps.taken.clear()
    wants(own, said="Hello, stranger. That's a picture for my album, hold still.")  # and if she has said it by herself, that is enough
    assert len(list(own.album)) == 2


@pytest.mark.parametrize("words, no", [
    ("No.", True), ("Not now, my helmet!", True), ("Oh no, the glue, please don't.", True), ("Nope.", True), ("Wait, wait.", True), ("Not this time, Loopy", True), ("Maybe later.", True), ("Leave it.", True),
    ("I don't want that.", True), ("I don't know if I want that.", True), ("I don't think so.", True), ("You don't have to warn the gulls.", False), ("I don't know what that foghorn is.", False), ("Why don't you juggle one?", False),
    ("Don't you think it suits the walrus?", False), ("No one hums it better.", False), ("Wait, did you shoot one?", False), ("Don't move, Bruno!", False), ("No problem.", False), ("Oh wow, go ahead.", False), ("Why not.", False), ("Ha, no way!", False), ("Stop giggling, she's taking it!", False), ("Don't worry.", False), ("Cheese!", False)])
def test_any_no_counts_whomever_it_was_said_to(words, no):
    assert s.Snaps.refused(words) == no


def test_after_a_no_she_takes_none_for_a_while_and_says_little(own):
    wants(own, called_off=lambda: "wait")
    assert not list(own.album) and own.snaps.why_not(time.monotonic()) == s.NOBODY_WANTS and own.snaps.why_not(time.monotonic() + s.MINDED_S + 1) == ""
    assert not wants(own)[0]["accepted"]


@pytest.mark.parametrize("words, gone", [("No, no, not now, my crown is crooked.", True), ("Not that one, please.", True), ("Oh. I'd rather not.", True), ("No, no, no!", True), ("Please don't!", True), ("No, no, the walrus ate that one.", False), ("So the captain said, no, the walrus needs one.", False),
                                         ("Gulls don't take tickets.", False), ("If it floods I don't", False), ("No way, that's splendid.", False), ("No, look up the mast.", False), ("Nice.", False)])
def test_a_no_right_after_it_takes_it_out_again_since_nobody_had_agreed(own, words, gone):
    wants(own)
    assert len(list(own.album)) == 1

    async def go(later):
        says(own, words, "Ada")
        own.snaps.step(time.monotonic() + later)
        await settled(own.photographer)
    asyncio.run(go(s.REGRETS_S + 1))
    assert len(list(own.album)) == 1  # after a while it is only talk
    asyncio.run(go(1.))
    assert bool(list(own.album)) != gone and ((s.TAKEN_BACK, True) in told(own)) == gone
    assert (own.snaps.why_not(time.monotonic() + 600) == s.NOBODY_WANTS) == gone


def test_whoever_only_wants_something_else_of_her_has_not_said_no(own):
    halted = own.photographer._halted
    own.photographer._halted = lambda: True  # "Look over there" has the body now
    wants(own)
    assert not list(own.album) and own.photographer.counts["called_off"] == 1 and own.snaps.why_not(time.monotonic()) == ""
    own.photographer._halted = halted
    wants(own)
    assert len(list(own.album)) == 1


@pytest.mark.parametrize("heard", [False, True])
def test_words_that_were_dropped_before_anybody_heard_them_announce_nothing(own, heard):
    """In company, or in somebody's pause, the beginning of a reply waits, and goes if they were not done or didn't mean her."""
    voice, words = own.host.provider, "Hold on. I want this one."

    def ends():
        voice.captions, voice.silent = {}, True
        if heard:
            says(own, words)
    voice.captions, voice.silent = {"model": SimpleNamespace(text=words)}, False
    wants(own, said="", then=ends)
    assert len(list(own.album)) == heard and ((s.UNHEARD, False) in told(own)) != heard and own.photographer.counts["clicked"] == 0
    assert own.snaps.rests == -math.inf and len(own.snaps.taken) == heard  # she may say it once more


def test_a_hand_before_a_face_is_a_no(own):
    """With the people as the eyes really tell of them."""
    now, eyes = [6.], Watching(clock=lambda: now[0])

    def shown(*palms):
        eyes.crowd.picture = 1, now[0], 0., tuple(person(now[0], name=f"p{k}", palms=both) for k, both in enumerate(palms))
    own.snaps.host = SimpleNamespace(body_policy=SimpleNamespace(stream=SimpleNamespace(people=People(), eyes=eyes)))
    waves, hides = ((1.2, -.4), None), (None, (.1, .2))
    shown(waves)
    assert not own.snaps.hides(1.) and not own.snaps.hides(5.)
    shown(waves, hides)
    assert not own.snaps.hides(6.) and own.snaps.hides(6.01 + s.HIDES_S)
    shown(waves, (None, (.1, .75)))  # a hand at the chin
    assert not own.snaps.hides(7.)
    shown(hides)
    eyes.fault = "none"
    assert not own.snaps.hides(8.) and not own.snaps.hides(9.)
    own.snaps.host.body_policy.stream = None
    assert not own.snaps.hides(10.)
    own.snaps.host, own.snaps.hides = own.host, lambda now: True
    wants(own)
    assert not list(own.album) and told(own)[-1] == (s.LEFT_ALONE, True) and own.snaps.why_not(time.monotonic()) == s.NOBODY_WANTS


def test_a_few_in_an_evening_with_time_between_and_none_twice_of_the_same(own):
    now = time.monotonic()
    own.snaps.taken, own.snaps.had = [now], ["walrus", "hat"]
    assert own.snaps.why_not(now + 10, "the cape") == s.JUST_NOW and own.snaps.why_not(now + 10, "Ada's walrus hat") == s.HAS_IT
    assert own.snaps.why_not(now + s.APART_S + 1, "the cape") == "" and own.snaps.why_not(now + 1000, "a walrus of a hat, again") == s.HAS_IT
    assert own.snaps.why_not(now + 1000, "Ada smiling") == "" and own.snaps.why_not(now + 1000) == ""  # who is on it is no thing
    own.snaps.taken = [now - 200. * n for n in range(s.MOST)]
    assert own.snaps.why_not(now + 5000) == s.ENOUGH


def test_what_somebody_has_asked_for_is_not_wanted_once_more(own):
    one = own.album.keep(b"x", began=time.time(), who=("Ada",))
    own.album.says(one.id, "The teapot wins.")
    own.photographer.mine.append((one.id, time.monotonic()))
    assert own.snaps.why_not(time.monotonic(), "the teapot") == s.HAS_IT and own.snaps.why_not(time.monotonic(), "a candle") == ""


@pytest.mark.parametrize("change", [
    lambda t: setattr(t.mind, "downcast", True), lambda t: setattr(t.mind, "carried", True), lambda t: t.feel.began.update({("bad_news", "Ada"): 0.}), lambda t: setattr(t.memory, "secret", (math.inf, "Ada")),
    lambda t: says(t, "One moment, I'm getting changed.", "Ada"), lambda t: says(t, "I'll put on my striped pajamas.", "Ada")])
def test_never_of_somebody_sad_or_changing_or_in_a_confidence(own, change):
    assert own.snaps.why_not(time.monotonic()) == ""
    change(own)
    assert own.snaps.why_not(time.monotonic()) == s.WRONG_MOMENT and not wants(own)[0]["accepted"] and not list(own.album)


def test_never_while_somebody_is_on_the_telephone(own, monkeypatch):
    from loopy.runtime import chest
    own.mind.telephoning = lambda: [(20., "Ada")]
    monkeypatch.setattr(chest, "on_a_call", lambda mind, now: bool(mind.telephoning()))
    assert own.snaps.why_not(time.monotonic()) == s.WRONG_MOMENT


@pytest.mark.parametrize("words, none", [("No pictures tonight, captain.", True), ("Please don't take any pictures of my boots.", True), ("I don't want pictures.", True), ("Don't take this so literally.", False),
                                         ("Don't take one of them.", True), ("Stop filming the geese.", True), ("Gulls don't take tickets.", False), ("Don't take the ferry.", False), ("Why don't you take a picture of the crew?", False), ("Did you not take a picture?", False), ("It's no use.", False), ("Don't take too long.", False)])
def test_who_wants_no_pictures_has_said_it_for_the_evening(own, words, none):
    says(own, words, "Ada")
    assert (own.snaps.why_not(time.monotonic() + 3000) == s.NOBODY_WANTS) == none
    says(own, "You can't take a picture of that. Get one from the barrel.", "Bruno")
    assert (own.snaps.why_not(time.monotonic()) == s.NOBODY_WANTS) == none
    says(own, "Okay, take a picture of the whole crew.", "Bruno")
    assert own.snaps.why_not(time.monotonic()) == ""


@pytest.mark.parametrize("change", ["game", "sleep", "forgotten"])
def test_what_changes_between_the_shutter_and_the_album_counts_too(own, monkeypatch, change):
    choose = taking.choose

    def later(*args, **more):  # beside the loop, while the best of them is looked for
        if change == "game":
            own.host.chest = SimpleNamespace(secret=True)
        elif change == "sleep":
            own.host.runtime.snapshot = SimpleNamespace(state=State.SLEEPING, scope=SimpleNamespace(epoch=2))
        else:
            own.ada.unkept = True
        return choose(*args, **more)
    monkeypatch.setattr(taking, "choose", later)
    own.ada.seen = math.inf
    wants(own)
    assert not list(own.album) and own.snaps.rests == -math.inf


def test_whoever_asked_to_be_forgotten_is_in_none_of_hers_either(own):
    own.ada.unkept, own.ada.seen = True, time.monotonic()
    assert wants(own)[0]["status"] == "not_taken" and wants(own, of="thing")[0]["status"] == "not_taken" and not list(own.album)


def steps(own, *lines, wait=s.WAITS_S + .1, passed_on=False):
    calls = []
    own.host.provider.own_picture = lambda of, about="": calls.append((of, about))
    own.snaps.heard = own.talk.count
    for who, words in lines:
        says(own, words, who)
    now = time.monotonic()
    own.snaps.step(now)
    if passed_on:
        own.snaps.passed_on = now
    own.snaps.step(now + wait)
    own.snaps.step(now + wait + 1)
    return calls


@pytest.mark.parametrize("words, comes", [
    ("Hold on. I want this one.", True), ("I'm taking a picture of that hat.", True), ("That one's for my album.", True), ("I'd like a photo of the teapot.", True), ("Let me get a picture.", True),
    ("Can I take a picture?", False), ("I'll take a picture when the tide is in.", False), ("I took a picture earlier.", False), ("I want this one to win.", False), ("Hold on, what?", False), ("I can't take a picture of that.", False)])
def test_what_she_announces_aloud_is_no_empty_promise(own, words, comes):
    assert bool(steps(own, (LOOPY, words))) == comes


def test_what_was_passed_on_is_not_taken_twice_and_a_no_counts_before_it_too(own):
    assert steps(own, (LOOPY, "I'm taking a picture of the walrus hat.")) == [("people", "walrus hat")]
    assert not steps(own, (LOOPY, "I'm taking a picture of that hat."), passed_on=True)
    assert not steps(own, (LOOPY, "I'm taking a picture of that hat."), ("Ada", "No, not now."))
    own.photographer.mine, own.photographer.done = [], time.monotonic()  # her line for a picture is none of a new one
    assert not steps(own, (LOOPY, "That one's for my album."))


def nudged(own, now):
    own.photographer.quiet_at = now - 10
    own.photographer._asks(now)
    return [c for c, response in told(own) if c["kind"] == "a_picture" and response]


def test_she_is_told_of_a_good_moment_and_never_told_to_ask(own):
    now = time.monotonic()
    own.snaps.heard = own.talk.count
    says(own, "Ta-da! What do you think of my new armour?", "Ada")
    own.snaps.step(now)
    assert [c["now"] for c in nudged(own, now + 3)] == [s.SHOWN] and "ask" not in s.NUDGE
    own.photographer.worth_it(s.SHOWN)
    assert len(nudged(own, now + 5)) == 1  # not again so soon
    calls = steps(own, (LOOPY, "Oh. Keep it there a second."))  # after a nudge these few words are enough
    assert calls == [("people", "")]


def test_whoever_shows_her_something_and_says_not_now_is_no_occasion(own):
    now = time.monotonic()
    own.snaps.heard = own.talk.count
    says(own, "Ta-da! Look at my new armour!", "Ada")
    own.snaps.step(now)
    assert own.photographer.worth is not None
    says(own, "Not now, wait. My visor is stuck.", "Ada")
    own.snaps.step(now + 1)
    assert own.photographer.worth is None and not nudged(own, now + 5)


@pytest.mark.parametrize("words, shows", [("I'm holding up the walrus hat for you.", True), ("Do you like that?", True), ("Look at this!", True), ("I knitted you a sail.", True), ("This is our friend the beekeeper.", True), ("Look at the tide.", False),
                                          ("I got up late.", False), ("What do you think of him?", False), ("I made it ashore.", False)])
def test_what_sounds_like_showing_her_something(words, shows):
    assert bool(s.SHOWS.search(words)) == shows


def test_no_nudge_where_there_may_be_no_picture(own):
    own.photographer.worth_it("You've just won a game.")
    own.mind.downcast = True
    assert not nudged(own, time.monotonic())


# What the voice and its helper are told.


def config(**more):
    return GPTConfig(gemma_body=True, motion_available=True, camera_enabled=True, conversational_body=True, er_looks=True, recorded_moves=True, character="new", mouth="cheeky", **more)


def texts(**more):
    c = config(**more)
    tools = gpt_tools.catalog(c, {"perform"}, composes=True, people=True, looks=True, keepsake=True, memory=True, album=True, chest=True)
    prompt = play_instructions(c, {t["name"] for t in tools}, functions={t["name"] for t in tools}, memory="on")
    return prompt, {t["name"]: t for t in tools}


def test_with_the_switch_off_nothing_that_she_reads_has_changed_and_with_it_she_asks_nobody():
    off, tools = texts()
    assert "You ask for a picture only when" in off and tools["take_picture"]["parameters"]["properties"]["what"]["enum"] == ["take", "not_that_one"] and "{" not in tools["chest"]["description"]
    prompt, tools = texts(own_pictures=True)
    assert "You ask for a picture" not in prompt and "a clear yes" not in prompt.split("Your album:")[1].split("\n\n")[0] and "whenever you want one yourself" in prompt
    assert "hers" in tools["take_picture"]["parameters"]["properties"]["what"]["enum"] and "whether she may" not in tools["take_picture"]["description"] and "about" not in tools["take_picture"]["parameters"]["required"]
    assert "except for a picture she wants." in gpt_tools.delegation([], wishes="a picture she wants")["responses"]["instructions"] and "except for" not in gpt_tools.delegation([])["responses"]["instructions"]


def test_a_wish_of_hers_needs_nobodys_words():
    functions = gpt_tools.Functions(texts(own_pictures=True)[1].values(), patient=True)
    cap = SimpleNamespace(outlived=False, ident="own", scope=1)
    functions.own = lambda request: cap
    functions.created(dict(delegation=dict(id="d1", target="responses", response_id="r1"), offset_ms=900000), 1, 0.)

    def call(what, ident):
        functions.receive(dict(delegation_id="d1", event=dict(type="response.output_item.done", item=dict(type="function_call", name="take_picture", call_id=ident, arguments=json.dumps(dict(what=what, of="thing", about="moon"))))))
        list(functions.ready(0., lambda scope: True))
        return list(functions.ready(5., lambda scope: True))
    functions_told = [call("hers", "c1"), call("take", "c2")]
    assert not functions_told[0]  # it came at once, in the first look
    assert functions_told[1][0][0]["problem"] == "Not done, because nobody has asked for it."


def test_the_switch_needs_an_album():
    from loopy.runtime.config import play_defaults, validate
    settings = play_defaults() | dict(body_motion="stream")
    assert validate(settings)["own_pictures"] == validate(settings)["draws"] == "off" == parser().parse_args([]).own_pictures
    for wrong, needs in ((dict(own_pictures="on"), "--own-pictures needs --album"), (dict(draws="on"), "--draws needs --chest")):
        with pytest.raises(ValueError, match=needs):
            validate(settings | wrong)
    everything = settings | dict(her_memory="on", album="on", own_pictures="on", chest="on", draws="on")
    assert validate(everything)["draws"] == validate(everything)["own_pictures"] == "on"


def test_a_picture_that_somebody_asks_for_is_taken_as_before(own, monkeypatch):
    monkeypatch.setattr(taking, "COUNTS_S", .3)
    own.snaps.taken = [time.monotonic()] * s.MOST
    asked = []

    async def go():
        filming = asyncio.create_task(camera(own.photographer, 2.))
        answer = own.photographer.wish("take", "people", body=lambda how, request: asked.append(how))
        await own.photographer.work
        await settled(own.photographer)
        filming.cancel()
        return answer
    assert asyncio.run(go())["accepted"] and len(list(own.album)) == 1 and told(own)[0][0]["now"] == taking.NOW and len(own.snaps.taken) == s.MOST


async def test_what_was_said_before_she_wanted_it_is_no_no_to_it_and_what_comes_after_is():
    asked = []

    def wish(what, of, *, body, called_off, about):
        asked.append((what, of, about, called_off))
        return dict(accepted=True, status="pending", result="x")
    snaps = SimpleNamespace(announced=lambda now: "Hold on. I want this one.", refused=s.Snaps.refused, passed_on=0., over=lambda now: asked.append(False))
    shot = SimpleNamespace(wish=wish, snaps=snaps, pose=None)
    async with rig(capabilities=composing(), album=shot, own_pictures=True) as (provider, peer, _):
        peer.user("No, no, that's a walrus.", 0, 900)
        peer.emit("output_transcript.delta", delta="Hold on. I want this one.", start_ms=2000, end_ms=2600)
        peer.function("take_picture", 2700, what="hers", of="thing", about="walrus hat")
        await until(lambda: peer.results, timeout=3)
        what, of, about, called_off = asked[0]
        assert peer.results[-1]["accepted"] and (what, of, about) == ("hers", "thing", "walrus hat") and not called_off()
        peer.user("Okay, don't move, Bruno!", 3000, 3500)
        await asyncio.sleep(.05)
        assert not called_off()
        peer.user("Oh. Not now, please.", 5000, 5600)
        await until(lambda: called_off(), timeout=3)
        assert not provider.own_picture("thing")["accepted"] and asked[-1] is False
        provider.chest = SimpleNamespace(forbids=lambda name: "a word is up", secret=False)
        assert provider.own_picture("thing")["status"] == "not_now"
        provider.chest = None
