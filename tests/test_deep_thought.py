"""She goes quiet over a question, and the thought comes to her by itself: ``runtime.deep_thought`` with the real provider, and ``providers.thoughts`` with a made-up service."""
import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from loopy.prompts.play_functions import DEEP
from loopy.providers import gpt_tools, own_helper, thoughts
from loopy.providers.gpt_live import Caption, GPTConfig
from loopy.providers.thoughts import Thinker, Thought
from loopy.runtime import deep_thought as D
from tests.test_gpt_live import patient_rig

FERRY = Thought("the ferry, while it floats", "another knot learnt by hand, still hers if it sinks", "enough on ferry pay?")
CHOICE, QUESTION = "What do you think, honestly? Should I take the lighthouse?", "Should Ada take the lighthouse on the rock?"


class Mind:
    """Of the judgment only what is asked here."""
    quick = inner = None
    watches = downcast = False
    began, spoke = 0., -1.

    def somebody_since(self, at):
        return self.spoke > at

    came = -1.  # when somebody came in

    def _heard(self, at):
        return at >= self.came

    def __getattr__(self, name):
        return dict(floor=lambda *_, **__: True, ours=lambda *_: True)[name] if name in ("floor", "ours") else lambda *_, **__: None


class Slow:
    """A model that answers when the test says so."""

    def __init__(self):
        self.asked, self.answer, self.thought = [], asyncio.Event(), FERRY

    async def think(self, question, **more):
        self.asked.append((question, more))
        await self.answer.wait()
        if isinstance(self.thought, Exception):
            raise self.thought
        return self.thought

    def status(self):
        return {}

    async def close(self):
        pass


class Small:
    def __init__(self):
        self.wants, self.read = "waiting", []

    async def __call__(self, _, text, form):
        self.read.append(text)
        return dict(wants=self.wants)

    close = Slow.close


class Table:
    """Somebody and Loopy at one, with a clock that goes on when the test says so."""

    def __init__(self, p, peer, now, deep, mind, moved):
        self.p, self.peer, self.now, self.deep, self.mind, self.moved, self.at = p, peer, now, deep, mind, moved, 0
        p._tool_result = lambda call, prepared=None: moved.append(call.args) or dict(status="queued", result="Queued.")

    async def passes(self, seconds):
        for _ in range(round(seconds / .25)):
            self.now[0] += .25
            await asyncio.sleep(.03)

    async def says(self, words):
        self.at += 1000
        self.peer.user(words, self.at, self.at + 400)
        self.p._last_sent_voice = self.mind.spoke = self.now[0]
        await asyncio.sleep(.06)
        await self.passes(2.)

    async def asks(self, words=CHOICE, question=QUESTION, **args):
        await self.says(words)
        self.peer.function("deep_thought", self.at + 400, question=question, **args)
        await self.passes(1.5)
        return self.peer.results[-1]

    def told(self, kind="commentary"):
        return [e["content"] for e in self.peer.sent if e["type"] == f"session.{kind}.append" and ("thought" in e["content"].lower() or "quiet over" in e["content"])]


@asynccontextmanager
async def table(deep=None, now=None, body="idle", **options):
    now, mind = now or [100.], Mind()
    deep = deep or D.DeepThought(Slow(), Small(), names=lambda: ("Ada", "Bruno"))
    async with patient_rig(clock=lambda: now[0], judging=lambda: mind, deep=deep, body_context=lambda _: dict(body=body), **options) as (p, peer, _):
        yield Table(p, peer, now, deep, mind, [])


async def test_she_goes_quiet_and_the_thought_comes_by_itself():
    async with table() as t:
        said = await t.asks()
        assert said["status"] == "pending" and said["accepted"] and said["result"] == D.UNDER_WAY  # an open call would stop everything else
        await t.passes(5.)
        assert not t.told() and t.deep.thinker.asked[0][0] == QUESTION
        (away,) = [m for m in t.moved if "perform" in m]
        assert [s["skill"] for s in away["perform"]["steps"]] == ["look", "daydream"]  # what she does in any pause of hers
        t.deep.thinker.answer.set()
        await t.passes(1.)
        assert t.told() == [D.TELL] and t.told("thinking") == [D.CAME.format(asked=QUESTION, thought=FERRY.words)]
        assert t.moved[-1]["purpose"] == "release" and t.deep.now is None and t.deep.counts["told"] == 1
        await t.passes(20.)
        assert len(t.told()) == 1


async def test_a_quick_thought_waits_until_she_has_been_quiet_for_a_moment():
    async with table() as t:
        t.deep.thinker.answer.set()
        await t.asks()
        await t.passes(2.)
        assert not t.told()
        await t.passes(6.)
        assert len(t.told()) == 1


async def test_once_she_has_looked_away_she_stays_there_for_a_moment():
    async with table() as t:
        await t.asks()
        away = t.deep.now.posed
        t.deep.thinker.answer.set()
        while t.deep.now is not None:
            await t.passes(.25)
        assert D.AWAY_S <= t.now[0] - away < D.AWAY_S + 1.


async def test_a_small_sign_of_life_once_and_never_an_answer():
    async with table() as t:
        await t.asks()
        await t.passes(8.)
        assert not t.told()
        await t.passes(4.)
        assert t.told() == [D.SIGN.format(asked=QUESTION)]
        await t.passes(15.)
        assert len(t.told()) == 1


async def test_whoever_adds_something_gets_a_thought_that_fits_it_and_she_looks_back_at_them_meanwhile():
    async with table() as t:
        await t.asks()
        await t.passes(2.)
        t.deep.thinker.answer.set()
        await t.says("The ferry is only behind the mill, too.")
        assert t.moved[-1]["purpose"] == "release"
        await t.passes(2.)
        assert t.told() == [D.TELL + D.MEANWHILE] and "Should person 2 take the lighthouse" in t.deep.small.read[0] and "Ada" not in t.deep.small.read[0]


async def test_she_does_not_come_out_with_it_while_somebody_speaks():
    async with table() as t:
        await t.asks()
        await t.passes(4.)
        t.deep.thinker.answer.set()
        for _ in range(8):
            t.p._last_sent_voice = t.now[0]
            await t.passes(.5)
        assert not t.told()
        await t.passes(2.)
        assert len(t.told()) == 1


async def test_what_they_have_left_behind_is_kept_and_only_told_if_they_ask():
    async with table() as t:
        await t.asks()
        t.deep.small.wants = "elsewhere"
        await t.says("Oh, the parade is here. What a tuba!")
        t.deep.thinker.answer.set()
        await t.passes(2.)
        assert not t.told() and t.told("thinking")[-1] == D.KEPT and FERRY.words in t.told("thinking")[-2] and t.deep.counts["kept"] == 1
        assert t.deep.comes_back(t.p) == ""  # which nothing calls yet
        t.now[0] += D.RIPE_S + 1
        assert FERRY.stance in t.deep.comes_back(t.p) and not t.deep.kept


@pytest.mark.parametrize("words, wants", [("Never mind.", "waiting"), ("Loopy, stop.", "waiting"), ("I've made up my mind, it's the ferry.", "dropped")])
async def test_never_mind_is_the_end_of_it(words, wants):
    async with table() as t:
        await t.asks()
        t.deep.small.wants = wants
        await t.says(words)
        await t.passes(1.)
        t.deep.thinker.answer.set()
        await t.passes(8.)
        assert t.deep.now is None and not t.told() and t.told("thinking") == [D.LET_GO.format(asked=QUESTION)] and not t.deep.kept


async def test_wait_is_no_stop():
    async with table() as t:
        await t.asks()
        await t.says("Wait, I forgot something. They'd pay for the lamp oil.")
        assert t.deep.now is not None


@pytest.mark.parametrize("what", [None, httpx.ConnectError("no")])
async def test_she_may_have_nothing_and_says_so(what):
    async with table() as t:
        t.deep.thinker.thought = what
        t.deep.thinker.answer.set()
        await t.asks()
        await t.passes(8.)
        assert t.told() == [D.NOTHING.format(asked=QUESTION)] and t.deep.counts["nothing"] == 1


async def test_two_at_once_come_one_after_the_other():
    async with table() as t:
        await t.asks()
        assert (await t.asks("And honestly, should I get a goat?", "Should Ada get a goat?"))["result"] == D.ONE
        t.deep.thinker.answer.set()
        await t.passes(6.)
        assert [q for q, _ in t.deep.thinker.asked] == [QUESTION, "Should Ada get a goat?"]
        await t.passes(6.)
        assert len(t.told()) == 2


async def test_the_same_question_once_more_is_the_same_thought():
    async with table() as t:
        await t.asks()
        assert (await t.asks("Honestly, the lighthouse, should I?", "Should Ada take the rock lighthouse?"))["result"] == D.UNDER_WAY
        assert len(t.deep.thinker.asked) == 1 and t.deep.next is None


async def test_whatever_somebody_says_may_be_worth_a_thought():
    """Her helper asks for one, and no list of words stands in its way."""
    async with table() as t:
        t.deep.thinker.answer.set()
        for words, question in (("The moon is out already.", "Why is the moon out by day?"), ("There's a goose on the mast.", "What does the goose want?"), (CHOICE, QUESTION)):
            assert (await t.asks(words, question))["accepted"]
            await t.passes(6.)
        assert len(t.told()) == 3 and t.deep.counts["herself"] == t.deep.counts["refused"] == 0


async def test_what_she_wants_to_think_over_herself_is_seldom_and_never_beside_another_thought():
    async with table() as t:
        def wonders(key):
            return t.deep.wish(t.p, Caption(t.p.supervisor.snapshot.scope, key, 0, 0, t.now[0], hers="I want to know why that buoy hums"), f"Why does buoy {key} hum, and who tunes it?")
        await t.asks()
        assert wonders("one")["result"] == D.ENOUGH  # somebody else waits for hers
        t.deep.thinker.answer.set()
        await t.passes(8.)
        assert wonders("two")["accepted"]
        await t.passes(8.)
        refused = wonders("three")
        assert not refused["accepted"] and refused["result"] == D.ENOUGH
        assert (await t.asks("There's that goose again.", "What does the goose want?"))["accepted"]  # whoever asks doesn't wait for that
        await t.passes(8.)
        t.now[0] += D.APART_S
        assert wonders("four")["accepted"] and t.deep.counts["herself"] == 2


@pytest.mark.parametrize("body", ["still requested", "performing"])
async def test_her_body_does_nothing_for_it_while_she_is_to_keep_still_or_is_busy(body):
    async with table(body=body) as t:
        await t.asks()
        await t.passes(3.)
        t.deep.thinker.answer.set()
        await t.passes(3.)
        assert not t.moved and len(t.told()) == 1


async def test_a_lost_line_does_not_lose_the_thought_and_a_sleep_does():
    now, thinker = [100.], Slow()
    deep = D.DeepThought(thinker, Small())
    async with table(deep, now) as t:
        await t.asks()
    assert deep.now is not None
    async with table(deep, now) as t:
        thinker.answer.set()
        await t.passes(6.)
        assert len(t.told()) == 1 and QUESTION in t.told("thinking")[0] and len(thinker.asked) == 1
        thinker.answer.clear()
        await t.asks()
        deep.now.wake = ("another", 7)
        deep.woke(t.p)
        assert deep.now is None


async def test_a_fault_ends_the_thought_and_not_the_talk(monkeypatch):
    async with table() as t:
        monkeypatch.setattr(t.mind, "_heard", None, raising=False)
        await t.asks()
        monkeypatch.setattr(t.deep, "_body", None)
        await t.passes(.5)
        assert t.deep.now is None and t.p.ready and (await t.asks("Honestly, should I get a goat?", "Should Ada get a goat?"))["accepted"]


async def test_forget_that_takes_the_kept_ones_as_well():
    async with table() as t:
        await t.asks()
        t.deep.kept.append(D.Kept("x", FERRY, 0.))
        t.deep.forget()
        await t.passes(1.)
        assert t.deep.now is None and not t.deep.kept and not t.told()


async def test_what_she_wonders_about_herself_is_one_sentence_or_nothing():
    async with table() as t:
        t.deep.thinker.answer.set()
        cap = Caption(t.p.supervisor.snapshot.scope, "w", 0, 0, t.now[0], hers="I want to know why that buoy hums")
        assert t.deep.wish(t.p, cap, "Why does the buoy hum?")["accepted"]
        await t.passes(5.)
        assert t.told() == [D.HERSELF]


@pytest.mark.parametrize("words, ends", [
    ("Never mind.", True), ("Oh, never mind, Loopy.", True), ("Actually, forget it.", True), ("Forget about it then.", True), ("It doesn't matter.", True), ("Loopy, leave it.", True), ("Be quiet for a bit.", True), ("Stop thinking about it.", True),
    ("It doesn't matter to the anchor.", False), ("The flag doesn't matter, but the mast does.", False), ("Who could stop thinking about such a walrus?", False), ("I'd never forget that foghorn.", False), ("I can't just leave it on the roof, can I?", False),
    ("Never mind the rope, I mean the rowers.", False), ("The captain told me to shut up about it.", False), ("Don't worry about it being wet, it floats.", False)])
def test_what_is_added_to_a_question_is_no_end_of_it(words, ends):
    assert bool(D.LEAVE.search(words)) == ends


class Pages:
    """Of her memory only who said what in confidence, and what she remembers for whom."""
    clock = staticmethod(lambda: 0.)
    room = told = staticmethod(lambda x: x)

    def __init__(self, *turns, hear=None):
        self.turns, self.shelf = list(turns), self
        self.find = lambda question, room: [(.9, SimpleNamespace(text="a line", hear=hear))] if hear else []


@pytest.mark.parametrize("pages, alone", [(Pages(dict(secret=True, at=100.)), True), (Pages(hear=("Ada",)), True), (Pages(dict(secret=False, at=100.)), False), (Pages(hear="anyone"), False)])
async def test_whoever_comes_in_meanwhile_hears_nothing_of_a_confidence(pages, alone):
    from loopy.book.shelf import ANYONE
    assert ANYONE == "anyone"
    for came in (False, True):
        async with table() as t:
            t.deep.memory = pages
            pages.told = lambda line: line.text
            if came and pages.turns:
                t.mind.came = 101.  # before the call for the thought, and after what was told
            await t.asks()
            if came and not pages.turns:
                t.mind.came = t.now[0]
            await t.passes(14.)
            sign = bool(t.told())
            t.deep.thinker.answer.set()
            await t.passes(4.)
            quiet = alone and came
            assert sign != quiet and t.deep.now is None and t.deep.counts["private" if quiet else "told"] == 1
            sent = json.dumps([e for e in t.peer.sent if e["type"].endswith("append")])
            assert (FERRY.stance in sent) != quiet and (D.PRIVATE[:60] in sent) == quiet


async def test_what_is_taken_back_by_its_words_takes_the_thought_along_and_a_confidence_does_not():
    from loopy.runtime.host import LoopyHost
    host = SimpleNamespace(memory=None, errands=None, continuity=None)
    async with table() as t:
        host.deep = t.deep
        await t.asks()
        LoopyHost.withdraw_talk(host, ["u1"], kept=True)
        assert t.deep.now is not None
        t.deep.kept.append(D.Kept("x", FERRY, 0.))
        LoopyHost.withdraw_talk(host, ["u1"])
        assert t.deep.now is None and not t.deep.kept


async def test_her_thoughts_of_one_day_have_an_end():
    async with table() as t:
        t.deep.thinker.usd = D.USD
        said = await t.asks()
        assert not said["accepted"] and said["result"] == D.ENOUGH and not t.deep.thinker.asked


async def test_a_movement_that_somebody_wants_meanwhile_is_told_of_and_not_broken_off():
    async with table() as t:
        await t.asks()
        await t.passes(3.)
        event = dict(source="requested", phase="end", movement="nod")
        assert t.deep.away
        t.peer.function("move", t.at + 400, movement="nod")  # the same turn wanted that, too, and its call comes later
        await t.passes(2.)
        n = len(t.moved)
        assert not t.deep.away and "nod" in str(t.moved[-1])
        t.p.offer_movement(event, t.now[0] + 5)
        await t.passes(1.)
        assert any("nod" in str(e.get("content")) for e in t.peer.sent)
        t.deep.thinker.answer.set()
        await t.passes(6.)
        assert len(t.told()) == 1 and len(t.moved) == n


async def test_what_people_said_meanwhile_is_not_in_the_log(caplog):
    async with table() as t:
        with caplog.at_level("INFO"):
            t.p._log_call(dict(name="deep_thought"), dict(accepted=False, status="superseded", reason="Not done yet, because more was said meanwhile. All of it: “My cousin lost her anchor.”. If they still want it, call again."))
        assert "Not done yet" in caplog.text and "cousin" not in caplog.text


def test_every_piece_fits_into_what_the_voice_takes():
    longest = Thought("s" * thoughts.STANCE, "b" * thoughts.BECAUSE, "m" * thoughts.MORE)
    asked = "q" * 120
    for text in (D.CAME.format(asked=asked, thought=longest.words), D.TELL + D.MEANWHILE, D.SIGN.format(asked=asked), D.NOTHING.format(asked=asked), D.KEPT, D.LET_GO.format(asked=asked), D.HERSELF):
        assert len(text.encode()) <= 500, text


# The model behind it.


def service(said, seen, status=200):
    def answer(request):
        seen.append(json.loads(request.content))
        return httpx.Response(status, json=dict(output=[dict(type="reasoning"), dict(type="message", content=[dict(type="output_text", text=said)])], usage=dict(input_tokens=3000, input_tokens_details=dict(cached_tokens=2000), output_tokens=500)))
    return httpx.MockTransport(answer)


async def test_nobodys_name_leaves_and_everybody_has_it_back():
    seen = []
    thinker = Thinker("none", transport=service(json.dumps(dict(stance="the ferry, for person 1", because="person 2 lights up there too", more="")), seen))
    thought = await thinker.think("Should Ada take it, Bruno's way?", talk=[("Ada", "Bruno says  no."), ("", "Hm.")], knows=["Ada mends accordions."], names=("Ada", "Bruno", "Loopy"), picture=b"jpeg")
    sent = json.dumps(seen[0])
    assert thought == Thought("the ferry, for Bruno", "Ada lights up there too") and not any(name in sent for name in ("Ada", "Bruno"))
    assert "person 2: person 1 says no." in sent and seen[0]["store"] is False and seen[0]["input"][0]["content"][1]["type"] == "input_image"
    assert round(thinker.usd, 4) == round(1000 * 8e-6 + 2000 * .4e-6 + 500 * 40e-6, 4)
    await thinker.close()


@pytest.mark.parametrize("said", ["", "[]", "not json", '{"stance": "", "because": "x", "more": ""}'])
async def test_an_answer_that_is_none_is_none(said):
    thinker = Thinker("none", transport=service(said, []))
    assert await thinker.think("Why?") is None
    await thinker.close()


async def test_a_refusal_is_counted_and_raised():
    thinker = Thinker("none", transport=service("{}", [], 500))
    with pytest.raises(httpx.HTTPStatusError):
        await thinker.think("Why?")
    assert thinker.faults == 1
    await thinker.close()


def test_no_part_is_longer_than_she_gets_nor_ends_in_half_a_word():
    thought = thoughts.read(dict(stance="word " * 40, because="b", more="m"))
    assert len(thought.stance) <= thoughts.STANCE + 1 and thought.stance.endswith("word…")


# Where it is offered, and that nothing of it is there without its switch.


@pytest.mark.parametrize("will", ["off", "on"])
def test_the_function_and_her_words_for_it_are_there_only_with_the_switch(will):
    from loopy.prompts.play import play_instructions
    config = GPTConfig(gemma_body=True, conversational_body=True, character="new", will=will)
    for deep in (False, True):
        tools = gpt_tools.catalog(config, {"runtime_sleep"}, composes=True, deep=deep)
        names = {t["name"] for t in tools}
        assert ("deep_thought" in names) == deep
        text, helper = play_instructions(config, names, functions=names, memory="on"), gpt_tools.delegation(tools, will)["responses"]["instructions"]
        assert (" ".join(DEEP.split())[:60] in text) == deep and (gpt_tools.WORKED_OUT in helper) == (will == "on" and not deep) and (gpt_tools.PONDERS in helper) == deep


def test_her_own_helper_says_that_she_thinks_and_not_that_she_looks():
    assert "thinking" in own_helper.PONDERS and "looking" not in own_helper.PONDERS
