"""GPT-Live hears everything. What people say to each other gets no words from it, asks for nothing and takes nothing back (``judgment.meant``)."""

import asyncio
import math
import re

import pytest

from loopy.providers.gpt_live import ON_SHOW, SHOW_OVER, UNHEARD
from tests.test_gemini_runtime import until
from tests.test_gpt_live import patient_rig

LOUD = b"\xff\x11" * 480


class Mind:
    """Says what the judgment would, for the voice to ask."""

    def __init__(self, floor=True, ours=True):
        self.may, self.for_us, self.over, self.newest, self.known, self.wondered, self.kept, self.on_show = floor, ours, None, None, True, None, [], False

    def floor(self, now, done=-math.inf, waited=False, kept=0):
        self.kept.append(kept)
        return self.known if waited and self.may is None else self.may(kept) if callable(self.may) else self.may

    def ours(self, begin, end):
        return self.for_us(begin, end) if callable(self.for_us) else self.for_us

    def breaks_in(self, now):
        return self.over

    def meant(self):
        return self.newest

    def shown(self, now):
        return self.on_show

    def question(self, now):
        return self.wondered

    speaks = looks = ""

    def speaker(self, now):
        return self.speaks

    def in_company(self, now):
        return self.two

    two = True

    def promised(self, now):
        return self.looks


def told(peer, words):
    return [e["content"] for e in peer.sent if e["type"] == "session.instructions.append" and words in e["content"]]


async def replies(peer, text="That one is a penguin.", begin=900, seconds=.3):
    peer.emit("output_transcript.delta", delta=text, start_ms=begin, end_ms=begin + 300)
    for _ in range(round(seconds / .02)):
        peer.pcm.put_nowait(LOUD)
        await asyncio.sleep(.01)


async def test_a_reply_to_what_people_say_to_each_other_is_never_heard():
    seen = []
    async with patient_rig(judging=lambda: mind, on_observation=lambda kind, **v: seen.append((kind, v.get("text")))) as (provider, peer, outputs):
        mind = Mind(floor=False)
        peer.user("Can you pass the corner pieces?", 100, 700)
        await replies(peer)
        assert not outputs.spoken and "model" not in provider.captions and not any(kind == "assistant_text" and text for kind, text in seen[1:])
        await until(lambda: told(peer, "Nobody heard you say this: “That one is a penguin.”"), timeout=3)  # the voice believes it has said it
        mind.may = True
        await asyncio.sleep(.7)  # the next one, after a pause
        await replies(peer, "Hello.", 3000)
        assert outputs.spoken and provider.captions["model"].text == "Hello."


async def test_the_voice_does_not_learn_to_be_silent():
    """Replies kept back one after the other, each time with the order to stay quiet, would teach her never to say a word again.
    What she says to the next line has to be more plainly for others to be kept back, and nothing that she is told sounds like an order."""
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind(floor=lambda kept: kept > 1)
        for n, line in enumerate((0., 0., 6., 12.)):  # to the first line it says something, and goes on after a pause
            mind.newest = provider._started_at + line, "unclear", 0., (), provider._started_at + line + 1
            await replies(peer, "Purple hums nicely.", 900 + 1000 * n, .1)
            assert bool(outputs.spoken) == (n == 3) and mind.kept[-1] == max(0, n - 1)
            await asyncio.sleep(.65)
        assert told(peer, "Nobody heard") == [UNHEARD.format("Purple hums nicely. Purple hums nicely. Purple hums nicely.")]  # all of it at once, before she speaks again
        mind.newest = provider._started_at + 20., "unclear", 0., (), provider._started_at + 21
        await replies(peer, "Is it?", 5000, .1)
        assert mind.kept[-1] == 0  # she has been heard
    assert not any(re.search("quiet|silent|stay|until|wait", text) for text in (UNHEARD, ON_SHOW))


async def test_what_is_plainly_for_others_does_not_count_as_a_reply_too_many():
    """Repeated side conversations must stay outside the retry count."""
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind(floor=False)
        for n, (kind, kept) in enumerate((("others", 0), ("about", 0), ("others", 0), ("unclear", 0), ("others", 1), ("unclear", 1), ("others", 2))):
            mind.newest = provider._started_at + 6. * n, kind, 0., (), provider._started_at + 6. * n + 1
            await replies(peer, "In blue.", 900 + 1000 * n, .1)
            assert not outputs.spoken and mind.kept[-1] == kept, n
            await asyncio.sleep(.65)


async def test_the_voice_is_told_once_that_loopy_is_shown_to_people():
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind()
        await asyncio.sleep(.1)
        assert not told(peer, ON_SHOW)
        for mind.on_show in (True, False, True):  # they talk among themselves for a while, and come back to her
            await asyncio.sleep(.1)
        assert len(told(peer, ON_SHOW)) == 1


async def test_the_voice_is_told_once_that_the_showing_is_over(monkeypatch):
    """Once for each showing. A short break in it makes no second one."""
    monkeypatch.setattr("loopy.providers.gpt_live.SHOW_OVER_S", .3)
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind()
        for mind.on_show, seconds, begun, over in ((True, .5, 1, 0), (False, .1, 1, 0), (True, .2, 1, 0), (False, .6, 1, 1), (True, .1, 2, 1)):
            await asyncio.sleep(seconds)
            assert (len(told(peer, ON_SHOW)), len(told(peer, SHOW_OVER))) == (begun, over)


@pytest.mark.parametrize("then", [True, False])
async def test_in_company_a_reply_waits_for_the_words_it_answers(then):
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind(floor=None)
        await replies(peer, seconds=.2)
        assert not outputs.spoken and not told(peer, "heard")
        mind.may = then
        await replies(peer, " And so on.", 1200, .1)
        await asyncio.sleep(.05)
        assert bool(outputs.spoken) == then
        assert not then or sum(len(data) for _, data in outputs.spoken) >= 14 * len(LOUD)  # with its beginning


@pytest.mark.parametrize("known", [True, False])
async def test_words_that_never_come_keep_nobody_waiting(monkeypatch, known):
    """Somebody may talk on and on. Then what is known of it has to do."""
    monkeypatch.setattr("loopy.providers.gpt_live.WORDS_S", .15)
    async with patient_rig(judging=lambda: mind) as (_, peer, outputs):
        mind = Mind(floor=None)
        mind.known = known
        await replies(peer, seconds=.4)
        await until(lambda: outputs.spoken or told(peer, "Nobody heard"), timeout=3)
        assert bool(outputs.spoken) == known


async def test_words_that_were_written_down_before_it_was_known_have_not_been_said():
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind(floor=None)
        await replies(peer, "In blue, with", seconds=.1)
        assert provider.captions["model"].text == "In blue, with" and not outputs.spoken
        mind.may = False
        await replies(peer, " stripes.", 1300, .1)
        assert "model" not in provider.captions and not outputs.spoken
        await until(lambda: told(peer, "Nobody heard you say this: “In blue, with stripes.”"), timeout=3)


@pytest.mark.parametrize("began", [1., 9.])
async def test_a_reply_that_was_kept_back_wrongly_is_asked_for_again(began):
    """The last words of a line may come after its answer has begun, and may be the ones that name Loopy."""
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind(floor=False)
        peer.user("Is that true,", 100, 700)
        await replies(peer, seconds=.1)
        peer.user(" Loopy?", 800, 900)
        assert not outputs.spoken and not told(peer, "after all")
        mind.may, mind.newest = True, (provider.clock() - began, "loopy", 5., ("called",), provider.clock())  # and somebody may have talked for a long time before
        await until(lambda: told(peer, "after all"))
        await asyncio.sleep(.1)
        assert len(told(peer, "That was for you after all: “Is that true, Loopy?”")) == len(told(peer, "after all")) == 1
        await asyncio.sleep(1.6)
        assert not told(peer, "Nobody heard you say this")  # or she would give the answer twice
        await replies(peer, "It is.", 3000)
        assert outputs.spoken


@pytest.mark.parametrize("how", ["missed", "answered", "passed on", "for others", "a wish", "talked on"])
async def test_a_question_that_the_voice_has_missed_is_put_to_it_once_more(monkeypatch, how):
    """A direct question after an aside can need one more opportunity to answer."""
    monkeypatch.setattr("loopy.providers.gpt_live.MISSED_S", .5)
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind(floor=how != "for others")
        peer.user("She told me that she likes thunder. Is that right?" if how != "a wish" else "Loopy, can you dance for us?", 100, 1900)
        mind.wondered = provider.clock()
        await asyncio.sleep(.1)
        mind.wondered = None  # the line before it is seen in another light, and with that this one is less certain
        if how == "answered":
            await replies(peer, "I do.", 2000, .1)
        if how == "passed on":
            peer.delegate("slow", 1900)
        if how == "talked on":
            mind.newest = provider.clock(), "others", -3., (), provider.clock() + 1.2
        await asyncio.sleep(.9)
        mind.wondered = how == "missed" and provider._asked + .2 or None  # when it ended is known a little better now, and it is no new question
        await asyncio.sleep(.5)
        assert len(told(peer, "you have said nothing")) == (how == "missed") and (how != "missed" or told(peer, "thunder. Is that right?"))


async def test_what_the_app_has_asked_it_to_say_is_said_whoever_is_talking():
    async with patient_rig(judging=lambda: Mind(floor=False)) as (provider, peer, outputs):
        assert provider.enqueue_context('{"kind": "looked_around"}', provenance="look:1", response=True, expires_at=provider.clock() + 5)
        await replies(peer, "There it is, by the lamp.")
        await until(lambda: outputs.spoken)


async def test_it_stops_for_who_means_it():
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind()
        peer.user("Nod twice.", 100, 300)
        peer.function("move", 300, movement="nod")
        await until(lambda: outputs.effects)
        await replies(peer, "Once upon a time")
        effect, revoked = outputs.spoken[-1][0], outputs.revoked
        peer.user("Loopy, stop.", 1500, 2000)
        mind.over = provider.clock()
        await replies(peer, " there was", 1600, .3)
        assert not provider.supervisor.permits(effect) and len(told(peer, "Yield immediately")) == 1  # once for each line
        assert provider.supervisor.permits(outputs.effects[0]) and outputs.revoked == revoked  # and the nod goes on
        spoken = len(outputs.spoken)
        await replies(peer, "All right.", 2400, .1)
        await until(lambda: len(outputs.spoken) > spoken)
        mind.over = provider.clock() - 5  # it has yielded by itself since
        await asyncio.sleep(.1)
        assert len(told(peer, "Yield immediately")) == 1
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):  # and what comes after is not the rest of the sentence that was stopped
        mind = Mind()
        await replies(peer, "Once upon a time", seconds=.1)
        peer.user("Loopy, stop.", 1500, 2000)
        mind.over = provider.clock()
        await until(lambda: told(peer, "Yield immediately"))
        mind.may, spoken = False, len(outputs.spoken)
        await asyncio.sleep(.7)
        await replies(peer, "there was a lighthouse", 2400, .1)
        assert len(outputs.spoken) == spoken


async def test_a_sentence_that_people_have_heard_begin_is_finished(monkeypatch):
    """She draws a breath in it, and meanwhile others have begun to talk. That must not cut her off. Only what comes after its end is kept back."""
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind()
        await replies(peer, "The cart with square wheels,", seconds=.1)
        mind.may, heard = False, len(outputs.spoken)
        await asyncio.sleep(.8)
        await replies(peer, " since the parade is so slow.", 2100, .1)
        await until(lambda: len(outputs.spoken) >= heard + 5)
        assert provider.captions["model"].text.endswith("slow.") and not told(peer, "Nobody heard")
        await asyncio.sleep(.8)
        heard = len(outputs.spoken)
        await replies(peer, "And the round one", 4000, .1)
        await replies(peer, " kept rolling off.", 4400, .1)
        assert len(outputs.spoken) == heard
        await until(lambda: told(peer, "Nobody heard you say this: “And the round one kept rolling off.”"), timeout=3)
        await asyncio.sleep(.1)
        assert len(told(peer, "Nobody heard")) == 1
    monkeypatch.setattr("loopy.providers.gpt_live.BREATH_S", .7)  # after longer than a breath nobody waits for the rest of it
    async with patient_rig(judging=lambda: mind) as (provider, peer, outputs):
        mind = Mind()
        await replies(peer, "The cart with square wheels,", seconds=.1)
        mind.may, heard = False, len(outputs.spoken)
        await asyncio.sleep(.8)
        await replies(peer, " since the parade is so slow.", 2100, .1)
        assert len(outputs.spoken) == heard


@pytest.mark.parametrize("ours,status", [(True, "superseded"), (False, "queued")])
async def test_nobody_elses_no_takes_a_request_back(ours, status):
    def meant(begin, end):
        return ours or begin - provider._started_at < -.7  # the request is for Loopy, and what comes after .5 s of the connection may be or not
    async with patient_rig(judging=lambda: Mind(ours=meant)) as (provider, peer, outputs):
        peer.user("Nod twice.", 100, 300)
        peer.delegate("slow", 300)
        await until(lambda: provider._decided_user)
        peer.user("No, not that string.", 1100, 1850)
        await until(lambda: peer.events.empty())
        peer.function("move", 300, ident="slow", movement="nod")
        await until(lambda: peer.results)
        assert [r["status"] for r in peer.results] == [status] and bool(outputs.effects) == (status == "queued")


@pytest.mark.parametrize("words", ["Stop! The goat's asleep.", "रुको रुको, बकरी सो रही है।"])
async def test_a_stop_is_never_weighed(words):
    """Somebody hisses it at whoever has asked for the nod. The call comes only then, and must not begin what has just been stopped."""
    async with patient_rig(judging=lambda: Mind(ours=lambda begin, end: begin - provider._started_at < -.7)) as (provider, peer, outputs):
        peer.user("Nod for us.", 100, 300)
        peer.delegate("slow", 300)
        await until(lambda: provider._decided_user)
        peer.user(words, 1100, 1850)
        await until(lambda: peer.events.empty())
        peer.function("move", 300, ident="slow", movement="nod")
        await until(lambda: peer.results)
        assert [r["status"] for r in peer.results] == ["superseded"] and not outputs.effects


async def test_nothing_is_done_that_people_have_only_asked_of_each_other():
    async with patient_rig(judging=lambda: Mind(ours=False)) as (_, peer, outputs):
        peer.user("Can you turn that lantern off?", 100, 300)
        peer.function("move", 300, movement="look_left")
        await until(lambda: peer.results)
        assert peer.results[0]["status"] == "superseded" and "each other" in peer.results[0]["reason"] and not outputs.effects
        peer.user("Stop, stop, the curtain!", 1100, 1300)
        peer.function("body_action", 1300, action="stop")  # and a stop is a stop, whoever it was for
        await until(lambda: len(peer.results) == 2)
        assert peer.results[1]["status"] == "queued"
        peer.user("Stop following me.", 2100, 2300)
        peer.function("body_action", 2300, action="stop_tracking")
        await until(lambda: len(peer.results) == 3)
        assert "each other" not in str(peer.results[2])


async def test_the_voice_is_told_who_speaks_when_that_is_somebody_else():
    async with patient_rig(judging=lambda: mind) as (provider, peer, _):
        mind = Mind()

        def heard():
            return [e["content"].removeprefix("[APP NOTES] ") for e in peer.sent if e["type"] == "session.thinking.append" and "speaking now" in e["content"]]
        await asyncio.sleep(.2)
        assert not heard()
        for name in ("Ada", "Bea", "Ada"):
            mind.speaks = f"That is {name} speaking now, by the voice."
            await until(lambda name=name: heard() and name in heard()[-1])
            peer.emit("thinking.appended", client_event_id=[e for e in peer.sent if "speaking now" in str(e.get("content"))][-1]["event_id"])
            await asyncio.sleep(.1)
            mind.speaks = f"That is {name} speaking now, by the voice, out of your view, to your left."
            await asyncio.sleep(.1)
        assert heard() == [f"That is {name} speaking now, by the voice." for name in ("Ada", "Bea", "Ada")]
        peer.with_one = lambda: gone.append(True)
        gone, mind.speaks = [], ""
        await asyncio.sleep(.1)
        assert not gone  # nobody knows whose voice it is just now
        mind.two = False
        await until(lambda: gone)
        await asyncio.sleep(.1)
        assert gone == [True] and "speaker" not in provider._orientation_sent  # and whoever comes back is told again


async def test_the_voice_is_told_whom_she_looks_at_after_it_has_said_so():
    async with patient_rig(judging=lambda: mind) as (provider, peer, _):
        mind = Mind()

        def heard():
            return [e["content"].removeprefix("[APP NOTES] ") for e in peer.sent if e["type"] == "session.thinking.append" and "looking at" in e["content"]]
        await asyncio.sleep(.2)
        assert not heard()
        mind.looks = "You said that you're looking at Ada, and you aren't."
        await until(heard)
        await asyncio.sleep(.2)
        assert heard() == [mind.looks]  # once


async def test_a_line_says_when_it_was_said_and_not_only_when_its_text_came():
    from loopy.judgment.live import TOLD_LATE_S
    seen = []
    async with patient_rig(on_observation=lambda kind, **v: seen.append((v.get("said"), v["provisional"])) if kind == "user_text" else None) as (provider, peer, _):
        peer.user("I'm Ada, by the way.", start=2000, end=3200)
        await until(lambda: seen and not seen[-1][1])
        assert seen[-1][0] == pytest.approx((provider._started_at + 2 - TOLD_LATE_S - .5, provider._started_at + 3.2 - TOLD_LATE_S + .3))
