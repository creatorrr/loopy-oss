"""The helper of our own (``--helper own``) gives the app the same events as the hosted one, one after the other, and asks with little."""

import asyncio
import json
import time
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest

from loopy.providers import own_helper
from loopy.providers.gpt_media import LivePeer
from loopy.providers.own_helper import LOOKING, OwnHelperPeer
from tests.test_gemini_runtime import until

BRIEF = dict(model="gpt-6.2-astra", service_tier="ultrafast", reasoning=dict(effort="medium"), instructions="You work for Loopy.", tools=[dict(type="function", name="move")])


class Rig:
    """A connection without a network: what GPT-Live says goes in by hand, and ``thinks`` are the model's answers in their order."""

    def __init__(self, monkeypatch, *thinks):
        self.asked, self.thinks, self.sent, self.got, self.slow = [], list(thinks), [], [], 0.

        async def answer(request):
            self.asked.append(json.loads(request.content))
            await asyncio.sleep(self.slow)
            told = self.thinks.pop(0) if self.thinks else "Nothing is open. Stay quiet."
            if type(told) is int:
                return httpx.Response(told)
            items = [dict(type="message", content=[dict(type="output_text", text=told)])] if type(told) is str else [dict(type="function_call", call_id=f"c-{len(self.asked)}-{n}", name=name, arguments=json.dumps(args)) for n, (name, args) in enumerate(told)]
            return httpx.Response(200, json=dict(output=items, usage=dict(input_tokens=4800, output_tokens=20, input_tokens_details=dict(cached_tokens=3800))))

        async def started(peer, session, *_):
            self.session = session
            return session
        monkeypatch.setattr(LivePeer, "start", started)
        self.peer = OwnHelperPeer("private", http=httpx.AsyncClient(transport=httpx.MockTransport(answer)))
        self.peer.channel = SimpleNamespace(readyState="open", bufferedAmount=0, send=lambda text: self.sent.append(json.loads(text)))

    async def __aenter__(self):
        self.active = await self.peer.start(dict(delegation=dict(type="responses", responses=BRIEF), input=[dict(role="user", content=[dict(type="input_text", text="Earlier.")])]), None, None, lambda *_, **__: None)
        self.listening = asyncio.create_task(self._listen())
        return self

    async def __aexit__(self, *_):
        self.listening.cancel()
        await self.peer.close()

    async def _listen(self):
        """The app: it answers every call at once."""
        while True:
            value = await self.peer.recv()
            self.got.append(value)
            item = value.get("event", {}).get("item", {})
            if item.get("type") == "function_call":
                self.peer.send_event(dict(type="response.item.create", item=dict(type="function_call_output", call_id=item["call_id"], output=json.dumps(self.says(item)))))
                self.peer.send_event(dict(type="response.create"))

    says = staticmethod(lambda item: dict(accepted=True, status="accepted"))

    def hears(self, kind, **fields):
        self.peer.events.put_nowait(json.dumps(dict(type="session." + kind, event_id=str(len(self.got)), **fields)))

    def delegates(self, ident):
        self.hears("delegation.created", delegation=dict(id=ident, target="client"), offset_ms=100)

    def told(self, ident):
        return [(e["type"], e["content"]) for e in self.sent if e.get("delegation_id") == ident and e["content"]]

    @property
    def calls(self):
        return [v["event"]["item"]["name"] for v in self.got if v.get("event", {}).get("item", {}).get("type") == "function_call"]


async def test_the_app_sees_what_it_would_see_of_the_hosted_one(monkeypatch):
    async with Rig(monkeypatch, [("move", dict(movement="nod"))]) as r:
        assert r.session["delegation"] == dict(type="client", acknowledgement_delay_ms=800) and r.active["delegation"]["responses"] == BRIEF
        r.hears("input_transcript.delta", delta="Could you ", start_ms=0, end_ms=200)
        r.hears("input_transcript.delta", delta="nod, please?", start_ms=200, end_ms=400)
        r.delegates("one")
        await until(lambda: r.told("one"), timeout=3)
        created = next(v for v in r.got if v["type"] == "session.delegation.created")
        assert created["delegation"]["target"] == "responses" and created["delegation"]["response_id"] and r.calls == ["move"]
        assert r.sent[0]["content"] == "" and r.sent[0]["type"] == "session.thinking.append"  # so that she needn't say that she's on it
        assert r.told("one") == [("session.thinking.append", "Nothing is open. Stay quiet.")]
        asked, = r.asked
        assert "HEARD: Could you nod, please?" in asked["input"][0]["content"][0]["text"] and asked["model"] == BRIEF["model"] and len(json.dumps(asked)) < 3000
        assert not any(e["type"].startswith("response.") for e in r.sent)  # GPT-Live knows of no function


async def test_wishes_wait_their_turn_and_each_knows_what_the_one_before_it_did(monkeypatch):
    async with Rig(monkeypatch, [("move", dict(movement="nod"))], [("move", dict(movement="look_left"))]) as r:
        r.slow = .1
        r.delegates("one")
        r.delegates("two")
        await until(lambda: r.told("two"), timeout=4)
        assert r.calls == ["move", "move"] and "DONE" not in str(r.asked[0]["input"]) and 'DONE: move {"movement": "nod"}' in r.asked[1]["input"][0]["content"][0]["text"]


async def test_a_refused_call_is_thought_about_once_more_with_the_reason(monkeypatch):
    async with Rig(monkeypatch, [("move", dict(movement="nod"))], "Which way do you mean?") as r:
        r.says = lambda item: dict(accepted=False, status="superseded", reason="They said something else.")
        r.delegates("one")
        await until(lambda: r.told("one"), timeout=3)
        assert len(r.asked) == 2 and "They said something else." in str(r.asked[1]["input"]) and r.told("one") == [("session.commentary.append", "Which way do you mean?")]


async def test_nobody_thinks_twice_about_what_is_on_its_way(monkeypatch):
    async with Rig(monkeypatch, [("look_up", dict(question="Who won?"))]) as r:
        r.says = lambda item: dict(accepted=True, status="pending")
        r.delegates("one")
        await until(lambda: r.told("one"), timeout=3)
        r.delegates("two")
        await until(lambda: r.told("two"), timeout=3)
        assert len(r.asked) == 1 and r.told("one") == r.told("two") == [("session.thinking.append", LOOKING)]
        r.hears("input_transcript.delta", delta="And nod.", start_ms=900, end_ms=1000)
        r.delegates("three")
        await until(lambda: r.told("three"), timeout=3)
        assert len(r.asked) == 2


async def test_what_goes_on_in_her_is_given_to_her_at_once(monkeypatch):
    """Nobody else brings it to her, and without it she would have nothing to say when she is asked what she is thinking."""
    async with Rig(monkeypatch, [("own_mind", {})]) as r:
        r.says = lambda item: dict(action="own_mind", accepted=True, status="found", thought="I want another look at that harp.", tell="Hers.")
        r.delegates("one")
        await until(lambda: r.told("one"), timeout=3)
        [(how, what)] = r.told("one")
        assert how == "session.commentary.append" and json.loads(what) == dict(kind="response_opportunity", content=dict(status="found", thought="I want another look at that harp.", tell="Hers."))


@pytest.mark.parametrize("wrong", [500, 429])
async def test_she_hears_it_when_the_helper_is_not_there_and_the_talk_goes_on(monkeypatch, wrong):
    async with Rig(monkeypatch, wrong, [("move", dict(movement="nod"))]) as r:
        r.delegates("one")
        await until(lambda: r.told("one"), timeout=3)
        assert r.told("one")[0][0] == "session.commentary.append" and "nothing was done" in r.told("one")[0][1] and any(v.get("event", {}).get("type") == "response.failed" for v in r.got)
        r.delegates("two")
        await until(lambda: r.told("two"), timeout=3)
        assert r.calls == ["move"]


async def test_what_the_app_tells_her_the_helper_knows_and_only_the_newest_picture_goes_along(monkeypatch):
    async with Rig(monkeypatch) as r:
        picture = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1].tobytes()
        r.peer.picture = SimpleNamespace(jpeg=picture, context="to your left")
        r.peer.send_event(dict(type="session.commentary.append", event_id="x", delegation_id=None, content="This moment is yours."))
        r.delegates("one")
        await until(lambda: r.told("one"), timeout=3)
        words, told, shown = r.asked[0]["input"][0]["content"]
        assert "APP: This moment is yours." in words["text"] and "to your left" in told["text"] and shown["type"] == "input_image" and len(shown["image_url"]) < 60000


async def test_a_word_of_the_helper_that_is_not_taken_ends_no_talk(monkeypatch):
    async with Rig(monkeypatch) as r:
        r.delegates("one")
        await until(lambda: r.told("one"), timeout=3)
        for event in r.sent:
            r.peer.events.put_nowait(json.dumps(dict(type="error", error=dict(code="too_late", client_event_id=event["event_id"]))))
        r.peer.events.put_nowait(json.dumps(dict(type="error", error=dict(code="else", client_event_id="somebody else's"))))
        await until(lambda: any(v["type"] == "error" for v in r.got), timeout=3)
        assert [v["error"]["code"] for v in r.got if v["type"] == "error"] == ["else"]
    assert own_helper.ROUNDS >= 2


async def test_what_she_wants_herself_stands_in_her_own_words_and_it_waits_for_them(monkeypatch):
    async with Rig(monkeypatch, [("move", dict(movement="wiggle"))]) as r:
        r.delegates("one")
        await asyncio.sleep(.6)
        assert not r.asked  # she has passed it on, and her words are still being written down
        r.hears("output_transcript.delta", delta="One little wiggle.", start_ms=900, end_ms=1500)
        await until(lambda: r.told("one"), timeout=3)
        assert "LOOPY: One little wiggle." in r.asked[0]["input"][0]["content"][0]["text"]


async def test_what_people_said_is_read_for_longer_than_what_she_said(monkeypatch):
    """The guide says what goes to OpenAI with each wish."""
    async with Rig(monkeypatch) as r:
        r.peer.lines.clear()
        now = time.monotonic()
        for ago in (1500, 300, 60):
            for who in ("HEARD", "LOOPY", "APP", "DONE"):
                r.peer.lines.append([now - ago, who, f"{who.lower()} {ago}", now - ago, False])
        assert [line.split("] ")[1] for line in r.peer._talk(now).splitlines()[:-1]] == ["HEARD: heard 1500", "HEARD: heard 300", "HEARD: heard 60", "LOOPY: loopy 60", "APP: app 60", "DONE: done 60"]
        r.peer.lines.extend([now - 50, "HEARD", f"Goose {n}.", now - 50, False] for n in range(40))
        assert len(r.peer._talk(now).splitlines()) == own_helper.LINES + 1


async def test_who_is_speaking_is_known_however_long_ago_the_app_has_told_it(monkeypatch):
    """The app tells it only when it is somebody else, and in company its other quiet lines soon fill what the helper reads. Without that line it can't tell who asks "what did I say?"."""
    async with Rig(monkeypatch, "Nothing.", "Nothing.", "Nothing.") as rig:
        def tells(text):
            rig.peer.send_event(dict(type="session.thinking.append", event_id="x", delegation_id=None, content=text))
        tells("[APP NOTES] That is Bruno speaking now, by the voice.")
        tells("[APP NOTES] That is Ada speaking now, by the voice, out of your view, to your right.")
        for n in range(own_helper.LINES + 200):
            tells(f"Her body nods {n}.")
        rig.hears("input_transcript.delta", delta="What did I say about the windmill?", start_ms=0, end_ms=900)
        await until(lambda: rig.got)
        for n, ident in enumerate(("d1", "d2")):
            rig.delegates(ident)
            await until(lambda n=n: len(rig.asked) > n, timeout=4)
        for asked in rig.asked:
            read = asked["input"][0]["content"][0]["text"]
            assert read.count("Ada speaking now") == 1 and "Bruno" not in read and read.index("Ada") < read.index("windmill")
        rig.peer.with_one()  # Ada has long gone, and nobody tells it that the one who is left speaks now
        assert rig.peer.speaks is None
        rig.peer.forget()  # of whom, only a new line of the app can say
        rig.delegates("d3")
        await until(lambda: len(rig.asked) > 2, timeout=4)
        assert "Ada" not in json.dumps(rig.asked[2]["input"])


async def test_what_is_to_be_forgotten_goes_out_no_more(monkeypatch):
    """The last lines are read anew with each wish, so what somebody wants forgotten would go to the model again and again."""
    async with Rig(monkeypatch, "Nothing.", "Nothing.") as rig:
        rig.hears("input_transcript.delta", delta="The green trombone is for Bruno.", start_ms=0, end_ms=900)
        rig.hears("output_transcript.delta", delta="Lips sealed.", start_ms=1000, end_ms=1500)
        rig.hears("input_transcript.delta", delta="Forget that. And nod.", start_ms=2000, end_ms=2900)
        await until(lambda: len(rig.got) == 3)
        rig.peer.forget()
        rig.delegates("d1")
        await until(lambda: rig.asked, timeout=4)
        read = json.dumps(rig.asked[0]["input"])
        assert "trombone" not in read and "Lips" not in read and "Forget that. And nod." in read
