"""A helper of our own behind GPT-Live's voice, for ``--helper own``.

GPT-Live's delegation is either answered by a model that it asks by itself ("responses"), or by the app ("client"). The first reads all of her
instructions, the talk and up to eight pictures twice for every wish, some 40,000 tokens. Here the app asks the same model one short question instead: what the
helper is told, its functions, the last lines of the talk with who said what and when, and the newest picture. Everything above sees the same events as before.

    peer = OwnHelperPeer(key)       in the place of a ``LivePeer``

She may pass on several things while one is still being thought about. They wait here, each under its own number, and are done in their order. She is told in a quiet
word how each came out, and says nothing meanwhile that she doesn't want to say.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections import deque
from uuid import uuid4

import cv2
import httpx
import numpy as np

from loopy.providers.gpt_context import encode
from loopy.providers.gpt_media import LivePeer

LOG = logging.getLogger("loopy.helper")
BACK_S, LINES = 90., 24  # how far back it reads what she said, was told and did, and how many lines in all. What people said may be older
SETTLED_S, WORDS_S = .3, 1.  # their last words have come when none did for so long, and it waits no longer than this for them
ALONE_S, HER_WORDS_S = 4., 2.5  # nobody has spoken for so long, so it's something she wants herself. She says what, mostly while she passes it on, and it waits so long for that
ROUNDS = 3  # so often it may try again when the app says no
ANSWERS_S = 60.
PENDING_S = 15.  # by then an answer from outside has come, or word that there is none
SPEAKS = " speaking now, by the voice"  # as ``judgment.mind`` tells whose voice it is, each time that it is somebody else's
LOOKING = "You're looking, and it comes to you by itself."
PONDERS = "You're thinking it over, and what you come to comes to you by itself. Nothing of it is there yet. Stay quiet."
EFFORT = "low"
FORM = """

You read the talk as it was written down, the oldest line first, each with its second. HEARD is anybody in the room, as the microphone had it. LOOPY is what she said.
APP is what the app has told her. DONE is what you have called already, with the result. The last line says since when she wants something of you. A picture, if there
is one, is what she sees now. Only the newest wish is still open, and what DONE has is not asked for again unless they say so."""


class OwnHelperPeer(LivePeer):
    def __init__(self, key, *, http=None, **kwargs):
        super().__init__(key, **kwargs)
        self.http = http or httpx.AsyncClient(timeout=20., headers={"Authorization": "Bearer " + key})
        self.lines, self.picture, self.heard_at, self.said_at = deque(maxlen=200), None, 0., 0.  # [when, who, words, when the last of them came, whether more may come]
        self.speaks = None  # the line that says who is speaking. It may be minutes old, and out of the last lines
        self.brief, self.began, self.waiting, self.own = None, time.monotonic(), {}, deque(maxlen=256)
        self.asked_at = self.looking = -float("inf")  # when it last thought, and until when an answer is on its way that goes to her by itself
        self.pending = LOOKING  # and what she is told of it meanwhile
        self.turn, self.tasks, self.used = asyncio.Lock(), set(), dict(calls=0, input=0, cached=0, output=0)

    async def start(self, session, pull, snapshot, on_frame):
        self.brief = session["delegation"]["responses"]
        for message in session.get("input") or ():
            self._line("LOOPY" if message["role"] == "assistant" else "HEARD", " ".join(p.get("text", "") for p in message["content"]), new=True)

        def seen(observation, **details):
            if observation.context != "card":
                self.picture = observation
            on_frame(observation, **details)
        active = await super().start(session | dict(delegation=dict(type="client", acknowledgement_delay_ms=800)), pull, snapshot, seen)
        self.began = time.monotonic()
        return active | dict(delegation=dict(type="responses", acknowledgement_delay_ms=800, responses=self.brief))

    def _line(self, who, words, new=False):
        now = time.monotonic()
        if not new and self.lines and self.lines[-1][1] == who and self.lines[-1][4] and now - self.lines[-1][3] < 4:
            self.lines[-1][2] += words
            self.lines[-1][3] = now
        elif words.strip():
            self.lines.append([now, who, words, now, not new])

    # What comes from GPT-Live, and what goes to it.

    async def recv(self):
        while True:
            value = await super().recv()
            kind = value["type"]
            if kind == "error" and value.get("error", {}).get("client_event_id") in self.own:
                LOG.warning("GPT-Live did not take a word of the helper's: %s", value["error"].get("code") or value["error"].get("type"))
                continue
            if kind.endswith(".appended") and value.get("client_event_id") in self.own:
                continue
            if kind == "session.input_transcript.delta":
                self.heard_at = time.monotonic()
                self._line("HEARD", value["delta"])
            elif kind == "session.output_transcript.delta":
                self.said_at = time.monotonic()
                self._line("LOOPY", value["delta"])
            elif kind == "session.delegation.created" and value["delegation"].get("target") == "client":
                ident = value["delegation"]["id"]
                task = asyncio.create_task(self._help(ident), name="helper")
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)
                value = dict(value, delegation=dict(value["delegation"], target="responses", response_id="own-" + ident))
            return value

    def send_event(self, event):
        item = event.get("item") or {}
        if event["type"] == "response.create":
            return
        if event["type"] == "response.item.create":
            if item.get("type") == "function_call_output" and item["call_id"] in self.waiting:
                answer = self.waiting.pop(item["call_id"])
                if not answer.done():
                    answer.set_result(item["output"])
            elif item.get("type") == "message":
                self._line("APP", " ".join(p.get("text", "") for p in item["content"]), new=True)
            return
        if event["type"].endswith(".append") and event.get("content"):
            self._line("APP", event["content"][:600], new=True)
            if SPEAKS in event["content"]:
                self.speaks = self.lines[-1]
        super().send_event(event)

    def with_one(self):
        """Only one person has been about for long. Whoever spoke last may have left, and is not who speaks now."""
        self.speaks = None

    def forget(self):
        """Somebody wants something forgotten, so nothing before their last words is read again. Else it would go out once more with each wish of the next minutes."""
        last = next((n for n in reversed(range(len(self.lines))) if self.lines[n][1] == "HEARD"), len(self.lines))
        for _ in range(last):
            self.lines.popleft()
        self.speaks = None

    def _tell(self, ident, words, aloud=False):
        event = uuid4().hex
        self.own.append(event)
        super().send_event(dict(type=f"session.{'commentary' if aloud else 'thinking'}.append", event_id=event, delegation_id=ident, content=words))

    def _emit(self, ident, **event):
        self.events.put_nowait(json.dumps(dict(type="response.event", event_id=uuid4().hex, delegation_id=ident, event=event)))

    def _over(self, ident, words, aloud=False):
        self._emit(ident, type="response.completed", response=dict(id="own-" + ident))
        self._emit(ident, type="response.output_item.done", item=dict(type="message", content=[dict(type="output_text", text=words)]))
        self._tell(ident, words, aloud=aloud or words.endswith("?"))

    # What it thinks.

    def _talk(self, came):
        now = time.monotonic()
        rows = [row for row in self.lines if now - row[3] < BACK_S or row[1] == "HEARD"][-LINES:]
        if self.speaks is not None and not any(row is self.speaks for row in rows):  # or it can't tell whose words "what did I say?" is about
            rows.insert(0, self.speaks)
        return "\n".join([*(f"[{at - self.began:.0f}] {who}: {' '.join(words.split())}" for at, who, words, *_ in rows), f"[{came - self.began:.0f}] Loopy wants something of you."])

    def _seen(self):
        picture = self.picture and cv2.imdecode(np.frombuffer(self.picture.jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        if picture is None:
            return []
        told = f"The picture was taken {self.picture.context}. " if self.picture.context else ""
        return [dict(type="input_text", text=told + "What she sees now:"), dict(type="input_image", detail="high", image_url="data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", picture)[1]).decode())]

    async def _words(self, came):
        """Wait until the words are written down that this is about: theirs, or her own if nobody has spoken for a while."""
        hers = came - self.heard_at > ALONE_S
        while (now := time.monotonic()) - came < (HER_WORDS_S if hers else WORDS_S):
            if now - self.heard_at >= SETTLED_S and (not hers or self.said_at > came - 1.5 and now - self.said_at >= 2 * SETTLED_S):
                return
            await asyncio.sleep(.02)

    async def _ask(self, input):
        body = dict(model=self.brief["model"], service_tier=self.brief["service_tier"], reasoning=dict(effort=EFFORT), instructions=self.brief["instructions"] + FORM, tools=self.brief["tools"],
                    tool_choice="auto", parallel_tool_calls=True, store=False, include=["reasoning.encrypted_content"], prompt_cache_key="loopy-helper", input=input)
        reply = await self.http.post("https://api.openai.com/v1/responses", json=body)
        reply.raise_for_status()
        reply = reply.json()
        use = reply.get("usage") or {}
        kept = (use.get("input_tokens_details") or {}).get("cached_tokens", 0)
        self.used = {k: self.used[k] + v for k, v in dict(calls=1, input=use.get("input_tokens", 0), cached=kept, output=use.get("output_tokens", 0)).items()}
        return reply

    async def _help(self, ident):
        came = time.monotonic()
        last, aloud = "", False
        try:
            self._tell(ident, "")  # or she says "one moment" of her own accord
            async with self.turn:
                await self._words(came)
                if self.heard_at < self.asked_at and time.monotonic() < self.looking:  # nobody has said a word, and she only wonders where it is
                    self._over(ident, self.pending)
                    return
                self.asked_at = time.monotonic()
                input = [dict(role="user", content=[dict(type="input_text", text=self._talk(came)), *await asyncio.to_thread(self._seen)])]
                for _ in range(ROUNDS):
                    reply = await self._ask(input)
                    calls = [item for item in reply["output"] if item["type"] == "function_call"]
                    last = " ".join(p.get("text", "") for item in reply["output"] if item["type"] == "message" for p in item["content"]).strip()
                    self._emit(ident, type="response.completed", response=dict(id="own-" + ident, usage=reply.get("usage")))
                    if not calls:
                        break
                    answers = {call["call_id"]: asyncio.get_running_loop().create_future() for call in calls}
                    self.waiting |= answers
                    for call in calls:
                        self._emit(ident, type="response.output_item.done", item=dict(type="function_call", call_id=call["call_id"], name=call["name"], arguments=call["arguments"], status="completed"))
                    async with asyncio.timeout(ANSWERS_S):
                        results = {call: await answer for call, answer in answers.items()}
                    for call in calls:
                        self._line("DONE", f"{call['name']} {call['arguments']} -> {results[call['call_id']][:300]}", new=True)
                    told = [json.loads(result) for result in results.values()]
                    if all(one.get("accepted") for one in told):
                        last = "Nothing is open. Stay quiet."
                        if any(one.get("status") == "pending" for one in told):
                            last = self.pending = PONDERS if any(call["name"] == "deep_thought" for call in calls) else LOOKING
                            self.looking = time.monotonic() + PENDING_S
                        for one in told:  # what goes on in her comes at once, for nobody else brings it to her and she would have nothing to say
                            if one.get("status") == "found" and "tell" in one:
                                last, aloud = encode(dict(kind="response_opportunity", content={k: v for k, v in one.items() if k not in ("action", "accepted")})), True
                        break
                    input += [*reply["output"], *(dict(type="function_call_output", call_id=call, output=result) for call, result in results.items())]
                self._over(ident, last or "Nothing is open. Stay quiet.", aloud)
        except asyncio.CancelledError:
            raise
        except Exception as wrong:
            LOG.warning("The helper could not be asked (%s)", type(wrong).__name__)
            self._emit(ident, type="response.failed")
            if not self.closed and self.channel.readyState == "open":
                self._tell(ident, "Your helper didn't answer, so nothing was done. Say so in a few words if somebody is waiting for it.", aloud=True)

    async def close(self):
        for task in tuple(self.tasks):
            task.cancel()
        await super().close()
        await self.http.aclose()
