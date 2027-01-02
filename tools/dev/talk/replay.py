"""A recorded connection once more, without the network and in no time: how this tree answers every call that came in it.

The words, the delegations and the calls come when they came then. The body only says yes and is busy for a while. A connection that was
recorded with one tree and played to another shows what the other would have refused. It cannot show what the live model would have done next.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from loopy.contracts.embodiment import COMPOSES
from loopy.contracts.observations import ObservationHub
from loopy.prompts import SessionCaps
from loopy.providers import gpt_tools
from loopy.providers.gpt_live import GPTConfig, GPTLiveProvider
from loopy.providers.live1 import Live1Provider
from loopy.runtime.runtime import State, Supervisor
from loopy.runtime.tools import runtime_tools

HEARD_LATE_S = .37  # from a mouth to the app, as in world.py

BUSY_S = dict(look_around=25., perform=6., dance=5., find_object=4.)  # how long the body has to do with each, and 1.5 s with the rest
NEEDED = {"session.input_transcript.delta", "session.output_transcript.delta", "session.delegation.created", "response.event"}
NESTED = {"response.created", "response.output_item.done", "response.completed", "response.failed", "response.incomplete", "response.cancelled"}


class Hours(asyncio.SelectorEventLoop):
    """Time passes only while everything waits, so minutes of talk take a second."""

    now = 1000.

    def time(self):
        return self.now

    def _run_once(self):
        if not self._ready:
            self.now = max(self.now, min((h._when for h in self._scheduled if not h._cancelled), default=0.))
        super()._run_once()


def essence(folder, begin=0., end=math.inf):
    """What the live model sent and the app acts on, without anything it only repeats, and when the microphone had a voice."""
    folder, out = Path(folder), []
    voiced = [(round(r["t"] + HEARD_LATE_S, 2), round(r["end"] + HEARD_LATE_S, 2)) for r in map(json.loads, (folder / "events.jsonl").open()) if r["kind"] in ("said", "noise") and "end" in r]
    for row in map(json.loads, (folder / "wire.jsonl").open()):
        if not begin <= row["t"] <= end:
            continue
        event = row["event"]
        if row["way"] == "in" and "type" not in event:
            content = event.get("serverContent", {})
            kept = {k: v for k, v in event.items() if k in {"toolCall", "toolCallCancellation", "voiceActivity", "interactionStatus"}}
            if content:
                kept["serverContent"] = {k: v for k, v in content.items() if k != "modelTurn"}
            if kept:
                out.append((round(row["t"], 2), kept))
            continue
        nested = event.get("event") or {}
        if row["way"] != "in" or event["type"] not in NEEDED or event["type"] == "response.event" and nested.get("type") not in NESTED:
            continue
        if event["type"] == "response.event":
            item = {k: v for k, v in nested.get("item", {}).items() if k in ("type", "name", "arguments", "call_id", "status")}
            response = nested.get("response", {}).get("id") or nested.get("response_id")
            event = dict(type="response.event", delegation_id=event["delegation_id"], event=dict(
                type=nested["type"], **({"item": item} if item else {}), **({"response": dict(id=response)} if response else {})))
        event.pop("event_id", None)
        out.append((round(row["t"], 2), event))
    return dict(voiced=[v for v in voiced if begin <= v[0] <= end], events=out)


class Peer:
    """The far end of the connection, which says what it said then."""

    def __init__(self, rows, begin):
        self.rows, self.begin, self.sent, self.stop = rows, begin, [], asyncio.Event()
        self.pcm, self.usd, self.hold_until = bytearray(), 0., 0.

    def reset_audio(self):
        """Bidi interruptions revoke the pending speaker, even in a replay without audio."""
        self.pcm.clear()
        self.hold_until = 0.

    async def start(self, session, *_):
        self.at = 0
        return session

    async def recv(self):
        if self.at == len(self.rows):
            await self.stop.wait()
        t, event = self.rows[self.at]
        self.at += 1
        await asyncio.sleep(max(0., self.begin + t - time.monotonic()))
        return dict(event, event_id=str(self.at))

    def send_event(self, event):
        self.sent.append((time.monotonic() - self.begin, event))

    async def send(self, data):
        self.send_event(data)

    async def audio(self):
        await self.stop.wait()
        yield np.zeros(480, np.int16).tobytes()

    async def close(self):
        self.stop.set()


async def _played(rows, voiced, tail):
    begin, busy, moved = time.monotonic() + 1, [0.], []
    peer = Peer(rows, begin)

    def moves(kind):
        moved.append((round(time.monotonic() - begin, 2), kind))
        busy[0] = time.monotonic() + BUSY_S.get(kind, 1.5)
        return dict(status="accepted", accepted=True, result="Movement accepted.")

    class Body:
        """Takes whatever it is asked for."""

        motion_ready, speech_pending, speech_audible = True, False, False

        def body_tool(self, effect, args, **_):
            return moves("still" if args.get("hold_across_interruptions") else "look_around" if "look_around" in args else "perform" if "perform" in args
                         else "dance" if "performance" in args else args.get("movement", "gesture"))

    async def connect():
        return peer

    runtime = Supervisor(lambda: provider, clock=time.monotonic)
    gemini = any("type" not in event for _, event in rows)
    factory = Live1Provider if gemini else GPTLiveProvider
    provider = factory(
        runtime, Body(), ObservationHub(clock=time.monotonic), connect, clock=time.monotonic, config=GPTConfig(model="gemini-live-1" if gemini else "gpt-live-1.2", gemma_body=True, conversational_body=True, recorded_moves=True, camera_enabled=False),
        capabilities=lambda: SessionCaps(motion=True, camera=False, body_reactions=(COMPOSES,), performance_cues=("word",)), extra_tools=runtime_tools(False),
        on_tool=lambda *_: dict(accepted=True), face=lambda: SimpleNamespace(seen=time.monotonic(), yaw=0., pitch=0.), object_tool=lambda _, **__: moves("find_object"),
        body_context=lambda now: dict(body="performing" if now < busy[0] else "attending"))
    provider._keep_in_mind = lambda **_: dict(accepted=True, status="kept", result="kept")
    runtime.wake()
    await runtime.wait_for(lambda s: s.state == State.ENGAGED)
    seeing = GPTConfig(gemma_body=True, conversational_body=True, recorded_moves=True, er_looks=True)  # every call is read as with a camera
    provider.functions.validators = gpt_tools.Functions(gpt_tools.catalog(seeing, {"runtime_sleep"}, objects=True, composes=True, keepsake=True, looks=True)).validators
    while (now := time.monotonic() - begin) < rows[-1][0] + tail:
        if any(a <= now <= b for a, b in voiced):  # as long as somebody speaks the app does not take their turn for over
            provider._last_sent_voice = time.monotonic()
        await asyncio.sleep(.02)
    calls = {e["event"]["item"]["call_id"]: dict(t=t, tool=e["event"]["item"]["name"], arguments=e["event"]["item"].get("arguments"), answer=None)
             for t, e in rows if e.get("type") == "response.event" and e["event"].get("item", {}).get("type") == "function_call"}
    for t, e in rows:
        for call in e.get("toolCall", {}).get("functionCalls", ()):
            calls.setdefault(call["id"], dict(t=t, tool=call["name"], arguments=json.dumps(call.get("args", {})), answer=None))
    for t, event in peer.sent:
        for result in event.get("toolResponse", {}).get("functionResponses", ()):
            if result["id"] in calls:
                calls[result["id"]].update(answered=round(t, 2), answer=result["response"]["result"])
        item = event.get("item") or {}
        if item.get("type") == "function_call_output" and item["call_id"] in calls:
            calls[item["call_id"]].update(answered=round(t, 2), answer=json.loads(item["output"]))
    await runtime.aclose()
    return dict(calls=list(calls.values()), moved=moved)


def play(talk, tail=20.):
    """What this tree makes of a recorded connection: each call with its answer and when it was given, None for none."""
    if not talk["events"]:
        return dict(calls=[], moved=[])
    loop, clock, threads = Hours(), time.monotonic, asyncio.to_thread

    async def inline(call, *args, **kwargs):
        return call(*args, **kwargs)

    time.monotonic, asyncio.to_thread = loop.time, inline
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(_played(talk["events"], talk["voiced"], tail))
    finally:
        time.monotonic, asyncio.to_thread = clock, threads
        asyncio.set_event_loop(None)
        loop.close()


def show(folder, begin=0., end=math.inf, save=None):
    talk = json.loads(Path(folder).read_text()) if Path(folder).is_file() else essence(folder, begin, end)
    if save:
        Path(save).write_text("{" + f'"voiced": {json.dumps(talk["voiced"])}, "events": [\n' + ",\n".join(json.dumps(e, ensure_ascii=False) for e in talk["events"]) + "]}\n")
    for call in play(talk)["calls"]:
        answer = call["answer"]
        said = "NO ANSWER, and from here on GPT-Live passes nothing on" if answer is None else f"{call['answered']:7.2f}  {answer.get('status')}" + (f"  {answer['reason']}" if answer.get("reason") else "")
        print(f"{call['t']:7.2f}  {call['tool']} {call['arguments']}\n         {said}")
