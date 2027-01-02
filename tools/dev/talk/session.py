"""One conversation: the app as Play starts it, its real connection to GPT-Live, and somebody who says the lines at their moments."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from body_gym.v70 import ledger

from loopy.paths import CHECKOUT_ROOT

from . import body_evidence, pictures, voices, world
from .script import Step, step_of

LIVE_USD = .07 / 60  # a second with the camera on
ASTRA_USD = dict(ultrafast=(24e-6, 1.2e-6, 120e-6), priority=(16e-6, .8e-6, 80e-6), default=(8e-6, .4e-6, 40e-6))
LUNA_USD = dict(ultrafast=(.6e-6, .06e-6, 3e-6), priority=(.4e-6, .04e-6, 2e-6), default=(.2e-6, .02e-6, 1e-6))  # read, read from the cache, written
SOL_USD = {tier: tuple(usd / 4 for usd in each) for tier, each in ASTRA_USD.items()}
MOVING = "move", "look_around", "body_action", "dance", "perform", "find_object"
ANSWER_S, DONE_S = 7., 12.  # how long somebody waits for Loopy's answer before going on, and for something they asked it to do
PATIENCE_S = 45.  # and for a moment that a script waits for


class Notes:
    """Everything that happens, in the order it happened, as rows with seconds since Loopy woke up."""

    def __init__(self, folder):
        self.folder, self.rows, self.wire, self.zero = Path(folder), [], [], time.monotonic()
        self.files = {name: (self.folder / f"{name}.jsonl").open("w", buffering=1) for name in ("events", "wire", "pose")}

    def now(self):
        return time.monotonic() - self.zero

    def tell(self, kind, at=None, **row):
        row = dict(t=round(self.now() if at is None else at - self.zero, 3), kind=kind, **row)
        self.rows.append(row)
        self.files["events"].write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def search(self, seek, status):
        """The tool can return queued long before we have a target or a measured pose."""
        now = seek.er.clock()
        hit = seek.hit if status == "found" else None
        pose = None
        if seek.trail:
            at, yaw, pitch = seek.trail[-1]
            if 0 <= now - at <= .3:
                pose = dict(yaw=round(float(yaw), 2), pitch=round(float(pitch), 2), age_s=round(now - at, 3))
        target = None if hit is None else dict(yaw=round(float(hit.yaw), 2), pitch=round(float(hit.pitch), 2), exact=bool(hit.spot.exact))
        self.tell("search_end", at=now, subject=seek.subject, status=status, target=target,
                  measured=pose, seconds=round(now - seek.started, 3), requests=seek.asks)

    def packet(self, way, value):
        row = dict(t=round(self.now(), 4), way=way, event=value)
        self.wire.append(row)
        self.files["wire"].write(json.dumps(row, ensure_ascii=False) + "\n")

    def close(self):
        for file in self.files.values():
            file.close()


def tapped(peer, notes, prices):
    """The real connection, with every event that passes written down for a later replay, and calls and answers told by name."""
    from loopy.providers.live1 import Live1Peer, usage_usd
    gemini_peer = issubclass(peer, Live1Peer)

    class Tapped(peer):
        names, spent = {}, [0., 0]

        async def send(self, data):
            await super().send(data)
            if "setup" in data:
                (notes.folder / "session.json").write_text(json.dumps(data["setup"], indent=1, ensure_ascii=False))
            elif set(data.get("realtimeInput", {})) & {"audio", "video"}:
                return
            else:
                # Keep the control trace as small as the video-free input
                # trace. An album reply can carry a whole JPEG.
                replies = data.get("toolResponse", {}).get("functionResponses", ())
                if any("parts" in reply for reply in replies):
                    summaries = [{k: v for k, v in reply.items() if k != "parts"} for reply in replies]
                    notes.packet("out", {"toolResponse": {"functionResponses": summaries}})
                else:
                    notes.packet("out", data)
                for result in data.get("toolResponse", {}).get("functionResponses", ()):
                    notes.tell("answer", id=result["id"], tool=result["name"], output=result["response"]["result"])

        async def exchange(self, session, sdp):
            (notes.folder / "session.json").write_text(json.dumps(session, indent=1, ensure_ascii=False))
            return await super().exchange(session, sdp)

        async def recv(self):
            value = await super().recv()
            if gemini_peer:
                sc = value.get("serverContent", {})
                notes.packet("in", dict(value, serverContent={k: v for k, v in sc.items() if k != "modelTurn"}))
                if use := value.get("usageMetadata"):
                    self.live[0] += usage_usd(use)
                    self.live[1] += 1
                for call in value.get("toolCall", {}).get("functionCalls", ()):
                    self.names[call["id"]] = call["name"]
                    notes.tell("call", id=call["id"], tool=call["name"], args=call.get("args", {}), delegation=None)
                return value
            notes.packet("in", value)
            kind, inner = value["type"], value.get("event") or {}
            if kind == "session.delegation.created":
                notes.tell("delegated", id=value["delegation"].get("id"), offset=value["offset_ms"])
            elif kind == "error":
                notes.tell("error", **{k: v for k, v in value.get("error", {}).items() if v})
            elif kind == "response.event" and inner.get("type") == "response.output_item.done":
                item = inner.get("item", {})
                if item.get("type") == "function_call":
                    self.names[item["call_id"]] = item["name"]
                    with contextlib.suppress(ValueError):
                        item = dict(item, arguments=json.loads(item["arguments"]))
                    notes.tell("call", id=item["call_id"], tool=item["name"], args=item["arguments"], delegation=value.get("delegation_id"))
                elif item.get("type") == "message":
                    notes.tell("backend", text=" ".join(p.get("text", "") for p in item.get("content", ())), delegation=value.get("delegation_id"))
            elif kind == "response.event" and inner.get("type") in ("response.completed", "response.failed", "response.incomplete"):
                use = (inner.get("response") or {}).get("usage") or {}
                kept = (use.get("input_tokens_details") or {}).get("cached_tokens", 0)
                usd = np.dot(prices, (use.get("input_tokens", 0) - kept, kept, use.get("output_tokens", 0)))
                self.spent[0] += float(usd)
                self.spent[1] += 1
                notes.tell("thought", how=inner["type"].removeprefix("response."), usd=round(float(usd), 4), read=use.get("input_tokens"), kept=kept,
                           wrote=use.get("output_tokens"), delegation=value.get("delegation_id"))
            return value

        def send_event(self, event):
            super().send_event(event)
            notes.packet("out", event)
            item = event.get("item") or {}
            if item.get("type") == "function_call_output":
                with contextlib.suppress(ValueError):
                    item = dict(item, output=json.loads(item["output"]))
                notes.tell("answer", id=item["call_id"], tool=self.names.get(item["call_id"], "?"), **{"output": item["output"]})
    return Tapped


class Conversation:
    """Says the lines of a script or of whoever tests it live, and waits for what each of them waits for."""

    def __init__(self, talk, notes, room, air, motors):
        self.talk, self.notes, self.room, self.air, self.motors = talk, notes, room, air, motors
        self.host, self.ended = None, 0.  # when the last line was over
        self.said, self.asked = 0, asyncio.Queue()
        self.telephones = {name for name, _, _, telephone in talk.sources if telephone}

    # What can be waited for.

    def loopy_speaks(self, within=0.):
        return self.air.loud_until > time.monotonic() - within

    async def until(self, ready, patience=PATIENCE_S):
        end = time.monotonic() + patience
        while not ready():
            if time.monotonic() > end:
                return False
            await asyncio.sleep(.02)
        return True

    def last_tool(self):
        return next((r["tool"] for r in reversed(self.notes.rows) if r["kind"] == "answer" and r["output"].get("accepted") and r["tool"] in MOVING), "")

    def moment(self, kind, tool):
        """When the app last said yes to a tool, or its movement began or was over, since a line last asked for it."""
        asked = next((r for r in reversed(self.notes.rows) if r["kind"] == "said" and any(tool in w for w in r["wants"] or ())), dict(t=0., wants=[tool]))
        yes = [r for r in self.notes.rows if r["kind"] == "answer" and r["output"].get("accepted") and r["t"] > asked["t"] and any(r["tool"] in w for w in asked["wants"])]
        if not yes:
            return body_evidence.handled_locally(self.notes.rows, asked, tool) if kind == "called" else None
        if kind == "called":
            return yes[-1]["t"]
        ways = dict(began=("start", "begins"), after=("end", "interrupted", "timeout", "error", "is over"))[kind]
        return next((r["t"] for r in self.notes.rows if r["t"] > yes[-1]["t"] - .3 and (r["kind"] == "doing" and r["what"] in ways
                     or r["kind"] == "body" and r["source"] != "autonomous" and r["phase"] in ways)), None)

    async def wait(self, when, *, final=False):
        kind, tool, seconds = when
        if kind == "quiet":
            fine = await self.until(lambda: time.monotonic() > max(self.ended, self.air.loud_until) + seconds and self.answered(final=final))
        elif kind == "then":
            fine = await self.until(lambda: time.monotonic() >= self.ended + seconds)
        elif kind == "speaks":
            fine = await self.until(lambda: self.loopy_speaks() and self.speech_began() <= time.monotonic() - seconds)
        else:
            fine = await self.until(lambda: (at := self.moment(kind, tool)) is not None and self.notes.now() >= at + seconds)
        if not fine:
            self.notes.tell("gave up", what=" ".join(map(str, when)))

    def answered(self, *, final=False):
        """Whether Loopy has reacted to the last line, or has had its time to."""
        last = next((r for r in reversed(self.notes.rows) if r["kind"] == "said"), None)
        if final and last and time.monotonic() < self.ended + DONE_S:
            # A lookup can finish just as the simulator hangs up. Leave
            # time for the answer on the speaker, even after "let me see".
            # Visitors still interrupt at the times in the original script.
            for row in reversed(self.notes.rows):
                if row is last:
                    break
                if row["kind"] in ("call", "answer") and row["tool"] in ("think_back", "whereabouts", "where_is", "look_up", "read_text", "deep_thought"):
                    return self.air.loud_until > self.notes.zero + row["t"] + .1
            # A local read may begin without a model call. The first
            # unverified reply can be entirely absent from the speaker.
            # Allow the same time for an unanswered final question.
            if (not last["wants"] and last.get("to", "") in ("", "loopy")
                    and last.get("text", "").rstrip().endswith(("?", "？"))):
                return self.air.loud_until > self.ended + .1
        if last and any(w != "still" and not w.startswith("says ") for w in last["wants"] or ()):
            done = any(r["kind"] == "answer" and r["t"] > last["t"] and r["output"].get("accepted") for r in self.notes.rows)
            return (done or time.monotonic() > self.ended + DONE_S
                    or any(body_evidence.handled_locally(self.notes.rows, last, tool) is not None for tool in ("move", "dance")))
        return self.air.loud_until > self.ended + .1 or time.monotonic() > self.ended + ANSWER_S

    def speech_began(self):
        """When what Loopy says now began to be heard."""
        begin, end = math.inf, math.inf
        for at, x in reversed(self.air.played):
            if np.abs(x).max(initial=0) < .01:
                continue
            if end < math.inf and end - at - len(x) / world.OUT > .6:
                break
            begin = end = at
        return begin

    # What can be done.

    async def do(self, step: Step):
        await self.wait(step.when)
        if step.what == "say":
            x = voices.read(voices.clip(step.who, step.tone, step.text))
            if step.who in self.telephones:
                x = self.air.telephone(x)
            begin, end = self.air.say(x, step.who)
            self.air.tell(begin, x, step.text)
            self.room.talks(step.who, end - begin, step.eyes == "away" or step.to not in ("", "loopy", "all") and not step.eyes)
            self.ended, self.said = end, self.said + 1
            wants = None if step.wanted is None else [str(w) for w in step.wanted]
            self.notes.tell("said", at=begin, n=self.said, who=step.who, text=step.text, end=round(end - self.notes.zero, 3), over=self.loopy_speaks(), wants=wants, within=step.within,
                            to=step.to, about=step.about, eyes=step.eyes, place=self.room.bearing(step.who))
        elif step.what == "scene":
            self.notes.tell("scene", what=" ".join(step.rest))
        elif step.what == "noise":
            begin, end = self.air.say(voices.noise(step.rest[0], int(step.rest[1]) if len(step.rest) > 1 else 0), db=-26)
            self.notes.tell("noise", at=begin, what=step.rest[0], end=round(end - self.notes.zero, 3))
        elif step.what == "music" and step.rest[:1] == ("off",):
            self.air.quiet("music")
            self.notes.tell("noise", what="music ends")
        elif step.what == "music":
            self.air.say(voices.noise("music", int(step.rest[0]) if step.rest else 0), "music", db=-27)
            self.notes.tell("noise", what="music")
        elif step.what == "walk":
            name, bearing, distance, seconds = step.rest[0], *map(float, step.rest[1:3]), float((*step.rest[3:], 2)[0])
            self.room.walk(name, bearing, distance, seconds)
            self.notes.tell("walks", who=name, to=bearing, distance=distance, seconds=seconds)
        elif step.what == "eyes":
            (self.room.elsewhere.add if step.rest[1] == "away" else self.room.elsewhere.discard)(step.rest[0])
            self.notes.tell("noise", what=f"{step.rest[0]} looks {'elsewhere' if step.rest[1] == 'away' else 'into her eyes'}")
        elif step.what == "turn":
            self.room.foot += float(step.rest[0])
            self.notes.tell("noise", what=f"somebody turns Loopy {step.rest[0]} degrees to its left")
        elif step.what == "hat":
            self.host.hats.hat.report(self.host.clock(), step.rest[0] == "on")
            self.notes.tell("noise", what=f"the sensor says that her hat is {step.rest[0]}")
        elif step.what == "leave":
            self.room.leave(step.rest[0])
            self.notes.tell("leaves", who=step.rest[0])
        elif step.what == "drop":
            peer = self.host.provider._ws
            if hasattr(peer, "socket"):
                peer.socket.transport.abort()
            else:
                peer.fail("gpt_peer_disconnected")
            self.notes.tell("noise", what="the connection is lost")
        elif step.what == "wake":
            self.notes.tell("noise", what="somebody wakes Loopy")
            await self.rouse()
            self.ended = time.monotonic()

    async def follow(self):
        """Writes down what the body does, ten times a second its pose, and each movement as the writer tells it."""
        told, number, doing, meant = set(), 0, None, {}
        stream = self.host.body_policy.stream
        while True:
            if (stream.run is None) != (doing is None):  # a performance or a look around. The writer tells only of single movements
                doing = stream.run and (self.last_tool(), self.notes.now())
                self.notes.tell("doing", what="begins" if doing else "is over", tool=self.last_tool())
            for e in tuple(self.host.motion.movements.recent):
                key = e["id"], e["phase"]
                if key not in told:
                    told.add(key)
                    self.notes.tell("body", at=e["at"], **{k: v for k, v in e.items() if k != "at"})
            mind = getattr(stream, "judging", None)
            for line in mind.judge.read.watcher.listener.lines.values() if mind is not None and hasattr(mind, "meant") else ():
                if meant.get(line.began) != (now := (line.meant.kind, line.words, line.loud, line.nobody)):  # whom the app takes a line to be for
                    meant[line.began] = now
                    self.notes.tell("meant", what=line.meant.kind, points=line.meant.points, why=" ".join(line.meant.why), words=line.words, who=line.who, voice=line.voice, bearing=line.bearing and round(float(line.bearing)),
                                    began=round(mind.began + line.began - self.notes.zero, 2), loud=bool(line.loud),
                                    nobody=bool(line.nobody), hidden=bool(line.hidden), looks=None if line.looks is None else float(line.looks))
            number += 1
            if number % 2 == 0:
                self.notes.files["pose"].write(json.dumps([round(self.notes.now(), 2), *(round(v, 3) for v in self.motors.now())]) + "\n")
            await asyncio.sleep(.05)

    async def rouse(self):
        answer = await self.host.handle(dict(command="wake", id=f"talk-wake-{time.monotonic():.3f}", expected_epoch=self.host.runtime.snapshot.scope.epoch))
        if not answer.get("accepted"):
            raise RuntimeError(f"Loopy does not wake up: {answer}")

    async def wake(self):
        await self.rouse()
        if not await self.until(lambda: self.host.provider is not None and getattr(self.host.provider, "ready", False), 40):
            raise RuntimeError("no connection to the live voice")
        await asyncio.sleep(3)  # it gets up
        if self.host.hats is not None:
            self.host.hats.hat.report(self.host.clock(), False)
        self.ended = time.monotonic()

    async def run(self, live=None):
        await self.wake()
        watching = asyncio.create_task(self.follow())
        try:
            self.notes.tell("awake", tools=list(self.host.provider.functions.validators))
            if self.talk.steps:
                await self.wait(("quiet", "", 2.5))  # it says hello first, with a pause in it
            for step in self.talk.steps:
                await self.do(step)
            if live is not None:
                await self.listen(live)
            elif self.talk.steps:
                await self.wait(("quiet", "", 4.), final=True)
        finally:
            watching.cancel()

    async def listen(self, live):
        """Takes one line after the other from the shell and answers each with what came of it."""
        async def serve(reader, writer):
            with contextlib.suppress(ConnectionError):
                ask = json.loads(await reader.readline())
                first = len(self.notes.rows)
                try:
                    if ask.get("line"):
                        step = step_of(ask["line"])
                        if step.what == "say":
                            await voices.prepare([(step.who, step.tone, step.text)])
                        await self.do(step)
                    await self.settled(ask.get("wait"))
                    rows = self.notes.rows[first:]
                except Exception as wrong:
                    rows = [dict(t=round(self.notes.now(), 2), kind="error", message=f"{type(wrong).__name__}: {wrong}")]
                writer.write(json.dumps(rows, default=str).encode() + b"\n")
                await writer.drain()
                if ask.get("end"):
                    self.asked.put_nowait("end")
            writer.close()

        server = await asyncio.start_unix_server(serve, live, limit=1 << 22)
        (self.notes.folder / "socket").write_text(str(live))
        self.notes.tell("listening")
        async with server:
            await self.asked.get()

    async def settled(self, seconds=None):
        """Until Loopy has answered and nothing is under way, or for so many seconds."""
        if seconds is not None:
            await asyncio.sleep(seconds)
            return
        await self.wait(("quiet", "", 1.5))
        calls = lambda: {r["id"] for r in self.notes.rows if r["kind"] == "call"} - {r["id"] for r in self.notes.rows if r["kind"] == "answer"}  # noqa: E731
        await self.until(lambda: not calls() and self.host.motion.movements.active is None, 25)


def options(folder, sockets, character="classic", clock="", place="off", web="auto", decide="off", mouth="clean", voice="marin", will="off", helper="hosted"):
    """Play's own choices for the streaming body, on the stand-ins. No notebook and no installed profile."""
    return ["--run", "--mode", "simulator", "--sim-room", str(folder), "--sim-audio-dir", str(folder), "--socket", str(sockets / "control.sock"),
            "--body-controller", "gemma", "--body-motion", "stream", "--body-face-follow", "--body-idle-motion", "--body-mirror-distance", "--body-mirror-tilt", "mirror",
            "--body-assist", "on", "--body-camera-fps", "4", "--tracking-speed", "42", "--reach-model", "refined", "--recorded-moves", "--sounds",
            "--live-model", "gpt-live-1.2", "--character", character, "--mouth", mouth, "--voice", voice, "--will", will, "--helper", helper, "--pretend-time", clock, "--place", place, "--web", web, "--media-resolution", "high", "--video-format", "jpeg", "--playback-reserve-ms", "800",
            "--er", "on", "--er-track", "on", "--er-track-seconds", "20", "--er-heartbeat", "0", "--er-paid-tier", "--er-budget-usd", "2",
            "--motion-bank", str(CHECKOUT_ROOT / "research/body-gym/body_gym/v70/starter_bank.npz"),
            "--diarization", "on", "--behavior", "off", "--no-motion-recovery", "--decide", decide]


class Told(logging.Handler):
    """The app's own log, line by line, among the other rows."""

    def __init__(self, notes):
        super().__init__(logging.INFO)
        self.notes = notes

    def emit(self, record):
        with contextlib.suppress(Exception):
            self.notes.tell("log", at=time.monotonic(), who=record.name, text=record.getMessage()[:400])


async def converse(talk, folder, *, live=False, echo_db=None, far=True, tier="ultrafast", usd=1.5, character="classic", decide="off", mouth="clean", whose="marin", will="off", helper="hosted", thinks="gpt-6.2-astra", full=False, more=(), deck_seed=None):
    """Hold one conversation and leave everything about it in ``folder``. Returns the notes and what it cost."""
    import reachy_mini

    from loopy.devices import devices, health, sim_audio, sim_room
    from loopy.motion import motion, stream_body
    from loopy.perception import diarization, keepsake, puppy_tilt, voice, watching
    from loopy.providers import gpt_media, gpt_tools, live1, outside, own_helper
    from loopy.runtime import app, seek
    from loopy.runtime.arguments import parser, validate_args
    from loopy.runtime.host import LoopyHost
    from loopy.sound import names
    from loopy.sound import words as quick_words

    folder = Path(folder)
    folder.mkdir(parents=True)
    voices.keys()
    await voices.prepare(talk.lines)
    _, remembered = world.book_from(talk.book, folder / "book") if talk.book else (None, ())
    if talk.album not in ("", "on"):
        pictures.album_from(talk.album, folder / "book")
    gemini = "gemini-live-1" in more
    model = "gemini-live-1" if gemini else "gpt-live-1.2"
    sockets = Path(tempfile.mkdtemp(prefix="loopy-talk-"))
    motors, notes = world.Motors(), Notes(folder)
    store = functools.partial(world.store_class(remembered, notes), "") if talk.book else None
    room = world.Room(motors, room=talk.room, people=talk.people, things=talk.things, sources=talk.sources)
    room.foot, room.apart = talk.turned, .2 * full
    air = world.Air(room, late=world.HEARD_LATE_S if far else 0., echo_db=echo_db, hiss=talk.hiss)
    peer = tapped(live1.Live1Peer if gemini else own_helper.OwnHelperPeer if helper == "own" else gpt_media.LivePeer, notes, (LUNA_USD if "luna" in thinks else SOL_USD if "sol" in thinks else ASTRA_USD)[tier])
    peer.names, peer.spent, peer.live = {}, [0., 0], [0., 0]
    people = Conversation(talk, notes, room, air, motors)
    real, observe, failed = app.serve, LoopyHost.observe_provider, []
    finish = seek.Seek.over

    def finish_search(search, status):
        result = finish(search, status)
        notes.search(search, status)
        return result

    async def serve(host, sidechannel, services, *, stop, seconds=0):
        people.host = host

        async def talk_to_it():
            try:
                await people.run(sockets / "talk.sock" if live else None)
            except Exception as wrong:
                failed.append(wrong)
            finally:
                stop.set()
        talking = asyncio.create_task(talk_to_it())
        try:
            await real(host, sidechannel, services, stop=stop, seconds=seconds)
        finally:
            talking.cancel()

    @functools.wraps(observe)
    def observed(host, kind, **values):
        if kind == "user_text" and values.get("provisional") and values.get("mic_interval"):
            start, end = (round(t - notes.zero, 3) for t in values["mic_interval"])
            notes.tell("caption_interval", start=start, end=end, turn=values.get("user_utterance"))
        if kind in ("user_text", "assistant_text") and not values.get("provisional"):
            notes.tell("heard" if kind == "user_text" else "spoke", text=values["text"].strip(), status=values.get("status"), turn=values.get("event_utterance"))
        elif kind in ("interrupted", "provider_disconnected"):
            notes.tell(kind.replace("_", " "))
        return observe(host, kind, **values)

    delegation = gpt_tools.delegation

    def cheaper(tools, *how):
        told = delegation(tools, *how)
        told["responses"].update(service_tier=tier, model=thinks)
        return told

    args = parser().parse_args(options(folder, sockets, character, talk.clock, talk.place, talk.web, decide, mouth, whose, will, helper) + [*more]
                               + (["--room-file", str(folder.parent / f"{talk.memory}.npz")] if talk.memory else [])
                               + (["--voice-gallery", str(world.gallery_of_voices(sockets, talk.hears))] if talk.hears else [])
                               + (["--her-memory", talk.remembers, "--memory-folder", str(folder / "book")] if talk.book else [])
                               + (["--album", "on"] if talk.album else []))
    validate_args(args)
    args.coordination, args.live_history_mode = "off", "native"  # no notebook, and nothing of an earlier talk
    telling, log = Told(notes), logging.getLogger("loopy")
    log.addHandler(telling)
    log.setLevel(logging.INFO)
    began = time.monotonic()
    faces = world.faces_class(room)
    deck = None if deck_seed is None else f"{deck_seed}:{talk.name}"
    entry = ledger.reserve("judge", usd, f"{voices.BOOK}: a made-up conversation with {model}, {talk.name}"[:120])
    try:
        with world.instead(
                (seek.Seek, "over", finish if live else finish_search),
                (app, "provider_factory", functools.partial(app.provider_factory, deck_seed=deck)),
                (reachy_mini, "ReachyMini", world.mini_class(motors)), (health, "RobotHealth", world.health_class(motors)), (app, "ROOT", folder),
                (devices, "owner_lock_path", lambda *_: sockets / "lock"), (sim_room, "SimRoomCamera", lambda *_, **__: room),
                (sim_audio, "SimAudio", lambda _: air), (watching, "Watching", world.eyes_class(room)), (puppy_tilt, "SDKFaceDetector", faces),
                (motion, "FaceDetector", faces), (diarization, "Worker", world.speakers_class(air)), (voice, "VoiceWorker", world.listener_class(air, talk.hears)), (names, "fetched", lambda: None), (quick_words, "QuickWords", world.words_class(air)),
                (live1, "Live1Peer", peer), (gpt_media, "LivePeer", peer), (own_helper, "OwnHelperPeer", peer), (keepsake, "gallery_names", world.gallery(room, talk.known, sure=bool(talk.book)) if talk.known or talk.book else keepsake.gallery_names),
                (app, "memory_store", lambda *_: store),
                (outside, "Outside", functools.partial(outside.Outside, transport=world.pages(talk.pages)) if talk.pages else outside.Outside), (gpt_tools, "delegation", cheaper), (app, "serve", serve), (LoopyHost, "observe_provider", observed),
                *(((stream_body, "LATE_S", 9.), (stream_body, "STUCK_S", 9.)) if full else ())):
            await app._run_connected(args, body_worker=world.Policy())
    finally:
        log.removeHandler(telling)
        if room.trouble is not None:
            failed.append(room.trouble)
        embodied = getattr(people.host, "embodied", None)
        # Ordinary Play captions are handled by the conversational provider.
        # Count actual ER work independently of proposals from the voice.
        er = {key: value for key, value in getattr(embodied, "counts", {}).items()
              if key in {"requests", "object_requests", "heartbeats", "regrounds", "tracks", "commanded"}}
        looks = float(getattr(getattr(embodied, "budget", None), "spent", 0) or 0)  # its book is in this folder, so it began at nothing
        web = getattr(getattr(getattr(people.host, "outside", None), "purse", None), "spent", 0)
        wonders = getattr(getattr(getattr(getattr(people.host, "curious", None), "library", None), "purse", None), "spent", 0)
        cost = dict(web=round(web, 4), wonders=round(wonders, 4), talk=round((time.monotonic() - began) * LIVE_USD, 4), backend=round(peer.spent[0], 4), thoughts=peer.spent[1], looks=round(looks, 4), pondering=round(getattr(getattr(getattr(people.host, "deep", None), "thinker", None), "usd", 0), 4))
        if gemini:
            cost["talk"] = round(peer.live[0], 5) if peer.live[1] else cost["talk"]
        ledger.settle(entry, sum(v for k, v in cost.items() if k != "thoughts"))
        end = max(time.monotonic(), notes.zero + 1)
        voices.write(folder / "loopy.wav", air.loudspeaker(notes.zero, end), world.OUT)
        if air.mic:
            mic = np.concatenate(air.mic)
            voices.write(folder / "room.wav", mic / 32768, world.RATE)
        (folder / "about.json").write_text(json.dumps(dict(name=talk.name, model=model, voice=args.voice, character=character, deck_seed=deck_seed,
                                                           thinking_level=args.thinking_level if gemini else None, vad_silence_ms=args.vad_silence_ms if gemini else None,
                                                           proactive_video=args.proactive_video if gemini else None, seconds=round(notes.now(), 1), cost=cost, mic_begins=round((air.began or 0) - air.late - notes.zero, 3),
                                                           er=er, failed=[f"{type(w).__name__}: {w}" for w in failed]), indent=1))
        notes.close()
        shutil.rmtree(sockets, ignore_errors=True)
    if failed:
        raise failed[0]
    return notes, cost


def ask(folder, line="", wait=None, end=False):
    """One line for a conversation that is going on, from the shell. Gives back what happened since."""
    import socket

    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(120)
        s.connect(re.sub(r"\s", "", (Path(folder) / "socket").read_text()))
        s.sendall(json.dumps(dict(line=line, wait=wait, end=end)).encode() + b"\n")
        data = b""
        while not data.endswith(b"\n"):
            piece = s.recv(1 << 16)
            if not piece:
                break
            data += piece
    return json.loads(data)
