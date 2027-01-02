"""What stands in for the robot and the room: fitted motors, a drawn room with people in it, one microphone and one loudspeaker.

Everything runs in real time in the process of the app. No device and no address of a robot is in here.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import threading
import time
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
from body_gym.v70.contract import Actor, Situation
from body_gym.v70.plant import Plant
from body_gym.v70.stage import Stage, shared_library

from loopy.contracts.observations import PoseObservation
from loopy.devices.media import PlaybackRevoked
from loopy.motion.body import SLEEP
from loopy.motion.motion import FIELDS, pose_from_measurement
from loopy.perception.fusion import Calibration
from loopy.perception.watching import Known, Person, Watching

NOWHERE = "127.0.0.2"  # nothing listens there, should anything ever ask
RATE, OUT = 16000, 24000
HEARD_LATE_S, RESERVE_S = .37, .8  # the wireless robot's microphone, and how far ahead Play fills its loudspeaker
ALWAYS = 1e7
CAST = dict(coral="person:p036", cedar="person:p017", ash="person:p020", sage="person:p014")  # whose voice comes from whose mouth
SEATS = ((12., .9), (-28., 1.3), (40., 1.2), (-55., 1.6))


class Motors:
    """The robot's body: the gym's fitted servos, moved on by as many ticks as have passed when somebody asks or tells."""

    def __init__(self, clock=time.monotonic):
        from dataclasses import astuple

        self.clock, self.lock = clock, threading.Lock()
        self.plant = Plant(pose=astuple(SLEEP))
        self.goal, self.at, self.sent = tuple(astuple(SLEEP)), clock(), 0

    def now(self):
        with self.lock:
            behind = int((self.clock() - self.at) * 50)
            for _ in range(min(behind, 100)):
                self.plant.step(self.goal)
            self.at += behind / 50
            return tuple(map(float, self.plant.measured))

    def tell(self, head, body_yaw, antennas):
        from dataclasses import astuple

        self.now()
        self.goal = astuple(pose_from_measurement(head, dict(body_yaw=body_yaw, antennas_position=list(antennas))))
        self.sent += 1


def mini_class(motors):
    """The part of the SDK's ``ReachyMini`` that the app uses."""
    from reachy_mini.utils import create_head_pose

    class Mini:
        def __init__(self, *, media_backend="local", log_level="WARNING", **_):
            self.client = SimpleNamespace(get_status=lambda: SimpleNamespace(model_dump=lambda: status()))
            self.media = self._configure_mediamanager(media_backend, log_level)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.media.audio.cleanup()

        def set_target(self, head, body_yaw, antennas):
            motors.tell(head, body_yaw, antennas)

        def get_current_head_pose(self):
            at = dict(zip(FIELDS, motors.now(), strict=True))
            return create_head_pose(**{k: at[k] for k in ("x", "y", "z", "roll", "pitch", "yaw")}, degrees=True)

        def get_current_joint_positions(self):
            at = motors.now()
            return [math.radians(at[3]), *[0.] * 6], [math.radians(at[4]), math.radians(at[5])]

    return Mini


def status():
    return dict(mockup_sim_enabled=True, simulation_enabled=False, state="running", hardware_id="pretended",
                backend_status=dict(motor_control_mode="enabled", error=None))


def health_class(motors):
    class Health:
        def __init__(self, _host):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def reset_connection(self):
            pass

        def get(self, path):
            at = dict(zip(FIELDS, motors.now(), strict=True))
            head = {k: math.radians(at[k]) for k in ("roll", "pitch", "yaw")} | {k: at[k] for k in "xyz"}
            return {"/api/daemon/status": status(), "/api/apps/current-app-status": None, "/api/state/full": dict(
                control_mode="enabled", head_pose=head, body_yaw=math.radians(at["body"]),
                antennas_position=[math.radians(at["right"]), math.radians(at["left"])])}[path]

    return Health


class Room:
    """A room of the gym with people and things in it, as the camera sees it from wherever the head is. Stands in for ``SimRoomCamera``."""

    splat = SimpleNamespace(name="drawn room")

    def __init__(self, motors, *, room="home-office", people=None, things=(), sources=(), clock=time.monotonic):
        people = {"coral": SEATS[0]} if people is None else people
        self.motors, self.clock, self.began, self.process = motors, clock, clock(), None
        self.sources = {name: (b, d) for name, b, d, _ in sources}  # a television or a telephone, which nobody sees
        there = [Actor(name, "person", CAST[name], [(-1., b, 9., d), (ALWAYS, b, 9., d)]) for name, (b, d) in people.items()]
        there += [Actor(name, "object", f"object:{name}", [(-1., b, e, d), (ALWAYS, b, e, d)]) for name, b, e, d in things]
        self.scene = Situation("talk", "dev", "talk", ALWAYS, room, "room", "plain", 1, actors=there)
        self.stage = Stage(self.scene, library=shared_library(720), size=(1280, 720))
        self.calibration = Calibration(self.stage.K, None, 1280, 720, self.stage.mount, source="drawn")
        self.world_from_head_base = np.eye(4)
        self.shots = deque(maxlen=60)  # when each picture was taken, and from where
        self.foot = 0.  # how far somebody has turned Loopy to its left
        self.elsewhere = set()  # who does not look into her eyes, though their face is toward her
        self.spoke = {}  # from when until when each of them last said something, for their lips
        self.apart = 0.  # so long between two pictures at the least, for a machine that is full
        self.trouble = None  # a picture that cannot be drawn would only look like a camera that is off
        for actor in there:
            if actor.asset.split(":", 1)[1] not in self.stage.library.meta:
                raise ValueError(f"nobody has drawn {actor.asset}")

    async def start(self):
        pass

    async def close(self):
        pass

    def actor(self, name):
        return next((a for a in self.scene.actors if a.id == name), None)

    def bearing(self, name):
        """Where somebody is now, to Loopy's left, and how far away. None for who is not there."""
        if name in self.sources:
            return self.sources[name]
        actor = self.actor(name)
        spot = actor and self.stage.where(actor, self.clock() - self.began)
        return spot and (spot[1] - self.foot, spot[3])

    def walk(self, name, bearing, distance, seconds=2.):
        now = self.clock() - self.began
        if (actor := self.actor(name)) is None:  # somebody comes in from the side
            side = 75. if bearing > 0 else -75.
            actor = Actor(name, "person", CAST[name], [(now - .1, side, 9., 2.2), (ALWAYS, side, 9., 2.2)])
            self.scene.actors.append(actor)
        path = np.array(actor.path)
        here = [float(np.interp(now, path[:, 0], path[:, k])) for k in (1, 2, 3)]
        actor.path = [(now - .05, *here), (now + seconds, bearing, here[1], distance), (ALWAYS, bearing, here[1], distance)]

    def leave(self, name):
        if actor := self.actor(name):
            now = self.clock() - self.began
            self.walk(name, 80. if (self.bearing(name) or (1,))[0] > 0 else -80., 2.4)
            actor.path[-1] = (now + 2.1, *actor.path[-1][1:])

    def talks(self, name, seconds, away=False):
        """``away`` is for somebody who looks at another person meanwhile, and a little longer."""
        self.spoke[name] = self.clock(), self.clock() + seconds
        if actor := self.actor(name):
            now = self.clock() - self.began
            actor.actions.append((now, now + seconds + .5 * away, "away" if away else "talk"))

    def _there(self, pose):
        """The head as the room sees it, on a foot that has been turned."""
        return np.array([[*pose[:2], pose[2] + self.foot, *pose[3:]]])

    def truth(self, at, pose):
        return [replace(one, bearing=one.bearing - self.foot) for one in self.stage.truth(at - self.began, self._there(pose))]

    async def read(self):
        if self.shots:
            await asyncio.sleep(max(0., self.shots[-1][0] + self.apart - self.clock()))
        pose, at = self.motors.now(), self.clock()
        self.shots.append((at, pose))
        try:
            picture = await asyncio.to_thread(self.stage.picture, at - self.began, self._there(pose))
        except Exception as wrong:
            self.trouble = wrong
            raise
        return cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), PoseObservation(pose, at, "exposure_synchronized")


def eyes_class(room):
    class Eyes(Watching):
        """The live eyes, told the truth about who is there instead of reading it from the picture."""

        def start(self):
            self.engine, self.born, self.met = "truth", {}, {}  # and since when each looks into her eyes

        def close(self):
            pass

        def offer_frame(self, frame, *, received_at, sequence=None, pose=None, taken_at=None):
            taken = received_at if taken_at is None else taken_at
            if taken < self.since or taken <= self.exposed or pose is None:
                return
            self.exposed, seen = taken, []
            for one in room.truth(taken, pose):
                if one.kind != "person" or one.id.startswith("resident") or one.visible < .3 or one.head is None:
                    continue
                away = one.distance * math.sin(math.radians(one.bearing))
                if looks := one.facing and one.id not in room.elsewhere:
                    self.met.setdefault(one.id, taken)
                else:
                    self.met.pop(one.id, None)
                begins, ends = room.spoke.get(one.id, (0., 0.))
                seen.append(Person(one.id, taken, self.born.setdefault(one.id, taken), .95, one.bearing, one.elevation, one.distance, away, one.head,
                                   min(one.head) > 0 and max(one.head) < 1, one.facing, one.roll, one.pitch, one.yaw, (0., 0., 0.), known=dict(angles=Known(.9, taken)),
                                   mouth=1.3 if begins < taken < ends + .4 else .2, contact=taken - self.met[one.id] + .01 if looks else 0.))
            self.frames += 1
            self.crowd.picture = self.frames, taken, float(pose[2]), tuple(sorted(seen, key=lambda p: p.distance))
    return Eyes


def faces_class(room):
    class Faces:
        """Stands in for the face detector: the true boxes, in its own coordinates."""

        SIZE = 320, 240

        async def start(self):
            pass

        async def close(self):
            pass

        async def detect(self, _frame, received_at):
            pose = next((p for at, p in reversed(room.shots) if at == received_at), None)
            if pose is None:
                return []
            w, h = self.SIZE
            boxes = [one.head for one in room.truth(received_at, pose) if one.kind == "person" and one.visible > .3 and one.facing and one.head]
            return [(a * w, (b + .15 * (d - b)) * h, (c - a) * w, .85 * (d - b) * h, .95) for a, b, c, d in boxes if a > 0 and c < 1]
    return Faces


def gallery(room, known, sure=False):
    """Stands in for ``keepsake.gallery_names``: whose face that is, for everybody who is enrolled. ``sure``: whoever is not among them is surely nobody's, as
    ``faces.Faces`` says after three clear views, and nobody is known without one."""
    def names(_perception, faces):
        there = {name: spot[0] for voice, name in known.items() if (spot := room.bearing(voice))}
        return [next((name for name, bearing in there.items() if abs(bearing - f.yaw) < 12), None if sure else "") for f in faces]
    return names


def book_from(path, folder):
    """A made-up memory as her shelf has it, written out of one file. Returns the folder and what a made-up store knows besides."""
    from loopy.book.shelf import Shelf

    told, shelf, serial = json.loads(Path(path).read_text()), Shelf(Path(folder)), iter(range(1, 1000))
    hears = {}

    def of(line):
        ident = f"M-MADE{next(serial):04d}"
        hears[ident] = line.get("hear", "anyone")
        return ident
    pages = {name: dict(made=time.time(), lines=[dict(text=line["text"], of=[of(line)], hear=line.get("hear", "anyone"), bring=line.get("bring", False)) for line in lines]) for name, lines in told["pages"].items()}
    store = [(of(line), line["text"]) for line in told["store"]]
    shelf.write("pages", pages)
    night = datetime.fromtimestamp(time.time() - 12 * 3600).astimezone().isoformat(timespec="seconds")  # when she dreamed, if a card says that
    shelf.write("cards", [dict(dict(id=f"c-{n}", state="here", kind="fact", day="d0", at=night if "dream" in card else "2026-05-20T18:00:00-07:00", bring=False), **card) for n, card in enumerate(told.get("cards", ()), 1)])
    shelf.write("book", dict(home=told["home"], reads=told["reads"], ids=hears, dreams=told.get("dreams", False), pages=[dict(subject=name, person=name in told["home"], ask=f"What about {name}?") for name in pages]))
    return shelf.folder, [*store, *((line["of"][0], line["text"]) for page in pages.values() for line in page["lines"])]


def store_class(memories, notes, slow=(3., 6.)):
    """Stands in for ``book.store.Store``: as slow as the real one, and a small model answers from made-up memories."""
    import random

    from loopy.providers.talk_notes import SmallModel

    chance, form = random.Random(1), dict(type="object", additionalProperties=False, required=["answer", "of"], properties=dict(answer=dict(type="string"), of=dict(type="array", items=dict(type="string"))))

    class Store:
        def __init__(self, _key, thread=""):
            self.thread = thread or "th_made_up"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def recall(self, question, context=""):
            import os
            began, model = time.monotonic(), SmallModel(os.environ["OPENAI_API_KEY"])
            try:
                found = await model("Answer a question from these memories alone. of: the numbers of those that the answer rests on. If they don't say it, answer that nothing is known of it, "
                                    "and of is empty. " + context, "\n".join(f"{i}: {text}" for i, text in memories) + f"\n\nTHE QUESTION\n{question}", form)
            finally:
                await model.close()
            await asyncio.sleep(max(0., began + chance.uniform(*slow) - time.monotonic()))
            notes.tell("recalled", question=question, answer=found["answer"], of=found["of"], took=round(time.monotonic() - began, 1))
            return dict(answer=found["answer"], sources=[(i, dict(memories)[i]) for i in found["of"] if i in dict(memories)])
    return Store


def pages(path):
    """A town fixture stands in for the whole network, including address geolocation."""
    if not str(path).endswith(".towns.json"):
        return Pages(path)
    from loopy.providers.outside import PLACES

    towns = json.loads(Path(path).read_text())

    def locate(request):
        if str(request.url.copy_with(query=None)) != PLACES or request.method != "GET":
            return httpx.Response(404)
        asked = request.url.params.get("name", "").casefold()
        return httpx.Response(200, json=dict(results=[row for row in towns if row["name"].casefold() == asked]))

    return httpx.MockTransport(locate)


class Pages(httpx.AsyncBaseTransport):
    """The web as it is in a file: a news feed that the papers have, and that every search finds. The small model that reads it is the real one."""

    def __init__(self, path):
        self.feed, self.out = Path(path).read_text(), httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request):
        if request.url.host != "api.openai.com":
            return httpx.Response(200, text=self.feed, request=request) if "feed" in request.url.path else await self.out.handle_async_request(request)
        asked = json.loads(request.content)
        searches = asked.pop("tools", None)
        if searches:
            asked = {k: v for k, v in asked.items() if k not in ("tool_choice", "include", "max_tool_calls")} | dict(input=f"{asked['input']}\n\nWhat the search has found:\n{self.feed}")
        again = httpx.Request("POST", request.url, headers={k: request.headers[k] for k in ("authorization", "user-agent")}, json=asked, extensions=request.extensions)
        reply = await self.out.handle_async_request(again)
        body = json.loads(await reply.aread())
        if searches:
            body["output"].append(dict(type="web_search_call", action=dict(sources=[dict(url=link) for link in re.findall(r"<link>(.*?)</link>", self.feed)])))
        return httpx.Response(reply.status_code, json=body, request=request)


class Air:
    """The room's sound: what reaches the microphone and what the loudspeaker plays. Stands in for ``SimAudio``."""

    def __init__(self, room, *, clock=time.monotonic, late=HEARD_LATE_S, echo_db=None, seed=0, hiss=(45., 0.)):
        self.room, self.clock, self.late, self.echo_db = room, clock, late, echo_db
        self.up = hiss  # the array turns itself up in an empty room, and down again once somebody has spoken a while
        self.sounds = []  # (begins, samples at 16 kHz, who or "")
        self.hiss = np.random.default_rng(seed).normal(0, 45 / 32768, 4 * RATE).astype(np.float32)
        self.heard = deque(maxlen=400)  # who spoke in each packet the app has had
        self.words = deque(maxlen=8)  # (begins, ends, words) of what was said, for ``words_class``
        self.mic = []  # all of them, for the witness
        self.next = self.began = None
        self.played, self.playback_end, self.reserve = [], 0., RESERVE_S  # (audible at, samples at 24 kHz), and how far ahead the last was laid
        self.loud_until = -math.inf

    def get_input_audio_samplerate(self):
        return RATE

    def get_output_audio_samplerate(self):
        return OUT

    def get_input_channels(self):
        return 1

    get_output_channels = get_input_channels

    # The microphone.

    @staticmethod
    def telephone(samples):
        """How a voice sounds that comes out of a telephone's loudspeaker."""
        from scipy.signal import butter, sosfilt
        return sosfilt(butter(4, (350, 3400), "band", fs=RATE, output="sos"), samples).astype(np.float32)

    def start_recording(self):
        self.next = self.began = self.next or self.clock()

    def say(self, samples, who="", at=None, db=-23.):
        """Put a sound into the room. Voices are as loud as from a metre away. Returns when it begins and ends."""
        at, x = self.clock() + .02 if at is None else at, np.asarray(samples, np.float32)
        loud = np.abs(x) > .05 * np.abs(x).max()
        x = x * (10 ** (db / 20) / (np.sqrt(np.mean(x[loud] ** 2)) + 1e-9))
        self.sounds.append((at, np.clip(x, -.98, .98), who))
        return at, at + len(x) / RATE

    def tell(self, begin, samples, words):
        """What is said in a clip, for ears that are told truly."""
        loud = np.flatnonzero(np.abs(samples) > .05 * np.abs(samples).max()) / RATE
        self.words.append((begin + loud[0], begin + loud[-1], words))

    def quiet(self, name=None):
        """A long sound such as music ends."""
        now = self.clock()
        self.sounds = [(at, x[:max(0, int((now - at) * RATE))], who) if who == name else (at, x, who) for at, x, who in self.sounds]

    def _at(self, begin, n=320):
        out, who = self.hiss[int(begin * RATE) % (3 * RATE):][:n].copy(), set()
        if begin - self.began < self.up[1]:
            out *= self.up[0] / 45
        for at, x, name in self.sounds:
            i = round((begin - at) * RATE)
            part = x[max(0, i): max(0, i + n)]
            if len(part):
                out[max(0, -i): max(0, -i) + len(part)] += part[:n - max(0, -i)]
                if name and np.abs(part).max() > .01:
                    who.add(name)
        if self.echo_db is not None and self.playback_end > begin - .1:
            for at, x in self.played[-80:]:
                i = round((begin - .02 - at) * OUT)
                part = x[max(0, i): max(0, i + n * 3 // 2)]
                if len(part) >= n * 3 // 2:
                    out += (10 ** (self.echo_db / 20)) * np.interp(np.arange(n) * 1.5, np.arange(len(part)), part).astype(np.float32)
        return np.clip(out, -1, 1), who

    def get_audio_sample(self):
        now = self.clock()
        if self.next is None or now < self.next:
            return None
        begin, self.next = self.next - self.late, self.next + .02
        if now - self.next > 1:
            self.next = now
        self.sounds = [s for s in self.sounds if s[0] + len(s[1]) / RATE > begin - 5]
        samples, who = self._at(begin)
        self.heard.append(who)
        self.mic.append(np.rint(samples * 32767).astype(np.int16))
        return samples

    def get_doa(self, read_pose, _placement=None):
        """The array's angle to whoever speaks. It cannot tell the front from the back."""
        speaking = self.heard[-1] if self.heard else ()
        spot = next((s for s in map(self.room.bearing, sorted(speaking)) if s), None)
        if spot is None:
            return None
        head = np.asarray(read_pose(), float)
        b = math.radians(spot[0])
        x, y, _ = head[:3, :3].T @ ([spot[1] * math.cos(b), spot[1] * math.sin(b), 0.] - head[:3, 3])
        return dict(angle=math.atan2(abs(x), y), speech_detected=True)

    # The loudspeaker.

    def start_playing(self):
        pass

    def push_audio_sample(self, data):
        pass

    def ahead(self, reserve_s=RESERVE_S):
        """In how many seconds a sound would be heard that is laid so far ahead, as ``BufferedPlayback`` has it."""
        now = self.clock()
        return max(self.playback_end - now, reserve_s) if self.playback_end < now or reserve_s > self.reserve else self.playback_end - now

    async def push_when_ready(self, samples, *, valid, reserve_s=None):
        """As ``BufferedPlayback`` does: a cue is laid ``RESERVE_S`` ahead, or as far as it is to be, what follows joins it, and nothing lies
        further ahead than 2.5 s."""
        x, reserve = np.ravel(samples).astype(np.float32), RESERVE_S if reserve_s is None else reserve_s
        while True:
            if not valid():
                raise PlaybackRevoked
            now = self.clock()
            onset = now + self.ahead(reserve)
            if onset - now + len(x) / OUT <= 2.5:
                break
            await asyncio.sleep(.02)
        self.played.append((onset, x.copy()))
        self.playback_end, self.reserve = onset + len(x) / OUT, reserve
        if np.abs(x).max(initial=0) > .01:
            self.loud_until = self.playback_end
        return onset - now

    def clear_player(self):
        now = self.clock()
        kept = [(at, x[:max(0, int((now - at) * OUT))]) for at, x in self.played[-200:]]
        self.played[-200:] = [(at, x) for at, x in kept if len(x)]
        self.playback_end = 0.
        self.loud_until = min(self.loud_until, now)

    def stop_recording(self):
        self.next = None

    def stop_playing(self):
        pass

    cleanup = stop_recording

    def loudspeaker(self, begin, end):
        """What came out of it between two moments."""
        out = np.zeros(max(1, round((end - begin) * OUT)), np.float32)
        for at, x in self.played:
            i = round((at - begin) * OUT)
            if -len(x) < i < len(out):
                part = x[max(0, -i): len(out) - i]
                out[max(0, i): max(0, i) + len(part)] += part
        return np.clip(out, -1, 1)


def speakers_class(air):
    class Speakers:
        """Stands in for the diarization worker: who really spoke, told in pieces of 0.64 s as the model tells it."""

        def __init__(self, *_):
            self.names, self.done, self.waiting = {}, 0, []

        async def start(self):
            pass

        async def close(self):
            pass

        async def infer(self, pcm, reset):
            if reset:
                self.names, self.done, self.waiting = {}, 0, []
            n = len(pcm) // 640
            self.waiting += list(air.heard)[-n:] if n else []
            if len(self.waiting) < 32:
                return dict(chunks=[])
            took, self.waiting, start = self.waiting, [], self.done / 50
            self.done += len(took)
            spans = []
            for name in sorted(set().union(*took)):
                slot, begun = self.names.setdefault(name, len(self.names) % 8), None
                for i, who in enumerate([*took, ()]):
                    if name in who and begun is None:
                        begun = i
                    elif name not in who and begun is not None:
                        spans.append([slot, start + begun / 50, start + i / 50, .9])
                        begun = None
            return dict(chunks=[dict(start=start, end=self.done / 50, spans=spans)])
    return Speakers


def gallery_of_voices(folder, names):
    """A file as ``tools/dev/voices.py`` writes it, for the worker below."""
    from loopy.perception.voice import MODEL_SHA

    rows = [dict(name=name, consent="a made-up voice, 2026", embeddings=np.eye(256)[[i] * 3].tolist()) for i, name in enumerate(names.values())]
    (path := Path(folder) / "voices.json").write_text(json.dumps(dict(version=2, model_sha256=MODEL_SHA, profiles=rows)))
    return path


def listener_class(air, names):
    """Stands in for the worker that tells whose voice that is. It is surer after three seconds than after one."""
    class Listener:
        def __init__(self, *_):
            pass

        async def start(self):
            pass

        async def close(self):
            pass

        async def embed(self, pcm):
            await asyncio.sleep(.08)
            lately = [who for frame in list(air.heard)[-(len(pcm) // 640 + 40):] for who in frame]
            who, sure = max(set(lately), key=lately.count, default=""), min(.6, .3 + .1 * len(pcm) / 32000)
            out = np.zeros(256)
            out[list(names).index(who) if who in names else 200], out[201] = sure, math.sqrt(1 - sure ** 2)
            return out
    return Listener


class Policy:
    """The local body model's place. With ``--body-motion stream`` it only answers what the stream asks it, and this one never says anything."""

    checkpoint, uses_conversation, uses_words, uses_direction = Path("nowhere"), True, True, True

    async def predict(self, _):
        await asyncio.sleep(.05)
        return {}

    async def close(self):
        pass


@contextlib.contextmanager
def instead(*places):
    """Put stand-ins where the app looks for the real thing, each as (module or class, name, thing). All go back at the end."""
    before = [(owner, name, vars(owner)[name]) for owner, name, _ in places]
    try:
        for owner, name, thing in places:
            setattr(owner, name, thing)
        yield
    finally:
        for owner, name, thing in reversed(before):
            setattr(owner, name, thing)


def spoken_words(text):
    """Keep combining marks with their letters, e.g. लूपी, रुको and हाँ."""
    import unicodedata

    return "".join(c if c.isalnum() or c in "'’" or unicodedata.category(c).startswith("M") else " " for c in text).split()


def words_class(air, late=.3):
    """The body's own ears for words, which need a Mac. They know every word so long after its end, as the real ones do, and hear while Loopy speaks as well."""
    from loopy.sound.words import Line

    class Words:
        fault, lost = None, 0

        def __init__(self, *_, **__):
            self.since = -math.inf

        async def start(self):
            pass

        async def close(self):
            pass

        def _nothing(self, *_):
            pass

        hear = played = hush = _nothing

        def forget(self, now):
            self.since = now

        def lines(self):
            now, out = air.clock(), []
            for begin, end, words in air.words:
                said = spoken_words(words)
                ends = begin + (end - begin) * np.cumsum([len(w) + 1 for w in said]) / max(1, sum(len(w) + 1 for w in said))
                n = int(np.searchsorted(ends, now - late))
                if n and begin > self.since:
                    out.append(Line(round(begin * 100), begin, " ".join(said[:n]), n == len(said) and now - end > 1.2, float(ends[n - 1])))
            return out

        def status(self):
            return dict(fault=None, lost=0, ms=None)
    return Words
