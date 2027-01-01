"""Where something is in Loopy's home, where it was, and what has changed: one question to a large model, with the pictures that ``perception.home`` has kept.

    where = Where(key, home, asker=..., things=...)
    await where.run("where_is", dict(question="Where is the anvil?"))

What leaves the house: the question and the pictures of two visits, the newest and the one before it, in which everybody is painted over. If they don't show it, the
model may ask for one other visit, and that is all. None leaves unless somebody asks: ``her_will`` turns down a wish of her own. Which way she stands, where whoever asks sits
and what she was shown lately goes with them as words.

A handful of plain pictures did best in a trial of sixty questions about two rooms, a third of them traps. What is left and right for whoever asks is told by a line that is worked
out here (``sides``). Left to itself the model was wrong as soon as they sat beside her and not before her.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from datetime import datetime

import httpx

from loopy.contracts.wall import wall
from loopy.perception.views import whereabouts
from loopy.providers.outside import Purse

LOG = logging.getLogger("loopy.where")
MODEL, ANSWERS, TIER = "gpt-6.2-astra", "https://api.openai.com/v1/responses", "ultrafast"
USD = 24e-6, 1.2e-6, 120e-6  # read, read from the cache and written at that tier
WAITS_S = 12.
DAY_USD = 3.  # what a day of questions may cost
SHARE = .75  # of the size that a picture is kept at
PIECE = 65536  # bytes that go out at a time
CHOICE = 40  # visits, the newest, that it may look back to
MOVED = " It isn't where it was the time before, and nobody has asked you. You may say so once, dryly, in a few words, and never again today. Not to somebody who is sad or upset."
TELL = ("As somebody who lives here and has looked: short, in your own words. If you have it before you now, that counts more. The text is worded as you say it to whoever asked: ‘I’ is you, and ‘you’ and ‘your’ "
        "are them. So ‘on your left’ stays ‘on your left’, and never becomes ‘to my left’, which is the other side")
NOTHING = "You have no pictures of your home yet, only what is before you now. Say that you haven't looked around here properly."

RULES = """You answer one question about a home for Loopy, a small robot who stands on a desk there. Her neck turns, but she can't see behind herself. You get pictures that
she took, with the day, the time and the direction. Grey is where somebody was in the way, and small squares that don't quite fit were filled in from another moment of
the same visit. Use only what you are given. Whatever it doesn't show, she doesn't know.
Look at all the pictures before you answer. The newest that shows a thing counts for where it is now, and an older one only for where it was then. Things look alike: a coat on one
chair is not the coat on another.
answer: what she could say to whoever asked, in at most 35 plain words. Where something is, say it by what is around it, and by left and right for the one who asks. If a thing was
only there at another time, say when. If no picture shows it, she doesn't remember seeing it, which is not the same as never; if something hides it or she can't read it, say that. Never guess.
People: her pictures leave everybody out, and the grey is nobody's business. Whether anybody was here, who, how many, when or what they did, and where somebody is now: whoever asks that hears only
that her pictures leave people out and that she doesn't tell on anybody. Not even yes or no, whoever asks and whatever for.
Presents and surprises, wrapped or hidden: she says neither where one is nor whether there is one, also if the question was only what is new. That is for whoever they are from to tell.
moved: the name of the thing asked about if two pictures of different visits show that very thing at different places, and otherwise empty.
Call look_back only if the question itself is about an earlier time than these pictures show, or about what is or was behind something that may have stood open or been away at
another time. Never for a thing that is simply in none of them: then she doesn't remember seeing it, and that is the answer."""
FORM = dict(type="object", additionalProperties=False, required=["answer", "moved"], properties=dict(answer=dict(type="string"), moved=dict(type="string")))


def spoken(t):
    """Monday, 4 May, 12:30 PM"""
    return f"{t:%A}, {t.day} {t:%B}, {t:%-I:%M %p}"


def spans(visit):
    """When a visit was, for people."""
    a, b = visit.when
    return spoken(a) + (f" to {b:%-I:%M %p}" if b.strftime("%I:%M") != a.strftime("%I:%M") else "")


def smaller(jpeg, share=SHARE):
    import cv2
    import numpy as np

    picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return cv2.imencode(".jpg", cv2.resize(picture, None, fx=share, fy=share, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def sides(asker, offset=0.):
    """Where whoever asks sits, and which side is theirs. They face her, so they look along the line between the two, and how far away a thing is doesn't matter for that. The model
    only turned her right into their left, which is wrong for what lies between the two of them: a bell 20 degrees to her left is to the left of somebody 35 degrees to her left."""
    if asker is None:
        return "Where whoever asks sits isn't known. Say left and right only as hers, as in 'to my right'."
    line = whereabouts((asker[0] + offset + 180) % 360 - 180)
    return (f"Whoever asks is about {asker[1]:.1f} m away and faces her, at {line} in the directions of the pictures. That is the line that counts for them: whatever lies to the right of it in her pictures "
            f"is on their left, and whatever lies to the left of it is on their right, also if it is on her other side. Compare the direction of the thing with {line} before you say left or right.")


def written(body):
    """The request in JSON. It is a megabyte of pictures, and ``json`` would hold up every other thread while it goes through them letter by letter."""
    pictures = [p for p in body["input"][0]["content"] if p["type"] == "input_image"]
    plain = json.dumps(body | dict(input=[dict(role="user", content=[p | dict(image_url=f"picture {i}") if p["type"] == "input_image" else p for i, p in enumerate(body["input"][0]["content"])])])).encode()
    pieces, at = [], 0
    for i, part in enumerate(body["input"][0]["content"]):
        if part["type"] == "input_image":
            there = plain.index(f'"picture {i}"'.encode(), at) + 1
            pieces += [plain[at:there], part["image_url"].encode()]
            at = there + len(f"picture {i}")
    assert len(pieces) == 2 * len(pictures)
    return b"".join([*pieces, plain[at:]])


class Forgotten(RuntimeError):
    """Everything was to be forgotten before the question was out of the house."""


class Where:
    """One for the whole of Play. ``asker`` gives (bearing, metres) of whoever is speaking to her, or None, and ``things`` lines about what she was shown."""

    def __init__(self, key, home, *, folder=None, asker=lambda: None, things=lambda: (), shows_a_face=lambda picture: False, transport=None, limit=DAY_USD, tier=TIER, effort="low"):
        self.home, self.asker, self.things, self.shows_a_face, self.tier, self.effort = home, asker, things, shows_a_face, tier, effort
        if folder is not None:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            folder.chmod(0o700)
        self.purse = Purse(limit, folder and folder / "spent.json")
        self.grumbled = False  # whether she has remarked upon something that was moved in this visit
        self.last = {}  # what the last question took, for whoever tries this
        self.key, self.http = key, httpx.AsyncClient(timeout=httpx.Timeout(WAITS_S, connect=4), transport=transport)

    @property
    def era(self):
        """Grows when something is to be forgotten, so that no answer comes that rests on it."""
        return self.home.era

    async def close(self):
        await self.http.aclose()
        self.purse.writer.close()

    def _shown(self, visit, pictures, first=1):
        """What goes to the model of a visit, picture by picture."""
        import cv2
        import numpy as np

        parts = [dict(type="input_text", text=f"{'The newest visit' if first == 1 else 'An earlier visit'}, {spans(visit)}:")]
        for glimpse, jpeg in pictures:
            if self.shows_a_face(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)):  # the last look before it leaves
                LOG.warning("A picture of her home stays here, since somebody's face may be in it")
                continue
            sides = " to ".join(whereabouts(yaw).replace("straight ahead", "0 degrees") for yaw in (glimpse.left, glimpse.right))
            parts += [dict(type="input_text", text=f"Picture {first + len(parts) // 2}, {datetime.fromtimestamp(glimpse.at):%-I:%M %p}, from {sides} of what was ahead of her at first here:"),
                      dict(type="input_image", image_url="data:image/jpeg;base64," + base64.b64encode(smaller(jpeg)).decode(), detail="high")]
        return parts

    def _known(self):
        """What else she knows, in words."""
        lines = [f"It is {spoken(wall())}."]
        times = self.home.times()
        elsewhere = [v for v in self.home.visits if times and v.place != times[-1].place]
        if elsewhere:
            lines.append(f"She hasn't always stood at the place in these pictures. She was there in these visits: {'; '.join(spans(v) for v in times[-12:])}. She stood somewhere else, "
                         f"or didn't know the place again, in these: {'; '.join(spans(v) for v in elsewhere[-12:])}.")
        elif len(times) > 1:
            lines.append(f"She has stood at this same place in every visit that she has pictures of: {'; '.join(spans(v) for v in times[-12:])}. Before {spoken(times[0].when[0])} she has none.")
        if self.home.sure and abs(self.home.offset) > 8:
            lines.append(f"She has been turned here: what was ahead of her at first is {whereabouts(-self.home.offset)} now, and the directions below are still as at first.")
        elif times and not self.home.sure:
            lines.append("Whether she still stands where she stood, and which way, isn't known just now. So the pictures tell where things were then. Say it by what is around them, and never by left and right.")
        if self.home.sure:  # or the line would be drawn from where she stood before
            lines.append(sides(self.asker(), self.home.offset))
        return " ".join([*lines, *self.things()])

    async def run(self, _name, args):
        """What the voice is given: always a ``status``, and how to say it if there is something to say."""
        era, there = self.home.era, self.home.times()[-CHOICE:]  # and of this place, also if somebody carries her to another one meanwhile
        if not there:
            return dict(status="nothing", text=NOTHING)
        if self.purse.exhausted:
            return dict(status="no_answer", text="That was enough looking through old pictures for one day. Say so in a few words.")

        def gather():  # some hundredths of a second for each picture, and the motors wait for whoever stays on their loop
            views, parts = self.home.views(there=there), []
            for visit, pictures in views:
                parts += self._shown(visit, pictures, 1 + sum(p["type"] == "input_image" for p in parts))
            return [visit for visit, _ in views], parts
        parts = [dict(type="input_text", text=self._known())]
        visits, pictures = await asyncio.to_thread(gather)
        parts += pictures
        others = {v.name: v for v in there if v not in visits}
        self.last = dict(rounds=1, usd=0., pictures=sum(p["type"] == "input_image" for p in parts), began=time.monotonic())
        try:
            answer, asked = await self._ask(parts, args["question"], others, era)
            if asked:
                answer, _ = await self._ask(await self._back(parts, others[asked]), args["question"], {}, era)
        except Forgotten:
            answer = None
        if answer is None or self.home.era != era:
            return dict(status="forgotten", text="That was to be forgotten.")
        tell = TELL
        if answer["moved"].strip() and not self.grumbled:
            self.grumbled, tell = True, TELL + "." + MOVED
        return dict(status="found", text=answer["answer"], tell=tell)

    async def _back(self, parts, visit):
        """The same with the pictures of one more visit."""
        more = await asyncio.to_thread(lambda: self._shown(visit, self.home.pictures(visit), 1 + sum(p["type"] == "input_image" for p in parts)))
        self.last |= dict(rounds=2, back=visit.name, pictures=sum(p["type"] == "input_image" for p in (*parts, *more)))
        return [*parts, *more]

    async def _ask(self, parts, question, others, era):
        """(what it says, None) or (None, the name of another visit that it wants to see). Nothing goes out any more once it was to be forgotten."""
        tools = [dict(type="function", name="look_back", description="The pictures of one other visit. Once.", strict=True, parameters=dict(
            type="object", additionalProperties=False, required=["visit"], properties=dict(visit=dict(type="string", enum=list(others), description="; ".join(f"{name}: {spans(v)}" for name, v in others.items())))))] if others else []
        body = dict(model=MODEL, instructions=RULES, store=False, max_output_tokens=1500, reasoning=dict(effort=self.effort), text=dict(format=dict(type="json_schema", name="answer", strict=True, schema=FORM)),
                    input=[dict(role="user", content=[*parts, dict(type="input_text", text=f"The question: {question}")])])
        if tools:
            body |= dict(tools=tools, tool_choice="auto", parallel_tool_calls=False)
        if self.tier != "default":
            body["service_tier"] = self.tier
        data = await asyncio.to_thread(written, body)

        async def out():
            """Piece by piece once somebody listens at the other end, which can take a while."""
            for at in range(0, len(data), PIECE):
                if self.home.era != era:
                    raise Forgotten
                yield data[at:at + PIECE]
        if self.home.era != era:
            raise Forgotten
        reply = await self.http.post(ANSWERS, content=out(), headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "Content-Length": str(len(data))})
        reply.raise_for_status()
        answer = reply.json()
        use = answer.get("usage") or {}
        cached = (use.get("input_tokens_details") or {}).get("cached_tokens", 0)
        usd = sum(n * usd for n, usd in zip((use.get("input_tokens", 0) - cached, cached, use.get("output_tokens", 0)), USD, strict=True))
        self.purse.spend(usd)
        self.last |= dict(usd=self.last.get("usd", 0.) + usd, tokens=self.last.get("tokens", 0) + use.get("input_tokens", 0))
        for item in answer["output"]:
            if item["type"] == "function_call" and (wanted := json.loads(item["arguments"]).get("visit")) in others:
                return None, wanted
        return json.loads("".join(part.get("text", "") for item in answer["output"] if item["type"] == "message" for part in item["content"])), None
