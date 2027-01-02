"""What Loopy draws, for the screen on her chest: a language model writes the shapes, and ``operator.chest_sketch`` makes the picture of them here.

    artist = Artist(key, folder=.., names=lambda: ("Ada",), glance=lambda: jpeg)
    picture = await artist.draw("a kettle that holds a grudge", "No comment")            as the glass shows it, or None if nothing came of it
    await artist.draw("the one before you as a lighthouse keeper", seen=True)            with the newest picture of her camera beside the words

What leaves this computer is one sentence, without the names that she knows, and the picture only if what is drawn is before her. She takes hair, glasses and clothes
from it. The title stays here. It takes 6 to 14 s and costs about 7 cents (12 drawings, 30 December 2026).

Three image models were tried beside it. They drew well, and like anybody. In four greys their shading became noise, and from two metres the flat shapes were easier to read.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time

import httpx

from loopy.operator import chest_sketch as sketch
from loopy.providers.outside import NOBODY, Purse

LOG = logging.getLogger("loopy.chest")
URL, MODEL, TIER = "https://api.openai.com/v1/responses", "gpt-6.2-astra", "priority"
READ_USD, KEPT_USD, WRITE_USD = 20e-6, 1e-6, 80e-6  # at that tier, as the pricing card of 21 December 2026 has it
ABOUT_USD, DAY_USD, LONGEST_S = .1, 2., 40.  # one drawing at the most, a day of them, and the longest that anybody waits
STYLE = """You draw for Loopy, a small desk robot with a dry sense of humour. She wears a small e-paper screen on her chest, and this picture stands on it. You draw as she would: like cut paper, few big flat shapes, bold, warm and funny, with one detail that makes people smile. People become kindly comic figures, never ugly and never a likeness: hair, glasses, beard, what they wear and what they hold do it.

The canvas is 480 wide and 690 high, x to the right and y down from the top left. Shades go from 0 (black) to 1 (white). Only four greys can be told apart, so neighbours have to differ by .3 or more, and everything has to be recognised from two metres away: no line thinner than 7, eyes at least 10 across, nothing small that matters. One thing or one figure fills most of the canvas. Later shapes cover earlier ones.

Write one shape a line and nothing else:
paper SHADE                                     the ground, first
oval X Y RX RY SHADE [TURN]                     by its middle and its two radii. TURN is in degrees with the clock
box X Y WIDE HIGH ROUND SHADE [TURN]            by its upper left corner. ROUND is the radius of its corners
shape SHADE X,Y X,Y X,Y ...                     straight edges
blob SHADE X,Y X,Y X,Y ...                      a closed round line through these points, for hair, bodies, animals, clouds, cloth
line WIDE SHADE X,Y X,Y ...                     a round line through these points, for arms, mouths, brows, whiskers, steam
loopy X Y SIZE TILT                             Loopy herself, complete with her face: a white rounded head with two big black eyes and two antennas, 167 wide and 107 high at size 1, by its middle. The antennas reach 90 higher

"Loopy", "me", "myself" and "herself" are always she: a robot that is nothing but this head on a short body of yours, without arms, legs or hair. Draw her with "loopy" and with nothing else, never as a person, on something darker than she is, and what she wears or carries on or around it. Where she isn't mentioned she isn't in it.

Plan it before you write: the ground in two or three big planes (a wall, a table, a patch of light), then the figure from back to front: hair behind, neck, body and clothes, head, face, hair in front, glasses, hands and what they hold. Heads are 180 to 260 wide. A face has eyes with a small white glint, brows that say what it feels, a nose of one shape, and a mouth. 25 to 50 shapes. Whatever a joke needs has to be large enough to be seen."""
SEEN = """ The photo is what she sees just now. It only tells you what somebody or something before her looks like in general: the hair, glasses, a beard, a hat, what they wear and hold. If there are several, take whoever the words mean, or else the one nearest to the middle. Say nothing with it about age, weight, skin or health, copy nothing from a screen or a paper, and leave the room out."""


class Artist:
    def __init__(self, key, *, folder=None, names=lambda: (), glance=lambda: None, limit=DAY_USD, transport=None, clock=time.monotonic):
        """``names`` are the people whose names stay here, and ``glance`` gives the newest picture of her camera, or None if there is none that may leave."""
        self.names, self.glance, self.clock = names, glance, clock
        self.http = httpx.AsyncClient(timeout=LONGEST_S, headers={"Authorization": f"Bearer {key}"}, transport=transport)
        self.purse = Purse(limit, folder and folder / "drawn.json")

    @property
    def broke(self):
        return self.purse.exhausted

    def nameless(self, words):
        """The same without anybody's name."""
        for name in sorted({w for whole in self.names() for w in (whole, *re.findall(r"[^\W\d_][\w'’-]+", whole)) if w[0].isupper() and len(w) > 1 or w.casefold() not in NOBODY if w.casefold() != "loopy"}, key=len, reverse=True):
            plain = name.casefold() in NOBODY  # "May" may be somebody, and "may" is nobody
            words = re.sub(rf"(?<!\w){re.escape(name)}(?=['’]s?(?!\w)|(?!\w))", "this person", words, flags=0 if plain else re.I)
        return words

    async def draw(self, what, title="", *, seen=False):
        photo = self.glance() if seen else None
        words = f"Draw: {self.nameless(what)}." + SEEN * bool(photo)
        parts = [dict(type="input_text", text=words), *([dict(type="input_image", image_url=f"data:image/jpeg;base64,{base64.b64encode(photo).decode()}")] if photo else [])]
        began = self.clock()
        self.purse.spend(ABOUT_USD)  # before anything leaves, or a crash would have cost nothing
        reply = await self.http.post(URL, json=dict(model=MODEL, service_tier=TIER, store=False, reasoning=dict(effort="low"), max_output_tokens=6000, prompt_cache_key="loopy-draws",
                                                    instructions=STYLE, input=[dict(role="user", content=parts)]))
        reply.raise_for_status()
        body = reply.json()
        use = body.get("usage") or {}
        kept = (use.get("input_tokens_details") or {}).get("cached_tokens", 0)
        usd = (use.get("input_tokens", 0) - kept) * READ_USD + kept * KEPT_USD + use.get("output_tokens", 0) * WRITE_USD
        self.purse.spend(usd - ABOUT_USD)
        shapes = "".join(part.get("text", "") for item in body.get("output", ()) if item.get("type") == "message" for part in item.get("content", ()))
        picture = await asyncio.to_thread(sketch.drawn, shapes, title)
        LOG.info("She has drawn something in %.1f s for $%.3f%s", self.clock() - began, usd, "" if picture is not None else ", and nobody could make anything of it")
        return picture

    async def close(self):
        await self.http.aclose()
