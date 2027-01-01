"""The large helper that writes and looks things over while Loopy sleeps, and what keeps it to what was said."""

from __future__ import annotations

import json
import re
from itertools import pairwise

import httpx

from loopy.providers.talk_notes import bare


def form(**fields):
    return dict(type="object", additionalProperties=False, required=list(fields), properties={k: v if isinstance(v, dict) else dict(type=v) for k, v in fields.items()})


def many(item):
    return dict(type="array", items=item if isinstance(item, dict) else dict(type=item))


class Helper:
    """One answer in a given form from the large model. It keeps nothing."""

    MODEL, USD = "gpt-6.2-astra", (8e-6, .4e-6, 40e-6)  # read, read from the cache, written

    def __init__(self, key, transport=None):
        self.http = httpx.AsyncClient(timeout=240, headers={"Authorization": "Bearer " + key}, transport=transport)
        self.usd = 0.

    async def __call__(self, instructions, text, schema):
        reply = await self.http.post("https://api.openai.com/v1/responses", json=dict(model=self.MODEL, instructions=instructions, input=text, store=False, max_output_tokens=16000,
                                     reasoning=dict(effort="medium"), text=dict(format=dict(type="json_schema", name="page", strict=True, schema=schema))))
        reply.raise_for_status()
        body, use = reply.json(), reply.json().get("usage") or {}
        kept = (use.get("input_tokens_details") or {}).get("cached_tokens", 0)
        self.usd += sum(n * usd for n, usd in zip((use.get("input_tokens", 0) - kept, kept, use.get("output_tokens", 0)), self.USD, strict=True))
        return json.loads("".join(part.get("text", "") for item in body["output"] if item["type"] == "message" for part in item["content"]))


ORDINALS = {word: str(n) for n, word in enumerate(("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth "
                                                   "twentieth").split(), 1)} | dict(thirtieth="30")


def odd(text, sources):
    """The names and numbers in it that none of the sources has. How somebody wrote a number does not matter for a small one or for a day of the month."""
    told = {w for source in sources for w in bare(source).split()}
    small = dict(zip("one two three four five six seven eight nine ten eleven twelve".split(), map(str, range(1, 13)), strict=True))
    told |= {small[w] for w in told & small.keys()} | {k for k, v in small.items() if v in told} | {ORDINALS[w] for w in told & ORDINALS.keys()}
    told |= {tens + ORDINALS[w] for source in sources for a, w in pairwise(bare(source).split()) if (tens := dict(twenty="2", thirty="3").get(a)) and w in list(ORDINALS)[:9]}
    names = re.findall(r"(?<=[\w,;)] )(?!I['’])[A-Z][\w'’-]+", text)  # and not whatever begins a sentence, which the second look has to see to
    return [w for w in (*names, *re.findall(r"\b\d[\d.:]*", text)) if not set(bare(re.sub(r"['’]s$", "", w)).split()) <= told | {"loopy", "i"}]
