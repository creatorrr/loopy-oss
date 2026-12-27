"""Robotics ER asked about single pictures, as many at once as somebody has.

The streaming session (``er.ErSession``) takes one question after the other, and whoever looks for something has the next picture long
before the answer to the last. Here every picture is a request of its own, which knows nothing of the others and is dropped with its
task. In drawn rooms 36 of 38 things of 2 to 20 degrees were found and nothing that was not there, after .86 s in the median and
1.13 s in nine of ten, for .13 cents. Low resolution cost a third of that, found 35 and was no quicker.
"""

from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass

MODEL = "gemini-robotics-er-2-preview"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
TIMEOUT_S = 6.
ASK = ('Find the {name} in this picture. If there is no {name}, but another {kind} in a different color or size, give that one, with exact false. '
       'Answer [] if there is no {kind} at all. held is true if somebody has it in their hand. label says its color and what it is.')
HOW = dict(thinkingConfig=dict(thinkingBudget=0), mediaResolution="MEDIA_RESOLUTION_HIGH", responseMimeType="application/json", responseSchema=dict(
    type="ARRAY", items=dict(type="OBJECT", required=["box_2d", "label", "exact", "held"], properties=dict(
        box_2d=dict(type="ARRAY", items=dict(type="INTEGER"), minItems=4, maxItems=4, description="ymin, xmin, ymax, xmax, normalized to 0-1000"),
        label=dict(type="STRING"), exact=dict(type="BOOLEAN"), held=dict(type="BOOLEAN")))))  # without a schema a third of the boxes had another name


def question(name):
    kind = re.split(r"\b(?:on|by|near|in|under|behind|beside|at|next|with|from|inside|over|above|below|that|which)\b", name, maxsplit=1)[0].split()
    return ASK.format(name=name, kind=kind[-1] if kind else name)


class Unanswered(RuntimeError):
    """The question got no answer that can be read. That says nothing about the thing."""


@dataclass(frozen=True, slots=True)
class Spot:
    """Where a thing is in a picture, as shares of its width and height."""

    box: tuple  # left, top, right, bottom
    label: str
    held: bool = False
    exact: bool = True  # False for the same kind of thing in another colour, which may still be what somebody meant

    @property
    def x(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def y(self):
        return (self.box[1] + self.box[3]) / 2


def read(answer):
    """The Spot in an answer, or None when the thing is not in the picture."""
    try:
        parts = answer["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        rows = json.loads(text)
        row = rows[0] if isinstance(rows, list) and rows else rows
        if not row:
            return None
        top, left, bottom, right = (float(v) / 1000 for v in row["box_2d"])
    except (KeyError, IndexError, TypeError, ValueError) as wrong:
        raise Unanswered("unreadable") from wrong
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (left, top, right, bottom)) or left >= right or top >= bottom:
        raise Unanswered("unreadable")
    label = row.get("label")
    return Spot((left, top, right, bottom), " ".join(label.split())[:80] if isinstance(label, str) else "", row.get("held") is True,
                row.get("exact") is not False)


class Glances:
    """``charge`` is called with the usage of every answer. The key is in no message and no error."""

    def __init__(self, key, *, charge=lambda usage: None):
        self.key, self.charge, self.http = key, charge, None

    async def where(self, name, jpeg):
        """The Spot of a thing in this picture, or None when it is not there. Raises ``Unanswered``."""
        answer = await self._post(dict(contents=[dict(parts=[dict(inlineData=dict(mimeType="image/jpeg", data=base64.b64encode(jpeg).decode())),
                                                             dict(text=question(name))])], generationConfig=HOW))
        self.charge(answer.get("usageMetadata") or {})
        return read(answer)

    async def _post(self, body):
        import httpx

        if self.http is None:
            self.http = httpx.AsyncClient(timeout=TIMEOUT_S, headers={"x-goog-api-key": self.key})
        try:
            answer = await self.http.post(URL, json=body)
            if answer.status_code != 200:
                raise Unanswered(f"status {answer.status_code}")
            value = answer.json()
        except (httpx.HTTPError, ValueError) as wrong:
            raise Unanswered(type(wrong).__name__) from None
        if not isinstance(value, dict):
            raise Unanswered("unreadable")
        return value

    async def close(self):
        if self.http is not None:
            await self.http.aclose()
            self.http = None
