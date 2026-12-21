"""Async client for the structured-reads service (research/structured-reads).

Copy into the app or import from here. Depends on httpx only.

    reads = ReadsClient()                       # http://127.0.0.1:8080
    r = await reads.ask(
        {"heard": "Loopy, look at this!"},
        {"addressed": noul("Is the speaker talking to the robot?"),
         "reaction": choice("Which expression fits?", ["happy", "curious", "none"])},
        context="You are the attention system of a small desk robot named Loopy.",
    )
    if r is None: ...                           # slow, down or malformed: make no decision
    elif r["addressed"].sure and r["addressed"].value: ...

`ask` never raises for a slow or absent service; it returns None. It does raise
ValueError for a schema the service rejects (HTTP 422), because that is a bug in
the caller and should be loud.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Literal

import httpx

Think = Literal["auto", "never", "always"]


def noul(instructions: str, *, true: str | None = None, false: str | None = None) -> dict:
    """A yes/no question. `true`/`false` optionally describe what each side means."""
    q: dict = {"type": "noul", "instructions": instructions}
    if true or false:
        q["criteria"] = {"true": true, "false": false}
    return q


def choice(instructions: str, options: list[str] | dict[str, str]) -> dict:
    """Pick one of 2 to 26 options. A dict maps each option to a description."""
    return {"type": "choice", "instructions": instructions, "criteria": options}


def score(instructions: str, levels: list[str]) -> dict:
    """An ordered scale, lowest level first, e.g. ["calm", "annoyed", "furious"]."""
    return {"type": "score", "instructions": instructions, "criteria": levels}


@dataclass(frozen=True, slots=True)
class Answer:
    type: str  # noul | choice | score
    value: bool | str | float  # noul: bool, choice: option name, score: expected level index (0-based float)
    confidence: float  # 0..1, 1 - normalised entropy over the alternatives
    probabilities: dict[str, float] = field(default_factory=dict)  # noul: {"yes","no"}; choice: by option; score: by level name
    floor: float = 0.7

    @property
    def sure(self) -> bool:
        return self.confidence >= self.floor

    @property
    def level(self) -> str | None:
        """For a score: the name of the most probable level."""
        return max(self.probabilities, key=self.probabilities.get) if self.type == "score" else None


@dataclass(frozen=True, slots=True)
class Read:
    answers: dict[str, Answer]
    wall_ms: float  # time inside the service
    thought: str | None  # text of the second-pass thought, if one ran
    thought_by: tuple[str, ...]  # question ids whose low confidence triggered it

    def __getitem__(self, qid: str) -> Answer:
        return self.answers[qid]


def _answer(a: dict, floor: float) -> Answer:
    conf = float(a["_read"]["confidence"])
    if a["type"] == "noul":
        p = float(a["noul"])
        return Answer("noul", p >= 0.5, conf, {"yes": p, "no": 1 - p}, floor)
    if a["type"] == "choice":
        return Answer("choice", a["choice"], conf, dict(a["probabilities"]), floor)
    probs = {a["legend"][i]: float(p) for i, p in a["probabilities"].items()}
    return Answer("score", float(a["score"]), conf, probs, floor)


class ReadsClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", *, timeout: float = 1.5, floor: float = 0.7):
        self.timeout, self.floor = timeout, floor
        self._http = httpx.AsyncClient(base_url=base_url)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def ready(self) -> bool:
        try:
            return (await self._http.get("/healthz", timeout=1.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def ask(
        self,
        state,
        questions: dict[str, dict],
        *,
        context: str | None = None,
        image: bytes | None = None,
        think: Think = "never",
        think_tokens: int | None = None,
        timeout: float | None = None,
    ) -> Read | None:
        """One request. `think="never"` is the default here (reflex reads, about
        0.5 s); pass "auto" with a timeout of 5 s or more to allow a second pass."""
        body: dict = {"state": state, "questions": questions, "think": think}
        if context:
            body["context"] = context
        if image is not None:
            body["image"] = base64.b64encode(image).decode()
        if think_tokens:
            body["think_tokens"] = think_tokens
        try:
            resp = await self._http.post("/v1/systemone", json=body, timeout=timeout or self.timeout)
        except httpx.HTTPError:
            return None
        if resp.status_code == 422:
            raise ValueError(f"structured-reads rejected the request: {resp.text}")
        if resp.status_code != 200:
            return None
        try:
            data = resp.json()
            thought = data.get("thought") or {}
            return Read(
                {qid: _answer(a, self.floor) for qid, a in data["answers"].items()},
                float(data["timing"]["wall_ms"]),
                thought.get("text"),
                tuple(thought.get("escalated_by") or ()),
            )
        except (KeyError, TypeError, ValueError):
            return None


if __name__ == "__main__":
    import asyncio
    import sys
    import time

    async def main() -> None:
        reads = ReadsClient(*(sys.argv[1:2]))
        if not await reads.ready():
            sys.exit("service is not ready; start it with research/structured-reads/run_service.sh")
        qs = {
            "addressed": noul("Is the speaker talking to the robot?"),
            "reaction": choice("Which expression fits?", ["happy", "curious", "sad", "startled", "none"]),
            "urgency": score("How urgent is this?", ["not at all", "somewhat", "very"]),
        }
        ctx = "You are the attention system of a small desk robot named Loopy."
        for _ in range(2):  # the second call shows the steady-state latency
            t = time.perf_counter()
            r = await reads.ask({"heard": "Loopy, look at this!"}, qs, context=ctx, timeout=10)
            print(f"{(time.perf_counter() - t) * 1e3:.0f} ms round trip")
            await asyncio.sleep(1.5)
        for qid, a in (r.answers if r else {}).items():
            print(f"  {qid}: {a.value!r} confidence={a.confidence:.2f} sure={a.sure} level={a.level}")
        await reads.aclose()

    asyncio.run(main())
