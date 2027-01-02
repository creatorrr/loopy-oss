"""Asks Gemini Decision about one moment. One line that stays open, no second try, and an answer that comes too late is none.

    decider = Decider(DecideClient(key), context=ABOUT)
    decider.ask(key, words, state, questions)     at once. ``answers()`` has what came of it, for whoever looks every 80 ms
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections import deque

import httpx

LOG = logging.getLogger("loopy.decide")
URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
MODEL = "gemini-decision-2"
USD = 1e-7  # for a token that goes in. None comes out


def normalize(body, questions):
    """{name: answer} of a reply, or None unless every question has a whole answer of its own kind."""
    answers = body.get("answers")
    if not isinstance(answers, dict) or answers.keys() != questions.keys():
        return None
    out = {}
    for name, spec in questions.items():
        a, kind = answers[name], spec["type"]
        if not isinstance(a, dict) or a.get("type") != kind:
            return None
        if kind == "noul":
            if not isinstance(p := a.get("noul"), (int, float)) or not 0 <= p <= 1:
                return None
            out[name] = dict(noul=float(p))
            continue
        p = a.get("probabilities")
        options = set(spec["criteria"]) if kind == "choice" else {str(i) for i in range(len(spec["criteria"]))}
        if not isinstance(p, dict) or not options >= p.keys() or not all(isinstance(x, (int, float)) and 0 <= x <= 1.001 for x in p.values()) or not .95 < sum(p.values()) < 1.05:
            return None
        p = {k: float(p.get(k, 0.)) for k in options}
        out[name] = dict(choice=max(p, key=p.get), probabilities=p)
    return out


class DecideClient:
    def __init__(self, key, *, model=MODEL, timeout=.8, transport=None):
        self.model, self.http = model, httpx.AsyncClient(timeout=timeout, headers={"x-goog-api-key": key}, transport=transport,
                                                          limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=120.))

    async def ask(self, state, questions, *, context=""):
        """(answers or None, tokens, milliseconds). Raises httpx.HTTPError like any request."""
        began = time.monotonic()
        r = await self.http.post(URL, json=dict(model=self.model, input=context + "\n" + (state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)),
                                                questions={k: {a: list(b) if a == "criteria" and q["type"] == "score" else b for a, b in q.items()} for k, q in questions.items()}))
        r.raise_for_status()
        body = r.json()
        return normalize(body, questions), (body.get("usage") or {}).get("total_input_tokens", 0), 1000 * (time.monotonic() - began)

    async def close(self):
        await self.http.aclose()


class Decider:
    """Asks in the background. ``ask`` and ``answers`` never wait, only the newest question about a line does, and whoever is too slow is not heard."""
    ANYTHING = True  # it can be asked whatever one likes, and not only what it was taught
    AT_ONCE = 3  # questions on their way
    DOWN = 3  # failures in a row, after which nobody relies on it
    REST_S = 20.  # and for so long nothing is asked. Then one question tells whether it is back

    def __init__(self, client, *, context="", usd=2., clock=time.monotonic, apart=False, price=USD, what="The quick decision"):
        """``apart`` asks from a thread of its own, since only to open the line takes 15 ms, in which the body would stand still. ``price`` is for one of what the client counts."""
        self.client, self.context, self.budget, self.clock, self.loop, self.price, self.what = client, context, usd, clock, None, price, what
        if apart:
            self.loop = asyncio.new_event_loop()
            threading.Thread(target=self.loop.run_forever, name="quick decision", daemon=True).start()
        self.waiting, self.going, self.found, self.took = {}, set(), deque(maxlen=64), deque(maxlen=200)
        self.failed, self.rests_until, self.asked, self.faults, self.usd, self.fault, self.spent = 0, 0., 0, 0, 0., None, False

    @property
    def up(self):
        return self.failed < self.DOWN and self.usd < self.budget and bool(self.took)

    def ask(self, key, words, state, questions):
        """Whether the question was taken."""
        if self.usd >= self.budget and not self.spent:
            self.spent = True
            LOG.warning("%s has used up its %.2f dollars. The rules go on without it until the app starts again", self.what, self.budget)
        if self.clock() < self.rests_until or self.spent:
            return False
        if self.loop is None:
            self._take(key, words, state, questions)
        else:
            self.loop.call_soon_threadsafe(self._take, key, words, state, questions)
        return True

    def _take(self, key, *question):
        self.waiting.pop(key, None)
        self.waiting[key] = question
        while len(self.waiting) > 4:
            del self.waiting[next(iter(self.waiting))]
        self._go_on()

    def _go_on(self):
        while self.waiting and len(self.going) < self.AT_ONCE:
            key = next(reversed(self.waiting))
            task = asyncio.get_running_loop().create_task(self._put(key, *self.waiting.pop(key)), name="quick decision")
            self.going.add(task)
            task.add_done_callback(self._ended)

    def _ended(self, task):
        self.going.discard(task)
        if not task.cancelled():
            self._go_on()

    async def _put(self, key, words, state, questions):
        self.asked += 1
        try:
            answers, tokens, ms = await self.client.ask(state, questions, context=self.context)
        except Exception as wrong:  # whatever it is, the rules go on without it. What was asked is not told
            self._failed(f"{type(wrong).__name__} {getattr(getattr(wrong, 'response', None), 'status_code', '')}".strip())
            return
        self.usd += tokens * self.price
        if answers is None:
            self._failed("an answer that is not whole")
            return
        self.failed = 0
        self.took.append(ms)
        self.found.append((key, words, answers, ms))

    def _failed(self, why):
        self.faults, self.failed, self.fault = self.faults + 1, self.failed + 1, why
        if self.failed >= self.DOWN:
            self.rests_until = self.clock() + self.REST_S
            self.waiting.clear()
            LOG.warning("%s does not answer (%s). The rules go on without it, and it is asked again in %.0f s", self.what, why, self.REST_S)

    def answers(self):
        found = []
        while self.found:  # which the other thread may be adding to
            found.append(self.found.popleft())
        return found

    def status(self):
        took = sorted(tuple(self.took))
        return dict(asked=self.asked, faults=self.faults, fault=self.fault, up=self.up, usd=round(self.usd, 4),
                    ms=dict(p50=round(took[len(took) // 2]), p95=round(took[int(.95 * len(took))]), worst=round(took[-1])) if took else None)

    async def _end(self):
        for task in tuple(self.going):
            task.cancel()
        await asyncio.gather(*self.going, return_exceptions=True)
        await self.client.close()

    async def close(self):
        if self.loop is None:
            return await self._end()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self._end(), self.loop)), 2.)
        self.loop.call_soon_threadsafe(self.loop.stop)
