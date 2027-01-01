"""Asks a language model for one filled-in form, for her inner voice (``judgment.inner``). ``decide.Decider`` keeps the questions, the budget and the thread.

    Decider(ThinkClient(key), context=ABOUT, usd=1., apart=True, price=1., what="Her inner voice")

What it is asked is what the voice has heard anyway, and it goes to the same house. Nothing is stored there.
"""

from __future__ import annotations

import json
import time

import httpx

URL, MODEL = "https://api.openai.com/v1/responses", "gpt-6.2-astra"
READ_USD, KEPT_USD, WRITE_USD = 8e-6, .4e-6, 40e-6  # at the ordinary tier. In a pause nobody waits for it: 2.8 s in the middle, 6.5 at the worst of 204


class ThinkClient:
    def __init__(self, key, *, model=MODEL, timeout=15., transport=None):
        self.model, self.http = model, httpx.AsyncClient(timeout=timeout, headers={"Authorization": f"Bearer {key}"}, transport=transport)

    async def ask(self, state, form, *, context=""):
        """(the form filled in, or None, dollars, milliseconds)."""
        began = time.monotonic()
        r = await self.http.post(URL, json=dict(model=self.model, reasoning=dict(effort="low"), store=False, prompt_cache_key="loopy-inner", max_output_tokens=1500, instructions=context,
                                                input=json.dumps(state, ensure_ascii=False), text=dict(format=dict(type="json_schema", name="inner", strict=True, schema=form))))
        r.raise_for_status()
        body = r.json()
        use = body.get("usage") or {}
        kept = (use.get("input_tokens_details") or {}).get("cached_tokens", 0)
        usd = (use.get("input_tokens", 0) - kept) * READ_USD + kept * KEPT_USD + use.get("output_tokens", 0) * WRITE_USD
        said = "".join(part.get("text", "") for item in body.get("output", ()) if item.get("type") == "message" for part in item.get("content", ()))
        try:
            answer = json.loads(said)
        except ValueError:
            answer = None
        return answer if isinstance(answer, dict) else None, usd, 1000 * (time.monotonic() - began)

    async def close(self):
        await self.http.aclose()
