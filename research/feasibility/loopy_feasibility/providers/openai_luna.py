"""O arm: OpenAI Luna through the Responses API with a strict option-key schema.

Each reasoning setting is its own condition (never pooled). ``gpt-6-luna`` and
the repo's older ``gpt-5.6-luna`` are separate arms. The resolved model is the
one the response reports. OPENAI_API_KEY comes from the environment or .env.
"""
from __future__ import annotations

import httpx

from . import (
    CONTEXT,
    Adapter,
    Reply,
    Stamp,
    credential,
    hooked_client,
    option_schema,
    parse_choice,
    user_message,
)


class LunaAdapter(Adapter):
    provider = "openai"

    def __init__(self, model: str = "gpt-6-luna", reasoning: str = "none", max_output_tokens: int = 512, *,
                 transport=None, **_):
        super().__init__()
        self.model, self.reasoning, self.max_output_tokens = model, reasoning, max_output_tokens
        self.condition = f"text_reasoning_{reasoning}"
        self._key = credential("OPENAI_API_KEY")
        self._client, self._transport = None, transport

    def _openai(self):
        if self._client is None:
            if not self._key:
                raise RuntimeError("OPENAI_API_KEY missing")
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self._key, max_retries=0, timeout=30.0,
                                       http_client=hooked_client(self._stamp, timeout=httpx.Timeout(30.0),
                                                                 transport=self._transport))
        return self._client

    async def _decide(self, case_input: dict, stamp: Stamp) -> Reply:
        if case_input.get("images"):
            raise ValueError(f"{self.provider} adapter is text-only here; images belong to a separate E03 arm")
        client = self._openai()
        response = await client.responses.create(
            model=self.model, instructions=CONTEXT, input=user_message(case_input), store=False,
            reasoning={"effort": self.reasoning}, max_output_tokens=self.max_output_tokens,
            text={"format": {"type": "json_schema", "name": "decision", "strict": True,
                             "schema": option_schema(case_input["options"])}})
        choice = parse_choice(getattr(response, "output_text", None))
        status = getattr(response, "status", None)
        usage = getattr(response, "usage", None)
        return Reply(choice, choice is not None and status in (None, "completed"), getattr(response, "model", None),
                     None, "" if status in (None, "completed") else f"status={status}",
                     {"output_tokens": getattr(usage, "output_tokens", None)})

    async def probe(self) -> dict:
        out = {"provider": self.provider, "model": self.model, "reasoning": self.reasoning}
        if not self._key:
            return out | {"availability": "BLOCKED", "reason": "OPENAI_API_KEY missing"}
        from . import synthetic_probe
        return out | await synthetic_probe(self)

    def settings(self) -> dict:
        return {"reasoning": {"effort": self.reasoning}, "max_output_tokens": self.max_output_tokens,
                "api": "responses", "store": False, "max_retries": 0}

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
