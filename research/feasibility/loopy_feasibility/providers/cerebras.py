"""C arm: one exact model served on Cerebras (OpenAI-compatible chat completions).

"Cerebras" alone is underspecified: the model id is required and is checked
against the account's model list before any case runs. CEREBRAS_API_KEY comes
from the environment or .env; CEREBRAS_BASE_URL overrides the endpoint.

Name the reasoning effort in the spec (``cerebras:<id>@none|low|medium|high``). Left
unset, the provider default applies, and it is not "no reasoning": on 2026-09-27
qwen-3.8-27b defaulted to high (about 3.5k reasoning tokens, ~3 s on an ambiguous
read) and gpt-oss-120b rejects ``none``.
"""
from __future__ import annotations

import os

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

REASONING_EFFORTS = ("none", "low", "medium", "high")


class CerebrasAdapter(Adapter):
    provider = "cerebras"

    def __init__(self, model: str, reasoning: str | None = None, max_output_tokens: int = 512, *,
                 transport=None, **_):
        super().__init__()
        if reasoning is not None and reasoning not in REASONING_EFFORTS:
            raise ValueError(f"cerebras reasoning effort must be one of {REASONING_EFFORTS}, got {reasoning!r}")
        self.model, self.reasoning, self.max_output_tokens = model, reasoning, max_output_tokens
        self.condition = f"text_reasoning_{reasoning or 'provider_default'}"
        self.base_url = os.environ.get("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1")
        self._key = credential("CEREBRAS_API_KEY")
        self._client, self._transport = None, transport

    def _openai(self):
        if self._client is None:
            if not self._key:
                raise RuntimeError("CEREBRAS_API_KEY missing")
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self._key, base_url=self.base_url, max_retries=0, timeout=30.0,
                                       http_client=hooked_client(self._stamp, timeout=httpx.Timeout(30.0),
                                                                 transport=self._transport))
        return self._client

    async def _decide(self, case_input: dict, stamp: Stamp) -> Reply:
        if case_input.get("images"):
            raise ValueError(f"{self.provider} adapter is text-only here; images belong to a separate E03 arm")
        extra = {} if self.reasoning is None else {"reasoning_effort": self.reasoning}
        response = await self._openai().chat.completions.create(
            model=self.model, max_completion_tokens=self.max_output_tokens, temperature=0,
            messages=[{"role": "system", "content": CONTEXT}, {"role": "user", "content": user_message(case_input)}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "decision", "strict": True, "schema": option_schema(case_input["options"])}},
            **extra)
        message = response.choices[0].message if response.choices else None
        choice = parse_choice(getattr(message, "content", None))
        finish = response.choices[0].finish_reason if response.choices else None
        return Reply(choice, choice is not None and finish in (None, "stop"), getattr(response, "model", None),
                     None, "" if finish in (None, "stop") else f"finish_reason={finish}")

    async def probe(self) -> dict:
        out = {"provider": self.provider, "model": self.model, "base_url": self.base_url}
        if not self._key:
            return out | {"availability": "BLOCKED", "reason": "CEREBRAS_API_KEY missing"}
        try:
            listed = sorted(m.id for m in (await self._openai().models.list()).data)
        except Exception as exc:  # noqa: BLE001 - any failure here means we cannot pin the model
            return out | {"availability": "BLOCKED", "reason": f"model list failed: {type(exc).__name__}"}
        out["listed_models"] = listed
        if self.model not in listed:
            return out | {"availability": "BLOCKED", "reason": "model not in account model list"}
        from . import synthetic_probe
        return out | await synthetic_probe(self)

    def settings(self) -> dict:
        return {"base_url": self.base_url, "reasoning_effort": self.reasoning, "temperature": 0,
                "max_completion_tokens": self.max_output_tokens, "max_retries": 0}

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
