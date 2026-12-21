"""J arm: hosted Jev over the published System One shape (docs.typesafe.ai).

Text/JSON state only: no images and no local extensions (think, context).
Credentials: TYPESAFE_API_KEY or TYPESAFE_AI_API_KEY (environment or the ignored .env). The base URL
can be overridden with TYPESAFE_BASE_URL. Check the auth header against the
current API docs before a run; a 401/403 is BLOCKED, not a model result.
"""
from __future__ import annotations

import json
import os

import httpx

from . import CONTEXT, Adapter, Reply, Stamp, credential, hooked_client
from .qwen import parse_typed, typed_request


class JevAdapter(Adapter):
    provider = "jev"

    def __init__(self, model: str = "jev-1.13.0", base_url: str | None = None, auth_header: str = "Authorization",
                 *, transport=None, **_):
        super().__init__()
        self.model, self.condition = model, "text_strict"
        self.base_url = (base_url or os.environ.get("TYPESAFE_BASE_URL") or "https://api.typesafe.ai").rstrip("/")
        self.auth_header = auth_header
        self._key = credential("TYPESAFE_API_KEY") or credential("TYPESAFE_AI_API_KEY")
        self._http = hooked_client(self._stamp, timeout=httpx.Timeout(30.0), transport=transport)

    def _headers(self) -> dict:
        if not self._key:
            raise RuntimeError("TYPESAFE_API_KEY missing")
        value = f"Bearer {self._key}" if self.auth_header.lower() == "authorization" else self._key
        return {"content-type": "application/json", self.auth_header: value}

    async def _decide(self, case_input: dict, stamp: Stamp) -> Reply:
        headers = self._headers()  # a missing key is a pre-send error: no request timestamp
        body = json.dumps(typed_request(case_input, context=CONTEXT, think=None, model=self.model, strict=True),
                          ensure_ascii=False).encode("utf-8")
        response = await self._http.post(self.base_url + "/v1/systemone", content=body, headers=headers)
        if response.status_code != 200:
            raise httpx.HTTPStatusError(f"HTTP {response.status_code}: {response.text[:120]}",
                                        request=response.request, response=response)
        return parse_typed(response.json())

    async def probe(self) -> dict:
        out = {"provider": self.provider, "model": self.model, "base_url": self.base_url}
        if not self._key:
            return out | {"availability": "BLOCKED", "reason": "TYPESAFE_API_KEY missing"}
        from . import synthetic_probe
        return out | await synthetic_probe(self)

    def settings(self) -> dict:
        return {"base_url": self.base_url, "dialect": "strict", "auth_header": self.auth_header}

    async def aclose(self) -> None:
        await self._http.aclose()
