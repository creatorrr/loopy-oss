"""Q arm: the local structured-reads service (research/structured-reads, POST /v1/systemone).

The question and criteria are byte-identical across calls and everything that
varies goes in ``state``, as the structured-reads skill requires for warm
slots. ``think`` defaults to "never": the fast path cannot afford a thought.
The resolved checkpoint comes from /healthz (the llama-server model path).
"""
from __future__ import annotations

import json
from pathlib import PurePath

import httpx

from . import CONTEXT, Adapter, Reply, Stamp, hooked_client

QUESTION_ID = "decision"


def typed_request(case_input: dict, *, context: str | None, think: str | None, model: str | None,
                  strict: bool = False) -> dict:
    """One choice question whose criteria map each option key to its meaning.

    ``strict`` is the published System One shape (no context/think fields):
    the context is folded into state, as research/structured-reads/eval_remote.py does.
    """
    questions = {QUESTION_ID: {"type": "choice", "instructions": case_input["question"],
                               "criteria": dict(case_input["options"])}}
    if strict:
        state = {"context": context, "input": case_input["state"]} if context else case_input["state"]
        body = {"state": state, "questions": questions}
    else:
        body = {"state": case_input["state"], "questions": questions}
        if context:
            body["context"] = context
        if think:
            body["think"] = think
    if model:
        body["model"] = model
    if case_input.get("images"):
        if strict:
            raise ValueError("the published System One shape takes text/JSON state only; no images")
        body["images"] = [{"id": i["id"], "data": i["data"]} for i in case_input["images"]]
    return body


def parse_typed(payload: dict) -> Reply:
    answer = (payload.get("answers") or {}).get(QUESTION_ID)
    if not isinstance(answer, dict) or answer.get("type") != "choice" or not isinstance(answer.get("choice"), str):
        return Reply(None, False, payload.get("model"), None, "no choice answer")
    confidence = answer.get("confidence", (answer.get("_read") or {}).get("confidence"))
    timing = payload.get("timing") or {}
    return Reply(answer["choice"], True, payload.get("model"),
                 float(confidence) if isinstance(confidence, (int, float)) else None, "",
                 {"wall_ms": timing.get("wall_ms"), "thought": bool(payload.get("thought")),
                  "prefix_reused_tokens": (payload.get("cache") or {}).get("prefix_reused_tokens")})


class QwenAdapter(Adapter):
    provider = "qwen_local"

    def __init__(self, url: str = "http://127.0.0.1:8080", think: str = "never", *, transport=None, **_):
        super().__init__()
        if think not in ("never", "auto", "always"):
            raise ValueError("think must be never, auto or always")
        self.url, self.think = url.rstrip("/"), think
        self.model = "structured-reads"
        self.condition = f"text_think_{think}"
        self.backend: str | None = None
        self._http = hooked_client(self._stamp, timeout=httpx.Timeout(30.0), transport=transport)

    async def _decide(self, case_input: dict, stamp: Stamp) -> Reply:
        body = json.dumps(typed_request(case_input, context=CONTEXT, think=self.think, model=None),
                          ensure_ascii=False).encode("utf-8")
        response = await self._http.post(self.url + "/v1/systemone", content=body,
                                         headers={"content-type": "application/json"})
        if response.status_code != 200:
            raise httpx.HTTPStatusError(f"HTTP {response.status_code}: {response.text[:120]}",
                                        request=response.request, response=response)
        reply = parse_typed(response.json())
        reply.resolved_model = self.backend or reply.resolved_model
        return reply

    async def probe(self) -> dict:
        out = {"provider": self.provider, "model": self.model, "url": self.url, "think": self.think}
        try:
            health = (await self._http.get(self.url + "/healthz", timeout=3.0)).json()
        except (httpx.HTTPError, ValueError) as exc:
            return out | {"availability": "BLOCKED", "reason": f"service unreachable: {type(exc).__name__}"}
        backend = health.get("backend")
        self.backend = PurePath(str(backend)).name if backend else None
        out |= {"availability": "AVAILABLE" if health.get("status") == "ok" else "BLOCKED",
                "resolved_model": self.backend, "backend_path": backend,
                "floor": health.get("floor"), "think_tokens": health.get("think_tokens")}
        if out["availability"] != "AVAILABLE":
            return out
        from . import synthetic_probe
        probe = await synthetic_probe(self)
        return out | {k: v for k, v in probe.items() if k != "resolved_model"} | {
            "availability": probe["availability"]}

    def settings(self) -> dict:
        return {"url": self.url, "think": self.think, "backend": self.backend}

    async def aclose(self) -> None:
        await self._http.aclose()
