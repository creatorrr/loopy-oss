"""Jev-compatible System One endpoint over ar_read.ARReader (a llama-server model).

    ./run_service.sh                       # llama-server + this API, Distill Q6_K candidate
    python server_ar.py --port 8080        # the API alone, llama-server already up

POST /v1/systemone  {state, model, questions}  ->  {model, answers, usage}
GET  /v1/models
GET  /healthz

Default policy: read with no thought; if any answer's confidence is under
``--floor``, let the model think for ``--think`` tokens (seeded, see
ar_read.THINK_SEED) and read again. Extensions a request may carry:

    context      extra instructions placed in the system prompt
    image        one base64 image the questions are about (server needs --mmproj)
    think        "auto" (default), "never", "always"
    think_tokens override the thought budget for this request
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import threading
from typing import Any, Literal

import httpx
from ar_read import THINK_SEED, ARReader
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from read_budget import ReadBudget, ReadExpired
from server import MODEL_NAMES, jev_answer
from structured_read import SchemaError


class ReadImage(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")
    data: str = Field(min_length=1, max_length=2800000)


class SystemOneRequest(BaseModel):
    state: Any
    questions: dict[str, dict]
    model: str = "openjev-latest"
    context: str | None = None
    image: str | None = Field(default=None, max_length=2800000)
    images: list[ReadImage] | None = Field(default=None, min_length=1, max_length=16)
    think: Literal["auto", "never", "always"] = "auto"
    think_tokens: int | None = Field(default=None, ge=1, le=512)
    seed: int | None = None


def create_app(reader: ARReader, floor: float = 0.7, think_tokens: int = 25, think_seed: str = THINK_SEED) -> FastAPI:
    app = FastAPI(title="structured reads on a llama-server model")
    admission = threading.BoundedSemaphore(4)
    lanes = {name: threading.BoundedSemaphore(1) for name in ('behavior', 'identity')}
    stats = {'active': 0, 'expired': 0, 'busy': 0}
    app.state.read_stats = stats

    @app.get("/healthz")
    def healthz():
        try:
            ok = reader.http.get("/health").json().get("status") == "ok"
        except httpx.HTTPError:
            ok = False
        if not ok:
            raise HTTPException(503, detail="llama-server is not ready")
        return {"status": "ok", "backend": reader.model_path, "floor": floor,
                "think_tokens": think_tokens, "n_probs": reader.n_probs, "reads": dict(stats)}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "local"} for m in MODEL_NAMES]}

    def evaluate(req: SystemOneRequest, lifetime: ReadBudget, lane):
        budget = req.think_tokens or think_tokens
        kw = {"context": req.context, "seed": req.seed, "budget": lifetime}
        try:
            lifetime.check()
            if req.image is not None and req.images is not None:
                raise ValueError("Use image or ordered images, not both")
            if req.images is not None:
                if len({image.id for image in req.images}) != len(req.images):
                    raise ValueError("Image IDs must be unique")
                if sum(len(image.data) for image in req.images) > 16000000:
                    raise ValueError("Image payload exceeds the aggregate bound")
                kw["images"] = [(image.id, base64.b64decode(image.data, validate=True)) for image in req.images]
                if any(not data for _, data in kw["images"]):
                    raise ValueError("Images must be nonempty")
            if req.image is not None:
                kw["image"] = base64.b64decode(req.image, validate=True)
            # No lock: the reader hands each request its own llama-server slot.
            if req.think == "always":
                r = reader.read(req.state, req.questions, think_budget=budget, think_prefix=think_seed, **kw)
                r["escalated"] = list(r["answers"])
            else:
                r = reader.read_auto(req.state, req.questions, floor=floor,
                                     think_budget=0 if req.think == "never" else budget, think_prefix=think_seed, **kw)
        except ReadExpired:
            stats['expired'] += 1
            raise HTTPException(504, detail="Local read expired") from None
        except SchemaError as e:
            raise HTTPException(422, detail=[{"loc": ["body", "questions"], "msg": str(e), "type": "value_error"}]) from e
        except ValueError as e:  # bad base64
            raise HTTPException(422, detail=[{"loc": ["body", "image"], "msg": str(e), "type": "value_error"}]) from e
        except httpx.HTTPError as e:
            raise HTTPException(502, detail="Local model service unavailable") from e
        finally:
            stats['active'] -= 1
            if lane is not None:
                lane.release()
            admission.release()
        log, think = r["log"], r.get("think")
        answers = {}
        for qid, a in r["answers"].items():
            answers[qid] = jev_answer(a)
            answers[qid]["_read"].update({k: a[k] for k in ("label_mass", "floored", "argmax_is_label") if k in a})
            answers[qid]["_read"]["confidence"] = a["confidence"]  # a noul has no confidence field on the wire
        return {
            "model": "openjev-0.1",
            "answers": answers,
            "usage": {"input_tokens": log["prompt_tokens"], "output_tokens": (think or {}).get("tokens") or 0},
            "timing": {"wall_ms": round(log["wall_ms"], 1), "question_ms": [round(x, 1) for x in log["forward_ms"]],
                       "think_ms": round(think["ms"], 1) if think else 0.0},
            "cache": {"prefix_reused_tokens": log.get("prefix_reused_tokens", 0),
                      "tokens_cached": log.get("tokens_cached", []),
                      "slot_was_primed": log.get("slot_was_primed", False)},
            "thought": {"escalated_by": r["escalated"], "text": think["text"]} if think else None,
        }

    @app.post("/v1/systemone")
    async def systemone(req: SystemOneRequest, request: Request):
        if req.model not in MODEL_NAMES:
            raise HTTPException(404, detail={"error_type": "model_not_found", "message": f"unknown model {req.model!r}"})
        try:
            seconds = float(request.headers.get('x-loopy-read-timeout-ms', '600000')) / 1000
        except ValueError:
            raise HTTPException(400, detail='Invalid read deadline') from None
        if not 0 < seconds <= 600:
            raise HTTPException(400, detail='Invalid read deadline')
        lane = lanes.get(request.headers.get('x-loopy-read-lane', ''))
        if lane is not None and not lane.acquire(blocking=False):
            stats['busy'] += 1
            raise HTTPException(429, detail='Previous local read is still finishing', headers={'Retry-After': '1'})
        if not admission.acquire(blocking=False):
            if lane is not None:
                lane.release()
            stats['busy'] += 1
            raise HTTPException(429, detail='Local read capacity exhausted', headers={'Retry-After': '1'})
        stats['active'] += 1
        lifetime = ReadBudget(seconds)
        work = asyncio.create_task(asyncio.to_thread(evaluate, req, lifetime, lane))
        try:
            while not work.done():
                if await request.is_disconnected():
                    lifetime.cancel()
                await asyncio.wait({work}, timeout=.025)
            return work.result()
        except asyncio.CancelledError:
            lifetime.cancel()
            # The worker retains admission and its slot until the actual
            # forward returns. Never admit replacement work into that slot.
            work.add_done_callback(lambda task: None if task.cancelled() else task.exception())
            raise

    return app


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--llama-url", default="http://127.0.0.1:8090")
    ap.add_argument("--floor", type=float, default=0.7, help="confidence under which a request gets a thought")
    ap.add_argument("--think", type=int, default=25, help="thought budget in tokens; 0 never thinks")
    ap.add_argument("--think-seed", default=THINK_SEED, help="text the thought starts from; '' for a free thought (MiMo 9B wants that with --think 256)")
    ap.add_argument("--n-probs", type=int, default=64, help="top logprobs per read; use 512 to reproduce earlier baselines")
    a = ap.parse_args()
    if a.n_probs < 1:
        ap.error("--n-probs must be positive")
    uvicorn.run(create_app(ARReader(a.llama_url, n_probs=a.n_probs), floor=a.floor, think_tokens=a.think, think_seed=a.think_seed), host=a.host, port=a.port)
