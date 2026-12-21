"""Jev-compatible System One endpoint over structured_read.Reader.

    python server.py --port 8080            # loads the model (about five minutes)
    create_app(reader)                       # reuse a model that is already loaded

POST /v1/systemone  {state, model, questions}  ->  {model, answers, usage}
GET  /v1/models

Extension: "samples": N (1-32) replaces the automatic re-reads with N reads.
Reads run one at a time; the GPU is the bottleneck and a lock keeps the
resident model's config untouched between requests.
"""

from __future__ import annotations

import argparse
import threading
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import structured_read

MODEL_NAMES = ["openjev-0.1", "openjev-latest", "jev-latest", "jev-preview"]


class SystemOneRequest(BaseModel):
    state: Any
    questions: dict[str, dict]
    model: str = "openjev-latest"
    samples: int | None = Field(default=None, ge=1, le=32)
    seed: int | None = None


def jev_answer(ans: dict) -> dict:
    """The Jev wire shape, as typesafe-sdk 0.7.0 validates it: every answer
    carries its `type`, and a score's `legend` and `probabilities` are keyed by
    level index. The read's own diagnostics ride along under `_read`."""
    diag = {k: ans[k] for k in ("reads", "stderr", "agreement", "h1", "label_mass")}
    if "noul" in ans:
        return {"type": "noul", "noul": float(ans["noul"]), "_read": diag}
    if "choice" in ans:
        return {"type": "choice", "choice": ans["choice"], "confidence": float(ans["confidence"]),
                "probabilities": {k: float(v) for k, v in ans["probabilities"].items()}, "_read": diag}
    levels = ans["legend"]
    return {"type": "score", "score": float(ans["score"]), "confidence": float(ans["confidence"]),
            "legend": {str(i): name for i, name in enumerate(levels)},
            "probabilities": {str(i): float(ans["probabilities"][name]) for i, name in enumerate(levels)}, "_read": diag}


def create_app(reader: structured_read.Reader) -> FastAPI:
    app = FastAPI(title="structured reads on DiffusionGemma")
    lock = threading.Lock()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "local"} for m in MODEL_NAMES]}

    @app.post("/v1/systemone")
    def systemone(req: SystemOneRequest):
        if req.model not in MODEL_NAMES:
            raise HTTPException(404, detail={"error_type": "model_not_found", "message": f"unknown model {req.model!r}"})
        kw = {"seed": req.seed}
        if req.samples is not None:
            kw.update(max_reads=req.samples, gate=-1.0)
        try:
            with lock:
                r = reader.read(req.state, req.questions, **kw)
        except structured_read.SchemaError as e:
            raise HTTPException(422, detail=[{"loc": ["body", "questions"], "msg": str(e), "type": "value_error"}])
        log = r["log"]
        return {
            "model": "openjev-0.1",
            "answers": {qid: jev_answer(a) for qid, a in r["answers"].items()},
            "usage": {"input_tokens": log["prompt_tokens"] * log["reads"], "output_tokens": 0},
            "timing": {"wall_ms": round(log["wall_ms"], 1), "prefill_ms": round(log["prefill_ms"], 1),
                       "forward_ms": [round(x, 1) for x in log["forward_ms"]], "reads": log["reads"]},
        }

    return app


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    uvicorn.run(create_app(structured_read.Reader()), host=args.host, port=args.port)
