#!/usr/bin/env python3
"""Synthetic ordered-image protocol/cache/contention probe; no human images.

Colored cards test image ordering and label selection, never face accuracy.
Run after the held-out text benchmark, since timed-out GPU work can linger.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from loopy.behavior.behavior import ReadsClient  # noqa: E402
from tools.evaluation.loopy_behavior_eval import MODELS  # noqa: E402

QUESTIONS = {"match": {"type": "choice", "instructions":
    "Which labeled reference card has the same background color as QUERY? Compare the images.",
    "criteria": ["red-reference", "blue-reference", "neither"]}}


def card(ident, bgr):
    pixels = np.full((128, 128, 3), bgr, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", pixels)
    assert ok
    return {"id": ident, "data": base64.b64encode(encoded).decode()}


async def main(args):
    images = [card("red-reference", (0, 0, 220)), card("blue-reference", (220, 0, 0)), card("QUERY", (0, 0, 220))]
    visual, text = ReadsClient(args.url, timeout=20), ReadsClient(args.url, timeout=1.5)
    try:
        health = (await visual.http.get("/healthz")).json()
        if MODELS[args.model] not in health.get("backend", ""):
            raise ValueError("Loaded backend does not match --model")

        async def image_read(ordered):
            start = time.monotonic()
            result = await visual.ask({"query": "QUERY"}, QUESTIONS, context="Compare only the supplied colored cards.", images=ordered)
            elapsed = time.monotonic()-start
            answer = result.get("answers", {}).get("match", {}) if result else {}
            return {"available": result is not None, "elapsed_s": elapsed,
                    "within_identity_budget": elapsed <= 5 and result is not None,
                    "correct": answer.get("choice") == "red-reference", "answer": answer,
                    "cache": result.get("cache") if result else None}

        async def text_read():
            start = time.monotonic()
            result = await text.ask({"role": "user", "text": "Loopy, what is that?", "holding": False, "provisional": False})
            return {"available": result is not None, "elapsed_s": time.monotonic()-start}

        rows = {}
        for label, ordered in (("first", images), ("repeated", images), ("shuffled", [images[1], images[0], images[2]])):
            rows[label] = await image_read(ordered)
            await asyncio.sleep(.5)
        image_result, text_result = await asyncio.gather(image_read(images), text_read())
        rows["contention"] = {"image": image_result, "text": text_result}
        report = {"evidence": "synthetic_color_card_protocol_only", "face_accuracy_measured": False,
                  "hardware_tested": False, "model": args.model, "health": health, "rows": rows}
        args.output.write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps({k: v for k, v in report.items() if k != "health"}, indent=2))
    finally:
        await visual.close()
        await text.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
