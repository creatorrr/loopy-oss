"""Blinded, order-balanced style recognition from measured simulator motion."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from loopy.perception.loopy_model import draw_loopy

from .personas import PROFILES

PAIRS = (
    ("toddler", "goth"),
    ("military", "california-teen"),
    ("good-guy", "sulking"),
    ("astromech", "princess"),
)


def filmstrip(trace, start):
    # Every image has the same camera, dimensions, sample count and exposure times.
    frames = []
    for tick in range(start, start + 144, 12):
        frame = np.full((186, 186, 3), 38, np.uint8)
        draw_loopy(frame, trace[np.clip(tick, 0, len(trace) - 1)])
        frames.append(frame)
    strip = np.vstack([np.hstack(frames[i : i + 4]) for i in range(0, 12, 4)])
    ok, encoded = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("filmstrip encoder failed")
    return encoded.tobytes()


def judge(client, model, images, direction):
    content = [
        dict(
            type="input_text",
            text=(
                "Two time series show the same tabletop robot hearing a person begin to speak. "
                "Each series contains twelve frames, read left to right and then top to bottom, "
                "240 ms apart. The viewpoint and scale stay fixed. Which performance better "
                "expresses this requested physical style? "
                + direction
                + " Attend to the actual movement and sequencing of the antennas, head, and torso. "
                "Choose tie if the evidence is indistinguishable. Give one concrete observation."
            ),
        )
    ]
    for tag, img in zip(("A", "B"), images, strict=True):
        content.extend(
            [
                dict(type="input_text", text=tag),
                dict(
                    type="input_image",
                    detail="high",
                    image_url="data:image/jpeg;base64,"
                    + base64.b64encode(img).decode(),
                ),
            ]
        )
    schema = dict(
        type="object",
        additionalProperties=False,
        required=["choice", "observation"],
        properties=dict(
            choice=dict(type="string", enum=["A", "B", "tie"]),
            observation=dict(type="string"),
        ),
    )
    reply = client.responses.create(
        model=model,
        input=[dict(role="user", content=content)],
        text={
            "format": dict(
                type="json_schema", name="style_choice", strict=True, schema=schema
            )
        },
        reasoning={"effort": "low"},
        max_output_tokens=1600,
        store=False,
    )
    result = json.loads(reply.output_text)
    return dict(**result, model=reply.model, usage=reply.usage.model_dump())


def run(args):
    from dotenv import dotenv_values
    from openai import OpenAI

    from loopy.paths import CHECKOUT_ROOT

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY")
        or dotenv_values(CHECKOUT_ROOT / ".env").get("OPENAI_API_KEY"),
        max_retries=2,
        timeout=60,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.corpus / args.split
    images = {}
    for profile in PROFILES:
        key = f"{args.group:03d}-0-{profile}-v-high-a-low"
        folder = root / key
        cue = json.loads((folder / "teacher.json").read_bytes())["audio"][0]
        if cue["role"] != "room":
            raise ValueError("expected the same room-speaker cue for all styles")
        path = args.traces / f"{key}.npy" if args.traces else folder / "measured.npy"
        images[profile] = filmstrip(np.load(path), cue["at"] - 12)
    rows = []
    for first, second in PAIRS:
        for target in (first, second):
            for order in ((first, second), (second, first)):
                rows.append((target, order, False))
        # Identical pairs expose order bias and confident invention.
        rows.append((first, (first, first), True))
    reports = []
    for target, order, identical in rows:
        prompt = PROFILES[target].direction
        imgs = [images[p] for p in order]
        digest = hashlib.sha256(
            b"\0".join([args.model.encode(), prompt.encode(), *imgs])
        ).hexdigest()
        path = args.out / (digest + ".json")
        if not path.exists():
            answer = judge(client, args.model, imgs, prompt)
            partial = path.with_suffix(".partial")
            partial.write_text(json.dumps(answer, indent=2))
            partial.replace(path)
        answer = json.loads(path.read_bytes())
        expected = "tie" if identical else ("A" if order[0] == target else "B")
        reports.append(
            dict(
                target=target,
                order=order,
                identical=identical,
                expected=expected,
                correct=answer["choice"] == expected,
                receipt=path.name,
                **answer,
            )
        )
        print(len(reports), len(rows), flush=True)
    rated = [r for r in reports if not r["identical"]]
    by_target = {
        target: all(r["correct"] for r in rated if r["target"] == target)
        for target in PROFILES
    }
    summary = dict(
        correct=sum(r["correct"] for r in rated),
        comparisons=len(rated),
        order_consistent_correct=by_target,
        identical_ties=sum(r["correct"] for r in reports if r["identical"]),
        identical_pairs=len(reports) - len(rated),
        split=args.split,
        group=args.group,
        input_tokens=sum(r["usage"]["input_tokens"] for r in reports),
        output_tokens=sum(r["usage"]["output_tokens"] for r in reports),
    )
    (args.out / "summary.json").write_text(
        json.dumps(dict(summary=summary, rows=reports), indent=2)
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--split", choices=("train", "validation", "test"), default="validation"
    )
    p.add_argument("--group", type=int, default=6)
    p.add_argument("--traces", type=Path)
    p.add_argument("--model", default="gpt-5.4")
    run(p.parse_args())
