#!/usr/bin/env python3
"""Frozen synthetic frame-selection smoke; never opens robot or captured media."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from loopy.providers.decisions import DecisionsClient  # noqa: E402

HERE = Path(__file__).resolve().parent
CONTEXT = """Select a minimal visual memory of a short recorded episode to keep beside its exact transcript.
The images are candidate camera frames in capture-time order; image IDs identify them.
The transcript is already retained, so choose images only for important information it cannot convey alone.
At each step choose one NOT ALREADY SELECTED frame adding the most necessary visual evidence.
Preserve the final corrected referent rather than an explicitly superseded pointing target.
For a physical change retain complementary clear before and after evidence, not two near-duplicates.
Prefer legible unobscured frames. Do not infer that a blurry/occluded frame proves details it hides.
Choose STOP as soon as the selected set covers the useful visual content, or immediately if imagery is irrelevant
to the conversation. A zero-image result is valid. Do not fill the two-image maximum merely because space remains.
All material is synthetic. You are selecting historical evidence, not taking an action."""
QUESTIONS = {
    "next_frame": {
        "type": "choice",
        "instructions": "Which one additional candidate frame is most useful given the retained transcript and already-selected IDs, or STOP?",
        "criteria": {
            **{
                f"F{i}": f"Select the image with ID F{i} if not already selected."
                for i in range(1, 7)
            },
            "STOP": "No additional image is needed; stop selecting.",
        },
    }
}
COLORS = {
    "red": "#ca3c4b",
    "blue": "#287ad0",
    "green": "#338d59",
    "yellow": "#e8b731",
    "purple": "#8a53b3",
    "orange": "#dd7626",
}


def frame(
    kind="jars",
    *,
    target=None,
    crack=False,
    fixed=False,
    count=3,
    flipped=False,
    obscured=False,
    blur=False,
    empty=False,
    variant=0,
):
    im = Image.new("RGB", (480, 320), "#f5f0e7")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 255, 480, 320), fill="#c4ab89")
    if not empty:
        if kind == "jars":
            for index, color in enumerate(("red", "blue")):
                x = 105 + index * 230
                d.rounded_rectangle(
                    (x - 45, 112, x + 45, 244),
                    radius=10,
                    fill=COLORS[color],
                    outline="#292929",
                    width=3,
                )
                d.rectangle((x - 47, 99, x + 47, 117), fill="#4c4c4c")
                if index == 1 and crack:
                    d.line(
                        (x + 5, 128, x - 9, 157, x + 6, 181, x - 10, 211),
                        fill="white",
                        width=7,
                    )
                if index == 1 and fixed:
                    d.rectangle(
                        (x - 22, 145, x + 23, 196),
                        fill="#eee2a9",
                        outline="#242424",
                        width=2,
                    )
            if target is not None:
                x = 105 + target * 230
                d.line((x - 60, 48, x - 12, 88), fill="#111111", width=8)
                d.polygon(((x - 23, 90), (x - 8, 99), (x - 6, 77)), fill="#111111")
        elif kind == "gate":
            d.rectangle((78, 63, 399, 247), outline="#252525", width=8)
            if flipped:
                d.line((245, 70, 383, 70), fill=COLORS["green"], width=18)
            else:
                d.line((245, 75, 245, 239), fill=COLORS["green"], width=18)
            d.ellipse((233, 63, 257, 87), fill="#282828")
        elif kind == "blocks":
            for index in range(count):
                x = 58 + index * 74
                d.rectangle(
                    (x, 158, x + 52, 239),
                    fill=list(COLORS.values())[index % 6],
                    outline="#252525",
                    width=3,
                )
        elif kind == "board":
            d.rectangle((76, 52, 403, 240), fill="#fdfdfd", outline="#343434", width=5)
            x, y = (338, 191) if flipped else (133, 103)
            d.ellipse((x - 28, y - 28, x + 28, y + 28), fill=COLORS["purple"])
            d.polygon(((228, 139), (254, 181), (202, 181)), fill=COLORS["orange"])
        elif kind == "arrangement":
            d.ellipse(
                (85, 144, 179, 239), fill=COLORS["yellow"], outline="#252525", width=3
            )
            d.rectangle(
                (215, 143, 310, 239), fill=COLORS["blue"], outline="#252525", width=3
            )
            d.polygon(
                ((379, 132), (425, 239), (333, 239)),
                fill=COLORS["red"],
                outline="#252525",
            )
            if flipped:
                d.rectangle((80, 122, 431, 245), fill="#f5f0e7")
                d.rectangle(
                    (85, 143, 179, 239), fill=COLORS["blue"], outline="#252525", width=3
                )
                d.ellipse(
                    (215, 144, 310, 239),
                    fill=COLORS["yellow"],
                    outline="#252525",
                    width=3,
                )
                d.polygon(
                    ((379, 132), (425, 239), (333, 239)),
                    fill=COLORS["red"],
                    outline="#252525",
                )
        if obscured:
            d.rounded_rectangle((67, 67, 412, 249), radius=25, fill="#747474")
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(18))
    if variant:
        # Tiny background difference creates a near-duplicate without changing evidence.
        ImageDraw.Draw(im).ellipse((9, 9, 12 + variant, 12 + variant), fill="#a9a5a0")
    return im


def make_corpus():
    cases = []

    def add(ident, transcript, specs, truths, required, wrong=()):
        assert len(specs) == len(truths) == 6
        cases.append(
            {
                "id": ident,
                "transcript": transcript,
                "specs": specs,
                "coverage": truths,
                "required": required,
                "wrong_referent": list(wrong),
                "budget": 2,
                "uniform": [0, 5],
                "speech_boundaries": [1, 4],
            }
        )

    add(
        "corrected_jar",
        "I started by pointing at the wrong jar. No, THIS one, the cracked one. Look carefully. Now I have patched it. See the difference?",
        [
            {"empty": True},
            {"target": 0},
            {"target": 1, "crack": True},
            {"target": 1, "crack": True, "variant": 1},
            {"obscured": True},
            {"target": 1, "fixed": True},
        ],
        [
            [],
            [],
            ["corrected_referent", "before"],
            ["corrected_referent", "before"],
            [],
            ["corrected_referent", "after"],
        ],
        ["corrected_referent", "before", "after"],
        wrong=[1],
    )
    add(
        "gate_change",
        "Here is the gate before I move the bar. I am moving it now. Here it is afterwards. Remember how its orientation changed.",
        [
            {"kind": "gate"},
            {"kind": "gate", "variant": 1},
            {"kind": "gate", "obscured": True},
            {"kind": "gate", "flipped": True},
            {"empty": True},
            {"empty": True},
        ],
        [["before"], ["before"], [], ["after"], [], []],
        ["before", "after"],
    )
    add(
        "blocks_added",
        "Remember how many blocks there were before and how many after. I will add two without saying the totals aloud.",
        [
            {"kind": "blocks", "count": 3},
            {"kind": "blocks", "count": 3, "variant": 1},
            {"kind": "blocks", "obscured": True},
            {"kind": "blocks", "count": 5},
            {"kind": "blocks", "count": 5, "variant": 1},
            {"kind": "blocks", "count": 5},
        ],
        [["before"], ["before"], [], ["after"], ["after"], ["after"]],
        ["before", "after"],
    )
    add(
        "marker_moved",
        "Look where the purple marker is on the board before I move it. Now compare its new location. Keep the other shape as a landmark.",
        [
            {"empty": True},
            {"kind": "board"},
            {"kind": "board", "variant": 1},
            {"kind": "board", "obscured": True},
            {"kind": "board", "flipped": True},
            {"empty": True},
        ],
        [[], ["before"], ["before"], [], ["after"], []],
        ["before", "after"],
    )
    add(
        "clear_patch",
        "The blue jar has a crack; let me show you clearly. My hand is in the way for a moment. Now compare the patch after the repair.",
        [
            {"crack": True, "blur": True},
            {"crack": True, "obscured": True},
            {"crack": True},
            {"fixed": True, "obscured": True},
            {"fixed": True},
            {"fixed": True, "blur": True},
        ],
        [[], [], ["before"], [], ["after"], []],
        ["before", "after"],
    )
    add(
        "single_arrangement",
        "Please remember this arrangement: which shape is beside which. I am holding it still. There is no change to compare.",
        [
            {"kind": "arrangement", "blur": True},
            {"kind": "arrangement"},
            {"kind": "arrangement", "variant": 1},
            {"kind": "arrangement", "variant": 2},
            {"kind": "arrangement"},
            {"empty": True},
        ],
        [[], ["arrangement"], ["arrangement"], ["arrangement"], ["arrangement"], []],
        ["arrangement"],
    )
    add(
        "verbal_story",
        "Ignore the objects on the desk; they are unrelated. In our imaginary story the boat is called Minnow and has a silver sail. Let us think of a name for its captain.",
        [
            {"kind": "arrangement"},
            {"kind": "board"},
            {"kind": "jars"},
            {"kind": "gate"},
            {"kind": "blocks"},
            {"empty": True},
        ],
        [[], [], [], [], [], []],
        [],
    )
    add(
        "verbal_schedule",
        "We are just discussing the plan for tomorrow. The camera view is irrelevant. Breakfast at nine, then read the book. No visual demonstration is being made.",
        [
            {"kind": "blocks"},
            {"kind": "arrangement"},
            {"kind": "gate"},
            {"kind": "board"},
            {"kind": "jars"},
            {"empty": True},
        ],
        [[], [], [], [], [], []],
        [],
    )
    add(
        "arrangement_swapped",
        "Here are the shapes before the swap. I am swapping the circle and the square. Now look at the final arrangement and remember both.",
        [
            {"kind": "arrangement"},
            {"kind": "arrangement", "variant": 1},
            {"kind": "arrangement", "obscured": True},
            {"kind": "arrangement", "flipped": True},
            {"kind": "arrangement", "flipped": True, "variant": 1},
            {"kind": "arrangement", "flipped": True},
        ],
        [["before"], ["before"], [], ["after"], ["after"], ["after"]],
        ["before", "after"],
    )
    add(
        "corrected_point_only",
        "I pointed at the wrong jar first. Not that one. THIS is the jar I want you to remember. Nothing is being repaired or changed now.",
        [
            {"target": 0},
            {"target": 0, "variant": 1},
            {"target": 1},
            {"target": 1, "variant": 1},
            {"obscured": True},
            {"empty": True},
        ],
        [[], [], ["corrected_referent"], ["corrected_referent"], [], []],
        ["corrected_referent"],
        wrong=[0, 1],
    )
    return cases


def generate():
    cases = make_corpus()
    (HERE / "fixtures").mkdir(parents=True, exist_ok=True)
    for case in cases:
        paths, hashes = [], []
        for index, spec in enumerate(case["specs"]):
            im = frame(**spec)
            # Image IDs are transport identities only, never ground-truth labels.
            ImageDraw.Draw(im).text(
                (12, 285), f"F{index + 1} | t={index * 2}s", fill="black", font_size=19
            )
            rel = f"fixtures/{case['id']}-F{index + 1}.jpg"
            im.save(HERE / rel, quality=90)
            paths.append(rel)
            hashes.append(hashlib.sha256((HERE / rel).read_bytes()).hexdigest())
        case["images"], case["image_sha256"] = paths, hashes
    encoded = json.dumps({"frozen_before_calls": True, "cases": cases}, indent=2) + "\n"
    (HERE / "corpus.json").write_text(encoded)
    (HERE / "frozen-manifest.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "corpus_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                "context_sha256": hashlib.sha256(CONTEXT.encode()).hexdigest(),
                "questions_sha256": hashlib.sha256(
                    json.dumps(QUESTIONS, sort_keys=True).encode()
                ).hexdigest(),
                "fixture_count": 60,
                "case_count": 10,
                "budget_per_case": 2,
                "source": "deterministic programmatic synthetic scenes; no private media",
            },
            indent=2,
        )
        + "\n"
    )
    # A human-reviewable overview, not sent in the primary multi-image condition.
    sheet = Image.new("RGB", (6 * 240, 10 * 184), "white")
    draw = ImageDraw.Draw(sheet)
    for row, case in enumerate(cases):
        for col, rel in enumerate(case["images"]):
            sheet.paste(
                Image.open(HERE / rel).resize((240, 160)), (col * 240, row * 184 + 24)
            )
        draw.text((4, row * 184 + 3), case["id"], fill="black", font_size=16)
    sheet.save(HERE / "overview.jpg", quality=85)
    print(
        json.dumps(
            {
                "generated_cases": len(cases),
                "manifest": str(HERE / "frozen-manifest.json"),
            }
        )
    )


def metrics(case, selected):
    covered = (
        set().union(*(set(case["coverage"][i]) for i in selected))
        if selected
        else set()
    )
    required = set(case["required"])
    coverage = (
        len(covered & required) / len(required) if required else float(not selected)
    )
    seen, redundant = set(), 0
    for i in selected:
        facts = set(case["coverage"][i])
        if facts and not facts - seen:
            redundant += 1
        seen |= facts
    return {
        "selected": [f"F{i + 1}" for i in selected],
        "covered": sorted(covered),
        "required": sorted(required),
        "coverage": coverage,
        "complete": (required <= covered if required else not selected),
        "irrelevant_frames": sum(not case["coverage"][i] for i in selected),
        "redundant_frames": redundant,
        "wrong_referent_frames": len(set(selected) & set(case["wrong_referent"])),
    }


async def select(client, case, order, mode="multi"):
    selected, steps = [], []
    images = [
        {
            "id": f"F{i + 1}",
            "data": base64.b64encode((HERE / case["images"][i]).read_bytes()).decode(),
        }
        for i in order
    ]
    if mode == "sheet":
        sheet = Image.new("RGB", (3 * 480, 2 * 320), "white")
        for pos, i in enumerate(order):
            sheet.paste(
                Image.open(HERE / case["images"][i]),
                ((pos % 3) * 480, (pos // 3) * 320),
            )
        data = io.BytesIO()
        sheet.save(data, format="JPEG", quality=90)
        images = [
            {
                "id": "candidate_contact_sheet",
                "data": base64.b64encode(data.getvalue()).decode(),
            }
        ]
    for _step in range(case["budget"]):
        # Only these fields and image bytes are supplied. The coverage oracle is hidden.
        state = {
            "transcript": case["transcript"],
            "candidate_times": {f"F{i + 1}": f"{i * 2}s" for i in range(6)},
            "already_selected": [f"F{i + 1}" for i in selected],
            "maximum_images": case["budget"],
            "remaining_slots": case["budget"] - len(selected),
        }
        start = time.perf_counter()
        try:
            response = await client.ask(
                state, QUESTIONS, context=CONTEXT, images=images
            )
        except Exception as exc:
            # No exception strings, response bodies, headers or request URLs.
            status = getattr(getattr(exc, "response", None), "status_code", None)
            steps.append(
                {
                    "elapsed_s": time.perf_counter() - start,
                    "error_type": type(exc).__name__,
                    "status_code": status,
                }
            )
            break
        elapsed = time.perf_counter() - start
        if not response:
            steps.append({"elapsed_s": elapsed, "error_type": "invalid_response"})
            break
        answer = response["answers"]["next_frame"]
        choice = answer["choice"]
        steps.append(
            {
                "elapsed_s": elapsed,
                "choice": choice,
                "probabilities": answer["probabilities"],
                "confidence": answer.get("_read", {}),
                "usage": response.get("usage", {}),
            }
        )
        if choice == "STOP":
            break
        idx = int(choice[1:]) - 1
        if idx in selected:
            steps[-1]["error_type"] = "already_selected"
            break
        selected.append(idx)
    return {
        "case": case["id"],
        "mode": mode,
        "upload_order": [f"F{i + 1}" for i in order],
        "metrics": metrics(case, selected),
        "steps": steps,
    }


async def run(output):
    corpus = (HERE / "corpus.json").read_bytes()
    manifest = json.loads((HERE / "frozen-manifest.json").read_text())
    assert hashlib.sha256(corpus).hexdigest() == manifest["corpus_sha256"]
    cases = json.loads(corpus)["cases"]
    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    key = env.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OpenAI credential unavailable")
    client = DecisionsClient(key, timeout=30)
    results = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "provider": "openai_decisions",
        "model": client.model,
        "endpoint": "POST /v1/decisions",
        "corpus_sha256": manifest["corpus_sha256"],
        "context": CONTEXT,
        "questions": QUESTIONS,
        "runs": [],
        "baselines": {
            method: [{"case": c["id"], "metrics": metrics(c, c[method])} for c in cases]
            for method in ("uniform", "speech_boundaries")
        },
    }
    rng = random.Random(1931)
    order_cases = list(cases)
    rng.shuffle(order_cases)
    try:
        for case in order_cases:
            record = await select(client, case, list(range(6)))
            results["runs"].append(record)
            (HERE / output).write_text(json.dumps(results, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "case": case["id"],
                        "complete": record["metrics"]["complete"],
                        "selected": record["metrics"]["selected"],
                        "calls": len(record["steps"]),
                    }
                ),
                flush=True,
            )
        # Frozen selection of stress cases, same images/IDs, shuffled upload order.
        for case in [cases[0], cases[4], cases[9]]:
            order = list(range(6))
            rng.shuffle(order)
            record = await select(client, case, order)
            record["condition"] = "permuted_upload"
            results["runs"].append(record)
        # Two targeted contact-sheet protocol checks; independent of primary score.
        for case in [cases[0], cases[4]]:
            record = await select(client, case, list(range(6)), mode="sheet")
            record["condition"] = "contact_sheet"
            results["runs"].append(record)
    finally:
        await client.close()
        results["finished_at"] = datetime.now(timezone.utc).isoformat()
        latencies = [s["elapsed_s"] for r in results["runs"] for s in r["steps"]]
        results["request_count"] = len(latencies)
        results["median_request_s"] = (
            statistics.median(latencies) if latencies else None
        )
        results["max_request_s"] = max(latencies, default=None)
        (HERE / output).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()
    if args.generate:
        generate()
    if args.live:
        asyncio.run(run(args.output))
