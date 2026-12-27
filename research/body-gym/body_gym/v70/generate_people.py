"""Film fictional adults, pets and props on a flat green background, one reference still per performer."""

import argparse
import asyncio
import base64
import json
import os
import random
from pathlib import Path

import httpx

from . import ledger
from .contract import split_of

API = "https://generativelanguage.googleapis.com/v1beta/interactions"
VIDEO, IMAGE = "gemini-omni-1.2-flash", "gemini-3.1-flash-lite-image"
# USD per million output tokens, read from the pricing page on 2026-12-24.
VIDEO_USD, VIDEO_TOKENS_S, IMAGE_USD = 12.0, 5792, 0.034
GREEN = ("The whole background is one flat, evenly lit chroma green (#00B140) with no texture, shadow, "
         "furniture or horizon. No green on the subject and no green light spilling on them. ")
CAMERA = ("Locked camera at the height of a small desk robot's eyes, about 80 cm away. Realistic silent footage, "
          "one unbroken shot, no text, no camera movement. ")

AGES = ("in their twenties", "in their thirties", "in their forties", "in their fifties", "in their sixties", "in their seventies")
SKIN = ("very fair", "fair", "olive", "light brown", "medium brown", "dark brown", "very dark brown")
HAIR = ("short black hair", "long straight black hair", "curly brown hair", "a shaved head", "gray hair in a bun",
        "short red hair", "box braids", "wavy blond hair", "a neat hijab in dark blue", "a turban in maroon",
        "a messy bun", "thinning white hair", "locs tied back", "a bob with bangs")
WEAR = ("a mustard sweater", "a white T-shirt", "a black hoodie", "a red plaid shirt", "a navy blazer", "a striped shirt",
        "an orange raincoat", "a gray cardigan", "a denim jacket", "a patterned blouse", "a lab coat", "a pink sweatshirt")
EXTRA = ("", "", "", "round glasses", "a full beard", "a mustache", "headphones around the neck", "a baseball cap", "a big scarf", "a nose ring")
WHO = ("woman", "man", "person")

ACTIONS = {
    "listen": "listens quietly, blinking, shifting slightly, with hands down and out of the way",
    "wave": "after one still second raises one open hand beside the shoulder and waves hello three times, then lowers it",
    "wave_stop": "after one still second starts to raise a hand as if to wave, hesitates halfway, and lowers it again",
    "scratch": "after one still second raises a hand to the side of the head, scratches it, and lowers the hand",
    "reach": "after one still second reaches one hand forward toward the bottom of the frame as if picking up a mug, then draws it back",
    "pet": "leans in and slowly reaches one hand toward the camera as if to stroke a small animal's head, then withdraws it",
    "talk": "talks animatedly to someone just beside the camera, with small natural hand gestures",
    "laugh": "suddenly bursts out laughing, shoulders shaking, then calms down with a smile",
    "clap": "claps enthusiastically about eight times, then lowers both hands",
    "dance": "dances with big, joyful, exaggerated movements to unheard upbeat music, arms up, shoulders and head bouncing on a steady beat",
    "conduct": "conducts an invisible orchestra with one raised hand in steady, large four-beat patterns",
    "tilt": "keeps looking at the camera, tilts the head clearly to one side, holds, returns, then tilts to the other side",
    "lean": "slowly leans in close to the camera with curiosity until the face is large, holds, then leans back",
    "away": "looks down at a phone held low, ignoring the camera, then glances up briefly and looks down again",
    "startle": "is startled by a sudden loud noise to one side, flinches and turns the head toward it, then relaxes",
    "show": "lifts a small bright toy into view beside the face, wiggles it, moves it slowly sideways, and lowers it out of view",
    "drop": "holds a rubber ball, drops it by accident out of the bottom of the frame, and looks down after it with surprise",
    "sing": "sings along happily, mouth open, swaying slightly with eyes half closed",
}
PETS = {"tabby cat": ("walk", "sit"), "small brown dog": ("walk", "sit"), "white rabbit": ("sit",), "black cat": ("walk", "sit"), "parrot": ("sit",)}


def cast(count):
    people = []
    for i in range(count):
        r = random.Random(f"v70-person-{i}")
        extra = r.choice(EXTRA)
        text = f"a fictional {r.choice(WHO)} {r.choice(AGES)} with {r.choice(SKIN)} skin and {r.choice(HAIR)}, wearing {r.choice(WEAR)}"
        people.append((f"p{i:03d}", text + (f" and with {extra}" if extra else "")))
    return people


async def call(client, body, attempts=4):
    for n in range(attempts):
        try:
            r = await client.post(API, json=body, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"{r.status_code} {r.text[:300]}")
        except httpx.TransportError:
            pass
        await asyncio.sleep(6 * 2**n + random.random())
    raise RuntimeError("provider unavailable")


def media(reply, kind):
    found = [part for step in reply.get("steps", ()) for part in step.get("content", ()) if part.get("type") == kind]
    if not found:
        raise RuntimeError(f"no {kind}: {json.dumps(reply)[:300]}")
    return base64.b64decode(found[-1]["data"])


async def still(client, folder, who):
    path = folder / "neutral.jpg"
    if not path.exists():
        key = ledger.reserve("video", IMAGE_USD, f"still {folder.name}")
        body = dict(model=IMAGE, input=f"Photograph of {who}, framed from the waist up, facing the camera with a relaxed "
                    f"neutral face and hands down. {GREEN}Natural soft light, realistic skin, 16:9.",
                    response_format=dict(type="image", mime_type="image/jpeg", aspect_ratio="16:9"))
        reply = await call(client, body)
        path.write_bytes(media(reply, "image"))
        ledger.settle(key, IMAGE_USD)
    return path.read_bytes()


async def film(client, folder, who, name, action, seconds, gate):
    path = folder / f"{name}.mp4"
    if path.exists():
        return "kept"
    async with gate:
        image = await still(client, folder, who) if not (folder / "neutral.jpg").exists() else (folder / "neutral.jpg").read_bytes()
        most = seconds * VIDEO_TOKENS_S * VIDEO_USD / 1e6 * 1.05
        key = ledger.reserve("video", most, f"{folder.name}/{name}")
        prompt = f"The same subject as in the reference image, framed from the waist up, {action}. {GREEN}{CAMERA}"
        body = dict(model=VIDEO, input=[dict(type="image", data=base64.b64encode(image).decode(), mime_type="image/jpeg"),
                                        dict(type="text", text=prompt)],
                    response_format=dict(type="video", duration=f"{seconds}s", aspect_ratio="16:9", resolution="720p"))
        try:
            reply = await call(client, body)
            path.write_bytes(media(reply, "video"))
        except RuntimeError as exc:
            ledger.settle(key, 0.0)
            return f"failed {folder.name}/{name}: {exc}"
        usage = reply.get("usage", {})
        tokens = usage.get("total_output_tokens") or usage.get("output_tokens") or 0
        ledger.settle(key, tokens * VIDEO_USD / 1e6 if tokens else most)
        path.with_suffix(".json").write_text(json.dumps(dict(
            person=folder.name, who=who, action=name, prompt=prompt, model=VIDEO, seconds=seconds, usage=usage,
            split=split_of(f"person:{folder.name}"), licence="generated"), indent=1))
        return "ok"


async def run(args):
    out, gate = Path(args.out), asyncio.Semaphore(args.parallel)
    jobs = []
    async with httpx.AsyncClient(timeout=600) as client:
        for pid, who in cast(args.people)[args.first:]:
            folder = out / pid
            folder.mkdir(parents=True, exist_ok=True)
            jobs.append((folder, who, {k: v for k, v in ACTIONS.items() if not args.actions or k in args.actions}))
        for pet, moves in PETS.items() if args.pets else ():
            folder = out / pet.replace(" ", "_")
            folder.mkdir(parents=True, exist_ok=True)
            text = {"walk": "walks slowly across the frame from one side to the other, looking around",
                    "sit": "sits facing the camera, looks around, and turns its head with curiosity"}
            jobs.append((folder, f"a {pet}", {m: text[m] for m in moves}))
        stills = await asyncio.gather(*(still(client, f, w) for f, w, _ in jobs), return_exceptions=True)
        for (f, _, _), s in zip(jobs, stills, strict=True):
            if isinstance(s, Exception):
                print("still failed", f.name, s, flush=True)
        tasks = [film(client, f, w, n, a, args.seconds, gate) for (f, w, acts), s in zip(jobs, stills, strict=True)
                 if not isinstance(s, Exception) for n, a in acts.items()]
        for done in asyncio.as_completed(tasks):
            print(await done, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--people", type=int, default=2)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--actions", nargs="*")
    p.add_argument("--seconds", type=int, default=5)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--pets", action="store_true")
    asyncio.run(run(p.parse_args()))
