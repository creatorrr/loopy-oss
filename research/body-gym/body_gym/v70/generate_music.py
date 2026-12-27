"""Commission varied instrumental and sung songs for dancing. Beats are annotated offline elsewhere."""

import argparse
import asyncio
import base64
import itertools
import json
import os
import random
from pathlib import Path

import httpx

from . import ledger
from .contract import split_of

MODEL, USD = "lyria-4", 0.10  # per song, pricing page read 2026-12-24
URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
STYLES = ("funk with slap bass", "bossa nova", "disco", "lo-fi hip hop", "ska with brass", "klezmer", "afrobeat", "reggae",
          "Irish jig", "waltz for accordion", "rockabilly", "big band swing", "chiptune", "house", "drum and bass", "heavy metal",
          "bhangra", "bollywood dance pop", "cumbia", "salsa", "tango", "gospel choir", "indie folk with claps", "surf rock",
          "Balkan brass", "solo cello lullaby", "music box", "marching band", "synthwave", "acoustic blues", "K-pop style dance pop",
          "flamenco guitar", "taiko drumming", "New Orleans jazz", "polka", "children's singalong", "ambient piano", "trap beat",
          "a cappella doo-wop", "string quartet")
SHAPES = ("a steady groove throughout", "a quiet opening, then a big drop", "a sudden two-bar silence in the middle, then back in",
          "a gradual speed-up near the end", "a slow half-time breakdown in the middle", "an abrupt ending", "a long fade-out")


async def song(client, gate, out, i, style, shape):
    path = out / f"s{i:03d}.mp3"
    if path.exists():
        return "kept"
    bpm = random.Random(f"v70-song-{i}").choice((62, 70, 78, 86, 94, 100, 108, 116, 124, 132, 140, 152, 168))
    prompt = f"An original 45 second {style} piece at about {bpm} BPM with a clear pulse. Structure: {shape}. No spoken words."
    async with gate:
        key = ledger.reserve("audio", USD, f"song {i}")
        try:
            r = await client.post(URL, json=dict(model=MODEL, input=prompt), headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
            if r.status_code != 200:
                raise RuntimeError(f"{r.status_code} {r.text[:300]}")
            parts = [p for s in r.json().get("steps", ()) for p in s.get("content", ()) if p.get("type") == "audio"]
            if not parts:
                raise RuntimeError(f"no audio {r.text[:300]}")
            path.write_bytes(base64.b64decode(parts[-1]["data"]))
        except (RuntimeError, httpx.HTTPError) as exc:
            ledger.settle(key, 0.0)
            return f"failed s{i:03d}: {exc!r}"
        ledger.settle(key, USD)
    path.with_suffix(".json").write_text(json.dumps(dict(id=path.stem, style=style, shape=shape, asked_bpm=bpm, model=MODEL,
        mime=parts[-1].get("mime_type"), split=split_of(f"song:{path.stem}"), licence="generated"), indent=1))
    return "ok"


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--parallel", type=int, default=6)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plan = list(itertools.product(STYLES, SHAPES))
    random.Random("v70-songs").shuffle(plan)
    gate = asyncio.Semaphore(a.parallel)
    async with httpx.AsyncClient(timeout=400) as client:
        for done in asyncio.as_completed([song(client, gate, a.out, i, *plan[i % len(plan)]) for i in range(a.count)]):
            print(await done, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
