"""Collect private affective Gemini Live turns with separate source, style and control labels."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import dotenv_values
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from loopy.paths import CHECKOUT_ROOT
from .conversation_transfer import record

SUBJECTS = {
    "train": (
        "paper flower",
        "wooden bird",
        "tiny wheel",
        "yellow teacup",
        "garden photograph",
        "rolled map",
        "green button",
        "folding chair",
        "porcelain shell",
        "empty envelope",
        "glass marble",
        "small compass",
        "new bookmark",
        "cardboard bridge",
    ),
    "validation": ("wicker star", "hand mirror", "blue postcard", "toy suitcase"),
    "test": (
        "brass telescope",
        "embroidered patch",
        "cracked tile",
        "red kite",
        "music box",
        "ribbon spool",
    ),
}
CUES = {
    "delight": "Respond with genuine, audible delight. Use a natural brief exclamation and say what pleases you.",
    "curiosity": "Sound eager to investigate a detail. Ask a brief wondering question about it.",
    "disappointment": "Let the letdown be audible. Say in one short sentence what turned out poorly.",
    "plain": "State an ordinary observation in an even matter-of-fact voice.",
    "reported": "Neutrally report someone else's happy, curious or disappointed reaction. You yourself sound neutral.",
}


async def collect(output, concurrency):
    config = {**dotenv_values(CHECKOUT_ROOT / ".env"), **os.environ}
    key = config.get("GEMINI_API_KEY") or config["GOOGLE_API_KEY"]
    sem = asyncio.Semaphore(concurrency)

    async def one(split, subject, i, variant):
        speaker = ("Laomedeia", "Puck")[variant]
        folder = output / split / f"{i:02d}-{variant}"
        if (folder / "clips.json").is_file():
            return
        lines = [
            (act, f"The object is a {subject}. {prompt} Say only the reply.")
            for act, prompt in CUES.items()
        ]
        off = (i + variant) % len(lines)
        folder.parent.mkdir(parents=True, exist_ok=True)
        async with sem:
            for attempt in range(3):
                try:
                    with TemporaryDirectory(dir=folder.parent) as tmp:
                        target = Path(tmp) / "session"
                        await asyncio.wait_for(
                            record(
                                key,
                                target,
                                voice=speaker,
                                lines=lines[off:] + lines[:off],
                                instruction="You are Loopy, a playful tabletop robot. Act the requested short line out loud, naturally, as if talking to someone beside you. Use different wording each time. Do not narrate the performance.",
                            ),
                            130,
                        )
                        meta = json.loads((target / "clips.json").read_bytes())
                        rate, pcm = wavfile.read(target / "gemini.wav")
                        assert rate == 24000
                        for idx, r in enumerate(meta["clips"]):
                            wave = pcm[
                                round(r["start"] * rate) : round(r["end"] * rate)
                            ]
                            if not len(wave) or not np.any(wave):
                                raise ValueError("empty turn")
                            wavfile.write(
                                target / (r["act"] + ".wav"),
                                16000,
                                np.clip(
                                    np.rint(resample_poly(wave.astype(float), 2, 3)),
                                    -32768,
                                    32767,
                                ).astype(np.int16),
                            )
                        target.rename(folder)
                    print(split, subject, speaker, flush=True)
                    return
                except Exception as e:
                    if attempt == 2:
                        raise RuntimeError(
                            f"session {split}/{i}/{variant} failed with {type(e).__name__}"
                        ) from None
                    await asyncio.sleep(2**attempt)

    await asyncio.gather(
        *(
            one(s, t, i, v)
            for s, subjects in SUBJECTS.items()
            for i, t in enumerate(subjects)
            for v in (0, 1)
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--concurrency", type=int, default=4)
    args = p.parse_args()
    asyncio.run(collect(args.output, args.concurrency))
