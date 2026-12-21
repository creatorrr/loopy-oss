"""Synthesize disjoint training and held-back voices for causal speech gesture trials."""

import argparse
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from .speech_bank import ACTS

TRAIN = {
    "yes": (
        "Yes, exactly.",
        "Absolutely.",
        "I agree.",
        "Yeah, that sounds right.",
        "Definitely.",
        "Yes, let's do that.",
    ),
    "no": (
        "No, that won't work.",
        "Actually, I disagree.",
        "Nope, let's try again.",
        "No, I see it differently.",
        "I don't agree.",
        "No, please leave it there.",
    ),
    "unsure": (
        "Maybe.",
        "I'm not sure.",
        "Perhaps.",
        "I'm uncertain.",
        "Hmm, I'm unsure.",
        "Possibly.",
    ),
    "quote_yes": (
        "The label says “yes”.",
        "I heard the word “yes”.",
        "Someone wrote “yes” there.",
        "Read the word “yes” aloud.",
        "They called it “yes”.",
        "It literally spells “yes”.",
    ),
    "quote_no": (
        "The label says “no”.",
        "I heard the word “no”.",
        "Someone wrote “no” there.",
        "Read the word “no” aloud.",
        "They called it “no”.",
        "It literally spells “no”.",
    ),
    "neutral": (
        "The lamp is on.",
        "There are two shelves.",
        "I can see it.",
        "The clock is ticking.",
        "It's on the table.",
        "Someone is at the door.",
    ),
}
HELD = {
    "yes": ("Oh yes, I'm with you.", "I absolutely agree with that."),
    "no": ("No, I'd choose the other one.", "I disagree with that suggestion."),
    "unsure": ("Well, maybe we could.", "Hmm, I'm still not sure."),
    "quote_yes": (
        "The handwritten note reads “yes”.",
        "I am repeating the printed word “yes”.",
    ),
    "quote_no": (
        "The handwritten note reads “no”.",
        "I am repeating the printed word “no”.",
    ),
    "neutral": ("A tiny bell rang.", "The brass key is beside the book."),
}
CONTEXT = {
    "train": (
        "About the blue mug.",
        "I can see the bookshelf.",
        "Let's consider the seating.",
        "Regarding that drawing.",
    ),
    "test": (
        "About the striped scarf.",
        "We're looking at the postcard.",
        "Thinking about the greenhouse.",
        "Regarding yesterday's rehearsal.",
    ),
}
MODEL = "gpt-4o-mini-tts"
STYLE = (
    "Speak conversationally and softly.",
    "Sound amused but intelligible.",
    "Speak thoughtfully with a natural pause.",
    "Be brisk and friendly.",
)


def requests():
    for split, lines, voices in (
        ("train", TRAIN, ("ash", "coral", "sage", "alloy")),
        ("test", HELD, ("nova", "onyx", "shimmer", "echo")),
    ):
        for a, act in enumerate(ACTS):
            for i, statement in enumerate(lines[act]):
                for j, context in enumerate(CONTEXT[split]):
                    text = (
                        f"{context} {statement}"
                        if (i + j) % 2
                        else f"{statement} {context}"
                    )
                    yield dict(
                        key=f"{split}/variation-{act}-{i}-{j}",
                        split=split,
                        act=act,
                        text=text,
                        voice=voices[(i + j + a) % 4],
                        instructions=STYLE[(i + 2 * j + a) % 4],
                        model=MODEL,
                    )


def synthesize(args, rows=None):
    from dotenv import dotenv_values
    from openai import OpenAI

    from loopy.paths import CHECKOUT_ROOT

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY")
        or dotenv_values(CHECKOUT_ROOT / ".env").get("OPENAI_API_KEY"),
        timeout=90,
        max_retries=2,
    )
    rows = list(requests() if rows is None else rows)

    def one(row):
        folder = args.output / row["split"]
        folder.mkdir(parents=True, exist_ok=True)
        path = args.output / (row["key"] + ".wav")
        receipt = path.with_suffix(".json")
        if (
            path.exists()
            and receipt.exists()
            and json.loads(receipt.read_bytes()) == row
        ):
            return
        reply = client.audio.speech.create(
            model=MODEL,
            input=row["text"],
            voice=row["voice"],
            instructions=row["instructions"],
            response_format="wav",
        )
        rate, pcm = wavfile.read(io.BytesIO(reply.read()))
        if pcm.ndim != 1 or pcm.dtype != np.int16 or not np.any(pcm):
            raise ValueError("invalid synthesized WAV")
        g = np.gcd(rate, 16000)
        audio = resample_poly(pcm.astype(np.float32), 16000 // g, rate // g)
        tmp = path.with_suffix(".partial")
        wavfile.write(
            tmp, 16000, np.clip(np.rint(audio), -32768, 32767).astype(np.int16)
        )
        tmp.replace(path)
        receipt.write_text(json.dumps(row, indent=2))

    with ThreadPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(one, rows), 1):
            if i % 12 == 0:
                print(i, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    synthesize(p.parse_args())
