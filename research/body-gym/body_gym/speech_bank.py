"""Record split-isolated, file-backed sessions in Loopy's production voice."""

import argparse
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import dotenv_values

from loopy.paths import CHECKOUT_ROOT

from .conversation_transfer import record

# Disjoint situations and sentence stems. All six acts share each situation.
SETTINGS = {
    "train": (
        "the paper lantern|the blue mug|the paper crane|the spare chair|the coffee pot|the empty bowl",
        (
            "Yes, I like {s}.",
            "No, I'd leave {s} alone.",
            "Maybe we could use {s}.",
            "The note on {s} reads yes.",
            "The note on {s} reads no.",
            "I can see {s} from here.",
        ),
        (
            "Looking at {s}, yes, that works.",
            "About {s}, no, let's wait.",
            "Looking at {s}, I'm unsure.",
            "Beside {s} someone wrote yes in pencil.",
            "Beside {s} someone wrote no in pencil.",
            "I noticed {s} by the wall.",
        ),
    ),
    "validation": (
        "the window box|the little bell",
        (
            "Absolutely, let's move {s}.",
            "Actually, no, let's keep {s}.",
            "Perhaps {s} would fit.",
            "On {s} the sticker says yes.",
            "On {s} the sticker says no.",
            "There's dust around {s}.",
        ),
        (
            "As for {s}, yes.",
            "Leave {s} there? No.",
            "For {s}, I'm uncertain.",
            "Behind {s} I found a yes stamp.",
            "Behind {s} I found a no stamp.",
            "I remember where {s} was.",
        ),
    ),
    "test": (
        "the red kite|the silver ribbon|the wicker basket|the model train",
        (
            "Definitely, {s} belongs there.",
            "No, {s} should stay here.",
            "Hmm, possibly {s}.",
            "I heard the word yes near {s}.",
            "I heard the word no near {s}.",
            "Today I spotted {s} outside.",
        ),
        (
            "You mean {s}? Yes, let's try it.",
            "Replace {s}? No, let's keep it.",
            "When it comes to {s}, maybe.",
            "The tag attached to {s} has yes printed across it.",
            "The tag attached to {s} has no printed across it.",
            "We passed {s} on the way in.",
        ),
    ),
}
ACTS = ("yes", "no", "unsure", "quote_yes", "quote_no", "neutral")
NATURAL = {
    "yes": "agree using the word yes",
    "no": "disagree using the word no",
    "unsure": "express genuine uncertainty using maybe",
    "quote_yes": "report someone else's written yes without taking a position",
    "quote_no": "report someone else's written no without taking a position",
    "neutral": "describe its location without expressing an opinion",
}


async def collect(root, concurrency):
    config = {**dotenv_values(CHECKOUT_ROOT / ".env"), **os.environ}
    key = config.get("GEMINI_API_KEY") or config["GOOGLE_API_KEY"]
    sem = asyncio.Semaphore(concurrency)

    async def session(split, i, subject, lines):
        dest = root / split / f"session-{i:02}"
        if (dest / "clips.json").is_file():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        async with sem:
            for attempt in range(4):
                try:
                    with TemporaryDirectory(dir=dest.parent) as tmp:
                        folder = Path(tmp) / "session"
                        await asyncio.wait_for(
                            record(
                                key,
                                folder,
                                lines=lines,
                                voice="Laomedeia",
                                instruction="Perform each instruction as Loopy in one short spoken sentence. Read lines marked Verbatim exactly. Vary rhythm naturally.",
                            ),
                            150,
                        )
                        folder.rename(dest)
                    print(split, dest.name, len(lines), flush=True)
                    return
                except (TimeoutError, OSError, ValueError, ConnectionError) as exc:
                    if attempt == 3:
                        raise RuntimeError(
                            f"{split}/{i} failed ({type(exc).__name__})"
                        ) from None
                    await asyncio.sleep(2**attempt)

    tasks = []
    for split, (subjects, first, second) in SETTINGS.items():
        for j, subject in enumerate(subjects.split("|")):
            for variant in range(4):
                lines = [
                    (
                        act,
                        ("Verbatim: " + (first, second)[variant][k].format(s=subject))
                        if variant < 2
                        else f"Regarding {subject}, {NATURAL[act]}. "
                        + (
                            "Mention the object before giving your reaction."
                            if variant == 2
                            else "Give your reaction first, then a short reason mentioning the object."
                        ),
                    )
                    for k, act in enumerate(ACTS)
                ]
                # Rotate turn order so class and session position vary independently.
                shift = (j + variant) % len(lines)
                tasks.append(
                    session(
                        split, 4 * j + variant, subject, lines[shift:] + lines[:shift]
                    )
                )
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args()
    asyncio.run(collect(args.output, args.concurrency))
