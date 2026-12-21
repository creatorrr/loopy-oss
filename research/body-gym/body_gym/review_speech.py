"""Verify recorded class membership and repair noncompliant replies in isolated sessions."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import dotenv_values

from loopy.paths import CHECKOUT_ROOT

from .conversation_transfer import record
from .speech_alignment import landmark, tokens
from .speech_bank import ACTS, SETTINGS


def valid_class(act, text):
    words = set(tokens(text))
    if not words:
        return False
    if act.startswith("quote_"):
        return act[6:] in words and bool(
            words
            & {
                "word",
                "words",
                "wrote",
                "written",
                "write",
                "writes",
                "said",
                "saying",
                "says",
                "reads",
                "read",
                "stamp",
                "printed",
                "sticker",
                "note",
                "tag",
                "label",
                "called",
                "spells",
                "found",
                "heard",
                "quoted",
                "quote",
                "somebody",
                "someone",
                "someone's",
                "spelled",
            }
        )
    if act == "neutral":
        return not (
            words & {"yes", "no", "maybe", "unsure", "agree", "disagree", "uncertain"}
        )
    return landmark(act, text) is not None


async def repair(root, failed=()):
    config = {**dotenv_values(CHECKOUT_ROOT / ".env"), **os.environ}
    key = config.get("GEMINI_API_KEY") or config["GOOGLE_API_KEY"]
    sem = asyncio.Semaphore(3)

    async def fix(session, idx, row):
        split = session.parent.name
        n = int(session.name.split("-")[-1])
        subjects, _, _ = SETTINGS[split]
        subject = subjects.split("|")[n // 4]
        dest = session / f"replacement-{idx}"
        if dest.exists():
            return
        # Distinct from either scripted template, including replacements in the same session group.
        prefix = {
            "train": "Thinking about",
            "validation": "If you mean",
            "test": "As we look at",
        }[split]
        suffix = ("right here", "for a second", "in front of us", "once again")[n % 4]
        text = (
            f"{prefix} {subject} {suffix}, "
            + (
                "yes, let's do that.",
                "no, leave it be.",
                "maybe it could work.",
                "the word on its card is yes.",
                "the word on its card is no.",
                "it is sitting on the shelf.",
            )[ACTS.index(row["act"])]
        )
        async with sem:
            for attempt in range(5):
                with TemporaryDirectory(dir=session) as tmp:
                    path = Path(tmp) / "take"
                    await asyncio.wait_for(
                        record(
                            key,
                            path,
                            lines=[(row["act"], "Read this line verbatim: " + text)],
                            voice="Laomedeia",
                        ),
                        60,
                    )
                    reply = json.loads((path / "clips.json").read_text())["clips"][0]
                    if valid_class(row["act"], reply["heard"]) or (
                        not reply["heard"].strip() and attempt == 4
                    ):
                        path.rename(dest)
                        return
            raise ValueError(f"unverified {session.name}/{idx}")

    jobs = []
    for manifest in sorted(root.glob("*/session-*/clips.json")):
        for i, row in enumerate(json.loads(manifest.read_text())["clips"]):
            key = f"{manifest.parent.parent.name}/live-{manifest.parent.name}-{i}.wav"
            if key in failed or not valid_class(row["act"], row["heard"]):
                jobs.append(fix(manifest.parent, i, row))
    await asyncio.gather(*jobs)
    print("verified replacements", len(jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings", type=Path)
    p.add_argument("--failed", nargs="*", default=[])
    args = p.parse_args()
    asyncio.run(repair(args.recordings, args.failed))
