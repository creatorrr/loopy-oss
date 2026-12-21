"""Offline word boundaries from two independent acoustic recognizers; labels stay in the judge."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from .conversation_sources import LINES, SPLITS, phrases

WORDS = {
    "yes": {
        "yes",
        "yeah",
        "yep",
        "absolutely",
        "definitely",
        "right",
        "agree",
        "certainly",
    },
    "no": {"no", "nope", "disagree", "not", "doubt", "don't"},
    "unsure": {
        "sure",
        "maybe",
        "wonder",
        "possibly",
        "uncertain",
        "it",
        "be",
        "moment",
        "unsure",
        "perhaps",
    },
}
# Later common words such as 'it' are decisive only in these authored lines.
SPECIAL = {
    "Wait, was that it?": "it",
    "Huh, could be.": "be",
    "Hmm, give me a moment.": "moment",
}


def tokens(line):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", line.lower().replace("’", "'"))


def landmark(act, text):
    if act in ("quote", "quote_yes", "quote_no"):
        return next((w for w in tokens(text) if w in ("yes", "no", "absolutely")), None)
    if text in SPECIAL:
        return SPECIAL[text]
    vocab = WORDS.get(act, set()) - {"be", "it", "moment"}
    return next((w for w in tokens(text) if w in vocab), None)


def boundary(result, word):
    hits = [r["timestamp"][1] for r in result["chunks"] if word in tokens(r["text"])]
    return hits[0] if len(hits) == 1 else None


def consensus(ends, samples):
    if any(t is None for t in ends):
        return None
    first, last = sorted(ends)
    if last - first > 0.52:
        return None
    # CTC spikes often end before the final phoneme and Whisper includes the
    # pause after punctuation. A shared intervening acoustic offset localizes it.
    frames = samples[: len(samples) // 160 * 160].reshape(-1, 160)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    lo, hi = max(0, round(100 * first) - 5), min(len(rms), round(100 * last) + 7)
    local = rms[max(0, lo - 18) : hi]
    if len(local) and hi - lo >= 5:
        floor = max(0.0015, 0.065 * float(local.max()))
        offsets = [
            k
            for k in range(max(lo, 1), hi - 4)
            if rms[k - 1] >= floor
            and rms[max(0, k - 10) : k].max() >= 1.8 * floor
            and np.all(rms[k : k + 5] < floor)
        ]
        if len(offsets) == 1:
            return offsets[0] / 100
    if last - first <= 0.240001:
        return round((first + last) / 2, 3)
    return None


def sources(voices, recordings):
    for split in SPLITS:
        for act in LINES:
            for i, text in enumerate(phrases(split, act)):
                name = f"{split}/{act}-{i}.wav"
                _, pcm = wavfile.read(voices / name)
                yield name, act, text, pcm, {}
        if recordings:
            for session in sorted((recordings / split).glob("*/clips.json")):
                manifest = json.loads(session.read_text())
                rate, stream = wavfile.read(session.parent / "gemini.wav")
                for i, clip in enumerate(manifest["clips"]):
                    replacement = session.parent / f"replacement-{i}"
                    recording = stream
                    if replacement.is_dir():
                        clip = json.loads((replacement / "clips.json").read_bytes())[
                            "clips"
                        ][0]
                        rate, recording = wavfile.read(replacement / "gemini.wav")
                    pcm = recording[
                        round(rate * clip["start"]) : round(rate * clip["end"])
                    ]
                    pcm = (
                        np.rint(resample_poly(pcm.astype(np.float32), 2, 3))
                        .clip(-32768, 32767)
                        .astype(np.int16)
                    )
                    name = f"{split}/live-{session.parent.name}-{i}.wav"
                    wavfile.write(voices / name, 16000, pcm)
                    yield (
                        name,
                        clip["act"],
                        clip["heard"],
                        pcm,
                        dict(
                            session=session.parent.name,
                            requested=clip["requested"],
                            voice=manifest["voice"],
                        ),
                    )


def variation_sources(root):
    for split in SPLITS:
        for receipt in sorted((root / split).glob("variation-*.json")):
            row = json.loads(receipt.read_text())
            path = receipt.with_suffix(".wav")
            rate, pcm = wavfile.read(path)
            if rate != 16000 or pcm.ndim != 1 or pcm.dtype != np.int16:
                raise ValueError(f"unexpected audio format in {path.name}")
            yield (
                str(path.relative_to(root)),
                row["act"],
                row["text"],
                pcm,
                {"voice": row["voice"], "model": row["model"]},
            )


def align(voices, recordings, variations=False):
    from transformers import pipeline

    whisper = pipeline(
        "automatic-speech-recognition", model="openai/whisper-base.en", device=0
    )
    ctc = pipeline(
        "automatic-speech-recognition", model="facebook/wav2vec2-base-960h", device=0
    )
    index = voices / "alignments.json"
    rows = json.loads(index.read_text()) if index.exists() else {}
    inputs = variation_sources(voices) if variations else sources(voices, recordings)
    for name, act, text, pcm, meta in inputs:
        digest = hashlib.sha256(pcm.tobytes()).hexdigest()
        if rows.get(name, {}).get("sha256") == digest:
            prev = rows[name]
            if "session" in prev:
                prev["word_end"] = consensus(
                    prev["boundaries"], pcm.astype(np.float32) / 32768
                )
            continue
        x = pcm.astype(np.float32) / 32768
        a = whisper(x, return_timestamps="word")
        b = ctc(x, return_timestamps="word")
        word = landmark(act, text)
        ends = [boundary(r, word) for r in (a, b)] if word else [None, None]
        end = (
            consensus(ends, x)
            if meta
            else (
                round(sum(ends) / 2, 3)
                if all(t is not None for t in ends) and abs(ends[0] - ends[1]) <= 0.24
                else None
            )
        )
        rows[name] = dict(
            act=act,
            text=text,
            whisper=a["text"],
            ctc=b["text"],
            word=word,
            boundaries=ends,
            word_end=end,
            sha256=digest,
            **meta,
        )
        tmp = index.with_suffix(".partial")
        tmp.write_text(json.dumps(rows, indent=2))
        tmp.replace(index)
    tmp = index.with_suffix(".partial")
    tmp.write_text(json.dumps(rows, indent=2))
    tmp.replace(index)
    print(
        "aligned",
        len(rows),
        "files;",
        sum(r["word_end"] is not None for r in rows.values()),
        "timed",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("voices", type=Path)
    p.add_argument("--recordings", type=Path)
    p.add_argument("--variations", action="store_true")
    args = p.parse_args()
    align(args.voices, args.recordings, args.variations)
