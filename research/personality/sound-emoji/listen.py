"""Measure and describe sound files, since the author of this library cannot hear.

  listen.py DIR_OR_FILES... --out listen.jsonl [--context "text"]

For each file: duration, integrated loudness and true peak (ffmpeg ebur128), and a
structured description from a Gemini audio model (what it literally sounds like,
Plutchik emotion, intensity, cuteness, harshness). Results append to a JSONL so a
run can be resumed. Descriptions are a model's hearing, not ground truth.
"""

import argparse
import base64
import concurrent.futures as cf
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[3]
MODEL = "gemini-3.8-flash"
EXTS = {".ogg", ".wav", ".mp3", ".flac", ".m4a"}
ASK = """You are the ears for a sound designer who cannot hear. Listen to this short sound.
It is a candidate "auditory emoji" for Loopy, a small, dry, gentle desk robot.
{context}
Answer with JSON only:
{{"heard": "<literal description in <=25 words: source/instrument/voice, pitch movement, rhythm, ending>",
 "kind": "<one of: synth-voice, human-voice, musical-sting, ui-blip, foley, crowd, mechanical, music-loop, other>",
 "has_words": <true|false>,
 "plutchik": "<joy|trust|fear|surprise|sadness|disgust|anger|anticipation|none>",
 "second": "<second-best plutchik primary or none>",
 "intensity": <1 mild, 2 medium, 3 strong>,
 "valence": <-2..2>, "arousal": <0..4>,
 "cute": <0..4>, "harsh": <0..4 how grating/startling/mocking it is>,
 "ironic": <true if it reads as sarcastic/comic commentary rather than sincere feeling>,
 "reads_as": "<the emoji or two-word caption a listener would attach>"}}"""


def measure(path):
    out = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
                          "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    lufs = re.findall(r"I:\s+(-?[\d.]+) LUFS", out)
    peak = re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", out)
    return {"seconds": round(int(dur[1]) * 3600 + int(dur[2]) * 60 + float(dur[3]), 2) if dur else None,
            "lufs": float(lufs[-1]) if lufs else None,
            "peak_db": None if not peak or peak[-1] == "-inf" else float(peak[-1])}


def describe(path, key, context):
    # WAV, with half a second of silence either side: very short MP3s were not heard reliably.
    mp3 = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-t", "20", "-ac", "1", "-ar", "16000",
                          "-af", "adelay=500,apad=pad_dur=0.5", "-f", "wav", "-"], capture_output=True).stdout
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "audio/wav",
                                                      "data": base64.b64encode(mp3).decode()}},
                                    {"text": ASK.format(context=context)}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(), headers={"x-goog-api-key": key, "content-type": "application/json"})
    for attempt in range(3):
        try:
            res = json.load(urllib.request.urlopen(req, timeout=90))
            return json.loads(res["candidates"][0]["content"]["parts"][-1]["text"])
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {str(exc)[:120]}"
    return {"error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--context", default="")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--glob", default="*")
    args = ap.parse_args()
    globals()["MODEL"] = args.model
    env = dotenv_values(ROOT / ".env")
    key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")
    files = []
    for p in map(Path, args.paths):
        files += sorted(f for f in p.rglob(args.glob) if f.suffix.lower() in EXTS) if p.is_dir() else [p]
    out = Path(args.out)
    done = {json.loads(l)["file"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [f for f in files if str(f) not in done]

    def one(f):
        return {"file": str(f), "name": f.stem, **measure(f), **describe(f, key, args.context)}

    with cf.ThreadPoolExecutor(args.jobs) as pool, out.open("a") as fh:
        for row in pool.map(one, todo):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(row["name"], row.get("seconds"), row.get("plutchik"), row.get("reads_as"), file=sys.stderr)


if __name__ == "__main__":
    main()
