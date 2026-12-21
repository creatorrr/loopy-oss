"""Feed file-backed recordings to an unmodified Mac v62 worker. No hardware or service."""

import io
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from body_gym.actions import empty_action, json_action
from body_gym.conversation_contract import IDLE
from loopy.contracts.playback_words import MarkedPlayback

BASE = Path.home() / "loopy-data/experiments"
CHECKPOINT = "trial-v62-wave-visibility"
NEUTRAL = [0, 0, 0, 0, -10, 10, 0, 0, 0]


def cases():
    for p in sorted((BASE / "loopy-speech-commit-v13/test").glob("*/clips.json")):
        for c in json.loads(p.read_bytes())["clips"]:
            act = c["act"]
            if (
                "".join(k["text"] for k in c["transcript_events"]).strip()
                != c["heard"].strip()
            ):
                raise ValueError("transcript mismatch")
            yield dict(
                id=f"own-{p.parent.name}-{act}",
                role="own",
                path=p.with_name(act + ".wav"),
                events=c["transcript_events"],
                expected=act.split("-")[0] in ("direct", "adopt", "oppose"),
                label=act.split("-")[1],
            )
    folder = BASE / "loopy-causal-listener-v45"
    for i, r in enumerate(json.loads((folder / "native.json").read_bytes())):
        if r["mode"] != "attend":
            continue
        yield dict(
            id=f"listen-{i}",
            role="room",
            path=folder / "native-audio" / (r["audio"] + ".wav"),
            events=[],
            expected=bool(r["kind"]),
            label=["quiet", "warm", "downcast"][r["kind"]],
            on=r["on"] * 0.02,
            end=r["end"] * 0.02,
        )


def audio(c):
    sr, pcm = wavfile.read(c["path"])
    x = pcm.astype(np.float32) / (32768 if pcm.dtype == np.int16 else 1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr)
    if x.ndim != 1 or not np.isfinite(x).all() or abs(x).max() > 1.3:
        raise ValueError(c["id"])
    return x


def window(x, end, width=32000):
    out = np.zeros(width, np.float32)
    start = max(end - width, 0)
    stop = min(len(x), end)
    if stop > start:
        out[start - end + width : stop - end + width] = x[start:stop]
    return out


def mac_worker(checkpoint="loopy-body-gym/" + CHECKPOINT, *, paired=False, director=None):
    return subprocess.Popen(
        [
            "mac",
            "sh",
            "-c",
            'sdk="$HOME/.local/share/loopy/simulator-venv/lib/python3.12/site-packages"; gst="$sdk/gstreamer_python/lib"; export PYTHONPATH="$PWD/src:$PWD/research/body-gym:$gst/python3.12/site-packages" GI_TYPELIB_PATH="$gst/girepository-1.0" HF_HUB_OFFLINE=1 LOOPY_SDK_PACKAGES="$sdk" LOOPY_SPEECH_DIRECTOR="$3"; exec "$HOME/loopy-body-gym/env/bin/python" -u "$2" "$HOME/$1"',
            "simulator",
            checkpoint,
            "research/body-gym/body_gym/interaction/sequence/paired_worker.py"
            if paired
            else "research/body-gym/body_gym/live_worker.py",
            str(director or ""),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )


def request(proc, meta, room, own, rgb):
    buf = io.BytesIO()
    np.savez_compressed(
        buf, metadata=json.dumps(meta), rgb=rgb, audio=room, own_audio=own
    )
    data = buf.getvalue()
    proc.stdin.write(struct.pack(">I", len(data)) + data)
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Worker ended")
    return json.loads(line)


def observations(c, x, origin, start):
    clock = MarkedPlayback(
        phrases=True,
        timing=json.loads(
            (
                Path("/mnt/mac/Users")
                / Path.home().name
                / "loopy-body-gym"
                / CHECKPOINT
                / "speech-clock.json"
            ).read_text()
        ),
    )
    key = c["id"]
    n = 0
    received = 0
    words = ""
    speaker = c["role"] == "own"
    if speaker:
        clock.schedule(key, start, round(len(x) * clock.rate / 16000))
    first = 0.24 if speaker else max(0.24, c["on"] + 0.24)
    last = len(x) / 16000 if speaker else min(len(x) / 16000, c["end"] + 0.8)
    for t in np.arange(first, last, 0.24):
        meta = dict(origin)
        if speaker:
            while n < len(c["events"]) and c["events"][n]["since_first_audio_s"] <= t:
                ev = c["events"][n]
                samples = round(ev["audio_received_s"] * clock.rate)
                clock.receive(key, 2 * (samples - received))
                received = samples
                words += ev["text"]
                n += 1
                clock.words(key, words)
            meta.update(clock.observation(start + t))
            if not meta.get("playback_words"):
                continue
        else:
            meta.update(
                sound_direction=[1.0, 1.0, 0.0, 0.0], listener_turn_age=t - c["on"]
            )
        stamp = start + t
        meta.update(
            time=[stamp],
            issued=[start - 5],
            exposure=[stamp - 0.25 * j for j in reversed(range(6))],
        )
        yield t, meta


def initial():
    style = json.loads((BASE / "loopy-listener-beats-v49/styles.json").read_text())[8][
        "system"
    ]
    return dict(
        system=style,
        instruction=IDLE,
        affect="calm",
        modes=[0.1, 0.62, 0.5],
        coverage=[1.0] * 5,
        sound_direction=[0.0] * 4,
        system2_directed=False,
        system2_first_observation=False,
        state=NEUTRAL,
        poses=[NEUTRAL] * 6,
        remaining=[0.0],
        preview=0.0,
        plan=json_action(empty_action(9)),
        tracking_face=True,
    )


def run(out):
    origin = initial()
    rgb = np.zeros((6, 180, 320, 3), np.uint8)
    started = time.monotonic()
    cache = out / "worker.jsonl"
    done = (
        {json.loads(line)["id"] for line in cache.read_text().splitlines()}
        if cache.exists()
        else set()
    )
    with mac_worker() as proc, cache.open("a") as fp:
        try:
            if proc.stdout.readline() != b"READY\n":
                raise RuntimeError("Mac worker failed startup")
            print("ready", time.monotonic() - started, flush=True)
            for i, c in enumerate(cases()):
                if c["id"] in done:
                    continue
                x = audio(c)
                history = []
                own = c["role"] == "own"
                for t, meta in observations(c, x, origin, 10.0 + 40 * i):
                    tail = window(x, round(t * 16000))
                    silence = np.zeros_like(tail)
                    at = time.monotonic()
                    action = request(
                        proc,
                        meta,
                        silence if own else tail,
                        tail if own else silence,
                        rgb,
                    )
                    event = dict(
                        t=round(float(t), 4),
                        latency=time.monotonic() - at,
                        action=action,
                    )
                    history.append(event)
                    if action["count"] and (own or action.get("listener_tone")):
                        break
                result = dict(
                    id=c["id"],
                    role=c["role"],
                    expected=c["expected"],
                    label=c["label"],
                    history=history,
                )
                print(json.dumps(result, allow_nan=False), file=fp, flush=True)
                print(
                    i,
                    c["id"],
                    len(history),
                    list(history[-1]["action"])
                    if history and history[-1]["action"]["count"]
                    else "-",
                    flush=True,
                )
        finally:
            proc.stdin.close()
            proc.wait(timeout=45)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
