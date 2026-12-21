"""Label fixed-order movies and add chapter markers, using the original PCM."""

import argparse
import json
import subprocess
import wave
from pathlib import Path


def chapters(folder, left, right):
    timeline = json.loads((folder / "timeline.json").read_bytes())
    key = json.loads((folder / "key.json").read_bytes())
    end = 0
    entries = []
    for item, clip in zip(timeline, key, strict=True):
        if (clip["X"], clip["Y"]) != (left, right):
            raise ValueError("Labeling requires the same fixed order in every scene")
        duration = round(item["duration_s"] * 1000)
        if (
            not duration
            or duration % 40
            or round(item["start_s"] * 1000) != end
            or round(clip["seconds"] * 1000) != duration
            or clip["scene"] != item["scene"]
        ):
            raise ValueError("Render differs from the audio edit")
        title = {
            "silence": "Joke with no reply",
            "amused": "Joke with laughter",
            "answer": "Joke with an unrelated reply",
            "clause-27": "Absolutely not" if right == "resolved" else "Early nod",
        }.get(clip["id"], item["title"])
        if any(c in title for c in "=;#\\\n\r"):
            raise ValueError("Unescaped metadata")
        entries.append((end, end + duration, title))
        end += duration
    with wave.open(str(folder / "review.wav")) as f:
        if not entries or f.getnframes() * 1000 != f.getframerate() * end:
            raise ValueError("Audio duration")
    return entries


def produce(folder, left, right, labels):
    entries = chapters(folder, left, right)
    info = folder / "chapters.txt"
    info.write_text(
        ";FFMETADATA1\ntitle=Loopy   /   Simulator review\n"
        + "".join(
            f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={a}\nEND={b}\ntitle={name}\n"
            for a, b, name in entries
        )
    )
    font = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "DejaVu Sans"], text=True
    )
    fx = []
    for label, x, color in zip(labels, (28, 524), ("white", "0x9be3b0"), strict=True):
        if (
            not label.isascii()
            or not label.replace(" ", "").isalnum()
            or len(label) > 14
        ):
            raise ValueError("Keep the labels short")
        width = max(76, len(label) * 12 + 22)
        fx.extend(
            [
                f"drawbox=x={x}:y=65:w={width}:h=37:color=0x181e23:t=fill",
                f"drawtext=fontfile={font}:text='{label}':x={x}+({width}-tw)/2:"
                f"y=83-th/2:fontsize=19:fontcolor={color}",
            ]
        )
    # Reuse the original lossless speech track. Only the small tags cover pixels.
    movie = folder / "loopy-building.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(folder / "preview.mp4"),
            "-i",
            str(folder / "review.wav"),
            "-f",
            "ffmetadata",
            "-i",
            str(info),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map_metadata",
            "2",
            "-map_chapters",
            "2",
            "-vf",
            ",".join(fx),
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        check=True,
    )
    stats = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-of",
                "json",
                "-show_chapters",
                "-show_streams",
                str(movie),
            ]
        )
    )
    streams = {s["codec_type"]: s for s in stats["streams"]}
    duration = entries[-1][1]
    if (
        duration != 40 * int(streams["video"]["nb_frames"])
        or (streams["video"]["width"], streams["video"]["height"]) != (1008, 492)
        or any(
            abs(float(streams[k]["duration"]) * 1000 - duration) > 1
            for k in ("video", "audio")
        )
        or len(entries) != len(stats["chapters"])
    ):
        raise ValueError("Movie verification failed")
    for (a, b, title), item in zip(entries, stats["chapters"], strict=True):
        if (
            round(float(item["start_time"]) * 1000),
            round(float(item["end_time"]) * 1000),
            item["tags"]["title"],
        ) != (a, b, title):
            raise ValueError("Chapter mismatch")
    movie = movie.replace(folder / "loopy.mp4")
    print(movie, len(entries), duration)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--arms", nargs=2, default=["v62", "inflection"])
    p.add_argument("--labels", nargs=2, default=["v62", "Candidate"])
    a = p.parse_args()
    produce(a.folder, *a.arms, a.labels)
