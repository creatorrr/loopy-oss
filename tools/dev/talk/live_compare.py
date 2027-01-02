"""Compare synthetic Play runs. Add --review DIR for shuffled transcript and audiovisual review.

    python -m tools.dev.talk.live_compare /tmp/aa /tmp/ab /tmp/kore
    python -m tools.dev.talk.live_compare /tmp/aa/01-* /tmp/kore/01-* --review /tmp/review

Run on the simulator's synthetic folders only. Use a directory, not its .log or .talk siblings.
"""

import argparse
import json
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import body_evidence, manners, report, voice_evidence, voices


def folders(paths):
    for path in paths:
        if path.is_dir():
            yield from sorted({file.parent for file in path.rglob("about.json")})


def album_after(folder):
    """Count surviving pictures independently of tool receipts. Only score the exact empty-album scripts."""
    from .script import talks_of, written

    script = folder.with_name(folder.name + ".talk")
    if not script.is_file() or "album on" not in (source := script.read_text()).splitlines():
        return None
    expected = {"01 a picture of us": 1, "05 no, not now": 0, "06 wait": 0, "07 yes, go on": 1}
    for scene in talks_of(Path(__file__).with_name("album.talk").read_text()):
        if scene.name in expected and source == written(scene):
            break
    else:
        return None
    book = folder / "book"
    index = book / "album.json"
    rows = json.loads(index.read_text()) if index.is_file() else {}
    names = {row.get("file") for row in rows.values()}
    files = {p.name for p in (book / "album").glob("*.jpg")}
    present = (book / "book.json").is_file()
    target = expected[scene.name]
    return dict(
        expected=target,
        present=present,
        files=len(files),
        rows=len(rows),
        unlisted=len(files - names),
        missing=len(names - files),
        matches=present and len(files) == len(rows) == target and files == names,
    )


def measurements(folder):
    """Pair actual loudspeaker energy with the preceding line. Exclude replies that began before it ended."""
    about = json.loads((folder / "about.json").read_text())
    failures = about["failed"]
    if failures or not (folder / "outcomes.json").exists():
        return {"failed": True, "cost": prices(about)}
    rows = report.load(folder)
    from loopy.providers.live1 import usage_usd

    starts, rates = 0, []
    with (folder / "wire.jsonl").open() as wire:
        for packet in map(json.loads, wire):
            event = packet["event"]
            if about.get("model") == "gemini-live-1" and (usage := event.get("usageMetadata")):
                rates.append(usage_usd(usage))
            starts += packet["way"] == "in" and ("setupComplete" in event or event.get("type") == "session.started")
    if rates:
        about["cost"]["talk"] = sum(rates)
    spans = manners.speech(folder)
    lines = [r for r in rows if r["kind"] == "said"]
    results = json.loads((folder / "outcomes.json").read_text())
    timings = []
    # A validated action can answer a request silently. Keep its delay distinct
    # from first sound (which may be filler) and from actually moving.
    accepted = [
        r["yes_s"] for r in results if r["want"] != "still" and "yes_s" in r and r["outcome"] in ("done", "late")
    ]
    by_request = [
        r["body"]["began_s"]
        for r in results
        if r["want"] != "still" and r.get("body") and r["outcome"] in ("done", "late")
    ]
    stop_seconds = [r["yes_s"] for r in results if r["want"] == "still" and "yes_s" in r]
    for i, row in enumerate(lines):
        end = row["end"]
        until = lines[i + 1]["t"] if i + 1 < len(lines) else end + 15
        reply = next((a for a, _ in spans if end <= a < until), None)
        tail = next((b - row["t"] for a, b in spans if a < row["t"] < b), None)
        words = [r for r in rows if r["kind"] == "spoke" and end < r["t"] < until]
        movement = [
            r
            for r in rows
            if r["kind"] == "body" and r["phase"] == "start" and r["source"] != "autonomous" and end <= r["t"] < until
        ]
        timings.append(
            dict(
                n=row["n"],
                delay=None if reply is None else round(reply - end, 3),
                overlap_tail=None if tail is None else round(tail, 3),
                movement=None if not movement else round(movement[0]["t"] - end, 3),
                spoken=[r["text"] for r in words],
            )
        )
    return dict(
        failed=False,
        album=album_after(folder),
        searches=[r for r in rows if r["kind"] == "search_end"],
        cost=prices(about),
        seconds=about["seconds"],
        accepted=accepted,
        by_request=by_request,
        stop_seconds=stop_seconds,
        rejected=Counter(r["why"].split(",")[0] for r in results if r["outcome"] == "refused"),
        outcomes=Counter(r["outcome"] for r in results),
        stops=[r["outcome"] for r in results if r["want"] == "still"],
        interruptions=sum(r["kind"] == "interrupted" for r in rows),
        waits_expired=[dict(t=r["t"], cue=" ".join(r["what"].split())) for r in rows if r["kind"] == "gave up"],
        reconnects=max(0, starts - 1),
        timings=timings,
    )


def prices(about):
    return sum(value for key, value in about["cost"].items() if key != "thoughts")


def summary(found):
    rows = [r for r in found if not r["failed"]]
    timings = [t for r in rows for t in r["timings"]]
    albums = [r["album"] for r in rows if r.get("album")]
    seconds = sum(r["seconds"] for r in rows)

    def values(key, per_run=False):
        items = [n for r in rows for n in r[key]] if per_run else [t[key] for t in timings if t[key] is not None]
        return dict(n=len(items), median_s=round(float(np.median(items)), 3) if items else None)

    return dict(
        complete=len(rows),
        failed=len(found) - len(rows),
        albums=dict(checked=len(albums), mismatches=sum(not a["matches"] for a in albums)),
        searches=Counter(s["status"] for r in rows for s in r.get("searches", ())),
        lines=len(timings),
        audible=values("delay"),
        moving=values("movement"),
        overlap_tail=values("overlap_tail"),
        accepted=values("accepted", True),
        requested_motion=values("by_request", True),
        still=values("stop_seconds", True),
        refused=sum((r["rejected"] for r in rows), Counter()),
        interruptions=sum(r["interruptions"] for r in rows),
        waits_expired=Counter(w["cue"] for r in rows for w in r["waits_expired"]),
        reconnects=sum(r["reconnects"] for r in rows),
        outcomes=sum((r["outcomes"] for r in rows), Counter()),
        stops=Counter(s for r in rows for s in r["stops"]),
        estimated_usd=round(sum(r["cost"] for r in found), 4),
        completed_minutes=round(seconds / 60, 2),
        completed_usd_per_minute=round(60 * sum(r["cost"] for r in rows) / seconds, 4) if seconds else None,
    )


def paired_delays(pairs):
    """Positive differences mean the second take was later. Keep one-sided observations in the denominators."""
    both = [(a, b) for a, b in pairs if a is not None and b is not None]
    differences = [b - a for a, b in both]

    def median(values):
        return round(float(np.median(values)), 3) if values else None

    return dict(
        both=len(both),
        first_only=sum(a is not None and b is None for a, b in pairs),
        second_only=sum(a is None and b is not None for a, b in pairs),
        neither=sum(a is None and b is None for a, b in pairs),
        first_s=median([a for a, _ in both]),
        second_s=median([b for _, b in both]),
        median_difference_s=median(differences),
        earlier=sum(d < 0 for d in differences),
        later=sum(d > 0 for d in differences),
    )


def script_times(cases, motion, speech):
    """Pair only recorded copies of identical visitor scripts. A scene title alone is insufficient."""
    scenes = {}
    for folder, result in cases:
        if result["failed"]:
            continue
        script = folder.with_name(folder.name + ".talk").read_text()
        if script in scenes:
            raise ValueError(f"Multiple takes of {folder.name} in one arm. Pass one run per folder.")
        scenes[script] = dict(
            first_sound=[(r["n"], r["delay"]) for r in result["timings"]],
            measured=[((r["n"], r["verb"]), r["measured_s"]) for r in motion[str(folder)] if r["verb"] != "still"],
            answer=[((r["n"], r["word"]), r["segment_s"]) for r in speech[str(folder)]["answers"]],
        )
    return scenes


def resample_conversations(groups):
    """Vary the script mix, keeping all paired observations from a conversation together."""
    if len(groups) < 2:
        return None
    rng = np.random.default_rng(70)
    draws = rng.integers(len(groups), size=(5000, len(groups)))
    medians = [np.median(np.concatenate([groups[i] for i in draw])) for draw in draws]
    return np.percentile(medians, [2.5, 97.5]).round(4).tolist()


def compare_times(first, second):
    """Only compare a metric when its full list of observations agrees for the scene."""
    matched = first.keys() & second.keys()
    if not matched:
        raise ValueError("No completed conversations with matching .talk scripts")
    stats = dict(matched=len(matched), first_only=len(first) - len(matched), second_only=len(second) - len(matched))
    for key in ("first_sound", "measured", "answer"):
        pairs, groups, skipped = [], [], 0
        for script in sorted(matched):
            a, b = first[script][key], second[script][key]
            if [k for k, _ in a] != [k for k, _ in b]:
                skipped += 1
                continue
            scene = [(x, y) for (_, x), (_, y) in zip(a, b, strict=True)]
            pairs.extend(scene)
            if deltas := [y - x for x, y in scene if x is not None and y is not None]:
                groups.append(np.asarray(deltas))
        stats[key] = dict(
            skipped_scenes=skipped,
            paired_scenes=len(groups),
            median_resampled_95_s=resample_conversations(groups),
            **paired_delays(pairs),
        )
    return stats


def render(folder, target, figure):
    """The actual simulated pose stream, viewed from the front. Speakers are aligned to the room microphone."""
    pose = np.array([json.loads(line) for line in (folder / "pose.jsonl").read_text().splitlines()])
    times, coords = pose[:, 0], pose[:, 1:]
    start = json.loads((folder / "about.json").read_text())["mic_begins"]
    mic, speaker = (voices.read(folder / name) for name in ("room.wav", "loopy.wav"))
    offset = round(start * voices.RATE)
    mic = np.pad(mic[max(0, -offset) :], (max(0, offset), len(speaker)))[: len(speaker)]
    mixed = target.with_suffix(".wav")
    voices.write(mixed, (speaker + mic) * 0.85, voices.RATE)
    fps = 10
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        "320x320",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-i",
        str(mixed),
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "19",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(target),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as movie:
        for at in np.arange(0.0, len(speaker) / voices.RATE, 1 / fps):
            pixels, _ = figure.draw([np.interp(at, times, axis) for axis in coords.T])
            movie.stdin.write(pixels.tobytes())
    if movie.returncode:
        raise RuntimeError("ffmpeg could not write the review")
    mixed.unlink()


def paired(paths):
    """Keep matching scenes side by side, randomize the arm independently in each."""
    groups = defaultdict(list)
    for path in paths:
        groups[json.loads((path / "about.json").read_text())["name"]].append(path)
    rnd = random.SystemRandom()
    for i, (name, takes) in enumerate(sorted(groups.items()), 1):
        rnd.shuffle(takes)
        for j, folder in enumerate(takes, 1):
            yield f"{i:02}-{j}", name, folder


def take(folder, label):
    """Blind labels for reading. Keep model names available for a deliberate reveal."""
    about = json.loads((folder / "about.json").read_text())
    source, rows = voice_evidence.dialogue(folder, report.load(folder))
    speakers = list(dict.fromkeys(r.get("who") for r in rows if r["kind"] == "said"))
    lines = []
    for row in rows:
        who = "Loopy"
        if row["kind"] == "said":
            who = "Visitor"
            if len(speakers) > 1:
                who += f" {speakers.index(row.get('who')) + 1}"
        words = row["text"]
        if who == "Loopy" and voice_evidence.missing(words):
            words = "[Transcription unavailable]"
        lines.append([round(row["t"], 2), who, words])
    return dict(label=label, source=source, lines=lines, model=about["model"], voice=about["voice"])


def listening_page(scenes):
    # A file opened locally cannot rely on fetch(). Keep untrusted words out
    # of the HTML parser, including a literal closing script tag.
    data = json.dumps(scenes, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return Path(__file__).with_name("listening.html").read_text().replace("<!--TAKES-->", data)


def review(paths, out):
    from loopy.perception.figure import Figure

    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for video review")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    key, scenes = {}, {}
    figure = Figure(front=True)
    try:
        for label, name, folder in paired(paths):
            key[label] = "/".join(folder.parts[-2:])
            scenes.setdefault(name, []).append(take(folder, label))
            render(folder, out / f"{label}.mp4", figure)
    finally:
        figure.close()
    (out / "key.json").write_text(json.dumps(key, indent=2))
    (out / "index.html").write_text(listening_page(scenes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--social", action="store_true", help="Also score directed lines from rooms.talk")
    parser.add_argument("--motion", action="store_true", help="Match simple wishes to writer starts and measured poses")
    parser.add_argument("--voice", action="store_true", help="Check speaker levels, repeated phrases and prompt echoes")
    parser.add_argument(
        "--paired", action="store_true", help="Compare each run with the first on identical .talk scripts"
    )
    parser.add_argument("--audit", type=Path, help="Write a new JSON file with per-scene motion and voice evidence")
    args = parser.parse_args()
    if args.paired and (len(args.paths) < 2 or not all(p.is_dir() for p in args.paths)):
        parser.error("--paired needs at least two run directories")
    audit, reference = {}, None
    for parent in args.paths:
        if parent.is_dir():
            cases = [(p, measurements(p)) for p in folders([parent])]
            stats = summary([result for _, result in cases])
            details = {}
            if args.motion or args.audit or args.paired:
                details = {str(p): body_evidence.measure(p) for p, result in cases if not result["failed"]}
                stats["motion"] = body_evidence.summary([d for rows in details.values() for d in rows])
            speech = {}
            if args.voice or args.audit or args.paired:
                speech = {str(p): voice_evidence.measure(p) for p, result in cases if not result["failed"]}
                stats["voice"] = voice_evidence.summary(speech.values())
            if args.paired:
                try:
                    times = script_times(cases, details, speech)
                    if reference is None:
                        reference = times
                    else:
                        stats["paired_to_first"] = compare_times(reference, times)
                except (ValueError, FileNotFoundError) as error:
                    parser.error(str(error))
            if args.social:
                stats["social"] = manners.counts(
                    [s for p, result in cases if not result["failed"] for s in manners.judge(p)]
                )
            audit[str(parent)] = dict(
                summary=stats,
                albums={str(p): r["album"] for p, r in cases if r.get("album")},
                searches={str(p): r["searches"] for p, r in cases if r.get("searches")},
                scenes=details,
                voice=speech,
                waits_expired={str(p): r["waits_expired"] for p, r in cases if r.get("waits_expired")},
                failed=[str(p) for p, r in cases if r["failed"]],
            )
            print(parent.name, json.dumps(stats, default=np.generic.item))
    if args.audit:
        with args.audit.open("x") as stream:
            json.dump(audit, stream, indent=2, default=np.generic.item, ensure_ascii=False)
    if args.review:
        review([d for d in folders(args.paths) if (d / "outcomes.json").exists()], args.review)


if __name__ == "__main__":
    main()
