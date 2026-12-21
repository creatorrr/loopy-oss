"""Compare held-out role, timing and motion outcomes independently of absolute trajectory matching."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks


def excursion(segment, axis):
    return float(np.ptp(segment[:, axis]))


def nod(segment):
    pitch = segment[:, 1] - segment[0, 1]
    apex = int(pitch.argmax())
    return bool(pitch[apex] >= 3 and pitch[apex] - pitch[apex:].min() >= 2)


def shake(segment):
    yaw = segment[:, 2]
    # Opposed lobes and a return distinguish a shake from a glance toward a speaker.
    return bool(
        find_peaks(yaw, prominence=2)[0].size
        and find_peaks(-yaw, prominence=2)[0].size
        and np.ptp(yaw) >= 5
    )


def case_metrics(root, run):
    samples = defaultdict(list)
    for ep in sorted((root / "test").glob("*/teacher.json")):
        source = json.loads(ep.read_bytes())
        trace = np.load(
            run / f"{ep.parent.name}.npy" if run else ep.parent / "measured.npy"
        )
        for speech in source["audio"]:
            role, act = speech["role"], speech["act"]
            t = speech["at"]
            if act in ("ask", "again"):
                # A delayed System 2 request ends the human-only segment.
                boundary = min(
                    (r["at"] for r in source["requests"] if r["at"] > t),
                    default=len(trace),
                )
                segment = trace[t : min(speech["end"] + 95, boundary)]
                if len(segment) >= 50:
                    samples["human request before System 2, no deliberate nod"].append(
                        int(not nod(segment))
                    )
                continue
            if act not in ("yes", "no", "quote", "unsure"):
                continue
            held = any(d["at"] <= t and d["kind"] == "hold" for d in source["requests"])
            segment = trace[t : min(speech["end"] + 95, len(trace))]
            if role == "self" and held:
                label = "self speech under head hold"
                success = max(excursion(segment, k) for k in (0, 1, 2)) <= 3
            elif role == "self" and act == "yes":
                label = "own agreement with nod"
                success = nod(segment)
            elif role == "self" and act == "no":
                label = "own disagreement with shake"
                success = shake(segment)
            elif role == "self" and act == "unsure":
                label = "own uncertainty with retreat"
                success = float(segment[0, 6] - segment[:, 6].min()) >= 0.002
            else:
                label = (
                    "quotation without nod or shake"
                    if act == "quote" and role == "self"
                    else "ambient speech without nod or shake"
                )
                success = not nod(segment) and not shake(segment)
            samples[label].append(int(success))
        for e in source["decisions"]:
            if e["kind"] not in ("listen", "startle", "ear", "explore", "double"):
                continue
            t = e["tick"]
            clip = trace[t : t + 100]
            label = e["kind"]
            if label == "listen":
                action = e["admitted"]
                if not action["axes"][0][0]:
                    continue
                target = action["target"][0][0] * 50
                success = abs(clip[-1, 2] - target) <= 4
            elif label == "double":
                peaks = find_peaks(clip[:, 1], prominence=2.5)[0]
                held = next(
                    (
                        r["at"]
                        for r in source["requests"]
                        if r["kind"] == "hold" and t < r["at"] < t + 100
                    ),
                    None,
                )
                if held is None:
                    success = len(peaks) >= 2
                else:
                    label = "interrupted double nod, head held"
                    settle = ((held + 11) // 12) * 12 + 8
                    success = (
                        max(
                            excursion(trace[settle : settle + 75], axis)
                            for axis in (0, 1, 2)
                        )
                        <= 3
                    )
            elif label == "explore":
                target = e["measured_end"][2]
                success = abs(clip[-1, 2] - target) <= 4
            elif label == "startle":
                success = clip[0, 6] - clip[:, 6].min() >= 0.002
            else:
                success = (
                    max(excursion(clip, 4), excursion(clip, 5)) >= 5
                    and excursion(clip, 2) < 4
                )
            samples[label].append(int(success))
    return {key: [int(sum(r)), len(r)] for key, r in sorted(samples.items())}


def report(args):
    report = {
        "situation_outcomes": {"verified teacher": case_metrics(args.corpus, None)}
    }
    for label, path in args.run:
        report["situation_outcomes"][label] = case_metrics(args.corpus, Path(path))
    if args.transfer:
        waves = []
        for v in range(2):
            path = args.transfer / f"007-{v}.npy"
            poses = np.load(path)
            waves.append(poses)
        timings = json.loads(args.clips.read_text())["clips"]
        responses = {}
        for role, trace in zip(("self", "room"), waves, strict=True):
            results = []
            for clip in timings:
                segment = trace[
                    round((1 + clip["start"]) * 50) : round(
                        (1 + clip["end"] + 1.7) * 50
                    )
                ]
                results.append(
                    dict(
                        act=clip["act"],
                        transcript=clip.get("offline_transcript", clip["heard"]),
                        nod=nod(segment),
                        shake=shake(segment),
                        retreat_mm=float(1000 * (segment[0, 6] - segment[:, 6].min())),
                    )
                )
            responses[role] = results
        report["private_gemini_audio_replay"] = dict(
            clips=responses,
            seconds=len(waves[0]) / 50,
            max_pose_delta=np.max(abs(waves[0] - waves[1]), axis=0).tolist(),
            audio_sha256=sha256(args.audio.read_bytes()).hexdigest(),
        )
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--run", nargs=2, action="append", default=[])
    p.add_argument("--transfer", type=Path)
    p.add_argument("--audio", type=Path)
    p.add_argument("--clips", type=Path)
    report(p.parse_args())
