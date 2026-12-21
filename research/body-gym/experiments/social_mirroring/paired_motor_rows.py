"""Build writer-rehearsed, matched training decisions at reviewed camera wave onsets."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from body_gym.actions import empty_action, json_action
from body_gym.conversation_contract import AXES, FACTOR, FIELD, IDLE
from body_gym.social_gestures import SocialGestures
from body_gym.waypoint_timing import rehearses

from loopy.motion.pose_goals import ConversationalGoals


class KnownStyles:
    """Pass exact canonical style prompts to the motor head in this teacher replay."""

    def __init__(self, styles):
        self.systems = [entry["system"] for entry in styles]
        self.language = self

    def resolve(self, policy, texts):
        if not all(s in self.systems for s in texts):
            raise ValueError("Unknown canonical style")
        return texts

    def style_index(self, obs):
        return self.systems.index(obs["performance_style"])

    def request(self, text):
        return "release" if text == IDLE else "other"


# Conservative prefixes reviewed against the archived utterance transcripts. One
# requested delight came back as a question; exclude it from delight supervision.
PREFIX_SECONDS = {
    "yes": (1.0, 1.0, 1.2, 1.3),
    "no": (1.0, 1.0, 1.0, 1.0),
    "unsure": (2.0, 1.5, 1.3, 1.8),
    "delight": (3.0, None, 2.2, 1.0),
}


def clip_prefix(root, source, name, seconds):
    dest = root / "audio" / f"{name}-{round(seconds * 1000)}ms.wav"
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        temp = dest.with_suffix(".part.wav")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-t",
                str(seconds),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(temp),
            ],
            check=True,
        )
        temp.replace(dest)
    return str(dest.relative_to(root))


def archived_impact(folder, split, actor_index):
    panel = "held" if split == "test" else "dev"
    rows = [
        r
        for path in sorted((folder / (panel + "-ears")).glob("rows-*.json"))
        for r in json.loads(path.read_text())
        if r["kind"] == "loud" and r["mode"] == "attend"
    ]
    scene = rows[actor_index % len(rows)]
    mark = next(m for m in scene["marks"] if m["t"] >= scene["on"])
    with np.load(folder / (panel + "-ears") / (scene["key"] + ".npz")) as data:
        state = data["poses"][mark["t"]].tolist()
    packet = {k: np.array(mark[k]) for k in ("axes", "target", "seconds")}
    packet.update(count=mark["count"], room_impact=True)
    return (
        scene,
        mark,
        state,
        packet,
        folder / (panel + "-audio") / (scene["audio"] + ".wav"),
    )


def build(root, library, labels):
    styles = json.loads(
        (
            library / "loopy-performance-v4/checkpoint-semantic/style-language.json"
        ).read_text()
    )
    proxy = SimpleNamespace(style_bank=KnownStyles(styles))
    head = SocialGestures(library / "loopy-room-expansion-v54/loss/fine.npz")
    bank = json.loads(
        (
            library / "loopy-performance-v4/checkpoint-semantic/style-bank.json"
        ).read_text()
    )
    semantic = {
        k: [r for r in bank["samples"] if r["kind"] == k]
        for k in ("shake", "uncertain")
    }
    limits = np.array([ConversationalGoals.limits[k] for k in AXES])
    audit, decisions = [], []
    with labels.open() as stream:
        cues = [
            r
            for r in csv.DictReader(stream)
            if r["view"] == "rgb" and r["wave_ticks"] and r["wave_ticks"] != "unclear"
        ]
    for cue in cues:
        actor, clip = cue["actor"], cue["clip"]
        index = "abcd".index(actor)
        tick = int(cue["wave_ticks"].split("-")[0])
        split = "test" if actor == "d" else "train"
        # These are simulated starting poses. Every ownership alternative sees the same pose and pixels.
        scene, mark, state, impact, impact_wav = archived_impact(
            library / "loopy-conversation-startle-v41", split, index
        )
        speech = library / "loopy-performance-v4/turns" / split / f"{index:02d}-0"
        for style in (1, 2, 3, 8):
            for strength in (0.15, 0.85):
                modes = [0.55, strength, 0.5]
                for act, kind in (("no", "shake"), ("unsure", "uncertain")):
                    # Replay a verified demonstration at its actual origin. Keep source-role
                    # alternatives at identical camera exposure, body pose, personality and audio.
                    pool = [
                        r
                        for r in semantic[kind]
                        if r["system"] == styles[style]["system"]
                    ]
                    if not pool:
                        continue
                    demo = min(pool, key=lambda r: abs(r["modes"][1] - strength))
                    origin = np.zeros(9)
                    origin[FIELD] = np.array(demo["origin"]) * limits / FACTOR
                    wire = demo["action"]
                    ok = rehearses(wire, origin)
                    seconds = PREFIX_SECONDS[act][index]
                    prefix = clip_prefix(
                        root, speech / (act + ".wav"), f"{actor}-{act}", seconds
                    )
                    for source in ("own", "room"):
                        result = wire if source == "own" else empty_action(9)
                        case = source + "-" + act
                        base = dict(
                            actor=actor,
                            split=split,
                            video=f"videos/{actor}/{clip}.mp4",
                            tick=tick,
                            fps=8,
                            case=case,
                            style=style,
                            arousal=demo["modes"][1],
                        )
                        audit.append(
                            dict(**base, count=int(result["count"]), admitted=bool(ok))
                        )
                        if ok:
                            decisions.append(
                                dict(
                                    **base,
                                    system=demo["system"],
                                    modes=demo["modes"],
                                    instruction=IDLE,
                                    synthetic_camera=True,
                                    state=origin.tolist(),
                                    audio=dict(
                                        path=prefix,
                                        source=source,
                                        available_s=seconds,
                                        archive_path=str(
                                            (speech / (act + ".wav")).relative_to(
                                                library
                                            )
                                        ),
                                        alignment="constructed",
                                    ),
                                    source_event=case,
                                    supervision_scope="semantic gesture admission"
                                    if source == "room"
                                    else "motor packet",
                                    action=json_action(result),
                                    motor_target_source="verified style-bank demonstration",
                                )
                            )
                for case in (
                    "mirror",
                    "hold",
                    "requested-wave",
                    "own-yes",
                    "own-delight",
                    "room-yes",
                    "room-impact",
                ):
                    if case == "room-impact" and (
                        style != scene["style"] or strength != scene["arousal"]
                    ):
                        continue
                    obs = dict(
                        instruction=IDLE,
                        system=styles[style]["system"],
                        state=state,
                        modes=modes,
                        remaining=[0.0],
                        hand_wave_stamp=tick / 8,
                        affect="calm",
                    )
                    packet = empty_action(9)
                    audio = None
                    if case in ("hold", "requested-wave"):
                        obs.update(
                            system2_directed=True,
                            system2_first_observation=True,
                            instruction="Hold your head still."
                            if case == "hold"
                            else "Wave back.",
                        )
                    if case in ("own-yes", "own-delight", "room-yes"):
                        act = "delight" if case == "own-delight" else "yes"
                        seconds = PREFIX_SECONDS[act][index]
                        if seconds is None:
                            continue
                        path = speech / (act + ".wav")
                        audio = dict(
                            path=str(path.relative_to(library)),
                            source="room" if case == "room-yes" else "own",
                            available_s=seconds,
                            alignment="constructed",
                        )
                        if case == "room-yes":
                            obs.update(sound_direction=[1, 1, 0])
                        else:
                            obs.update(playback_turn="utterance")
                            packet.update(
                                count=1,
                                playback_turn="utterance",
                                playback_phrase=0,
                                playback_gesture="nod"
                                if case == "own-yes"
                                else "delivery-delight",
                            )
                    if case == "room-impact":
                        obs.update(
                            room_onset_age=(mark["t"] - scene["on"]) / 50,
                            sound_direction=[1, 1, scene["bearing"]],
                        )
                        audio = dict(
                            path=str(impact_wav.relative_to(library)),
                            source="room",
                            available_s=mark["t"] / 50,
                            bearing_deg=scene["bearing"],
                            alignment="archived-impact",
                        )
                        packet = impact
                    if audio and not (library / audio["path"]).is_file():
                        raise FileNotFoundError(audio["path"])
                    if audio:
                        prefix = clip_prefix(
                            root,
                            library / audio["path"],
                            f"{actor}-{case}",
                            audio["available_s"],
                        )
                        audio.update(archive_path=audio["path"], path=prefix)
                    valences = (
                        (0.55, -0.40)
                        if case in ("mirror", "requested-wave", "hold")
                        else (0.55,)
                    )
                    for valence in valences:
                        obs["modes"] = [valence, strength, modes[2]]
                        result = head.replace(proxy, obs, packet)
                        # A marked phrase only supplies a semantic cue here. Dropped motor proposals cannot
                        # be relabeled as successful zero-valued playback gestures.
                        fallback = case.startswith("own-") and result is packet
                        wire = {
                            k: result[k] for k in ("count", "axes", "target", "seconds")
                        }
                        admitted = not fallback and (
                            not wire["count"] or rehearses(wire, state)
                        )
                        base = dict(
                            actor=actor,
                            split=split,
                            video=f"videos/{actor}/{clip}.mp4",
                            tick=tick,
                            fps=8,
                            case=case,
                            style=style,
                            arousal=strength,
                            valence=valence,
                        )
                        audit.append(
                            dict(
                                **base,
                                count=int(result["count"]),
                                admitted=bool(admitted),
                            )
                        )
                        if admitted:
                            decisions.append(
                                dict(
                                    **base,
                                    system=obs["system"],
                                    modes=obs["modes"],
                                    instruction=obs["instruction"],
                                    synthetic_camera=True,
                                    state=state,
                                    audio=audio,
                                    source_event=case,
                                    supervision_scope="social gesture admission"
                                    if case == "room-yes"
                                    else "motor packet",
                                    action=json_action(wire),
                                    motor_target_source="archived room response"
                                    if case == "room-impact"
                                    else "conditional social motor teacher",
                                )
                            )
    for name, rows in [("paired-motor", decisions), ("paired-admissions", audit)]:
        with (root / (name + ".jsonl")).open("w") as stream:
            for r in rows:
                stream.write(json.dumps(r) + "\n")
    for case in sorted({r["case"] for r in audit}):
        rows = [r for r in audit if r["case"] == case]
        print(
            case,
            "admitted",
            sum(r["admitted"] for r in rows),
            "/",
            len(rows),
            "active",
            sum(r["admitted"] and r["count"] > 0 for r in rows),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "library", "labels"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    build(a.root, a.library, a.labels)
