"""Generate and verify expressive posture demonstrations for speech and System 2 state."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from pathlib import Path

import cv2
import numpy as np

from loopy.motion.pose_goals import ConversationalGoals

from .actions import json_action
from .controller import pack
from .conversation import PERSONAS, specification
from .conversation_corpus import retime, verify
from .personas import PROFILES, world
from .style_bank import origin

ACTS = ("delight", "curiosity", "disappointment")


def goals(label, style, side, arousal, valence, amount=1.0):
    # Expressive axes are absolute. A response keeps the speaker's current
    # yaw and torso heading and leaves a softer version of the peak posture.
    intensity = (0.82 + 0.26 * arousal + 0.07 * abs(valence)) * style.amplitude * amount
    tempo = style.tempo * (1.12 - 0.27 * arousal)
    poses = []
    for j, (weight, _progress, accent, right, left) in enumerate(style.beats):
        middle = j == int(np.argmax([b[2] for b in style.beats]))
        level = 1.0 if middle else 0.32 + 0.22 * accent
        if label == "curiosity":
            axes = dict(
                roll_deg=side * (5.2 + abs(style.posture[0]) * 0.40) * level,
                forward_mm=3.4 * level,
                lateral_mm=side * 1.2 * level,
                height_mm=1.1 * level,
                pitch_deg=-1.4 * level,
            )
            er, el = (
                (0.18 * right, 1.1 * left) if side > 0 else (1.1 * right, 0.18 * left)
            )
        elif label == "delight":
            axes = dict(
                height_mm=(3.1 + abs(style.posture[4]) * 0.25) * level,
                forward_mm=1.6 * level,
                roll_deg=side * 1.6 * level,
                pitch_deg=-2.6 * level,
            )
            er, el = 0.40 + 0.6 * right, 0.40 + 0.6 * left
        else:
            axes = dict(
                height_mm=-2.9 * level,
                forward_mm=-0.65 * level,
                pitch_deg=6.8 * level,
                roll_deg=side * 1.15 * level,
            )
            er, el = -0.42 - 0.32 * right, -0.42 - 0.32 * left
        axes = {k: v * intensity for k, v in axes.items()}
        axes.update(
            right_antenna_deg=-10 - style.ears[0] * er * intensity,
            left_antenna_deg=10 + style.ears[1] * el * intensity,
        )
        poses.append((axes, max(0.16, 1.12 * tempo * weight), 0.16 if middle else 0.0))
    return poses


def collect(job):
    label, key, g, arousal, phrased = job
    if phrased:
        from .acting_phrases import phrased_goals as performance
    else:
        performance = goals
    cv2.setNumThreads(1)
    valence = (-0.55, 0.75)[g % 2]
    default = key in ("shy", "outgoing")
    profile = ("good-guy" if key == "shy" else "toddler") if default else key
    spec = dict(
        specification(g, 0),
        profile=profile,
        arousal=arousal,
        valence=valence,
        exploration=0.5,
    )
    e = world(spec, Path(BUILD_BAKES), Path(BUILD_VOICES))
    system = PERSONAS[key == "outgoing"] if default else e.personality
    styles = PROFILES[profile]
    rows = []
    for j in range(4):
        side = (-1, 1)[(j + g) % 2]
        t = 150 * j
        state = astuple(e.writer.measured)
        for strength in (1.0, 0.85, 0.70):
            a = pack(
                performance(label, styles, side, arousal, valence, strength),
                ConversationalGoals,
            )
            for candidate in (a, retime(a, e.writer.measured, 1.12)):
                if candidate is None:
                    continue
                try:
                    accepted = verify(e, candidate, t)
                except ValueError:
                    continue
                e.writer.submit(accepted)
                rows.append(
                    dict(
                        kind="delivery-" + label,
                        system=system,
                        modes=[valence, arousal, 0.5],
                        direction=side,
                        origin=origin(state).tolist(),
                        action=json_action(accepted),
                    )
                )
                break
            else:
                continue
            break
        for k in range(150):
            e.writer.step((t + k + 1) / 50)
            e.pose_history.append(e.writer.measured.body)
    return rows


def initialize(bakes, voices):
    global BUILD_BAKES, BUILD_VOICES
    BUILD_BAKES, BUILD_VOICES = bakes, voices


def build(checkpoint, bakes, voices, output, phrased=False):
    jobs = [
        (label, key, g, arousal, phrased)
        for label in ACTS
        for key in (*PROFILES, "shy", "outgoing")
        for g in (96, 97)
        for arousal in (0.35, 0.85)
    ]
    with ProcessPoolExecutor(
        14, initializer=initialize, initargs=(bakes, voices)
    ) as pool:
        rows = [r for rr in pool.map(collect, jobs) for r in rr]
    if len({(r["kind"], r["system"]) for r in rows}) < len(ACTS) * (len(PROFILES) + 2):
        raise ValueError("missing admitted performances for an emotion or personality")
    shutil.copytree(checkpoint, output)
    (output / "delivery-performances.json").write_text(
        json.dumps(rows, separators=(",", ":"))
    )
    print(len(rows), "admitted performances", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "bakes", "voices", "output"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--phrased",
        action="store_true",
        help="use distinct movement timing for each emotion",
    )
    args = p.parse_args()
    build(args.checkpoint, args.bakes, args.voices, args.output, args.phrased)
