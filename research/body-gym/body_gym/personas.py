"""Performance directions for the matched conversational personality expansion."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .conversation import Conversation, specification


@dataclass(frozen=True)
class Profile:
    name: str
    direction: str
    tempo: float
    amplitude: float
    scan_period: float
    # peak roll, pitch, forward, lateral and lift (degrees and millimetres)
    posture: tuple[float, ...]
    # right and left excursions from relaxed antennas, in anatomical coordinates
    ears: tuple[float, float]
    # relative travel, gaze progress, posture intensity, right/left ear intensity
    beats: tuple[tuple[float, ...], ...]


PROFILES = {
    "astromech": Profile(
        "Chirpy astromech",
        "Notice in a quick antenna ripple. Register the source with your head, then let the torso catch up and click into a still finish.",
        0.82,
        1.00,
        0.82,
        (2.5, 0, 1.5, 1, 3.5),
        (32, 30),
        (
            (0.26, 0.10, 0.1, 1, 0),
            (0.44, 0.88, 1, 0.35, 1),
            (0.30, 1, 0.35, 0.55, 0.30),
        ),
    ),
    "toddler": Profile(
        "Curious toddler",
        "Lead with a whole-body peek. Rise a little too far, bounce once, and settle closer with both antennas still curious.",
        0.86,
        1.18,
        0.70,
        (4.5, -2.5, 5, 1.5, 6),
        (36, 34),
        (
            (0.45, 0.83, 1.15, 1, 1),
            (0.23, 0.96, 0.25, 0.25, 0.30),
            (0.32, 1, 0.70, 0.70, 0.65),
        ),
    ),
    "goth": Profile(
        "Understated goth",
        "Keep a low center and a quiet gaze. A single antenna notices first. Give a slow, oblique look and leave a small asymmetry behind.",
        1.20,
        0.80,
        1.25,
        (-8, 2.5, -3, -1.5, -4.5),
        (-5, 27),
        ((0.36, 0.08, 0.20, 0.05, 0.90), (0.64, 1, 0.85, 0.70, 0.55)),
    ),
    "military": Profile(
        "Formal military bearing",
        "Hold a level, upright bearing. Turn your torso and head together, bring both antennas up in unison, then stop cleanly at attention.",
        0.90,
        0.88,
        1.05,
        (0, 0, 1, 0, 4.2),
        (26, 26),
        ((0.72, 1, 1, 1, 1), (0.28, 1, 0.95, 0.62, 0.62)),
    ),
    "california-teen": Profile(
        "Irritated California teenager",
        "Take a beat before acknowledging someone. Give a sideways head roll and one late antenna flick, then settle into a relaxed sideways lean.",
        1.06,
        1.02,
        1.12,
        (10, -2, -3, 3, 1),
        (34, -5),
        (
            (0.31, 0.05, 0.14, 0.05, 0.15),
            (0.39, 0.88, 0.95, 0.20, 0.35),
            (0.30, 1, 0.65, 1, 0.05),
        ),
    ),
    "sulking": Profile(
        "Sulking brat",
        "Pull back and lower both antennas. Keep watching from a low posture. Let one antenna give away your interest only after the head has settled.",
        1.17,
        1.00,
        1.44,
        (-3.5, 4, -6, -2, -4.5),
        (-23, -28),
        ((0.45, 0.48, 1, 0.95, 0.95), (0.32, 1, 0.95, 1, 1), (0.23, 1, 0.85, 0.35, 1)),
    ),
    "princess": Profile(
        "Innocent storybook princess",
        "Carry your head high. Float toward a new voice with a gentle incline, opening the antennas smoothly and settling with a small, poised return.",
        1.12,
        0.93,
        0.97,
        (6.5, -1.8, 3.5, 1, 4.5),
        (22, 24),
        (
            (0.28, 0.22, 0.36, 0.20, 0.45),
            (0.48, 0.87, 1, 0.87, 1),
            (0.24, 1, 0.70, 0.70, 0.75),
        ),
    ),
    "good-guy": Profile(
        "Easygoing good guy",
        "Give the speaker room. Lean in with a steady, friendly gaze. Your antennas respond as a relaxed pair, one following the other, then soften.",
        1.00,
        1.00,
        0.94,
        (-1.5, 0.7, 6, 0, 1.4),
        (24, 23),
        (
            (0.44, 0.69, 0.74, 0.85, 0.36),
            (0.30, 1, 1, 0.85, 0.95),
            (0.26, 1, 0.64, 0.42, 0.50),
        ),
    ),
}

POSTURE_AXES = ("roll_deg", "pitch_deg", "forward_mm", "lateral_mm", "height_mm")
EAR_AXES = ("right_antenna_deg", "left_antenna_deg")


def name(spec):
    if "clip" in spec:
        return f"{spec['clip'].split('/')[-1][:-4]}-{spec['condition']}"
    key = f"{spec['group']:03}-{spec['variant']}"
    if "profile" in spec:
        key += "-" + spec["profile"]
    if "affect_probe" in spec:
        key += "-" + spec["affect_probe"]
    return key


def worlds():
    # Retain the original room, speaker and wording boundaries.
    quotas = {
        "speech": (18, 3, 3),
        "environment": (10, 1, 1),
        "explore": (4, 1, 1),
        "instruction": (4, 1, 1),
    }
    rng = np.random.default_rng(8327)
    for family, counts in quotas.items():
        for split, count in zip(("train", "validation", "test"), counts, strict=True):
            groups = [
                g
                for g in range(192)
                if (s := specification(g, 0))["family"] == family
                and s["split"] == split
            ]
            for g in sorted(rng.choice(groups, size=count, replace=False).tolist()):
                for variant, profile in product(range(4), PROFILES):
                    spec = specification(g, variant)
                    # The two matched pairs cross the same exploration strengths
                    # with every persona. No persona monopolizes a mode strength.
                    spec.update(
                        profile=profile,
                        exploration=(0.25, 0.85)[(variant // 2 + g // 8) % 2],
                    )
                    yield spec

    # Cross valence and arousal on the same two self-speech scenes, free or held.
    # These use existing split-specific source groups and disjoint audio across splits.
    for g in (0, 6, 7):
        for variant, profile, (vname, valence), (aname, arousal) in product(
            (0, 2),
            PROFILES,
            (("low", -0.60), ("high", 0.8)),
            (("low", 0.35), ("high", 0.85)),
        ):
            yield dict(
                specification(g, variant),
                profile=profile,
                exploration=0.5,
                valence=valence,
                arousal=arousal,
                affect_probe=f"v-{vname}-a-{aname}",
            )


class PersonaConversation(Conversation):
    def __init__(self, spec, bakes, voices):
        self.style = PROFILES[spec["profile"]]
        super().__init__(spec, bakes, voices)
        self.personality = (
            "You are Loopy. "
            + self.style.direction
            + " Respect a held head and deliberate instructions."
        )

    def beat(self, t, kind, side):
        # Personality changes how long an environmental acknowledgement takes.
        # Holds and deliberate System 2 requests retain their original onset.
        if kind in ("listen", "ear", "startle"):
            delay = {
                "astromech": 0,
                "toddler": 3,
                "goth": 25,
                "military": 0,
                "california-teen": 17,
                "sulking": 23,
                "princess": 10,
                "good-guy": 5,
            }[self.spec["profile"]]
            t += min(6, delay) if kind == "startle" else delay
        super().beat(t, kind, side)

    def scan_interval(self):
        return round((580 - 305 * self.explore) * self.style.scan_period)

    @property
    def gain(self):
        return (
            0.72 + 0.30 * self.spec["arousal"] + 0.08 * self.spec["valence"]
        ) * self.style.amplitude

    @property
    def tempo(self):
        return self.style.tempo * (1.10 - 0.24 * self.spec["arousal"])

    def shape_residual(self, curve, source_ticks):
        # Apply style to an unanchored candidate, then pass its whole shape
        # through the same verifier as the unstyled teacher.
        curve = curve.copy() * self.gain
        phase = np.sin(np.linspace(0, np.pi, len(curve))) ** 2
        roll, pitch, x, y, z = self.style.posture
        side = self.spec["side"]
        accent = np.array(
            [
                side * roll,
                pitch,
                0,
                0,
                -self.style.ears[0],
                self.style.ears[1],
                x / 1000,
                side * y / 1000,
                z / 1000,
            ]
        )
        curve += phase[:, None] * accent[None, :] * 0.35
        return curve, min(96, max(40, 2 * round(source_ticks * self.tempo / 2)))

    def goals(self, kind, side):
        base = super().goals(kind, side)
        if kind == "hold":
            return base
        held = self.state(self.now)["kind"] == "hold"
        ears = dict(
            zip(EAR_AXES, (-self.style.ears[0], self.style.ears[1]), strict=True)
        )
        rest = dict(zip(EAR_AXES, (-10.0, 10.0), strict=True))
        if kind in ("nod", "shake", "double") and not held:
            # Retain the semantic lobes, including both requested nods.
            scale = min(self.tempo, 1.88 / sum(t + h for _, t, h in base))
            return [
                (
                    {
                        **axes,
                        **{
                            k: rest[k]
                            + ears[k] * self.gain * (0.55 if i % 2 == 0 else 0.15)
                            for k in ears
                        },
                    },
                    t * scale,
                    h * scale,
                )
                for i, (axes, t, h) in enumerate(base)
            ]
        if kind in ("center", "release", "recover") and not held:
            axes, t, h = base[0]
            return [
                (
                    {**dict.fromkeys(POSTURE_AXES, 0.0), **rest, **axes},
                    t * self.tempo,
                    h,
                )
            ]
        target = base[0][0]
        p = self.writer.measured
        total = (1.18 if kind in ("listen", "scan", "explore") else 0.96) * self.tempo
        # The event fixes the gaze goal or retreat. The prompt shapes the lead,
        # paired antenna phrasing, posture, and follow-through.
        goals = []
        for weight, progress, posture, right, left in self.style.beats:
            axes = {
                k: rest[k] + ears[k] * self.gain * amount
                for k, amount in zip(EAR_AXES, (right, left), strict=True)
            }
            if not held:
                for k, value, sign in zip(
                    POSTURE_AXES, self.style.posture, (side, 1, 1, side, 1), strict=True
                ):
                    axes[k] = target.get(k, 0.0) + value * posture * self.gain * sign
                for k, origin in (("yaw_deg", p.yaw), ("body_yaw_deg", p.body)):
                    if k in target:
                        fraction = progress
                        if k == "body_yaw_deg" and self.spec["profile"] in (
                            "astromech",
                            "toddler",
                        ):
                            fraction = progress**2
                        destination = target[k]
                        if k == "body_yaw_deg" and self.spec["profile"] == "military":
                            destination = 0.93 * target["yaw_deg"]
                        axes[k] = origin + fraction * (destination - origin)
                if kind in ("uncertain", "startle"):
                    axes["forward_mm"] = min(-2.6, axes["forward_mm"])
            goals.append((axes, max(0.12, total * weight), 0.0))
        return goals

    def fallback(self, t):
        from loopy.motion.pose_goals import ConversationalGoals

        from .controller import pack

        return pack(super().goals(*self.beats[t]), ConversationalGoals)


def world(spec, bakes, voices):
    return (PersonaConversation if "profile" in spec else Conversation)(
        spec, bakes, voices
    )
