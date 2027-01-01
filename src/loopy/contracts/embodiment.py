"""Shared public embodiment contract. No device or provider dependencies."""

import math
from dataclasses import asdict, dataclass

from loopy.contracts.own_sound import valid_sound
from loopy.contracts.performance import read_performance

HORIZONTAL_MAX = 70.0
VERTICAL_MAX = 30.0
MAX_QUEUE_MOVES = 8
QUEUE_MAX_SECONDS = 20.0
BODY_TOOLS = ("move_view", "queue_moves", "set_emotion", "direct_body", "set_body_state")
BODY_MODES = ("valence", "arousal", "exploration")
WAVE_VARIANTS = ("peek", "bounce", "sweep")
BODY_PURPOSES = ("request", "initiative", "release", "speech_accent")
SPEECH_GESTURES = ("nod", "shake", "uncertain", "delivery-curiosity", "delivery-pleased", "delivery-delight")
BODY_AFFECTS = ("curious", "joyful", "calm", "concerned")
EMOTIONS = (
    "joy",
    "trust",
    "fear",
    "surprise",
    "sadness",
    "disgust",
    "anger",
    "anticipation",
)
# Existing composer vocabulary, not a second gesture engine.
EMOTION_PROFILES = dict(
    zip(
        EMOTIONS,
        ("happy", "grateful", "shy", "surprised", "sad", "averse", "firm", "curious"),
        strict=True,
    )
)


def bounded(value, limit):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and -limit <= value <= limit
    )


def valid_move(args):
    return (
        isinstance(args, dict)
        and set(args) == {"horizontal", "vertical"}
        and bounded(args["horizontal"], HORIZONTAL_MAX)
        and bounded(args["vertical"], VERTICAL_MAX)
    )


DANCE_ROUTINES = ("torso_twist", "little_giant", "level_up")
PERFORMANCES = (*DANCE_ROUTINES, 'chicken_peck', 'groovy_sway_and_roll', 'grid_snap', 'happy', 'laugh', 'surprised', 'proud')
LOOK_AROUND = dict(part=("all", "left", "right"), also=("up", "down", "both"), pace=("slow", "normal", "quick"))
MAX_TURN = 90  # degrees in one move
MOVEMENTS = ("nod", "shake", "wiggle", "look_up", "look_down", "look_left", "look_right",
             "tilt_left", "tilt_right", "sleepy")
# A body that runs PerformanceRun lists this among its reactions. Only then is perform offered.
COMPOSES = "composed performances"


def _one_view(around):
    """Whether that is no look all around, but to one place, (yaw, pitch), as for a picture. No model is offered it."""
    at = around.get("at") if around.keys() == {"at"} else None
    return isinstance(at, tuple) and len(at) == 2 and all(type(v) is float and abs(v) <= 90 for v in at)


def valid_body_args(name, args):
    if not isinstance(args, dict):
        return False
    state_fields = {"affect", *BODY_MODES}
    if name in ("set_body_state", "direct_body"):
        if "affect" in args and args["affect"] not in BODY_AFFECTS:
            return False
        if any(not bounded(args[k], 1) or (k != "valence" and args[k] < 0)
               for k in BODY_MODES if k in args):
            return False
        if name == "set_body_state":
            return bool(args) and args.keys() <= state_fields
        purpose = args.get("purpose", "request")
        allowed = {"instruction", "purpose", "hold_across_interruptions"} | state_fields
        if purpose == "release" and args.get("focus") in ("speaker", "attention"):
            allowed.add("focus")
        if purpose == 'request' and 'performance' in args:
            if args['performance'] not in PERFORMANCES or 'movement' in args:
                return False
            allowed.add('performance')
        if purpose == 'request' and 'movement' in args:
            allowed.update(('movement', 'cycles', 'speed', 'size', 'endpoint'))
            if args['movement'].startswith('look_') and type(args.get('degrees')) in (int, float) and 1 <= args['degrees'] <= MAX_TURN:
                allowed.add('degrees')
            count = args.get('cycles', 1)
            if (args['movement'] not in MOVEMENTS or type(count) is not int or not 1 <= count <= 8
                    or args.get('speed', 'normal') not in ('slow', 'normal', 'fast')
                    or args.get('size', 'normal') not in ('small', 'normal', 'large', 'maximum')
                    or args.get('endpoint', 'hold') not in ('return', 'hold')):
                return False
        if purpose == 'request' and 'perform' in args:
            if args.keys() & {'movement', 'performance', 'hold_across_interruptions'}:
                return False
            try:
                read_performance(args['perform'])
            except ValueError:
                return False
            allowed.add('perform')
        if purpose == 'request' and 'look_around' in args:
            around = args['look_around']
            if (args.keys() & {'movement', 'performance', 'perform', 'hold_across_interruptions', 'with_sound'} or not isinstance(around, dict)
                    or not _one_view(around) and any(value not in LOOK_AROUND.get(name, ()) for name, value in around.items())):
                return False
            allowed.add('look_around')
        if purpose == "request" and "with_sound" in args and not args.get("hold_across_interruptions"):
            if not valid_sound(args["with_sound"]):
                return False
            allowed.add("with_sound")
        if purpose == "speech_accent":
            allowed.update(("gesture", "phrase"))
            if (args.get("gesture") not in SPEECH_GESTURES or not isinstance(args.get("phrase"), str)
                    or not 0 < len(args["phrase"].strip()) <= 160):
                return False
        hold = args.get("hold_across_interruptions", False)
        return (purpose in BODY_PURPOSES and args.keys() <= allowed
                and type(hold) is bool and (not hold or purpose == "request")
                and isinstance(args.get("instruction"), str) and 0 < len(args["instruction"].strip()) <= 512)
    if name == "move_view":
        return valid_move(args)
    if name == "queue_moves":
        return (
            set(args) == {"moves"}
            and isinstance(args["moves"], list)
            and 1 <= len(args["moves"]) <= MAX_QUEUE_MOVES
            and all(valid_move(move) for move in args["moves"])
        )
    return (
        name == "set_emotion"
        and set(args) == {"emotion", "valence"}
        and args["emotion"] in EMOTIONS
        and bounded(args["valence"], 1)
    )


@dataclass(frozen=True, slots=True)
class Emotion:
    emotion: str
    valence: float

    def __post_init__(self):
        if self.emotion not in EMOTIONS or not bounded(self.valence, 1):
            raise ValueError("Invalid emotion or valence")

    def summary(self):
        return {**asdict(self), "strength": 0.5}


def style_performance(name, state):
    """Style discretionary reactions; agreement, distress and corrections retain meaning."""
    if state is None or name not in ("amused", "play", "curious", "reflect"):
        return name
    if state.emotion in ("fear", "anger") and name in ("amused", "play", "curious"):
        return "still"
    if state.emotion == "sadness" and name in ("amused", "play"):
        return "support"
    if state.emotion == "disgust" or (state.valence < 0 and name in ("amused", "play")):
        return "reflect"
    if state.emotion == "trust" and name == "curious":
        return "support"
    return name
