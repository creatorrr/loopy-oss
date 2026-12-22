"""Frozen copies of the runtime tool enums. Tests fail if these drift.

Do not import reachy_motion here (face-tracking work owns that module).
"""

MOTION_ACTIONS = (
    "nod",
    "shake",
    "antennas",
    "look_left",
    "look_right",
    "look_up",
    "look_down",
    "center",
    "track_face",
    "stop",
)

POSES = (
    "alarm",
    "anticipate",
    "attentive",
    "command",
    "counsel",
    "deadpan",
    "detective",
    "dream",
    "explorer",
    "follow",
    "glance",
    "lean",
    "neutral",
    "night",
    "notice",
    "orient",
    "peek",
    "perk",
    "rest",
    "smug",
    "startle",
    "sulk",
    "watch",
    "wistful",
    "work",
)

GESTURES = (
    "agree",
    "beat_nod",
    "blink",
    "check_in",
    "curiosity",
    "disagree",
    "exhale",
    "inhale",
    "nod",
    "nuzzle",
    "play_invite",
    "shake",
    "sigh",
)

MOVE_PALETTE = (
    "agree",
    "annoyed",
    "attentive",
    "bored",
    "calm",
    "confused",
    "curious",
    "disagree",
    "excited",
    "grateful",
    "happy",
    "helpful",
    "laugh",
    "oops",
    "proud",
    "relief",
    "sad",
    "scared",
    "shy",
    "success",
    "surprised",
    "thoughtful",
    "tired",
    "waiting",
    "welcoming",
)

DANCES = (
    "level_up",
    "little_giant",
    "torso_twist",
    "chicken_peck",
    "chin_lead",
    "dance1",
    "dance2",
    "dance3",
    "dizzy_spin",
    "grid_snap",
    "groovy_sway_and_roll",
    "head_tilt_roll",
    "interwoven_spirals",
    "jackson_square",
    "neck_recoil",
    "pendulum_swing",
    "polyrhythm_combo",
    "sharp_side_tilt",
    "side_glance_flick",
    "side_peekaboo",
    "side_to_side_sway",
    "simple_nod",
    "stumble_and_recover",
    "uh_huh_tilt",
    "yeah_nod",
)


def motion_actions(*, tracking: bool) -> tuple[str, ...]:
    if tracking:
        return MOTION_ACTIONS
    return tuple(name for name in MOTION_ACTIONS if name != "track_face")


def express_names(*, recorded_moves: bool) -> tuple[str, ...]:
    names = set(POSES) | set(GESTURES)
    if recorded_moves:
        names.update(MOVE_PALETTE)
        names.update(DANCES)
    return tuple(sorted(names))
