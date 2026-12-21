"""Seeded paired directions and tempos for the System 1 imitation curriculum."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from loopy.motion.pose_goals import AXES

from .actions import empty_action
from .audio import RATE, VOICES, speak
from .controller import body_matrix, pack
from .env import AFFECTS, FAMILIES, PROMPT, BodyGym
from .scene import ROOMS, H, W
from .teacher import demonstration

GESTURES = (
    "tilt",
    "turn",
    "look_vertical",
    "torso",
    "antennas",
    "one_antenna",
    "height",
    "level",
    "nod",
    "shake",
    "scan",
    "sequence",
)
PRIMARY_TASKS = (*GESTURES, *FAMILIES, "attend_person")
TIMED = ("double_nod", "greet", "absolute_turn")
GESTURES = (*GESTURES, *TIMED)
TASKS = (*PRIMARY_TASKS, *TIMED)
GROUPS = {"train": 32, "validation": 4, "test": 4}
OFFSETS = {"train": 120000, "validation": 220000, "test": 320000}
TEMPOS = ("quick", "normal", "slow")
SPLITS = tuple(GROUPS)
# Hand-marked face centers in the two 400 x 250 previews of each spherical bake.
FACE = {
    "community-kitchen": ((170, 116), (148, 116)),
    "coworking-lounge": ((216, 102), (187, 102)),
    "home-office": ((255, 113), (224, 113)),
    "library": ((223, 131), (206, 131)),
    "music-room": ((198, 124), (163, 124)),
    "pottery-studio": ((225, 135), (208, 135)),
}
SYSTEMS = (
    PROMPT,
    "You are Loopy, a small expressive robot. Follow the latest direction and listen for pauses.",
    "Use Loopy's head, torso and antennas to respond to the conversation. Respect requested timing.",
    "You are Loopy. Pay attention to people and use clear, deliberate movements.",
)

# First four forms train; the final two forms are reserved for validation and test.
FORMS = {
    "double_nod": (
        "Nod twice with a pause between nods",
        "Give two distinct nods",
        "Dip and return twice",
        "Say yes twice with your head",
        "Show two nods separated by a pause",
        "Give me a pair of nods with a break in between",
    ),
    "greet": (
        "Look {side}, perk your antennas, then face forward",
        "Greet the {side} side: turn, lift your feelers, and turn back",
        "Glance {side}, raise your antennas, then center yourself",
        "Face {side}, perk up, and come back to center",
        "Turn {side} to greet someone, lift your feelers, and face forward again",
        "Look {side}, lift both antennas, then turn back to the front",
    ),
    "absolute_turn": (
        "Turn your head to {deg} degrees {side} of center",
        "Aim {deg} degrees to the {side} of straight ahead",
        "Face an absolute angle of {deg} degrees {side}",
        "Set your heading to {deg} degrees {side} of center",
        "Point your nose {deg} degrees {side} of center",
        "From straight ahead, face {deg} degrees to your {side}",
    ),
    "tilt": (
        "Tilt your head to your {side}",
        "Lean your head {side}",
        "Tip your head toward your {side} shoulder",
        "Give me a head tilt to the {side}",
        "Let your head lean over to the {side}",
        "Cock your head to your {side}",
    ),
    "turn": (
        "Look {side}",
        "Turn your head to the {side}",
        "Face a little to your {side}",
        "Point your nose {side}",
        "Aim your gaze to your {side}",
        "Turn to face the {side}",
    ),
    "look_vertical": (
        "Look {vertical}",
        "Point your nose {vertical}",
        "Angle your gaze {vertical}",
        "Look {vertical} with your head",
        "Direct your gaze {vertical}",
        "Tip your chin {vertical}",
    ),
    "torso": (
        "Turn your base {side}",
        "Rotate your torso to the {side}",
        "Swivel your body {side}",
        "Point your body to your {side}",
        "Swing your base toward the {side}",
        "Turn your torso {side} while keeping your gaze",
    ),
    "antennas": (
        "{ears} both antennas",
        "{ears} your two feelers",
        "{ears} your antennas together",
        "Use both antennas and move them {vertical}",
        "Move both antenna tips {vertical}",
        "Let your pair of feelers move {vertical}",
    ),
    "one_antenna": (
        "Raise only your {side} antenna",
        "Lift the {side} feeler",
        "Put your {side} antenna up",
        "Raise the antenna on your {side}",
        "Perk up your {side} feeler alone",
        "Lift just the {side} antenna for me",
    ),
    "height": (
        "Move your head {vertical} without pitching it",
        "{lift} your head vertically",
        "Slide your head {vertical}",
        "Keep looking forward and move your head {vertical}",
        "Change your head height {vertical}",
        "Move straight {vertical} with your gaze level",
    ),
    "level": (
        "Straighten your head",
        "Level your head",
        "Bring your head upright",
        "Undo the head tilt",
        "Return your head to level",
        "Take the lean out of your head",
    ),
    "nod": (
        "Nod once",
        "Give a single nod",
        "Dip your head and bring it back",
        "Make one nod of agreement",
        "Acknowledge me with one nod",
        "Give me a single yes with your head",
    ),
    "shake": (
        "Shake your head once, starting {side}",
        "Say no with your head; start {side}",
        "Shake your head from {side} to the other side",
        "Give one head shake beginning {side}",
        "Make one no gesture, {side} first",
        "Start to your {side} and shake your head no",
    ),
    "scan": (
        "Look {side}, then return to center",
        "Glance {side} and face forward again",
        "Check to your {side} and come back",
        "Look briefly to your {side}, then center",
        "Sweep your gaze {side} and bring it back",
        "Take a look {side} before facing front again",
    ),
    "sequence": (
        "Tilt {side} and hold",
        "Lean your head {side} for me",
        "Tip your head over to the {side}",
        "Tilt to your {side} side",
        "Start with a head lean {side}",
        "First incline your head to the {side}",
    ),
    "pursuit": (
        "Follow the {color} car",
        "Track the {color} car",
        "Keep watching the {color} toy",
        "Keep the {color} car centered",
        "Stay with the moving {color} car",
        "Keep your eyes on the {color} car",
    ),
    "group": (
        "Keep both cars in view",
        "Watch the two cars together",
        "Frame both toy cars",
        "Look between the moving cars",
        "Keep the pair of cars in your shot",
        "Watch both cars at the same time",
    ),
    "occlude": (
        "Follow the {color} car past the block",
        "Find the {color} car again when it reappears",
        "Watch the {color} car through the occlusion",
        "Reacquire the {color} toy after it passes behind the box",
        "Stay with the {color} car as it hides",
        "Keep following the {color} one when it emerges",
    ),
    "switch": (
        "Track the {color} car now",
        "Follow the {color} one",
        "Switch your attention to the {color} car",
        "Focus on the {color} toy",
        "Make the {color} car your target",
        "Watch the one that's {color}",
    ),
    "interrupt": (
        "Follow the {color} toy car",
        "Watch the {color} car for now",
        "Keep the {color} car in view",
        "Track the {color} toy",
        "Keep up with the {color} car",
        "For now follow the {color} one",
    ),
    "express": (
        "Show how you feel",
        "Express your mood with your posture",
        "Let your antennas show your feelings",
        "Act out your emotional state",
        "Show me that feeling with your body",
        "Use your posture to convey your mood",
    ),
    "listen": (
        "Listen and nod when the speaker pauses",
        "Wait until the voice pauses to acknowledge it",
        "Nod after they finish talking",
        "Listen first, then acknowledge the pause",
        "Let the speaker finish before nodding",
        "Give a listening nod when the voice goes quiet",
    ),
    "idle": (
        "Rest quietly",
        "Hold still",
        "Keep your present pose",
        "Stay where you are",
        "Let your body remain still",
        "Wait here without moving",
    ),
    "attend_person": (
        "Look at the person",
        "Face the person nearby",
        "Center the person's face",
        "Look toward the person across the table",
        "Turn your gaze to the person in front of you",
        "Look at the face across from you",
    ),
}
SPEED_WORDS = (
    (
        ("Quickly", "Briskly", "In a quick motion", "Right away"),
        ("At an easy pace", "Normally", "At a moderate speed", ""),
        ("Very slowly", "Take your time", "Gradually", "With a slow movement"),
    ),
    (("At a brisk pace",), ("At your regular pace",), ("In slow motion",)),
    (("Make it quick",), ("At a steady pace",), ("Go slowly",)),
)
SPEECH = (
    (
        "Good morning, are you there?",
        "I think I found it.",
        "Can we watch that one?",
        "One moment please.",
        "There it is!",
        "Listen to this.",
        "That looks interesting.",
        "Hello there, little robot.",
    ),
    ("We can try again.", "Thanks for listening.", "Did that catch your eye?"),
    ("I have something to show you.", "Give me a second.", "Now it is your turn."),
)


def teacher_curves(traces):
    raw = Path(traces).read_bytes()
    curves = {}
    for line in raw.splitlines():
        trial = json.loads(line)
        if not trial["passed"] or trial["receipts"][-1]["state"] != "completed":
            continue
        trace = np.asarray(trial["measured"])
        onset = next(
            x["at"] for x in trial["receipts"] if x["state"] == "first_writer_output"
        )
        duration = trial["receipts"][-1]["at"] - onset
        ts = np.linspace(0, duration, 101)
        roll = np.interp(ts, trace[:, 0] - onset, trace[:, 1])
        normalized = np.clip((roll - roll[0]) / (roll[-1] - roll[0]), 0, 1)
        curves[f"{trial['arm']}/{trial['case']}"] = normalized.tolist()
    if len(curves) != 4:
        raise ValueError("Expected four completed teacher tilt traces")
    return dict(sha256=hashlib.sha256(raw).hexdigest(), curves=curves)


def episode_index(split, repeat, task, condition):
    if task in PRIMARY_TASKS:
        return (repeat * len(PRIMARY_TASKS) + PRIMARY_TASKS.index(task)) * 6 + condition
    return (
        GROUPS[split] * len(PRIMARY_TASKS) + repeat * len(TIMED) + TIMED.index(task)
    ) * 6 + condition


def specification(split, index):
    group, condition = divmod(index, 6)
    if group < GROUPS[split] * len(PRIMARY_TASKS):
        repeat, task_id = divmod(group, len(PRIMARY_TASKS))
    else:
        repeat, extra_id = divmod(
            group - GROUPS[split] * len(PRIMARY_TASKS), len(TIMED)
        )
        task_id = len(PRIMARY_TASKS) + extra_id
    task = TASKS[task_id]
    if task in ("level", "nod", "double_nod"):
        variant = condition % 2
    elif task in ("pursuit", "switch", "interrupt", "occlude"):
        variant = condition // 2
    elif task in FAMILIES or task == "attend_person":
        variant = condition
    else:
        variant = 0
    seed = OFFSETS[split] + group * 6 + variant
    rng = np.random.default_rng(seed)
    yaw = int(rng.choice((-18, -10, 0, 10, 18)))
    pose = dict(
        yaw=yaw,
        body=yaw + int(rng.choice((-5, 0, 5))),
        roll=int(rng.choice((-6, 0, 6))),
        pitch=int(rng.choice((-4, 0, 4))),
        z=0.006,
        right=int(rng.integers(-18, 19)),
        left=int(rng.integers(-18, 19)),
    )
    return dict(
        split=split,
        index=index,
        seed=seed,
        task=TASKS[task_id],
        repeat=repeat,
        sign=1 if condition % 2 == 0 else -1,
        tempo=TEMPOS[condition // 2],
        room=ROOMS[split][(repeat + task_id) % len(ROOMS[split])],
        perch=("room", "room-offset")[(repeat // 4 + task_id + repeat) % 2]
        if split == "train"
        else ("room", "room-offset")[repeat % 2],
        initial_pose=pose,
        affect=AFFECTS[(repeat * 3 + repeat // 8 + task_id + variant) % 4],
        amount=("small", "medium", "large")[(repeat + task_id) % 3],
        pan_deg=float(rng.uniform(-18, 18)),
        exposure=float(rng.uniform(0.78, 1.16)),
        warmth=float(rng.uniform(0.92, 1.08)),
        hz=(1, 2, 4, 4)[(task_id + repeat) % 4],
        sound=("speech", "room_tone", "dialogue", "quiet")[
            (repeat // 2 + repeat // 8 + task_id + variant) % 4
        ],
        form=(repeat + repeat // 4 + variant) % 4
        if split == "train"
        else (4 if split == "validation" else 5),
        valence=round(float(rng.uniform(-1, 1)), 2) if repeat % 3 else None,
        arousal=round(float(rng.uniform(0.15, 0.85)), 2) if repeat % 3 else None,
        prompt=SYSTEMS[(task_id + repeat // 2) % len(SYSTEMS)],
        issue_step=1 + repeat % 4,
    )


def caption(spec, task, sign):
    split, form = SPLITS.index(spec["split"]), spec["form"]
    side = "right" if sign > 0 else "left"
    vertical = "up" if sign > 0 else "down"
    text = FORMS[task][form].format(
        side=side,
        vertical=vertical,
        ears="Raise" if sign > 0 else "Lower",
        deg=(8, 12, 18, 24)[spec["repeat"] % 4],
        lift="Lift" if sign > 0 else "Lower",
        color="red" if sign > 0 else "blue",
    )
    if task == "absolute_turn":
        travel = (0.4, 0.8, 1.2)[TEMPOS.index(spec["tempo"])]
        hold = (0.2, 0.4, 0.6, 0.8)[(spec["repeat"] // 4 + spec["repeat"]) % 4]
        text += f" in {travel:.1f} seconds and hold for {hold:.1f} seconds"
    if task in GESTURES:
        if task in (
            "tilt",
            "turn",
            "look_vertical",
            "height",
            "torso",
            "nod",
            "shake",
            "scan",
            "sequence",
        ):
            # Magnitude is specified independently of tempo.
            text += {
                "small": ", with a small movement",
                "medium": "",
                "large": ", with a pronounced movement",
            }[spec["amount"]]
        prefix = SPEED_WORDS[split][TEMPOS.index(spec["tempo"])][
            spec["repeat"] % len(SPEED_WORDS[split][TEMPOS.index(spec["tempo"])])
        ]
        if prefix:
            text = prefix + ", " + text[:1].lower() + text[1:]
    return text + "."


class CurriculumGym(BodyGym):
    def capture(self):
        previous = self.history[-1][0] if self.history else None
        super().capture()
        if self.history[-1][0] != previous:
            t, frame, pose = self.history[-1]
            self.history[-1] = (t, cv2.LUT(frame, self.color_lut), pose)


def setup(bakes, spec):
    task = spec["task"]
    base = task if task in FAMILIES else "idle"
    env = CurriculumGym(bakes, spec["split"], seconds=7.5, camera_hz=spec["hz"])
    gain = spec["exposure"] * np.array([spec["warmth"], 1, 1 / spec["warmth"]])
    env.color_lut = np.clip(np.arange(256)[:, None, None] * gain, 0, 255).astype(
        np.uint8
    )
    env.reset(
        seed=spec["seed"],
        options=dict(
            family=base,
            room=spec["room"],
            perch=spec["perch"],
            system=spec["prompt"],
            initial_pose=spec["initial_pose"],
        ),
    )
    env.scene.inv_wide = (
        Rotation.from_euler("y", spec["pan_deg"], degrees=True).as_matrix()
        @ env.scene.inv_wide
    )
    env.primary = 0 if spec["sign"] > 0 else 1
    env.affect = spec["affect"]
    env.instruction = "Rest quietly."
    env.external_directive = True
    env.history.clear()
    env.next_publish = 0
    env.capture()
    # The source is identical for a six-way counterfactual group.
    rng = np.random.default_rng(spec["seed"] + 471)
    env.audio.fill(0)
    mode = spec["sound"]
    if mode in ("speech", "dialogue"):
        for start in (
            [rng.uniform(0.4, 1.2), rng.uniform(3.6, 4.1)]
            if mode == "dialogue"
            else [rng.uniform(0.6, 2.4)]
        ):
            voice = str(rng.choice(VOICES[spec["split"]]))
            phrase = str(rng.choice(SPEECH[SPLITS.index(spec["split"])]))
            pcm = speak(voice, phrase, bool(rng.integers(2)))
            a = int(start * RATE)
            n = min(len(pcm), len(env.audio) - a)
            env.audio[a : a + n] += pcm[:n] * rng.uniform(0.45, 0.95)
    if mode in ("room_tone", "dialogue"):
        noise = rng.normal(0, rng.uniform(0.0006, 0.003), len(env.audio))
        env.audio += noise.astype(np.float32)
    return env


def motor_program(spec, task, state, sign, curves):
    """Absolute key poses and bounded chunks, with a clock anchored to the directive."""
    origin = asdict(state)
    a = {"small": 0.65, "medium": 1.0, "large": 1.22}[spec["amount"]]
    amp = a * sign
    yaw = -18 * amp  # SDK yaw is left-positive; roll is right-positive.
    level = dict(roll_deg=0.0, pitch_deg=0.0, body_yaw_deg=origin["yaw"], height_mm=5.0)
    roll = dict(level, roll_deg=12 * amp)
    center = dict(yaw_deg=0.0, body_yaw_deg=0.0)
    if task in TIMED:
        return timed_program(spec, task, state, sign)
    goals = {
        "tilt": [roll],
        "turn": [dict(yaw_deg=yaw, body_yaw_deg=yaw * 0.45)],
        "look_vertical": [dict(pitch_deg=-8 * amp, height_mm=6.0)],
        "torso": [dict(body_yaw_deg=-12 * amp)],
        "antennas": [dict(left_antenna_deg=35 * sign, right_antenna_deg=-35 * sign)],
        "one_antenna": [
            {"right_antenna_deg": -35.0} if sign > 0 else {"left_antenna_deg": 35.0}
        ],
        "height": [dict(height_mm=4 + 4 * amp)],
        "level": [level],
        "nod": [
            dict(pitch_deg=8 * a, height_mm=6.0),
            dict(pitch_deg=0.0, height_mm=6.0),
        ],
        "shake": [dict(yaw_deg=yaw * 0.6), dict(yaw_deg=-yaw * 0.6), dict(yaw_deg=0.0)],
        "scan": [dict(yaw_deg=yaw, body_yaw_deg=yaw * 0.4), center],
        "sequence": [roll],
    }[task]
    speed = TEMPOS.index(spec["tempo"])
    total_steps = (4, 8, 20)[speed]  # One, two or five seconds of movement.
    per_leg = max(1, total_steps // len(goals))
    actions, step = {}, 0
    for target in goals:
        start = {
            axis: origin[field] * factor
            for axis, (field, _, factor) in AXES.items()
            if axis in target
        }
        for i in range(0, per_leg, 4 if per_leg > 8 else per_leg):
            length = min(4 if per_leg > 8 else per_leg, per_leg - i)
            samples = []
            # A short gesture can use one exact waypoint. Long paths reproduce
            # intermediate positions on the older measured roll time course.
            fractions = (0.5, 1.0) if per_leg > 8 else (1.0,)
            for frac in fractions:
                u = (i + frac * length) / per_leg
                ratio = (1 - np.cos(np.pi * u)) / 2
                if task in ("tilt", "sequence") and per_leg > 8:
                    curve = curves[f"intent/tilt_{'right' if sign > 0 else 'left'}"]
                    ratio = float(np.interp(u, np.linspace(0, 1, len(curve)), curve))
                travel = round(length * 0.25 * 25 / len(fractions)) / 25
                if frac == 1 and len(fractions) == 2:
                    travel = round(length * 0.25 * 25) / 25 - samples[0][1]
                samples.append(
                    (
                        {
                            k: start[k] + (v - start[k]) * ratio
                            for k, v in target.items()
                        },
                        travel,
                        0.0,
                    )
                )
            actions[step + i] = pack(samples)
        step += per_leg
        for axis, v in target.items():
            field, _, factor = AXES[axis]
            origin[field] = v / factor
    return actions


def timed_program(spec, task, state, sign):
    speed = TEMPOS.index(spec["tempo"])
    if task == "absolute_turn":
        angle = -(8, 12, 18, 24)[spec["repeat"] % 4] * sign
        hold = (0.2, 0.4, 0.6, 0.8)[(spec["repeat"] // 4 + spec["repeat"]) % 4]
        return {
            0: pack(
                [
                    (
                        dict(yaw_deg=angle, body_yaw_deg=0.5 * angle),
                        (0.4, 0.8, 1.2)[speed],
                        hold,
                    )
                ]
            )
        }
    if task == "double_nod":
        down = dict(pitch_deg=8.0, height_mm=6.0)
        up = dict(pitch_deg=0.0, height_mm=6.0)
        travel = (0.16, 0.28, 0.60)[speed]
        hold = (0.08, 0.24, 0.40)[speed]
        legs = [
            (down, travel, 0.0),
            (up, travel, hold),
            (down, travel, 0.0),
            (up, travel, 0.08),
        ]
    else:
        look = dict(yaw_deg=-16.0 * sign, body_yaw_deg=-7.0 * sign)
        perk = dict(left_antenna_deg=32.0, right_antenna_deg=-32.0)
        reset = dict(
            yaw_deg=0.0,
            body_yaw_deg=0.0,
            left_antenna_deg=state.left,
            right_antenna_deg=state.right,
        )
        travel = (0.20, 0.40, 0.72)[speed]
        hold = (0.08, 0.20, 0.40)[speed]
        legs = [(look, travel, 0.08), (perk, travel, hold), (reset, travel, 0.12)]
    if sum(move + hold for _, move, hold in legs) <= 2:
        return {0: pack(legs)}
    # Issue the second chunk only once the first one's explicit hold has elapsed.
    split = 2
    next_step = int(np.ceil(4 * sum(move + hold for _, move, hold in legs[:split])))
    return {0: pack(legs[:split]), next_step: pack(legs[split:])}


def person_point(env):
    t, _, pose = env.history[-1]
    from loopy.motion.body import Pose

    scene = env.scene
    x, y = FACE[env.room][int(env.perch == "room-offset")]
    h, w = scene.bg.shape[:2]
    cam = body_matrix(Pose(*pose)) @ scene.mount
    direction = (
        cam[:3, :3].T
        @ scene.mount[:3, :3]
        @ scene.inv_wide
        @ [x * w / 400, y * h / 250, 1]
    )
    pixel = scene.K @ direction
    x, y = pixel[:2] / pixel[2]
    return (x, y) if direction[2] > 0 and 0 <= x < W and 0 <= y < H else None


class Lesson:
    def __init__(self, env, spec, curves):
        self.env, self.spec, self.curves = env, spec, curves
        self.task = "idle"
        self.start = 0
        self.program = {}
        self.events = []

    def update(self):
        env, spec = self.env, self.spec
        k = env.decisions
        if k == spec["issue_step"]:
            task, sign = spec["task"], spec["sign"]
        elif k == spec["issue_step"] + 10 and spec["task"] in (
            "switch",
            "interrupt",
            "sequence",
        ):
            task = {"switch": "switch", "interrupt": "idle", "sequence": "turn"}[
                spec["task"]
            ]
            sign = -spec["sign"]
        else:
            return
        text = caption(spec, task, sign)
        env.instruct(
            text,
            affect=spec["affect"],
            valence=spec["valence"],
            arousal=spec["arousal"],
            task=task if task in FAMILIES else "idle",
            primary=0 if sign > 0 else 1,
        )
        # Re-evaluate the nominated target using the retained exposure. At a
        # target switch the previous colored car's centroid is no longer valid.
        if task == "switch":
            _, _, old_pose = env.history[-1]
            from loopy.motion.body import Pose

            from .env import centroid

            _, mask = env.scene.render(body_matrix(Pose(*old_pose)), env.history[-1][0])
            env.exposed_center = centroid(mask, (env.primary + 1,))
        self.task, self.start = task, k
        self.program = (
            motor_program(spec, task, env.writer.measured, sign, self.curves)
            if task in GESTURES
            else {}
        )
        self.events.append(dict(step=k, task=task, sign=sign, instruction=text))

    def action(self, obs):
        if self.task in GESTURES:
            return self.program.get(self.env.decisions - self.start, empty_action())
        if self.task == "attend_person":
            point = person_point(self.env)
            if point is None:
                return empty_action()
            x, y = point
            p = obs["poses"][-1]
            K = self.env.scene.K
            yaw = p[2] - np.degrees(np.arctan((x - K[0, 2]) / K[0, 0]))
            pitch = p[1] + np.degrees(np.arctan((y - K[1, 2]) / K[1, 1]))
            return pack(
                [
                    (
                        dict(yaw_deg=yaw, pitch_deg=pitch, body_yaw_deg=0.4 * yaw),
                        0.36,
                        0.12,
                    )
                ]
            )
        if self.task == "idle":
            return empty_action()
        return demonstration(self.env, obs)


def replay_episode(bakes, episode, curves, on_frame, *, plans=None, measured=None):
    """Replay teacher or student actions through the writer and its head camera."""
    env = setup(bakes, episode)
    lesson = Lesson(env, episode, curves)
    capture = env.capture

    def emit():
        on_frame(env, cv2.LUT(env.frame, env.color_lut))

    def capture_frame():
        capture()
        if env.tick < round(env.seconds * 50):
            emit()

    try:
        emit()
        env.capture = capture_frame
        if plans is not None and (
            len(plans) != len(episode["steps"]) or len(measured) != len(plans)
        ):
            raise ValueError(
                "student replay requires a plan and measured pose per decision"
            )
        for i, row in enumerate(episode["steps"]):
            lesson.update()
            if plans is None:
                action = lesson.action(env.observe())
                reference = row["receipt"]["measured"]
            else:
                action = pack(plans[i])
                reference = measured[i]
            _, _, _, _, receipt = env.step(action)
            np.testing.assert_allclose(
                receipt["measured"], reference, rtol=0, atol=1e-5
            )
    finally:
        env.close()
