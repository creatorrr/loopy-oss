"""Frozen candidate selection inputs, before model generation."""

MODEL = "binhpham/reachy-mini-motion-planner-4b"
REVISION = "1b60d8f16b85473ceb20e3b62e464780c532b519"
UPSTREAM = "18ff98574a8f0652b21db32f204a8029f8930d88"
SEEDS = (101, 202, 303, 404)
SELECT_SEEDS = SEEDS[:2]
EVAL_SEEDS = SEEDS[2:]
FAMILIES = {
    "nod": ["nodding. You nod yes in agreement.", "agreement. Give a clear affirmative head nod.", "yes. Nod your head to acknowledge a good suggestion."],
    "shake": ["disagreement. Shake your head no.", "no. Gently shake your head from side to side.", "refusal. Politely disagree with a clear head shake."],
    "tilt_left": ["curious. Tilt your head toward your left.", "puzzled. Cock your head to your left while listening.", "inquisitive. Make a curious leftward head tilt."],
    "tilt_right": ["curious. Tilt your head toward your right.", "puzzled. Cock your head to your right while listening.", "inquisitive. Make a curious rightward head tilt."],
    "look_up": ["thinking. Raise your head to look upward.", "wonder. Look up toward the ceiling.", "pondering. Lift your gaze upward thoughtfully."],
    "look_down": ["examining. Lower your head to look down at the table.", "focused. Look downward at something below you.", "inspection. Bow your head to examine the desk."],
    "look_left": ["attention. Turn your head to look to your left.", "glance. Look left toward a new sound.", "noticing. Turn toward something on your left."],
    "look_right": ["attention. Turn your head to look to your right.", "glance. Look right toward a new sound.", "noticing. Turn toward something on your right."],
    "sleepy": ["sleepy. Your head slowly droops as you doze off.", "drowsy. Lower your head slowly with heavy eyelids.", "tired. Slowly let your head droop downward."],
    "wiggle": ["happy. Wiggle your head playfully from side to side.", "delighted. Make a playful side-to-side head wiggle.", "cheerful. Wiggle with delight for a few beats."],
}
PROMPTS = [dict(id=f"{family}-{i}", family=family, prompt=p)
           for family, prompts in FAMILIES.items() for i, p in enumerate(prompts)]
ORIGINS = {
    "neutral": {}, "left": {"yaw": 12}, "right": {"yaw": -12},
    "up": {"pitch": -8}, "down": {"pitch": 10},
    "tilt_left": {"roll": -8}, "tilt_right": {"roll": 8},
    "down_turned": {"pitch": 10, "yaw": 5},
}
