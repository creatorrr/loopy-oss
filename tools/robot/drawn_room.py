"""A room for the practice start that needs nothing but this checkout: a drawn wall, two songs from the gym's own composer and
a short talk. The gym has better ones, with filmed people and real sounds, but its files are not in the public downloads.

Nobody can be seen in it, and the voices are a mumble with the tune of speech, so what depends on faces or on hearing words is
not tried here. The words themselves come as captions, as they do from the conversation.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np
from body_gym.v70 import music, soundscape
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation

RATE, SECONDS = 16000, 300.
PER_DEG, TALL = 8, 120  # pixels of the drawing for a degree, and the degrees from its top to its bottom
SPEAKER = 20., 1.  # where the visitor's voice comes from: degrees to Loopy's left, metres
FLIP = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])  # from the camera's right, down and forward to the head's forward, left and up
SONGS = (("tune-00015", 44., 66.), ("tune-00007", 104., 140.))  # the first is there when somebody asks her to dance
KNOCKS = 90.
TALK = (  # when, for how long, who and what
    (3., 2.6, "p1", "Good morning, Loopy. I have only just unpacked you."),
    (8., 2.6, "loopy", "Good morning. The box was roomy, if anybody asks."),
    (15., 2., "p1", "What do you think of this room?"),
    (19., 3., "loopy", "One window, one shelf, two lamps. I can work with that."),
    (78., 1.8, "p1", "That was a good dance."),
    (82., 2.4, "loopy", "I have more of them. You only had to ask."),
    (146., 2.4, "p1", "I am going to make some tea now."),
    (151., 2.8, "loopy", "I will keep an eye on the shelf until you are back."),
    (200., 2.2, "p1", "So, did anything happen in here?"),
    (205., 2.6, "loopy", "A great deal. The lamp and I are not speaking."))


def mumble(seconds, pitch, seed):
    """Syllables without words: a voice's harmonics through two moving formants, about four and a half times a second."""
    rng, n = np.random.default_rng(seed), int(seconds * RATE)
    t = np.arange(n) / RATE
    knots = np.arange(0, seconds + .3, .22)
    tune, first, second = (np.interp(t, knots, rng.uniform(*span, len(knots))) for span in ((.85, 1.2), (350, 800), (1100, 2200)))
    f = pitch * tune * (1.08 - .16 * t / seconds)  # it falls towards the end of a line
    phase, out = 2 * np.pi * np.cumsum(f) / RATE, np.zeros(n)
    for k in range(1, 24):
        loud = np.exp(-((k * f - first) / 180) ** 2) + .5 * np.exp(-((k * f - second) / 260) ** 2) + .03
        out += loud * np.sin(k * phase) * (k * f < 7000)
    syllables = np.interp(t, np.arange(0, seconds + .12, .11), np.resize([.05, 1.], len(np.arange(0, seconds + .12, .11))))
    out = lfilter([1, -.6], [1], out * syllables) * np.minimum(1, np.minimum(t, seconds - t) / .04)
    return .07 * out / np.sqrt(np.mean(out ** 2))


def drawing():
    """The whole way round and 60 degrees up and down, BGR. What is left of Loopy is left in it."""
    wide, high = 360 * PER_DEG, TALL * PER_DEG
    rng = np.random.default_rng(7)
    wall = np.linspace(214, 176, high)[:, None, None] * np.array([.86, .95, 1.])
    room = np.broadcast_to(wall, (high, wide, 3)).copy()
    edge = high // 2 + 16 * PER_DEG  # where the desk ends and the wall begins
    room[edge:] = np.array([78, 116, 158]) * np.linspace(.8, 1.1, high - edge)[:, None, None]

    def box(left, right, up, down, colour, border=None):
        a, b = (int(v) for v in ((180 - left) * PER_DEG, (60 - up) * PER_DEG))
        c, d = (int(v) for v in ((180 - right) * PER_DEG, (60 - down) * PER_DEG))
        cv2.rectangle(room, (a, b), (c, d), colour, -1)
        if border:
            cv2.rectangle(room, (a, b), (c, d), border, 6)

    box(62, 22, 34, -6, (236, 214, 178), (240, 246, 250))  # the window, with a hill behind it
    cv2.ellipse(room, (int(138 * PER_DEG), int(66 * PER_DEG)), (17 * PER_DEG, 12 * PER_DEG), 0, 180, 360, (110, 160, 120), -1)
    box(42.5, 41.5, 34, -6, (240, 246, 250))
    box(-14, -60, 2, 0, (70, 98, 130))  # the shelf and its books
    left = -16.
    while left > -56:
        size, tall = rng.uniform(1.4, 3.6), rng.uniform(8, 14)
        box(left, left - size, 2 + tall, 2, tuple(int(v) for v in rng.uniform(50, 215, 3)), (60, 60, 60))
        left -= size + rng.choice([.2, .2, 1.8])
    box(8, -8, 30, 12, (150, 120, 84), (52, 74, 96))  # a picture
    cv2.circle(room, (int(180 * PER_DEG), int(39 * PER_DEG)), 4 * PER_DEG, (92, 190, 240), -1)
    box(120, 98, 40, -16, (120, 142, 168), (84, 104, 128))  # a door
    for at in (82, -78):  # two lamps
        box(at + .5, at - .5, 14, -16, (72, 72, 78))
        cv2.fillConvexPoly(room, np.array([[(180 - at - x) * PER_DEG, (60 - y) * PER_DEG] for x, y in ((-6, 10), (6, 10), (3, 22), (-3, 22))], np.int32), (188, 232, 250))
    box(170, 150, 30, 4, (140, 170, 150), (90, 90, 90))
    box(-130, -160, 26, -16, (150, 150, 176), (96, 96, 120))
    grain = cv2.GaussianBlur(rng.normal(0, 9, (high, wide)).astype(np.float32), (0, 0), 1.2)
    return np.clip(room + 2.5 * grain[..., None], 0, 255).astype(np.uint8)


class DrawnScene:
    """In the place of ``preflight.Scene``: the same ``head``, ``room``, ``own``, ``picture`` and ``close``."""

    def __init__(self, seconds=SECONDS):
        placed, own = [], []
        for n, (at, lasts, who, _) in enumerate(TALK):
            voice = soundscape.Placed(at, mumble(lasts, 235 if who == "loopy" else 150, n), SPEAKER[0], SPEAKER[1], speech=True)
            (own if who == "loopy" else placed).append(voice)
        for name, at, end in SONGS:
            placed.append(soundscape.Placed(at, music.compose(name, end - at).pcm, -40., 1.5, -10., end))
        placed.append(soundscape.Placed(KNOCKS, music.rhythm("knock", taps=3).pcm, -90., 1.5, -6.))
        sound = soundscape.mix(sorted(placed, key=lambda s: s.t), seconds, seed=7, own=own)
        self.room, self.own = (x.astype("<i2").tobytes() for x in (sound.room, sound.own))
        self.head = dict(seconds=seconds, lines=[dict(t=t, end=t + lasts, who=who, text=text) for t, lasts, who, text in TALK],
                         room=len(self.room), own=len(self.own), bearing=SPEAKER[0], distance=SPEAKER[1])
        self.wall, self.lock = drawing(), threading.Lock()

    def picture(self, t, pose, size=(1280, 720)):
        """What the robot's camera sees from this pose of its head, BGR. The room is far away: only turning the head changes the view."""
        from loopy.perception.fusion import MEASURED_FOCAL_720P
        x, y = np.meshgrid(np.linspace(0, size[0] - 1, 33), np.linspace(0, size[1] - 1, 19))
        rays = np.stack([(x - size[0] / 2) / MEASURED_FOCAL_720P[0], (y - size[1] / 2) / MEASURED_FOCAL_720P[1], np.ones_like(x)], -1)
        turn = Rotation.from_euler("xyz", np.asarray(pose[:3], float), degrees=True).as_matrix() @ FLIP
        rays = rays @ turn.T
        ahead = np.arctan2(turn[1, 2], turn[0, 2])
        side = ahead + (np.arctan2(rays[..., 1], rays[..., 0]) - ahead + np.pi) % (2 * np.pi) - np.pi  # no jump behind Loopy's back
        up = np.arctan2(rays[..., 2], np.hypot(rays[..., 0], rays[..., 1]))
        across = (180 - np.degrees(side)) * PER_DEG
        down = np.clip((TALL / 2 - np.degrees(up)) * PER_DEG, 0, TALL * PER_DEG - 2)
        rows, columns = (np.stack([np.interp(np.arange(n), knots, one) for one in np.eye(len(knots))], 1) for n, knots in ((size[1], y[:, 0]), (size[0], x[0])))
        maps = [np.einsum("ij,jk,lk->il", rows, m, columns, optimize=True).astype(np.float32) for m in (across, down)]
        with self.lock:
            return cv2.remap(self.wall, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def close(self):
        pass
