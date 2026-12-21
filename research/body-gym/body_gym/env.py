"""Gymnasium environment for Loopy's causal, multimodal body policy."""

import string
from collections import deque
from copy import deepcopy
from dataclasses import astuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .actions import json_action
from .audio import RATE, soundtrack
from .controller import Writer
from .scene import H, Scene, W, room_splits

FAMILIES = (
    "pursuit",
    "group",
    "occlude",
    "switch",
    "interrupt",
    "express",
    "listen",
    "idle",
)
PROMPT = "You are Loopy. You are curious, observant and playful. Listen before you respond. Use your head, body and antennas to carry out the latest instruction."
AFFECTS = ("curious", "joyful", "calm", "concerned")
HISTORY = 6


def action_space(n_axes=7):
    return spaces.Dict(
        dict(
            count=spaces.Discrete(5),
            axes=spaces.MultiBinary((4, n_axes)),
            target=spaces.Box(-1.0, 1.0, (4, n_axes), np.float32),
            seconds=spaces.Box(0.0, 2.0, (4, 2), np.float32),
        )
    )


def centroid(mask, labels):
    y, x = np.where(np.isin(mask, labels))
    return (float(x.mean()), float(y.mean())) if x.size >= 5 else None


class BodyGym(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 12.5}

    def __init__(
        self,
        bakes=None,
        split="train",
        seconds=6,
        render_mode="rgb_array",
        camera_hz=None,
        miniature=False,
        procedural=False,
        hud=False,
    ):
        self.rooms = room_splits(bakes)
        if split not in self.rooms or not np.isfinite(seconds) or seconds < 0.02:
            raise ValueError(
                "expected a known room split and a positive episode horizon of at least one tick"
            )
        if camera_hz is not None and not 0 < camera_hz <= 12.5:
            raise ValueError("camera rate must be positive and at most 12.5 Hz")
        self.bakes, self.split, self.seconds = bakes, split, seconds
        self.render_mode = render_mode
        self.hud = hud
        self.camera_hz, self.miniature, self.procedural = (
            camera_hz,
            miniature,
            procedural,
        )
        self.action_space = action_space()

        def text(length):
            return spaces.Text(max_length=length, charset=string.printable + "’‘“”–—…°")

        self.observation_space = spaces.Dict(
            dict(
                system=text(8192),
                instruction=text(2048),
                affect=text(256),
                epoch=spaces.Discrete(2**31),
                issued=spaces.Box(0, np.inf, (1,), np.float32),
                time=spaces.Box(0, np.inf, (1,), np.float32),
                rgb=spaces.Box(0, 255, (HISTORY, H, W, 3), np.uint8),
                exposure=spaces.Box(-1, np.inf, (HISTORY,), np.float32),
                poses=spaces.Box(-np.inf, np.inf, (HISTORY, 9), np.float32),
                state=spaces.Box(-np.inf, np.inf, (9,), np.float32),
                audio=spaces.Box(-1.0, 1.0, (2 * RATE,), np.float32),
                plan=action_space(),
                remaining=spaces.Box(0, 2, (1,), np.float32),
            )
        )
        self.history = deque(maxlen=18)
        if hud:
            self.observation_space["hud"] = spaces.Box(0, 255, (768, 768, 3), np.uint8)
            self.observation_space["hud_age"] = spaces.Box(-1, 1.5, (), np.float32)
        if miniature:
            self.observation_space["miniature"] = spaces.Box(
                0, 255, (180, 160, 3), np.uint8
            )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        r, opts = self.np_random, options or {}
        self.family = opts.get("family", str(r.choice(FAMILIES)))
        self.room = opts.get("room", str(r.choice(self.rooms[self.split])))
        self.perch = opts.get("perch", str(r.choice(("room", "room-offset"))))
        self.close()
        self.scene = Scene(self.bakes, self.room, self.perch, r, self.family)
        self.prefer_primary = bool(opts.get("prefer_primary"))
        self.scene.separation = 3.0 if opts.get("wide_group") else 1.0
        if self.procedural:
            from .procedural import Desk

            self.scene = Desk(self.scene)
        if opts.get("mirror"):
            (self.scene.scene if self.procedural else self.scene).sign *= -1
        self.writer = Writer(opts.get("initial_pose"))
        self.affect = str(r.choice(AFFECTS))
        self.audio = soundtrack(
            r,
            self.split,
            self.seconds,
            silent=opts.get("silent", False) or (self.family not in ("listen", "demo") and r.random() < 0.35),
            fast_override=opts.get("fast"),
        )
        self.tick = self.decisions = self.epoch = self.issued = 0
        self.primary = 1 if self.family == "demo" else self.scene.primary
        self.external_directive = False
        self.phase = self.family
        self.pending = []
        self.stale = 0
        self.system_prompt = opts.get("system", PROMPT)
        if not self.observation_space["system"].contains(self.system_prompt):
            raise ValueError("invalid system prompt")
        self.valence = self.arousal = None
        self.stopped = False
        self.change = int(r.integers(115, 175))
        self.history.clear()
        self.next_publish = 0.0
        self.seen = False
        self.instruction = self.directive()
        self.capture()
        self.grounding = opts.get("target_reference")
        if self.grounding:
            which = self.grounding["frame_s"]
            coordinates = self.grounding["xy"]
            if (
                which != 0
                or len(coordinates) not in (2, 4)
                or not all(0 <= x <= 1 for x in coordinates)
            ):
                raise ValueError(
                    "initial point or box must use normalized coordinates from frame zero"
                )
            self.instruction += (
                " Target in frame 0.00s at "
                + ", ".join(f"{x:.2f}" for x in coordinates)
                + "."
            )
        if opts.get("prefer_primary") and self.family == "group":
            self.instruction += (
                " If both cannot fit, prioritize the "
                + ("red", "blue")[self.primary]
                + " car."
            )
        return self.observe(), {}

    def directive(self):
        color = ("red", "blue")[self.primary]
        return {
            "demo": "Follow the blue car.",
            "pursuit": f"Follow the {color} car.",
            "group": "Keep both cars in view.",
            "occlude": f"Follow the {color} car and find it when it reappears.",
            "switch": f"Watch the {color} car.",
            "interrupt": f"Follow the {color} car.",
            "express": "Show how you feel with your posture and antennas.",
            "listen": "Listen, then acknowledge the end of the utterance with a nod.",
            "idle": "Rest quietly.",
        }[self.family]

    def capture(self):
        self.frame, self.mask = self.scene.render(self.writer.matrix, self.tick / 50)
        self.capture_yaw, self.capture_pitch = (
            self.writer.measured.yaw,
            self.writer.measured.pitch,
        )
        labels = (1, 2) if self.phase == "group" else (self.primary + 1,)
        self.priority_fallback = False
        if self.phase == "group" and self.prefer_primary:
            centers = [centroid(self.mask, (i,)) for i in (1, 2)]
            self.priority_fallback = (
                any(c is None for c in centers)
                or abs(centers[0][0] - centers[1][0]) > 0.9 * W
            )
            if self.priority_fallback:
                labels = (self.primary + 1,)
        self.center = centroid(self.mask, labels)
        self.seen |= self.center is not None
        rate = self.camera_hz or (
            1 if self.stopped or self.phase in ("idle", "express", "listen") else 4
        )
        if self.tick >= self.next_publish:
            self.next_publish += 50 / rate
            self.exposed_center = self.center
            self.exposed_angles = (self.capture_yaw, self.capture_pitch)
            self.history.append(
                (self.tick / 50, self.frame.copy(), astuple(self.writer.measured))
            )

    def observe(self):
        from loopy.contracts.camera_history import six_exposures

        hist = six_exposures(list(self.history))
        stamps = [-1.0] * (HISTORY - len(hist)) + [s for s, _, _ in hist]
        hist = [hist[0]] * (HISTORY - len(hist)) + hist
        end = min(len(self.audio), self.tick * RATE // 50)
        pcm = np.zeros(2 * RATE, np.float32)
        window = self.audio[max(0, end - len(pcm)) : end]
        if len(window):
            pcm[-len(window) :] = window
        result = dict(
            system=self.system_prompt,
            instruction=self.instruction,
            affect=self.affect_text(),
            epoch=self.epoch,
            issued=np.array([self.issued / 50], np.float32),
            time=np.array([self.tick / 50], np.float32),
            exposure=np.array(stamps, np.float32),
            rgb=np.stack([im for _, im, _ in hist]),
            poses=np.asarray([p for _, _, p in hist], np.float32),
            state=np.asarray(astuple(self.writer.measured), np.float32),
            audio=pcm,
            plan=deepcopy(self.writer.plan),
            remaining=np.array([self.writer.remaining / 50], np.float32),
        )

        if self.miniature:
            from loopy.perception.loopy_model import draw_loopy

            card = np.full((180, 160, 3), 45, np.uint8)
            draw_loopy(card, result["state"])
            result["miniature"] = card[:, :, ::-1].copy()
        if self.hud:
            from .hud import add_dashboard

            add_dashboard(result, self.bakes, self.room, self.perch)
        return result

    def affect_text(self):
        text = self.affect
        if self.valence is not None:
            text += f", valence {self.valence:+.2f}"
        if self.arousal is not None:
            text += f", arousal {self.arousal:.2f}"
        return text

    def instruct(
        self,
        text,
        *,
        affect=None,
        valence=None,
        arousal=None,
        target=None,
        task=None,
        primary=None,
    ):
        """Accept a live System 2 update at the current simulation time."""
        if task is not None and task not in FAMILIES:
            raise ValueError("unknown scoring task")
        if primary is not None and primary not in (0, 1):
            raise ValueError("primary must designate the red or blue car")
        if target is not None:
            stamp, coords = target
            if not any(abs(t - stamp) < 1e-5 for t, _, _ in self.history):
                raise ValueError("the designated frame is unavailable")
            if len(coords) not in (2, 4) or not all(0 <= v <= 1 for v in coords):
                raise ValueError("expected a normalized point or box")
            text += (
                f" Target in frame {stamp:.2f}s at "
                + ", ".join(f"{v:.2f}" for v in coords)
                + "."
            )
        if not self.observation_space["instruction"].contains(text):
            raise ValueError("invalid instruction")
        if affect is not None and affect not in AFFECTS:
            raise ValueError("unknown expression family")
        if valence is not None and not -1 <= valence <= 1:
            raise ValueError("valence must be in [-1,1]")
        if arousal is not None and not 0 <= arousal <= 1:
            raise ValueError("arousal must be in [0,1]")
        self.writer.cancel()
        self.epoch += 1
        self.issued = self.tick
        self.instruction = text
        self.external_directive = True
        self.stopped = False
        if task is not None:
            self.phase = task
            self.next_publish = self.tick
        if primary is not None:
            self.primary = primary
            self.prefer_primary = True
        self.affect = affect or self.affect
        self.valence, self.arousal = valence, arousal
        return self.epoch

    def schedule(self, action, epoch, delay_s):
        """Enqueue a timestamped inference result. Delivery happens on the writer clock."""
        if not np.isfinite(delay_s) or delay_s < 0:
            raise ValueError("invalid policy delay")
        self.pending.append(
            (self.tick + max(1, int(np.ceil(delay_s * 50))), epoch, deepcopy(action))
        )

    def close(self):
        if self.procedural and hasattr(self, "scene"):
            self.scene.close()

    def submit(self, action, epoch):
        if epoch != self.epoch:
            return False
        if not self.action_space.contains(action):
            raise ValueError("action outside Gym space")
        self.writer.submit(action)
        return True

    def step(self, action):
        if self.tick >= round(self.seconds * 50):
            raise RuntimeError("episode finished")
        before = self.tick
        invalid = False
        try:
            self.submit(action, self.epoch)
        except ValueError:
            invalid = True
        admitted = json_action(self.writer.plan)
        self.decisions += 1
        end = min(round(self.seconds * 50), round(self.decisions * 12.5))
        score = 0.0
        intervened = 0
        while self.tick < end:
            self.tick += 1
            if (
                not self.external_directive
                and self.family == "demo"
                and self.tick in (65, 150)
            ):
                self.writer.cancel()
                self.epoch += 1
                self.issued = self.tick
                self.phase = "listen" if self.tick == 65 else "group"
                self.instruction = (
                    "Listen, then acknowledge the end of the utterance with a nod."
                    if self.phase == "listen"
                    else "Keep both cars in view."
                )
                self.next_publish = self.tick
            if (
                not self.external_directive
                and self.tick == self.change
                and self.family in ("interrupt", "switch")
            ):
                self.writer.cancel()
                self.epoch += 1
                self.issued = self.tick
                if self.family == "interrupt":
                    self.stopped = True
                    self.instruction = "Stop and hold your current pose."
                else:
                    self.primary = 1 - self.primary
                    self.instruction = self.directive()
            due = [p for p in self.pending if p[0] <= self.tick]
            self.pending = [p for p in self.pending if p[0] > self.tick]
            for _, epoch, queued in due:
                try:
                    self.stale += int(not self.submit(queued, epoch))
                except ValueError:
                    invalid = True
            self.writer.step(self.tick / 50)
            actual = self.writer.motion.pose
            intervened += int(
                any(
                    abs(getattr(actual, k) - v)
                    > (0.0001 if k in ("x", "y", "z") else 0.05)
                    for k, v in self.writer.reference.items()
                )
            )
            if self.tick % 4 == 0:
                self.capture()
            score += self.score() / 50
        info = dict(
            family=self.family,
            room=self.room,
            visible=self.center is not None,
            duration=(self.tick - before) / 50,
            invalid=invalid,
            admitted=admitted,
            writer_limited_ticks=intervened,
            commanded=list(astuple(self.writer.motion.pose)),
            measured=list(astuple(self.writer.measured)),
        )
        return (
            self.observe(),
            score - float(invalid),
            False,
            self.tick >= round(self.seconds * 50),
            info,
        )

    def score(self):
        p = self.writer.measured
        if self.stopped or self.phase == "idle":
            return np.exp(
                -abs(self.writer.motion.vel.yaw) / 12
                - abs(self.writer.motion.vel.pitch) / 10
            )
        if self.phase == "express":
            ear, roll = expression(self.affect)
            return np.exp(-abs(p.left - ear) / 20 - abs(p.roll - roll) / 8)
        if self.phase == "listen":
            expected = nod_target(self.audio, self.tick / 50)
            return np.exp(-abs(p.pitch - expected) / 4)
        if self.center is None:
            return 0.0
        x, y = self.center
        score = np.exp(-np.hypot((x - W / 2) / (W * 0.32), (y - H / 2) / (H * 0.4)))
        if self.phase == "group" and not self.priority_fallback:
            score *= all(centroid(self.mask, (i,)) is not None for i in (1, 2))
        return score

    def render(self):
        return self.frame.copy()


def expression(affect):
    return {
        "joyful": (28, 5),
        "curious": (17, -6),
        "calm": (4, 0),
        "concerned": (-18, 4),
    }[affect]


def nod_target(audio, t):
    end = min(len(audio), round(t * RATE))
    active = np.flatnonzero(abs(audio[max(0, end - RATE) : end]) > 0.025)
    if active.size == 0:
        return 0.0
    pause = (min(RATE, end) - 1 - active[-1]) / RATE
    return 7.0 * np.sin(np.pi * (pause - 0.16) / 0.42) if 0.16 < pause < 0.58 else 0.0
