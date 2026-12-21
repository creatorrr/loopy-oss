"""Gymnasium entry point for closed-loop conversation episodes and simulation rewards."""

import json
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .conversation_corpus import verify
from .env import BodyGym, action_space
from .event_rewards import assess, cues, episode_diagnostics, gestures, quiet_windows
from .personas import world

TOLERANCE = np.array([3, 3, 4, 4, 6, 6, 0.002, 0.002, 0.002])


class ConversationGym(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        corpus,
        bakes,
        voices,
        split="train",
        render_mode="rgb_array",
        reward_mode="trajectory",
        latency_s=0.0,
        hud=False,
        camera_fps=1,
    ):
        if (
            reward_mode not in {"trajectory", "events"}
            or not np.isfinite(latency_s)
            or latency_s < 0
        ):
            raise ValueError("invalid reward mode or decision latency")
        if camera_fps not in (1, 4):
            raise ValueError("camera rate must be 1 or 4 fps")
        self.camera_fps = camera_fps
        self.hud = hud
        self.reward_mode = reward_mode
        self.delay = int(np.ceil(50 * latency_s))
        if split not in {"train", "validation", "test"} or render_mode not in (
            None,
            "rgb_array",
        ):
            raise ValueError("invalid split or render mode")
        self.bakes, self.voices, self.render_mode = (
            Path(bakes),
            Path(voices),
            render_mode,
        )
        self.paths = {
            p.parent.name: p for p in (Path(corpus) / split).glob("*/episode.json")
        }
        if not self.paths:
            raise ValueError(f"empty conversation split {split}")
        self.keys = sorted(self.paths)
        self.action_space = action_space(9)
        self.observation_space = BodyGym(bakes, split, hud=hud).observation_space
        del self.observation_space.spaces["epoch"]
        self.observation_space["plan"] = self.action_space
        for name, shape, low, high in (
            ("own_audio", (32000,), -1, 1),
            ("coverage", (5,), 0, 1),
            ("modes", (3,), -1, 1),
            ("sound_direction", (4,), -1, 1),
            ("preview", (), 0, 0.3),
            ("playback_cut_age", (), -1, 2),
            ("system2_directed", (), 0, 1),
            ("system2_first_observation", (), 0, 1),
            ("directive_elapsed", (), 0, np.inf),
        ):
            self.observation_space[name] = spaces.Box(low, high, shape, np.float32)
        self.env = None
        self.tick = 0

    def observation(self):
        obs = self.env.observe(self.tick)
        obs["system2_first_observation"] = (
            bool(obs["system2_directed"])
            and self.env.state(self.tick) != self.evaluated_directive
        )
        obs["directive_elapsed"] = (
            (self.tick - self.directive_started) / 50
            if obs["system2_directed"] and not obs["system2_first_observation"]
            else 0.0
        )
        if self.hud:
            from .hud import add_dashboard

            add_dashboard(
                obs, self.bakes, self.env.spec["room"], self.env.spec["perch"]
            )
        for k, space in self.observation_space.spaces.items():
            if isinstance(space, spaces.Box):
                obs[k] = np.asarray(obs[k], dtype=space.dtype)
        obs["plan"] = deepcopy(self.env.writer.plan)
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        key = (options or {}).get("episode")
        path = self.paths[key if key is not None else self.np_random.choice(self.keys)]
        spec = json.loads(path.read_bytes())
        spec.pop("steps")
        self.env = world(spec, self.bakes, self.voices)
        self.reference = np.load(path.parent / "measured.npy", mmap_mode="r")
        self.tick = 0
        self.evaluated_directive = None
        self.directive_started = 0
        self.cues = cues(self.env) if self.reward_mode == "events" else []
        self.trace = (
            np.zeros((self.env.ticks, 9)) if self.reward_mode == "events" else None
        )
        self.quiet = (
            quiet_windows(self.env, self.cues) if self.trace is not None else []
        )
        self.env.expose(0)
        return self.observation(), {}

    def step(self, action):
        if self.env is None or self.tick >= self.env.ticks:
            raise gym.error.ResetNeeded("reset before stepping")
        error = None
        issued = self.tick
        due = self.tick + self.delay
        results = []
        trajectory_scores = []
        for _ in range(min(max(12, self.delay + 1), self.env.ticks - self.tick)):
            if self.tick == due:
                invalidated = (
                    self.env.state(issued) != self.env.state(due)
                    or self.env.interrupt_at is not None
                    and issued < self.env.interrupt_at <= due
                    and self.env.interrupt_at < issued + self.env.spec["preview"]
                )
                if invalidated:
                    error = "superseded"
                else:
                    error = self._admit(action)
                    directive = self.env.state(issued)
                    if directive != self.evaluated_directive:
                        self.evaluated_directive = directive
                        self.directive_started = due
            pose = self.env.writer.step((self.tick + 1) / 50)
            self.env.pose_history.append(self.env.writer.measured.body)
            if self.trace is not None:
                self.trace[self.tick] = pose
            else:
                diff = (pose - self.reference[self.tick]) / TOLERANCE
                trajectory_scores.append(np.exp(-np.mean(np.square(diff))))
            self.tick += 1
            if self.tick * self.camera_fps // 50 > (self.tick - 1) * self.camera_fps // 50:
                self.env.expose(self.tick)
        rejected = -float(error not in (None, "superseded"))
        info = {"rejection": error}
        if self.trace is not None:
            for cue in self.cues:
                if issued < cue.stop <= self.tick:
                    results.append(
                        assess(
                            cue, self.trace, self.reference, self.env.scene.mount[:3, 2]
                        )
                    )
            components = {
                k: sum(r[k] for r in results) for k in ("task", "timing", "style")
            }
            components["task"] -= 0.25 * sum(
                bool(gestures(self.trace[a:b]))
                for a, b in self.quiet
                if issued < b <= self.tick
            )
            components["rejection"] = rejected
            if self.tick == self.env.ticks:
                info["diagnostics"] = episode_diagnostics(self.trace, self.env)
            reward = sum(components.values())
            info.update(components=components, outcomes=results)
        else:
            reward = float(np.mean(trajectory_scores)) + rejected
        return self.observation(), reward, False, self.tick == self.env.ticks, info

    def _admit(self, action):
        try:
            if not self.action_space.contains(action):
                raise ValueError("invalid action")
            if action["count"]:
                self.env.writer.submit(verify(self.env, action, self.tick))
        except ValueError as exc:
            return str(exc)
        return None

    def render(self):
        return self.env.frame(self.tick) if self.env else None
