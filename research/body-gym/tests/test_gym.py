"""Offline contract checks. Set LOOPY_GYM_BAKES to the pre-baked six-room directory."""

import os
import unittest

import gymnasium as gym
import numpy as np
from body_gym.controller import empty_action, pack
from body_gym.env import BodyGym
from body_gym.teacher import demonstration
from gymnasium.utils.env_checker import check_env


class LegacyTiltLabels(unittest.TestCase):
    def test_relative_accepted_target_and_receipt(self):
        from dataclasses import asdict

        from body_gym.controller import LIMIT, NAMES
        from body_gym.distill_tilts import teacher_plans

        from loopy.motion.body import Pose

        goal = dict(frame="start_offset", target={"roll_deg": 18}, move_s=.4, hold_s=.2)
        trial = dict(case="tilt_right", arm="pose_goals", passed=True, goals=[goal], receipts=[
            {"state": "clamped", "accepted": [dict(goal, target={"roll_deg": 12})]},
            {"state": "admitted"}, {"state": "first_writer_output"}, {"state": "completed"},
        ])
        plans, _ = teacher_plans(trial, asdict(Pose(roll=-3)))
        i = NAMES.index("roll_deg")
        self.assertAlmostEqual(float(plans[0]["target"][0, i] * LIMIT[i]), 9)
        trial["receipts"].pop()
        with self.assertRaisesRegex(ValueError, "did not complete"):
            teacher_plans(trial, asdict(Pose()))


@unittest.skipUnless(os.environ.get("LOOPY_GYM_BAKES"), "requires the room bakes")
class BodyGymTests(unittest.TestCase):
    def setUp(self):
        self.env = BodyGym(os.environ["LOOPY_GYM_BAKES"])

    def test_gymnasium(self):
        check_env(self.env, skip_render_check=True)
        env = gym.make("LoopyBody-v0", bakes=self.env.bakes)
        obs, _ = env.reset(seed=10)
        self.assertTrue(env.observation_space.contains(obs))
        env.close()

    def test_action_changes_camera_and_body(self):
        options = {"family": "pursuit"}
        obs, _ = self.env.reset(seed=14, options=options)
        held = BodyGym(self.env.bakes)
        held.reset(seed=14, options=options)
        for _ in range(6):
            obs, *_ = self.env.step(demonstration(self.env, obs))
            still, *_ = held.step(empty_action())
        self.assertGreater(abs(obs["state"][2]), 1)
        self.assertGreater(
            np.abs(obs["rgb"][-1].astype(float) - still["rgb"][-1]).mean(), 2
        )

    def test_dashboard_uses_observed_frame_and_its_pose(self):
        from body_gym.hud import add_dashboard

        env = BodyGym(self.env.bakes, hud=True)
        obs, _ = env.reset(seed=19)
        raw, _ = self.env.reset(seed=19)
        self.assertTrue(env.observation_space.contains(obs))
        np.testing.assert_array_equal(obs["rgb"], raw["rgb"])
        # The current pose, the next directive and the pending plan are not HUD labels.
        changed = dict(raw, state=np.ones(9), instruction="Tilt left", plan=empty_action())
        add_dashboard(changed, env.bakes, env.room, env.perch)
        np.testing.assert_array_equal(obs["hud"], changed["hud"])
        self.assertEqual(obs["hud_age"], 0)
        stale = dict(raw, time=[2.0])
        add_dashboard(stale, env.bakes, env.room, env.perch)
        self.assertEqual(stale["hud_age"], -1)
        self.assertFalse(stale["hud"].any())
        env.close()

    def test_interrupt_and_delayed_result(self):
        obs, _ = self.env.reset(seed=14, options={"family": "interrupt"})
        self.env.schedule(
            pack([({"yaw_deg": 24}, 0.2, 0)]), obs["epoch"], (self.env.change + 1) / 50
        )
        while self.env.tick <= self.env.change:
            obs, *_ = self.env.step(empty_action())
        self.assertEqual(obs["epoch"], 1)
        self.assertEqual(self.env.stale, 1)
        self.assertLess(abs(obs["state"][2]), 0.05)

    def test_external_system_two_update(self):
        o, _ = self.env.reset(seed=4, options={"system": "Stay curious."})
        epoch = self.env.instruct(
            "Watch this one.", target=(0.0, (0.4, 0.6)), arousal=0.8, valence=0.4
        )
        self.assertFalse(self.env.submit(empty_action(), o["epoch"]))
        obs = self.env.observe()
        self.assertEqual(epoch, obs["epoch"])
        self.assertEqual(obs["system"], "Stay curious.")
        self.assertIn("0.40, 0.60", obs["instruction"])
        self.assertIn("arousal 0.80", obs["affect"])

    def test_audio_is_causal_and_seeded(self):
        a, _ = self.env.reset(seed=19, options={"family": "listen", "fast": False})
        self.assertFalse(a["audio"].any())
        for _ in range(7):
            a, *_ = self.env.step(empty_action())
        stamp = round(float(a["time"][0]) * 50) * 320
        np.testing.assert_array_equal(a["audio"][-stamp:], self.env.audio[:stamp])
        self.assertTrue(a["audio"].any())

    def test_extreme_sparse_plans_stay_finite(self):
        from body_gym.controller import LIMIT, NAMES

        self.env.reset(seed=5)
        rng = np.random.default_rng(77)
        for _ in range(20):
            values = dict(
                zip(NAMES, (rng.choice([-1, 1], size=7) * LIMIT).tolist(), strict=True)
            )
            obs, _, _, _, receipt = self.env.step(pack([(values, 0.04, 0.0)]))
            self.assertFalse(receipt["invalid"])
            self.assertTrue(np.isfinite(obs["state"]).all())

    def test_invalid_action_preserves_queue(self):
        self.env.reset(seed=11)
        self.env.submit(pack([({"yaw_deg": 12}, 0.48, 0)]), 0)
        before = self.env.writer.remaining
        invalid = pack([({"yaw_deg": 5}, 1.2, 1.0)])
        with self.assertRaises(ValueError):
            self.env.submit(invalid, 0)
        self.assertEqual(before, self.env.writer.remaining)


if __name__ == "__main__":
    unittest.main()
