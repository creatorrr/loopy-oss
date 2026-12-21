import os
import unittest

import numpy as np
from body_gym.curriculum import (
    GROUPS,
    SPLITS,
    TASKS,
    caption,
    episode_index,
    motor_program,
    setup,
    specification,
)

from loopy.motion.body import Pose


class CurriculumTests(unittest.TestCase):
    def test_small_tilt_still_requires_signed_travel(self):
        from body_gym.evaluate_curriculum import gesture_metrics

        still = np.zeros((5, 9))
        still[:, 0] = 6
        expert = still.copy()
        expert[:, 0] += [0, 0.4, 1.55, 1.8, 1.8]
        episode = dict(
            task="tilt",
            issue_step=0,
            steps=[
                dict(observation=dict(state=still[i]), receipt=dict(measured=row))
                for i, row in enumerate(expert)
            ],
        )
        self.assertFalse(gesture_metrics(episode, still)["reached_80pct"])
        self.assertTrue(gesture_metrics(episode, expert)["reached_80pct"])

    def test_legacy_labels_score_extra_translation_as_unrequested(self):
        from body_gym.actions import empty_action
        from body_gym.evaluate_curriculum import action_metrics

        ref, pred = empty_action(7), empty_action(9)
        ref["count"] = pred["count"] = 1
        ref["axes"][0, 0] = pred["axes"][0, 0] = pred["axes"][0, 7] = 1
        m = action_metrics([(ref, pred)])
        self.assertAlmostEqual(m["axis_f1"], 2 / 3)
        self.assertEqual(m["active_target_mae"], {"yaw_deg": 0.0})

    def test_index_and_wording_holdouts(self):
        vocab = {}
        for split in SPLITS:
            seen = set()
            texts = set()
            for repeat in range(GROUPS[split]):
                for task in TASKS:
                    for condition in range(6):
                        index = episode_index(split, repeat, task, condition)
                        spec = specification(split, index)
                        self.assertEqual((spec["task"], spec["repeat"]), (task, repeat))
                        self.assertNotIn(index, seen)
                        seen.add(index)
                        texts.add(caption(spec, task, spec["sign"]))
            self.assertEqual(len(seen), len(TASKS) * GROUPS[split] * 6)
            vocab[split] = texts
        self.assertFalse(vocab["train"] & vocab["test"])
        self.assertFalse(vocab["validation"] & vocab["test"])

    def test_timed_actions_fit_writer_horizon(self):
        for task, quick in (("greet", 3), ("double_nod", 4), ("absolute_turn", 1)):
            for c in range(6):
                spec = specification("train", episode_index("train", 0, task, c))
                program = motor_program(spec, task, Pose(), spec["sign"], {})
                self.assertEqual(
                    program[0]["count"],
                    quick if c < 4 or task == "absolute_turn" else 2,
                )
                for action in program.values():
                    self.assertLessEqual(float(action["seconds"].sum()), 2.00001)

    @unittest.skipUnless(os.environ.get("LOOPY_GYM_BAKES"), "requires room bakes")
    def test_direction_and_speed_pair_starts_with_identical_media(self):
        first = None
        for c in range(6):
            spec = specification("train", episode_index("train", 0, "tilt", c))
            env = setup(os.environ["LOOPY_GYM_BAKES"], spec)
            try:
                obs = env.observe()
                if first is None:
                    first = obs, env.audio.copy()
                np.testing.assert_array_equal(first[0]["rgb"], obs["rgb"])
                np.testing.assert_array_equal(first[0]["state"], obs["state"])
                np.testing.assert_array_equal(first[1], env.audio)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
