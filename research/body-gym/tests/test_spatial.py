import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from body_gym.actions import empty_action
from body_gym.backbones import E4B, MODEL, checkpoint_config
from body_gym.controller import pack
from body_gym.spatial_corrections import aim, specs


class SpatialTest(unittest.TestCase):
    def test_model_identity_is_explicit(self):
        with TemporaryDirectory() as root:
            self.assertEqual(checkpoint_config(root)["model"], MODEL)
            with self.assertRaises(ValueError):
                checkpoint_config(root, E4B)
            meta = checkpoint_config(model=E4B)
            (Path(root) / "backbone.json").write_text(json.dumps(meta))
            self.assertEqual(checkpoint_config(root)["model"], E4B)
            with self.assertRaises(ValueError):
                checkpoint_config(root, MODEL)

    def test_direction_quartet_is_matched(self):
        quartet = list(specs("train", 1))[6:]
        variant = {"index", "case", "behind", "source_offset_deg"}
        self.assertEqual(
            len(
                {
                    json.dumps(
                        {k: v for k, v in ep.items() if k not in variant},
                        sort_keys=True,
                    )
                    for ep in quartet
                }
            ),
            1,
        )
        self.assertEqual(
            len({(ep["behind"], ep["source_offset_deg"]) for ep in quartet}), 4
        )

    def test_shake_recovery_uses_the_student_state(self):
        goal = {"yaw_deg": 12.0}
        obs = dict(state=np.zeros(9), remaining=[0.4], plan=pack([(goal, 0.4, 0.0)]))
        self.assertEqual(aim(obs, goal, 0.4)["count"], 0)
        self.assertEqual(aim(obs, {"yaw_deg": -12.0}, 0.4)["count"], 1)
        obs.update(remaining=[0.0], plan=empty_action())
        self.assertEqual(aim(obs, goal, 0.4)["count"], 1)
        obs["state"][2] = 12.0
        self.assertEqual(aim(obs, goal, 0.4)["count"], 0)
