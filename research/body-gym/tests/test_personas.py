import os
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from body_gym.personas import PROFILES, name, world, worlds


class PersonaTest(unittest.TestCase):
    def test_cue_metrics_distinguish_head_height_and_gaze_elevation(self):
        from body_gym.reward_calibration import cue_motion

        trace = np.zeros((200, 9))
        trace[40:, 8] = 0.004
        trace[40:, 1] = -10
        trace[32, 0] = 2  # One isolated sample does not start the gesture.
        m = cue_motion(trace, 30, np.array([1.0, 0.0, 0.0]))
        self.assertEqual(m["onset_ms"], 220)
        self.assertAlmostEqual(m["mean_height_above_rest_mm"], 4 * 115 / 125)
        self.assertAlmostEqual(m["mean_optical_elevation_deg"], 10 * 115 / 125)
        still = cue_motion(np.zeros_like(trace), 30, np.array([1.0, 0.0, 0.0]))
        self.assertIsNone(still["onset_ms"])

    def test_full_factorial_and_split_isolation(self):
        specs = list(worlds())
        self.assertEqual(len({name(s) for s in specs}), 1728)
        self.assertEqual(
            Counter(s["split"] for s in specs),
            {"train": 1216, "validation": 256, "test": 256},
        )
        matched = defaultdict(list)
        for s in specs:
            matched[(s["group"], s["variant"], s.get("affect_probe"))].append(s)
        for conditions in matched.values():
            self.assertEqual({s["profile"] for s in conditions}, set(PROFILES))
            self.assertEqual(
                len(
                    {
                        (s["room"], s["valence"], s["arousal"], s["exploration"])
                        for s in conditions
                    }
                ),
                1,
            )
        for split in ("train", "validation", "test"):
            for profile in PROFILES:
                probes = [
                    s
                    for s in specs
                    if s["profile"] == profile
                    and s["split"] == split
                    and "affect_probe" in s
                ]
                self.assertEqual(
                    len({(s["valence"], s["arousal"], s["variant"]) for s in probes}), 8
                )

    @unittest.skipUnless(
        os.getenv("LOOPY_CONVERSATION_ROOT"), "requires the frozen speech bank"
    )
    def test_head_hold_transfers_expression_to_antennas(self):
        root = Path(os.environ["LOOPY_CONVERSATION_ROOT"])
        specs = [
            s
            for s in worlds()
            if s["group"] == 7
            and s["variant"] == 2
            and s.get("affect_probe") == "v-high-a-low"
        ]
        worlds_ = [
            world(s, os.environ["LOOPY_GYM_BAKES"], root / "voices") for s in specs
        ]
        ear_paths = set()
        for e in worlds_:
            tick = next(t for t, (kind, _) in e.beats.items() if kind == "nod")
            a = e.target(tick)
            self.assertFalse(a["axes"][:, [0, 1, 2, 3, 4, 7, 8]].any())
            self.assertTrue(a["axes"][:, 5:7].any())
            ear_paths.add(a["target"][:, 5:7].tobytes())
            np.testing.assert_array_equal(e.own, worlds_[0].own)
            np.testing.assert_array_equal(e.room, worlds_[0].room)
        self.assertEqual(len(ear_paths), 8)
