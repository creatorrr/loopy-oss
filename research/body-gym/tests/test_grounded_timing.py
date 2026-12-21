import unittest

from body_gym.grounded_timing import compare_onsets


class GroundedTimingTests(unittest.TestCase):
    def test_shifting_just_the_speech_changes_the_preference(self):
        self.assertEqual(compare_onsets(1.0, 2.28, cue_s=1.12)["preference"], "left")
        self.assertEqual(compare_onsets(1.0, 2.28, cue_s=2.40)["preference"], "right")

    def test_uncertain_speech_and_known_quiet_differ(self):
        self.assertIsNone(compare_onsets(None, 1.0)["preference"])
        self.assertEqual(compare_onsets(None, 1.0, quiet=True)["preference"], "left")
        self.assertEqual(compare_onsets(1.0, 2.0, quiet=True)["preference"], "tie")
        self.assertEqual(compare_onsets(None, None, cue_s=2.0)["preference"], "tie")
        self.assertEqual(compare_onsets(0.0, None, cue_s=0.0)["preference"], "left")

    def test_measurement_resolution_applies_in_seconds(self):
        result = compare_onsets(1.0, 2.0, cue_s=1.52, resolution_s=0.08)
        self.assertEqual(result["preference"], "tie")
        self.assertAlmostEqual(result["lag_s"][0], -0.52)

    def test_contradictory_and_nonfinite_inputs_fail(self):
        with self.assertRaises(ValueError):
            compare_onsets(None, None, quiet=True, cue_s=0.8)
        for invalid in (float("nan"), float("inf"), -0.1):
            with self.assertRaises(ValueError):
                compare_onsets(invalid, 2.0, cue_s=1.0)
