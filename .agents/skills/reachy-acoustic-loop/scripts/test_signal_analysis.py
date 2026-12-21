"""Run offline: python -m unittest discover -s <this directory>."""

import json
import unittest

import numpy as np
from signal_analysis import RATE, analyze, analyze_speech, tone


class AcousticEvidenceTests(unittest.TestCase):
    def sample(self):
        data = np.random.default_rng(7).normal(0, 0.00001, 15 * RATE)
        data[3 * RATE : 13 * RATE] += tone(amplitude=0.03)
        return data

    def evaluate(self, data):
        return analyze(data, start_seconds=2, duration=10, frequency=660)

    def test_continuous_tone(self):
        result = self.evaluate(self.sample())
        self.assertEqual(result["status"], "tone_observed")
        self.assertEqual(result["longest_weak_gap_ms"], 0)

    def test_half_second_dropout(self):
        data = self.sample()
        data[7 * RATE : int(7.5 * RATE)] = 0
        result = self.evaluate(data)
        self.assertEqual(result["status"], "weak_intervals_observed")
        self.assertGreaterEqual(result["longest_weak_gap_ms"], 460)
        json.dumps(result)

    def test_silence_and_wrong_frequency(self):
        for data in (np.zeros(15 * RATE), np.tile(tone(5, 1000), 3)):
            self.assertEqual(self.evaluate(data)["status"], "inconclusive")

    def test_short_and_pretrigger_transients(self):
        for start in (0.5, 4):
            data = np.zeros(15 * RATE)
            data[int(start * RATE) : int((start + 0.5) * RATE)] = tone(0.5)
            result = self.evaluate(data)
            self.assertEqual(result["status"], "inconclusive")
            self.assertNotIn("longest_weak_gap_ms", result)

    def test_missing_tail(self):
        data = self.sample()
        data[10 * RATE :] = 0
        self.assertEqual(self.evaluate(data)["status"], "inconclusive")

    def test_near_silent_signal(self):
        self.assertEqual(self.evaluate(self.sample() * 0.001)["status"], "inconclusive")

    def test_empty_capture(self):
        self.assertEqual(self.evaluate(np.array([]))["status"], "inconclusive")


class SpeechEvidenceTests(unittest.TestCase):
    def reference(self):
        t = np.arange(6 * RATE) / RATE
        envelope = 0.25 + 0.75 * np.sin(2 * np.pi * 0.63 * t) ** 2
        envelope[(t > 2) & (t < 2.6)] = 0  # Expected speech pause.
        carrier = 0.7 * np.sin(2 * np.pi * 370 * t) + 0.3 * np.sin(2 * np.pi * 930 * t)
        return 0.2 * envelope * carrier

    def capture(self):
        reference = self.reference()
        samples = np.random.default_rng(42).normal(0, 0.000001, 10 * RATE)
        onset = int(2.3 * RATE)
        samples[onset : onset + len(reference)] += reference * 0.6
        return samples

    def evaluate(self, samples):
        return analyze_speech(samples, self.reference(), 2)

    def test_aligned_speech_and_expected_pause(self):
        result = self.evaluate(self.capture())
        self.assertEqual(result["status"], "speech_envelope_observed")
        self.assertAlmostEqual(result["aligned_reference_start_seconds"], 2.3)
        self.assertEqual(result["weak_active_windows"], 0)
        self.assertLess(result["source_active_seconds"], 6)

    def test_intentional_active_speech_dropout(self):
        samples = self.capture()
        samples[5 * RATE : int(5.5 * RATE)] = 0
        result = self.evaluate(samples)
        self.assertEqual(result["status"], "weak_intervals_observed")
        self.assertGreaterEqual(result["longest_weak_gap_ms"], 400)
        json.dumps(result)

    def test_uncorrelated_noise(self):
        samples = np.random.default_rng(16).normal(0, 0.01, 10 * RATE)
        self.assertEqual(self.evaluate(samples)["status"], "inconclusive")

    def test_incomplete_capture(self):
        self.assertEqual(
            self.evaluate(self.capture()[: int(7.8 * RATE)])["status"], "inconclusive"
        )

    def test_low_signal(self):
        self.assertEqual(
            self.evaluate(self.capture() * 0.001)["status"], "inconclusive"
        )

    def test_clipping_qualifies_interpretation(self):
        samples = self.capture()
        samples[5 * RATE] = 1
        result = self.evaluate(samples)
        self.assertTrue(result["clipping_possible"])
        self.assertGreater(result["clipped_sample_fraction"], 0)
        self.assertIn("cannot certify clean sound", result["limitation"])


if __name__ == "__main__":
    unittest.main()
