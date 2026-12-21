"""Offline ownership and cleanup checks; no Pulse, SDK, or network calls."""

import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from acoustic_loop import Robot, daemon_test, load_reference, stimulus_pcm
from signal_analysis import RATE, tone


class RunnerBoundaryTests(unittest.TestCase):
    def test_reference_format_bounds_and_exact_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.wav"
            for rate, seconds, amplitude, valid in (
                (RATE, 3, 0.25, True),
                (16000, 3, 0.25, False),
                (RATE, 2, 0.25, False),
                (RATE, 3, 0.4, False),
            ):
                pcm = (tone(seconds, amplitude=amplitude, rate=rate) * 32767).astype(
                    "<i2"
                )
                with wave.open(str(path), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(rate)
                    stream.writeframes(pcm.tobytes())
                if valid:
                    loaded = load_reference(path)
                    self.assertTrue(np.array_equal(loaded, pcm))
                    self.assertIs(
                        stimulus_pcm(SimpleNamespace(reference_pcm=loaded)), loaded
                    )
                else:
                    with self.assertRaises(ValueError):
                        load_reference(path)

    def test_failed_capture_deletes_only_owned_synthetic_upload(self):
        calls = []

        def call(path, data=None, method="GET", headers=None):
            calls.append((path, data, method))
            return {}

        args = SimpleNamespace(seconds=3, frequency=660, amplitude=0.06)
        with patch("acoustic_loop.Capture", side_effect=RuntimeError("No input")):
            with patch("acoustic_loop.report"):
                with self.assertRaisesRegex(RuntimeError, "No input"):
                    daemon_test(SimpleNamespace(call=call), args)
        self.assertEqual(len(calls), 2)
        upload, deletion = calls
        self.assertEqual(upload[0], "/api/media/sounds/upload")
        self.assertIn(b"RIFF", upload[1])
        self.assertEqual(deletion[2], "DELETE")
        owned_name = deletion[0].split("/")[-1]
        self.assertRegex(owned_name, r"^acoustic-test-[0-9a-f]{32}\.wav$")
        self.assertIn(('filename="' + owned_name + '"').encode(), upload[1])

    def test_wrong_identity_stops_before_any_further_request(self):
        robot = Robot(SimpleNamespace(host="unused.invalid", expected_id="expected"))
        with patch.object(robot, "call", return_value={"hardware_id": "wrong"}) as call:
            with self.assertRaisesRegex(RuntimeError, "identity"):
                robot.preflight()
        call.assert_called_once_with("/api/daemon/status")

    def test_active_app_prevents_test(self):
        robot = Robot(SimpleNamespace(host="unused.invalid", expected_id="expected"))
        values = [
            {
                "hardware_id": "expected",
                "state": "running",
                "backend_status": {"ready": True},
            },
            {"name": "another-app"},
        ]
        with patch.object(robot, "call", side_effect=values):
            with self.assertRaisesRegex(RuntimeError, "Another robot app"):
                robot.preflight()


if __name__ == "__main__":
    unittest.main()
