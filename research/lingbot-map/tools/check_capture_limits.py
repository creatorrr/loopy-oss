"""Capture HTTP validation with synthetic JPEGs; no model or physical camera."""
import base64
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from PIL import Image
import camera_capture as capture


class CaptureLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        capture.ROOT = Path(cls.temp.name)
        capture.reconstruct = lambda *args: capture.update(status="test_saved")
        cls.server = capture.ThreadingHTTPServer(("127.0.0.1", 0), capture.Handler)
        capture.PORT = cls.server.server_port
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        image = io.BytesIO()
        Image.new("RGB", (96, 54), "gray").save(image, format="JPEG")
        cls.jpeg = base64.b64encode(image.getvalue()).decode()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.temp.cleanup()

    def post(self, count=256, **overrides):
        data = {"frames": [self.jpeg] * count, "timestamps": [i*2 for i in range(count)],
                "sample_fps": 0.5, "frame_limit": 256}
        data.update(overrides)
        request = Request(f"http://127.0.0.1:{capture.PORT}/reconstruct",
                          data=json.dumps(data).encode(),
                          headers={"X-Capture-Token": capture.TOKEN, "Content-Type": "application/json"})
        try:
            response = urlopen(request)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def test_full_256_saved_with_duration_and_rate(self):
        status, result = self.post()
        self.assertEqual(status, 202, result)
        folder = capture.ROOT / "captures" / result["name"]
        self.assertEqual(len(list((folder / "frames").glob("*.jpg"))), 256)
        metadata = json.loads((folder / "capture.json").read_text())
        self.assertEqual(metadata["duration_seconds"], 510)
        self.assertEqual(metadata["measured_sample_fps"], 0.5)
        self.assertEqual(metadata["requested_frame_limit"], 256)
        self.assertEqual(metadata["capture_profile"], capture.PROFILE)
        self.assertEqual(metadata["reconstruction_profile"],
                         "window32" if capture.PROFILE == "fixed_base" else "window8")
        self.assertFalse(metadata["position_constraint_applied"])
        self.assertEqual((folder / "capture.json").stat().st_mode & 0o777, 0o600)

    def test_bounds_and_invalid_metadata(self):
        for count in (7, 257):
            self.assertEqual(self.post(count)[0], 400)
        for overrides in ({"sample_fps": 0}, {"sample_fps": True}, {"frame_limit": 128},
                          {"timestamps": [0]*256}, {"timestamps": [float("nan")]*256},
                          {"timestamps": []}, {"timestamps": None}):
            with self.subTest(overrides=str(overrides)[:60]):
                self.assertEqual(self.post(**overrides)[0], 400)

    def test_old_tab_without_settings(self):
        capture.update(status="idle")
        self.assertEqual(self.post(8, sample_fps=None, frame_limit=None)[0], 202)


if __name__ == "__main__":
    unittest.main(verbosity=2)
