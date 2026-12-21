"""Exercise profile routing with saved synthetic frames; no camera or model."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import camera_capture as capture


class CaptureProfiles(unittest.TestCase):
    def test_build_routes_profiles_and_reaches_ready(self):
        for profile, runner, window in (("walkthrough", "run_trial.py", "8"),
                                        ("fixed_base", "run_diagnostic.py", "32")):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                name = "camera-profile-test"
                folder = root / "captures" / name / "frames"
                folder.mkdir(parents=True)
                (root / "logs").mkdir()
                result = root / "results" / name
                result.mkdir(parents=True)
                (result / "metrics.json").write_text(json.dumps({"inference_seconds": 2.5}))
                process = Mock()
                process.wait.return_value = 0
                with patch.object(capture, "ROOT", root), patch.object(capture, "PROFILE", profile), \
                        patch.object(capture, "JOB", {}), \
                        patch.object(capture.subprocess, "Popen", return_value=process) as spawn, \
                        patch.object(capture, "open_viewer") as viewer:
                    capture.reconstruct(name, folder, 120)
                    command = spawn.call_args.args[0]
                    self.assertEqual(Path(command[2]).name, runner)
                    self.assertEqual(command[command.index("--window") + 1], window)
                    self.assertEqual(command[command.index("--frames") + 1], "120")
                    self.assertEqual("--bucket-sdpa" in command, profile == "fixed_base")
                    self.assertEqual("--clear-mps-cache" in command, profile == "fixed_base")
                    if profile == "fixed_base":
                        self.assertEqual(command[command.index("--kv-window") + 1], "8")
                        self.assertEqual(command[command.index("--scale-frames") + 1], "2")
                    viewer.assert_called_once_with(name)
                    saved = json.loads((folder.parent / "job.json").read_text())
                    self.assertEqual(saved["status"], "ready")
                    self.assertEqual(saved["frames"], 120)

    def test_viewer_routes_profiles_and_checks_readiness(self):
        for profile, script, marker in (("walkthrough", "view_trial.py", "Saved reconstruction viewer:"),
                                        ("fixed_base", "view_quality.py", '{"reconstructions": []}')):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                log = root / "viewer.log"
                process = Mock(pid=123)
                process.poll.return_value = None
                response = Mock(status=200)
                context = Mock()
                context.__enter__ = Mock(return_value=response)
                context.__exit__ = Mock(return_value=False)

                def spawn_viewer(*args, **kwargs):
                    kwargs["stdout"].write(marker)
                    kwargs["stdout"].flush()
                    return process

                with patch.object(capture, "ROOT", root), patch.object(capture, "PROFILE", profile), \
                        patch.object(capture, "VIEWER", None), \
                        patch.object(capture, "VIEWER_LOG", log), \
                        patch.object(capture, "VIEWER_PID", root / "viewer.pid"), \
                        patch.object(capture.subprocess, "Popen", side_effect=spawn_viewer) as spawn, \
                        patch.object(capture.urllib.request, "urlopen", return_value=context):
                    capture.open_viewer("camera-profile-test")
                    command = spawn.call_args.args[0]
                    self.assertEqual(Path(command[2]).name, script)
                    self.assertEqual("--name-label" in command, profile == "fixed_base")


if __name__ == "__main__":
    unittest.main(verbosity=2)
