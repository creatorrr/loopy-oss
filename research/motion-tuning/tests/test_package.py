"""The GPU source bundle must work without the originating checkout."""
import json
import subprocess
import sys
import tarfile

from motion_tuning.core import ROOT


def test_extracted_bundle_loads_its_own_motion_code_and_clearance_assets(tmp_path):
    archive = tmp_path / "source.tar.gz"
    subprocess.run(
        [sys.executable, str(ROOT / "research/motion-tuning/package.py"), "--out", str(archive)],
        check=True, capture_output=True, text=True,
    )
    with tarfile.open(archive) as bundle:
        assert not any(".pytest_cache" in name or "__pycache__" in name
                       for name in bundle.getnames())
        bundle.extractall(tmp_path, filter="data")
    extracted = tmp_path / "reachy-training"
    probe = r'''
import hashlib
import inspect
import json
import sys
from pathlib import Path

root = Path.cwd()
sys.path.insert(0, str(root / "research/motion-tuning"))
from motion_tuning.core import evaluator
ev = evaluator()
from motion_tuning.augmentation import source_hashes

manifest = json.loads((root / "portable-manifest.json").read_text())
for name, expected in manifest["files"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
sources = source_hashes()
assert all(manifest["files"][name] == digest for name, digest in sources.items())
body_path = Path(inspect.getfile(ev.Pose))
assert body_path == root / "src/loopy/motion/body.py"
assert str(root / "vendor") in inspect.getfile(ev.RecordedMove)
assert "reachy_mini.reachy_mini" not in sys.modules
assert "reachy_mini.media.media_manager" not in sys.modules
motion = ev.Motion(initial=ev.Pose(), track=False, sway=False, reach_model="worst")
assert isinstance(motion.step(motion.now + ev.DT, ev.DT), ev.Pose)
assert ev.head_clearance(0., 0., 0.) >= 3
assert len(ev.verify_table()) == 64
body_path.write_text(body_path.read_text() + "\n# provenance check\n")
assert sources != source_hashes()
print(json.dumps({"verified_files": len(manifest["files"])}))
'''
    completed = subprocess.run(
        [sys.executable, "-I", "-c", probe], cwd=extracted,
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["verified_files"] > 0
    assert not (extracted / ".env").exists()
