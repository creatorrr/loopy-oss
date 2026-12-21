"""Regression checks for preview/confirm and persistent independent-point history."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from calibration_geometry import apply_transform
from calibration_session import CalibrationSession, StaleState

ROOT = Path(__file__).resolve().parent


class SessionChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.session = CalibrationSession(ROOT / "results/loop-16-windowed", self.out)

    def tearDown(self):
        self.tmp.cleanup()

    def act(self, action, **kwargs):
        return self.session.action({"action": action, "revision": self.session.revision, **kwargs})

    def choose(self, role, frame=0, u=120, v=240):
        preview = self.act("preview", role=role, frame=frame, u=u, v=v)["candidate"]
        self.act("accept", candidate=preview["id"])

    def test_preview_does_not_commit_and_photo_projection_roundtrip(self):
        before = copy.deepcopy(self.session.inputs)
        result = self.act("preview", role="A", frame=3, u=140, v=160)["candidate"]
        self.assertEqual(before, self.session.inputs)
        p = result["point"]
        pc = apply_transform(p["raw_xyz"], np.linalg.inv(self.session.poses[3]))
        uv = self.session.intrinsics[3] @ pc
        np.testing.assert_allclose(uv[:2] / uv[2], [140,160], atol=1e-5)
        self.act("accept", candidate=result["id"])
        self.assertEqual(self.session.selected("A"), p)

    def test_replace_floor_point_preserves_others_and_undo_redo_survive_restart(self):
        for role,u in [("F1",70),("F2",250),("F3",420)]:
            self.choose(role,u=u)
        before=copy.deepcopy(self.session.inputs)
        self.choose("F2",frame=2,u=270,v=200)
        after=copy.deepcopy(self.session.inputs)
        self.assertEqual(before["floor_points"][0],after["floor_points"][0])
        self.assertEqual(before["floor_points"][2],after["floor_points"][2])
        self.session=CalibrationSession(ROOT/"results/loop-16-windowed",self.out)
        self.act("undo")
        self.assertEqual(self.session.inputs,before)
        self.session=CalibrationSession(ROOT/"results/loop-16-windowed",self.out)
        self.act("redo")
        self.assertEqual(self.session.inputs,after)

    def test_legacy_draft_preserves_coordinates_and_measurement(self):
        self.choose("A");self.choose("B",u=300)
        self.act("measurement",distance_cm=88.5,reference="TV width")
        original=copy.deepcopy(self.session.inputs)
        legacy={"version":1,"source":self.session.source,"inputs":original,"updated_utc":"2026-10-24"}
        (self.out/"draft.json").write_text(json.dumps(legacy))
        loaded=CalibrationSession(ROOT/"results/loop-16-windowed",self.out)
        self.assertEqual(loaded.inputs,original)
        loaded.persist()
        self.assertEqual(json.loads((self.out/"draft.json").read_text())["inputs"],original)

    def test_cancel_by_abandoning_preview_and_stale_accept(self):
        self.choose("F1")
        saved=copy.deepcopy(self.session.inputs)
        preview=self.act("preview",role="F1",frame=2,u=200,v=150)["candidate"]
        self.assertEqual(self.session.inputs,saved)
        self.act("measurement",distance_cm=100)
        with self.assertRaises(StaleState):
            self.act("accept",candidate=preview["id"])
        self.assertEqual(self.session.inputs["floor_points"],saved["floor_points"])

    def test_new_edit_clears_redo_and_rejects_other_tab_revision(self):
        self.choose("F1");self.choose("F2",u=300)
        stale=self.session.revision
        self.act("undo")
        self.assertTrue(self.session.redo)
        self.choose("F3",u=400)
        self.assertFalse(self.session.redo)
        with self.assertRaises(StaleState):
            self.session.action({"action":"undo","revision":stale})

    def test_partial_progress_saves_without_export_and_invalid_data_rejected(self):
        self.choose("F3")
        self.act("save")
        self.assertTrue((self.out/"draft.json").exists())
        self.assertFalse((self.out/"latest.json").exists())
        with self.assertRaises(ValueError):self.act("export")
        for invalid in [float('nan'),float('inf'),-4]:
            with self.assertRaises(ValueError):self.act("measurement",distance_cm=invalid)
        with self.assertRaises(ValueError):self.act("preview",role="F1",frame=0,u=-1,v=20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
