"""Synthetic pixel-mapping, confidence-gate and immutable export checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from annotation_support import analyze, export
from annotation_tool import digest, save_json
from annotated_cloud import sample_world


class SupportChecks(unittest.TestCase):
    def fixture(self):
        bundle = {'version': 1, 'source': {'scan': 'synthetic', 'predictions_sha256': 'a'*64},
                  'image_size': [56, 56], 'frames': [{'frame_index': 0, 'path': '/synthetic.jpg'}]}
        annotations = {k: copy.deepcopy(bundle[k]) for k in ('version', 'source', 'image_size')}
        annotations['regions'] = [{'id': 'face', 'label': 'Synthetic face', 'kind': 'plane', 'constraint': 'free',
            'frame_index': 0, 'polygon': [[0, 0], [55, 0], [55, 55], [0, 55]],
            'fit_points': [[.5, .5], [2.5, .5], [.5, 2.5]], 'enabled': True, 'fill': False}]
        depth = np.ones((1, 28, 28), np.float32)
        confidence = np.ones_like(depth)
        confidence[0, 0, 1] = .1
        depth[0, 1, 0] = np.nan
        return bundle, annotations, depth, confidence

    def test_matches_anchor_gate_and_pixel_centers(self):
        bundle, annotations, depth, confidence = self.fixture()
        before = copy.deepcopy(annotations)
        report, support, valid = analyze(bundle, annotations, depth, confidence)
        points = report['regions'][0]['anchors']
        self.assertEqual([p['prediction_pixel'] for p in points], [[0, 0], [1, 0], [0, 1]])
        self.assertEqual([p['usable_anchor'] for p in points], [True, False, False])
        self.assertIsNone(points[2]['depth_raw'])
        self.assertTrue(points[0]['meets_confidence_gate'], 'Equality must match the explicit anchor >= gate')
        self.assertEqual(annotations, before)
        self.assertEqual(report['regions'][0]['usable_anchor_count'], 1)
        json.dumps(report, allow_nan=False)
        correction_data = {'depth': depth, 'confidence': confidence, 'threshold': report['confidence_threshold'],
                           'image_size': np.asarray(bundle['image_size']), 'poses': np.eye(4)[None],
                           'intrinsic': np.eye(3)[None]}
        for anchor in points:
            if anchor['usable_anchor']:
                self.assertTrue(np.isfinite(sample_world([anchor['photo_pixel']], 0, correction_data)).all())
            else:
                with self.assertRaises(ValueError):
                    sample_world([anchor['photo_pixel']], 0, correction_data)

    def test_shape_and_nonfinite_confidence_rejected(self):
        bundle, annotations, depth, confidence = self.fixture()
        confidence[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            analyze(bundle, annotations, depth, confidence)
        with self.assertRaisesRegex(ValueError, 'matching'):
            analyze(bundle, annotations, depth, confidence[:, :, :2])

    def test_frame_indices_must_address_prediction_sequence(self):
        bundle, annotations, depth, confidence = self.fixture()
        bundle['frames'][0]['frame_index'] = 1
        annotations['regions'][0]['frame_index'] = 1
        with self.assertRaisesRegex(ValueError, 'zero-based prediction sequence'):
            analyze(bundle, annotations, depth, confidence)

    def test_export_preserves_inputs_and_rejects_stale_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); workspace = root/'task'; workspace.mkdir()
            result = root/'results/synthetic'; result.mkdir(parents=True)
            bundle, annotations, depth, confidence = self.fixture()
            prediction = result/'predictions.npz'
            np.savez(prediction, depth=depth, depth_conf=confidence)
            bundle['source']['predictions_sha256'] = digest(prediction)
            annotations['source'] = bundle['source'].copy()
            image = workspace/'source.jpg'; Image.new('RGB', (56, 56), 'white').save(image)
            bundle['frames'][0]['path'] = str(image)
            save_json(workspace/'bundle.json', bundle); save_json(workspace/'annotations.json', annotations)
            paths = [prediction, image, workspace/'bundle.json', workspace/'annotations.json']
            before = {p: digest(p) for p in paths}
            out = export(root, workspace)
            self.assertTrue((out/'report.json').is_file())
            self.assertTrue((out/'frame-000.png').is_file())
            self.assertEqual(before, {p: digest(p) for p in paths})
            prediction.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'do not match'):
                export(root, workspace)


if __name__ == '__main__':
    unittest.main(verbosity=2)
