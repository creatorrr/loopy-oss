"""Pinned FIBO harness adapter. Blocking calls belong exclusively to a worker."""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from loopy.perception.hud import Detection

REVISION = '4ad25696db1a094154521943ae411a618c03bd73'


def parse_detections(answer):
    """FIBO's post-processed coordinates are percentages, not ER's 0..1000."""
    result = []
    objects = answer.get('objects') if isinstance(answer, dict) else None
    if not isinstance(objects, list):
        return ()
    for obj in objects[:64]:
        if not isinstance(obj, dict):
            continue
        kind = 'person' if obj.get('kind') == 'person' else 'object'
        boxes = obj.get('bounding_boxes')
        if not isinstance(boxes, list):
            continue
        for box in boxes[:8]:
            try:
                a, b = box['top_left'], box['bottom_right']
                result.append(Detection(obj.get('name', kind), kind,
                    tuple(float(v)/100 for v in (a['x'], a['y'], b['x'], b['y']))))
            except (KeyError, ValueError, TypeError):
                continue
    return tuple(sorted(result, key=lambda d: (d.kind != 'person',
        -(d.box[2]-d.box[0])*(d.box[3]-d.box[1])))[:8])


class FiboClient:
    def __init__(self, harness: Path, url: str, *, timeout=8):
        if urlparse(url).hostname not in ('127.0.0.1', 'localhost', '::1'):
            raise ValueError('FIBO must use the configured local service')
        release = json.loads((harness.parent / 'release.json').read_text())
        if release['revision'] != REVISION:
            raise ValueError('FIBO harness revision mismatch')
        required = {'harness/data_model.py', 'harness/scene_analyzer.py', 'harness/scene_analyzer_gguf.py'}
        if not required <= release['harness_sha256'].keys():
            raise ValueError('FIBO harness manifest incomplete')
        for name, digest in release['harness_sha256'].items():
            path = (harness.parent / name).resolve()
            if not path.is_relative_to(harness.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError('FIBO harness integrity mismatch')
        sys.path.insert(0, str(harness.resolve()))
        module = importlib.import_module('scene_analyzer_gguf')
        if Path(module.__file__).resolve() != (harness / 'scene_analyzer_gguf.py').resolve():
            raise ValueError('FIBO harness module collision')
        self.task = module.SceneAnalyzerTask.DETECT
        class BoundedModel(module.SceneAnalyzerModel):
            def _get(self, path):
                # The publisher uses a 60 s setup timeout. Keep local startup
                # within the same bounded deadline as inference and teardown.
                with urllib.request.urlopen(f'{self.base_url}{path}', timeout=self.request_timeout) as response:
                    return json.load(response)
        self.model = BoundedModel(url, tokenizer=None, max_concurrency=1,
            max_output_tokens=2048, request_timeout=timeout, use_grammar=True)

    def detect(self, bgr):
        from PIL import Image
        image = Image.fromarray(bgr[:, :, ::-1])
        results = self.model.generate([image], self.task, num_samples=1, num_iterations=0, retries=0,
                                      thinking_effort=None)
        result = results[0]
        if result is None:
            raise ValueError('FIBO returned no valid detection')
        result.post_process()
        return parse_detections(result.model_dump())
