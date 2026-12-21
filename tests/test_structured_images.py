"""Wire contract tests without loading weights or requiring the GPU environment."""
import base64
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest


@pytest.fixture
def service(monkeypatch):
    directory = Path(__file__).resolve().parents[1]/'services/structured_reads'
    monkeypatch.syspath_prepend(str(directory))
    if 'torch' not in sys.modules:
        # Only decorators are needed by this module's pure schema/parser code.
        monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(no_grad=lambda: lambda f: f))
    loaded = []
    for name in ('structured_read', 'ar_read', 'server', 'server_ar'):
        if name not in sys.modules:
            loaded.append(name)
    module = importlib.import_module('server_ar')
    calls = []
    class Reader:
        def read_auto(self, state, questions, **kw):
            calls.append(kw)
            return {'answers': {}, 'log': {'prompt_tokens': 0, 'wall_ms': 0, 'forward_ms': []}, 'escalated': []}
    yield module.create_app(Reader()), calls
    for name in reversed(loaded):
        sys.modules.pop(name, None)


async def test_ordered_images_backward_compatibility_and_bounds(service):
    app, calls = service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        b64 = base64.b64encode(b'image').decode()
        base = {'state': {}, 'questions': {}, 'think': 'never'}
        assert (await client.post('/v1/systemone', json={**base, 'image': b64})).status_code == 200
        assert calls[-1]['image'] == b'image'
        images = [{'id':'person-a', 'data':b64}, {'id':'QUERY', 'data':b64}]
        assert (await client.post('/v1/systemone', json={**base, 'images':images})).status_code == 200
        assert calls[-1]['images'] == [('person-a', b'image'), ('QUERY', b'image')]
        for payload in ({'image':b64, 'images':images}, {'images':images*2},
                        {'images':[{'id':'x', 'data':'%%%'}]}, {'images':[]},
                        {'images':[{'id':'inject\nmarker','data':b64}]}):
            assert (await client.post('/v1/systemone', json={**base, **payload})).status_code == 422
