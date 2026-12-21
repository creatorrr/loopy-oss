"""Native HUD export preserves resolution, timing, privacy and the cloud boundary."""
import base64
import json
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub
from loopy.perception.hud import Detection, HudSnapshot, Track, render, render_image
from loopy.perception.perception import Perception
from tests.test_loopy_host import rig, wake
from tools.diagnostics import loopy_hud as exporter


async def test_native_capture_uses_exact_full_frame_without_replacing_cloud_image():
    hub = ObservationHub(clock=lambda: 10.1)
    cloud = hub.publish_video(b'cloud-640', source_sequence=8, source_size=(1280,720))
    active = [True]
    p = Perception(hub, SimpleNamespace(observation=None), active=lambda: active[0], clock=lambda: 10.1)
    source = np.full((720,1280,3), 80, np.uint8)
    source.flags.writeable = False
    track = Track('P7', Detection('person', 'person', (.2,.2,.4,.6)), 10.)
    p.latest = ((source, 10., 9), (track,))
    result, snapshot = await p.capture_native()
    decoded = cv2.imdecode(np.frombuffer(result,np.uint8),1)
    assert decoded.shape == source.shape and snapshot.source_sequence == 9
    assert snapshot.tracks == (track,) and snapshot.frame_id == 9
    assert np.all(source == 80) and hub.latest_video is cloud and hub.hud_video is None
    assert await p.capture_native(after=9) is None
    active[0] = False
    assert await p.capture_native() is None


def test_full_resolution_hud_encodes_directly_from_immutable_source():
    source = np.full((720,1280,3),80,np.uint8)
    source.flags.writeable = False
    snap = HudSnapshot(8,8,10.,1280,720)
    result = render(b'not-a-jpeg',snap,source=source)
    assert cv2.imdecode(np.frombuffer(result,np.uint8),1).shape == source.shape
    assert np.all(source==80)


async def test_native_export_pins_chunks_across_camera_updates_and_expires_on_sleep():
    async with rig() as (host, *_):
        await wake(host)
        image = np.full((720,1280,3), 80,np.uint8)
        p = Perception.for_host(host)
        p.latest = ((image,host.clock(),19), ())
        host.perception = p
        info = await host.handle({'id':'native','command':'hud_capture'})
        assert info['accepted'] and info['frame'] == 19
        host.hub.publish_video(b'new-camera')
        chunk = await host.handle({'id':'chunk','command':'hud_capture','capture':info['capture'],'offset':0})
        assert chunk['accepted'] and base64.b64decode(chunk['jpeg_base64']).startswith(b'\xff\xd8')
        assert len(json.dumps(chunk)) < 16384
        host.runtime.sleep()
        stale = await host.handle({'id':'stale','command':'hud_capture','capture':info['capture'],'offset':0})
        assert stale['reason'] == 'preview_changed'
        absent = await host.handle({'id':'asleep','command':'hud_capture'})
        assert absent['reason'] == 'preview_unavailable'


async def test_native_capture_lifecycle_change_during_render_drops_result(monkeypatch):
    import loopy.perception.perception as loopy_perception
    state = [1]
    p = Perception(ObservationHub(), SimpleNamespace(observation=None), clock=lambda:10.1,
                   lifecycle=lambda:state[0])
    p.latest = ((np.zeros((720,1280,3),np.uint8),10.,4), ())
    def draw(image, snapshot):
        state[0] += 1
        return render_image(image,snapshot)
    monkeypatch.setattr(loopy_perception,'render_image',draw)
    assert await p.capture_native() is None


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='Local video encoder unavailable')
async def test_record_exports_native_motion_and_measured_frame_rate(tmp_path, monkeypatch):
    import loopy.operator.sidechannel as loopy_sidechannel
    async def status(*args, **kwargs): return {'state':'engaged'}
    monkeypatch.setattr(loopy_sidechannel,'request',status)
    seen = []
    async def capture(socket, after):
        seq = len(seen)+1
        seen.append(seq)
        frame = np.zeros((720,1280,3),np.uint8)
        cv2.rectangle(frame,(seq*12,100),(seq*12+80,180),(100,255,100),-1)
        jpeg=cv2.imencode('.jpg',frame)[1].tobytes()
        return {'frame':seq,'at':100+seq/15},jpeg
    monkeypatch.setattr(exporter,'fetch_native',capture)
    path=tmp_path/'video.mp4'
    report=await exporter.record(tmp_path/'socket',path,seconds=1,fps=15)
    assert report['width']==1280 and report['height']==720 and report['unique_frames']>=10
    assert report['capture_fps']==pytest.approx(15) and report['audio'] is False
    reader=cv2.VideoCapture(str(path))
    try:
        images=[]
        while True:
            ok,image=reader.read()
            if not ok:
                break
            images.append(image)
        assert images[0].shape == (720,1280,3)
        assert np.mean(np.abs(images[-1].astype(float)-images[0])) > 1
    finally:
        reader.release()


async def test_record_refuses_sleeping_camera_and_invalid_bounds(tmp_path,monkeypatch):
    import loopy.operator.sidechannel as loopy_sidechannel
    async def status(*args, **kwargs): return {'state':'asleep'}
    monkeypatch.setattr(loopy_sidechannel,'request',status)
    with pytest.raises(RuntimeError,match='asleep'):
        await exporter.record(tmp_path/'socket',tmp_path/'x.mp4')
    with pytest.raises(ValueError):
        await exporter.record(tmp_path/'socket',tmp_path/'x.mp4',seconds=float('nan'))
    assert not (tmp_path/'x.mp4').exists()
