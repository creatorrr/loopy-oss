"""Offline acceptance for Live display events and native PNG publication."""
import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub
from loopy.coordination.coordination import Coordination
from loopy.devices.devices import camera_capture
from loopy.perception.hud import HudSnapshot, render, render_image
from loopy.providers.gemini_runtime import GeminiConfig
from loopy.runtime.app import parser
from loopy.runtime.config import app_arguments, defaults, validate
from tests.test_coordination import fake_host
from tests.test_gemini_runtime import rig, until


def test_live_settings_round_trip(tmp_path):
    settings = validate(defaults() | {'media_resolution': 'medium', 'include_thoughts': 'on',
                                      'video_format': 'png', 'live_model': 'gemini-3.8-live'})
    args = parser().parse_args(app_arguments(settings, tmp_path/'control', tmp_path/'coord', tmp_path))
    assert (args.media_resolution, args.include_thoughts, args.video_format) == ('medium', 'on', 'png')
    assert validate({})['video_format'] == 'png'
    assert args.live_model == 'gemini-3.8-live'
    assert validate({})['live_model'] == 'gemini-3.8-live-extended-thinking'


def test_hud_png_keeps_exact_annotated_pixels():
    image = np.random.default_rng(4).integers(0,256,(72,128,3),dtype=np.uint8)
    snapshot = HudSnapshot(1,1,10.,128,72)
    encoded = render(b'', snapshot, source=image, image_format='png')
    assert encoded.startswith(b'\x89PNG\r\n\x1a\n')
    assert np.array_equal(cv2.imdecode(np.frombuffer(encoded,np.uint8),1), render_image(image,snapshot))


async def test_camera_publishes_png_from_source_pixels():
    image = np.random.default_rng(2).integers(0,256,(720,1280,3),dtype=np.uint8)
    media = SimpleNamespace(get_frame=lambda:image)
    @dataclass
    class Pose:
        pitch: float = 0.
    hub = ObservationHub()
    task = asyncio.create_task(camera_capture(media,hub,SimpleNamespace(pose=Pose())))
    try:
        await until(lambda:hub.latest_video is not None)
        decoded = cv2.imdecode(np.frombuffer(hub.latest_video.png,np.uint8),1)
        assert decoded.shape == (432,768,3)
        assert np.array_equal(decoded, cv2.resize(image,(768,432),interpolation=cv2.INTER_AREA))
        assert cv2.imdecode(np.frombuffer(hub.latest_video.jpeg,np.uint8),1).shape == image.shape
    finally:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)


async def test_thoughts_accumulate_finalize_and_never_become_spoken_text():
    events=[]
    async with rig(on_observation=lambda kind,**values:events.append((kind,values))) as (_,_,socket,_,_):
        socket.push({'serverContent':{'modelTurn':{'parts':[{'thought':True,'text':'Check '}]}}})
        socket.push({'serverContent':{'modelTurn':{'parts':[{'thought':True,'text':'the result.'}]}}})
        socket.push({'serverContent':{'turnComplete':True,'interactionStatus':'IDLE'}})
        await until(lambda:any(kind=='assistant_thought' and not value['provisional'] for kind,value in events))
        thoughts=[value for kind,value in events if kind=='assistant_thought']
        assert [v['text'] for v in thoughts] == ['Check ','Check the result.','Check the result.']
        assert len({v['utterance'] for v in thoughts}) == 1
        assert thoughts[-1]['status'] == 'complete'
        assert not any(kind=='assistant_text' and value['text']=='Check the result.' for kind,value in events)


async def test_setup_can_disable_thoughts_and_select_video_detail():
    async with rig(config=GeminiConfig(include_thoughts=False,media_resolution='MEDIA_RESOLUTION_LOW',video_mime='image/jpeg')) as (_,_,socket,_,_):
        config=socket.sent[0]['setup']['generationConfig']
        assert 'includeThoughts' not in config['thinkingConfig']
        assert config['mediaResolution']=='MEDIA_RESOLUTION_LOW'


async def test_standard_live_model_setup_uses_its_native_reasoning():
    async with rig(config=GeminiConfig(model='gemini-3.8-live')) as (_, _, socket, _, _):
        setup = socket.sent[0]['setup']
        assert setup['model'] == 'models/gemini-3.8-live'
        assert 'thinkingConfig' not in setup['generationConfig']


def test_provisional_channels_do_not_overwrite_each_other():
    host,_=fake_host()
    coordinator=Coordination(host,launch=False)
    coordinator.observe('user_text',utterance='a1',user_utterance='u1',at=1,text='hello',provisional=True)
    coordinator.observe('assistant_text',utterance='a1',at=1,text='hi',provisional=True)
    coordinator.observe('assistant_thought',utterance='a1',at=1,text='considering',provisional=True)
    assert len(coordinator._telemetry)==3
    coordinator.observe('assistant_text',utterance='a1',at=2,text='hi there',provisional=False)
    assert len(coordinator._telemetry)==2
    assert coordinator._spool[-1]['text']=='hi there'

async def test_interrupted_text_is_finalized_as_interrupted():
    events=[]
    async with rig(on_observation=lambda kind,**values:events.append((kind,values))) as (_,provider,socket,_,_):
        socket.push({'serverContent':{'modelTurn':{'parts':[{'thought':True,'text':'Considering'}]},'outputTranscription':{'text':'Let me'}}})
        await until(lambda:any(k=='assistant_thought' for k,_ in events))
        provider.interrupt()
        final=[(k,v) for k,v in events if not v.get('provisional',True)]
        assert {k for k,_ in final}=={'assistant_text','assistant_thought'}
        assert all(v['status']=='interrupted' for _,v in final)


def test_oversized_png_is_refused():
    hub=ObservationHub()
    import pytest
    with pytest.raises(ValueError,match='oversized'):
        hub.publish_video(b'jpeg',png=b'\x89PNG\r\n\x1a\n'+bytes(4*1024*1024))

async def test_failed_frame_does_not_send_its_hud_context():
    events=[]
    async with rig(on_observation=lambda kind,**values:events.append((kind,values))) as (_,provider,socket,_,hub):
        hub.hud_mode='on'
        raw=hub.publish_video(b'invalid-image')
        hub.publish_hud(raw,b'also-invalid','[PERCEPTION] must not be sent')
        await until(lambda:any(k=='video_frame_skipped' for k,_ in events))
        await asyncio.sleep(.1)
        assert provider._video_sent==0
        assert not any('must not be sent' in str(item) for item in socket.sent)


@pytest.mark.parametrize('role,boundary', [
    ('user','complete'), ('user','close'), ('assistant','complete'),
    ('assistant','interrupt'), ('assistant','native_interrupt'), ('assistant','close'),
])
async def test_overflow_finalizes_partial_with_empty_truncated_observation(role,boundary):
    events=[]
    kind=f'{role}_text'
    field='inputTranscription' if role=='user' else 'outputTranscription'
    async with rig(on_observation=lambda k,**v:events.append((k,v))) as (_,provider,socket,_,_):
        socket.push({'serverContent':{field:{'text':'last available words'}}})
        await until(lambda:any(k==kind and v.get('provisional') for k,v in events))
        partial=next(v for k,v in events if k==kind and v.get('provisional'))
        socket.push({'serverContent':{field:{'text':'x'*9000}}})
        await until(lambda:provider._user_overflow if role=='user' else provider._text_overflow)
        if boundary=='close':
            await provider.close()
        elif boundary=='interrupt':
            provider.interrupt()
        elif boundary=='native_interrupt':
            socket.push({'serverContent':{'interrupted':True}})
        elif role=='user':
            socket.push({'serverContent':{'inputTranscription':{'finished':True}}})
        else:
            socket.push({'serverContent':{'turnComplete':True,'interactionStatus':'IDLE'}})
        await until(lambda:any(k==kind and not v.get('provisional',True) for k,v in events))
        final=next(v for k,v in events if k==kind and not v.get('provisional',True))
        assert final['text']=='' and final['status']=='truncated'
        assert final['session']==partial['session'] and final['feed_utterance']==partial['feed_utterance']
        if role=='user':
            assert final['user_utterance']==partial['user_utterance']
        assert final['revision']>partial['revision']


async def test_display_identity_survives_interrupt_without_changing_control_scope_identity():
    events=[]
    async with rig(on_observation=lambda k,**v:events.append((k,v))) as (_,provider,socket,_,_):
        socket.push({'serverContent':{'outputTranscription':{'text':'Let me finish'}}})
        await until(lambda:any(k=='assistant_text' for k,_ in events))
        partial=next(v for k,v in events if k=='assistant_text')
        provider.interrupt()
        final=next(v for k,v in events if k=='assistant_text' and not v.get('provisional',True))
        assert final['utterance']!=partial['utterance']  # Real control scope was revoked.
        assert final['feed_utterance']==partial['feed_utterance']
        host,_=fake_host()
        coordinator=Coordination(host,launch=False)
        for v in (partial,final):
            coordinator.observe('assistant_text',**v)
        assert not coordinator._telemetry
        assert coordinator._spool[-1]['status']=='interrupted'
