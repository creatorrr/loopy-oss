"""Visual geometry and the real Live payload boundary, without robot I/O."""
import base64
import json
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub
from loopy.perception.dashboard import (
    DisplayAliases,
    antenna_segments,
    camera_rays,
    camera_rulers,
    context,
    motion_ranges,
    pose_labels,
    render_dashboard,
    speech_overlap,
    view_bearings,
)
from loopy.perception.diarization import SpeakerActivity, SpeakerSpan
from loopy.perception.er_dashboard import render_er_panel
from loopy.perception.fusion import Calibration, jpeg_size
from loopy.perception.hud import (
    Body,
    Detection,
    Direction,
    HudCalibration,
    HudSnapshot,
    Track,
)
from loopy.perception.loopy_model import draw_loopy
from loopy.perception.perception import Perception
from loopy.perception.video import encode_live_jpeg, encode_live_png
from tests.test_gemini_runtime import rig, until
from tests.test_loopy_host import rig as host_rig


def snapshot(**changes):
    base = HudSnapshot(104, 104, 10., 1280, 720,
        tracks=(Track('P74', Detection('person', 'person', (.42, .25, .62, .60)), 10.),),
        body=Body((0, -9, 10, 0, 11, -17, 0, 0, 0), 10.),
        direction=Direction(30, True, 10.),
        speakers=SpeakerActivity(30, 8, 9.7, 10., (
            SpeakerSpan('D30-S1', 8.1, 9.2, .9), SpeakerSpan('D30-S2', 8.8, 9.7, .9))),
        person_names=(('P74', 'Person'),),
        voice_names=(('D30-S1', 'Voice 1'), ('D30-S2', 'Voice 2')),
        camera_rays=camera_rays(Calibration.pinhole()))
    return replace(base, **changes)


def test_canvas_keeps_camera_geometry_and_source_immutable():
    source = np.random.default_rng(4).integers(0, 255, (720,1280,3), np.uint8)
    original = source.copy()
    pixels, rect = render_dashboard(source, snapshot(tracks=()))
    assert rect == (0,0,768,432)
    assert pixels.shape == (768,768,3)
    assert np.array_equal(source, original)
    assert np.array_equal(pixels[:432], cv2.resize(source,(768,432),interpolation=cv2.INTER_AREA))
    # Extreme pose projection must never draw across the camera boundary.
    extreme = snapshot(tracks=(), body=Body((80,80,170,0,175,-175,1,1,1),10))
    assert np.array_equal(render_dashboard(source, extreme)[0][:432], pixels[:432])
    small = np.zeros((240,320,3), np.uint8)
    assert render_dashboard(small, snapshot(tracks=()))[1] == (224,96,320,240)
    badge = snapshot(tracks=(), embodiment=json.dumps({"emotion": {"emotion": "joy", "valence": .7}}))
    assert render_dashboard(small, badge)[1] == (224,96,320,240)


def test_antenna_cad_mirroring_and_folded_height():
    up = antenna_segments(0,0)
    down = antenna_segments(-175,175)
    outward = antenna_segments(-45,45)
    inward = antenna_segments(45,-45)
    for i in range(2):
        assert up[i][1,2] > up[i][0,2]
        assert down[i][1,2] < down[i][0,2]
        assert abs(outward[i][1,1]) > abs(up[i][1,1])
        assert abs(inward[i][1,1]) < abs(up[i][1,1])
    # CAD export rounds the mirrored transforms to roughly micrometre precision.
    assert up[0][:,1] == pytest.approx(-up[1][:,1], abs=3e-6)
    for angles in ((0,0), (-175,175), (45,-45)):
        body = Body((0,25,0,0,*angles,0,0,0),10)
        labels = pose_labels(body)
        assert labels['head_tilt'] == 'down'
        for side, segment in zip(('right','left'), antenna_segments(*angles), strict=True):
            expected = 'up' if segment[1,2] > segment[0,2] else 'down'
            assert labels['antennas_relative_to_head'][side] == expected
    assert pose_labels(None) == {}


def test_view_uses_head_pose_in_base_frame_without_double_body_rotation():
    s = snapshot(body=Body((0,0,30,70,0,0,0,0,0),10))
    left, center, right = view_bearings(s)
    assert center == pytest.approx(30)
    assert left > center > right
    assert not view_bearings(replace(s, body=None))
    assert not view_bearings(replace(s, camera_rays=()))


def test_motion_room_follows_command_limits_and_shell_clearance():
    from loopy.motion.reach import pose_clear
    command = (0,0,0,0,0,0,0,0,0)
    s = snapshot(commanded=command)
    ranges = motion_ranges(s)
    assert len(ranges) == 3
    for index, (low, current, high) in zip((2,1,3), ranges, strict=True):
        assert low < current < high
        for end in (low, high):
            candidate = list(command)
            candidate[index] = end
            r,p,y,b,_,_,x,yy,z = candidate
            assert pose_clear(r,p,y,b,x,yy,z)
    down = motion_ranges(replace(s, commanded=(0,10,0,0,0,0,0,0,0)))
    assert down[0][2] < ranges[0][2]
    assert not motion_ranges(replace(s, commanded=(0,26,0,0,0,0,0,0,0)))
    assert not motion_ranges(replace(s, commanded=None))
    assert motion_ranges(replace(s, yaw_limit=5))[0] == (-5,0,5)


def test_readable_bottom_badge_and_quiet_speech_pane(monkeypatch):
    calls = []
    original = cv2.putText
    def spy(image, value, xy, font, scale, *args, **kwargs):
        calls.append((value,xy,font,scale))
        return original(image,value,xy,font,scale,*args,**kwargs)
    monkeypatch.setattr(cv2, 'putText', spy)
    s = snapshot(speakers=None, awake_seconds=93)
    render_dashboard(np.zeros((720,1280,3),np.uint8), s)
    person = next(c for c in calls if c[0] == 'PERSON')
    assert person[1][1] > .60*432
    assert all(c[0] == c[0].upper() and c[3] >= .46 for c in calls)
    assert not any('SPEECH' in c[0] or 'LOOPY POSE' in c[0] or 'POSE ESTIMATE' in c[0] for c in calls)
    assert any(c[0] == 'FRAME 104 / 1.6 MIN AWAKE' for c in calls)


def test_awake_timer_resets_on_sleep_but_not_scope_changes():
    active, epoch = [False], [0]
    p = Perception(ObservationHub(), SimpleNamespace(observation=None),
                   active=lambda:active[0], lifecycle=lambda:epoch[0])
    def frame(at):
        return p._snapshot_at(1,1,at,(1280,720),())
    assert frame(10).awake_seconds is None
    active[0] = True
    assert frame(20).awake_seconds == 0
    epoch[0] += 1
    assert frame(113).awake_seconds == 93
    active[0] = False
    assert frame(120).awake_seconds is None
    active[0] = True
    assert frame(150).awake_seconds == 0


def test_person_labels_are_reused_while_voice_generations_remain_distinct():
    aliases = DisplayAliases()
    s = snapshot()
    assert aliases.person_labels(s.tracks) == (('P74','Person'),)
    assert aliases.person_labels(s.tracks) == (('P74','Person'),)
    aliases.person_labels(())
    assert aliases.person_labels((replace(s.tracks[0], id='P99'),)) == (('P99','Person'),)
    assert dict(aliases.voice_labels(s.speakers))['D30-S1'] == 'Voice 1'
    reset = replace(s.speakers, generation=31, spans=(SpeakerSpan('D31-S1',9,10,.9),))
    assert aliases.voice_labels(reset) == (('D31-S1','Voice 3'),)
    assert 'D31-S1' not in aliases.voice_context(reset)


def test_person_numbers_only_distinguish_concurrently_visible_people():
    aliases = DisplayAliases()
    first = snapshot().tracks[0]
    second = replace(first, id='P99')
    assert dict(aliases.person_labels((first, second))) == {'P74': 'Person', 'P99': 'Person 2'}
    assert dict(aliases.person_labels((second, first))) == {'P74': 'Person', 'P99': 'Person 2'}
    assert aliases.person_labels((second,)) == (('P99', 'Person'),)
    assert dict(aliases.person_labels((second, replace(first, id='P100')))) == {
        'P99': 'Person', 'P100': 'Person 2'}
    recognized = replace(second, identity='Diwank')
    s = snapshot(tracks=(recognized,), person_names=aliases.person_labels((recognized,)))
    assert 'Diwank' in context(s, (0, 0, 768, 432))


def test_dashboard_context_has_readable_labels_and_keeps_diagnostics_separate():
    s = snapshot()
    value = context(s, (0,0,768,432))
    assert 'Person' in value and 'Voice 1' in value
    assert not any(word in value for word in ('P74', 'D30', 'measured_body', 'receipt'))
    assert 'right and up positive' in value
    assert 'P74' in s.summary() and 'D30-S1' in s.summary()
    assert json.loads(value[value.index('{'):])['camera_rect'] == [0,0,768,432]
    assert 'Voice 1' not in context(replace(s, echo=True), (0,0,768,432))
    assert speech_overlap(s) is True
    assert speech_overlap(replace(s, echo=True)) is None
    assert speech_overlap(replace(s, received_at=15)) is False
    same_voice = replace(s.speakers, spans=tuple(replace(span, speaker='one') for span in s.speakers.spans))
    assert speech_overlap(replace(s, speakers=same_voice)) is False


@pytest.mark.parametrize('mime', ['image/jpeg','image/png'])
async def test_exact_square_payload_reaches_gemini_and_preview_while_er_stays_native(mime):
    from loopy.providers.gemini_runtime import GeminiConfig
    source = np.full((720,1280,3), 130, np.uint8)
    source_jpeg = cv2.imencode('.jpg',source)[1].tobytes()
    async with rig(config=GeminiConfig(video_mime=mime)) as (_, provider, socket, _, hub):
        hub.hud_mode = 'on'
        raw = hub.publish_video(source_jpeg, source_sequence=104, source_size=(1280,720),
                                png=encode_live_png(source) if mime == 'image/png' else None)
        horizontal, vertical = camera_rulers(Calibration.pinhole(hfov_deg=100))
        s = snapshot(frame_id=raw.sequence, received_at=raw.captured_at,
                     horizontal_ruler=horizontal, vertical_ruler=vertical)
        jpeg, dashboards = Perception._render_live(raw, s, source, er_dashboard=True)
        live, png, summary = (dashboards[k] for k in ('live_jpeg', 'png', 'live_context'))
        assert live != dashboards['er_jpeg']
        assert hub.publish_hud(raw, jpeg, s.summary(), **dashboards)
        await until(lambda: provider.metrics['video_frames'] == 1 and provider._hud_context_sent == raw.sequence)
        videos = [m['realtimeInput']['video'] for m in socket.sent if 'video' in m.get('realtimeInput',{})]
        wire = base64.b64decode(videos[0]['data'])
        assert wire == (png if mime == 'image/png' else live)
        assert cv2.imdecode(np.frombuffer(wire,np.uint8),1).shape == (768,768,3)
        assert jpeg_size(hub.model_video_snapshot().jpeg) == (1280,720)
        assert hub.latest_video is raw
        assert any(summary == p.get('text') for m in socket.sent
                   for t in m.get('clientContent',{}).get('turns',[]) for p in t['parts'])
    async with host_rig() as (host, *_):
        host.hub.live_video_mime = mime
        raw = host.hub.publish_video(source_jpeg)
        host.hub.publish_hud(raw, jpeg, s.summary(), **dashboards)
        info = await host.handle({'id':'meta','command':'hud_preview'})
        assembled = bytearray()
        while len(assembled) < info['bytes']:
            answer = await host.handle({'id':f'part-{len(assembled)}','command':'hud_preview',
                                        'frame':raw.sequence,'offset':len(assembled)})
            assembled.extend(base64.b64decode(answer['jpeg_base64']))
        assert assembled == wire and info['mime_type'] == mime
        assert info['dashboard']['frame'] == s.frame_id
        assert info['dashboard']['tracks'][0]['name'] == 'Person'
        assert info['dashboard']['sound'] is None
        assert info['dashboard']['sound_direction'] is False
        assert [v for v,_ in info['dashboard']['horizontal_ruler']] == [-40,-20,0,20,40]
        assert [v for v,_ in info['dashboard']['vertical_ruler']] == [30,15,0,-15,-30]
        er = await host.handle({'id':'er','command':'hud_preview','view':'er'})
        assert er['mime_type'] == 'image/jpeg' and er['context'] == dashboards['er_context']
        assert er['bytes'] == len(dashboards['er_jpeg'])


def test_er_motion_panel_renders_each_measured_axis_independently_and_preserves_camera():
    camera = np.full((768, 768, 3), 85, np.uint8)
    rect = (64, 36, 640, 360)
    zero = (0.,) * 9
    base = snapshot(commanded=zero, body=Body(zero, 10.))
    neutral, _ = render_er_panel(camera, base, rect)
    for axis, (x, label_y) in enumerate(((22,203), (22,141), (22,79), (22,265), (600,245), (600,292),
                                         (600,71), (600,113), (600,155))):
        values = list(zero)
        values[axis] = .008 if axis >= 6 else 15
        image, ctx = render_er_panel(camera, replace(base, body=Body(tuple(values), 10.)), rect)
        assert np.array_equal(image[:432], camera[:432])
        assert all(k not in json.loads(ctx) for k in ('cognition', 'voices', 'emotion', 'commanded'))
        # A new pose changes the CAD model even with the readouts cropped away.
        assert not np.array_equal(image[432:,185:583], neutral[432:,185:583])
        # The dot and filled rail must change even if every numeric label is cropped away.
        y = 432 + label_y + 11
        assert not np.array_equal(image[y-4:y+5, x:x+147], neutral[y-4:y+5, x:x+147])
    assert json.loads(ctx)['measured']['z'] == 8
    changed_command, _ = render_er_panel(camera, replace(base, commanded=(8.,) * 9), rect)
    assert np.array_equal(changed_command, neutral)
    unknown, ctx = render_er_panel(camera, replace(base, body=None), rect)
    assert json.loads(ctx)['measured'] is None and not np.array_equal(unknown[432:], neutral[432:])
    assert np.all(camera == 85)


def test_body_renderer_can_replay_the_same_pose_from_two_fixed_views():
    pose = (7, -4, 13, 6, -35, 12, .002, 0, 0)
    default, front, reverse = [np.full((192, 160, 3), 42, np.uint8) for _ in range(3)]
    draw_loopy(default, pose)
    draw_loopy(front, pose, azimuth_deg=-20, elevation_deg=10)
    draw_loopy(reverse, pose, azimuth_deg=38, elevation_deg=10)
    np.testing.assert_array_equal(default, front)
    assert np.count_nonzero(np.any(front != reverse, axis=2)) > 400
    with pytest.raises(ValueError, match="Camera angles"):
        draw_loopy(reverse, pose, azimuth_deg=float("nan"))


def test_png_and_jpeg_preserve_canvas_and_reject_accidental_camera_input():
    image, _ = render_dashboard(np.zeros((720,1280,3),np.uint8), snapshot())
    for encoder in (encode_live_png, encode_live_jpeg):
        assert cv2.imdecode(np.frombuffer(encoder(image,dashboard=True),np.uint8),1).shape == (768,768,3)
        with pytest.raises(ValueError):
            encoder(image[:432],dashboard=True)


def test_perception_drops_stale_telemetry_and_wrong_camera_geometry():
    hub = ObservationHub(clock=lambda:10.)
    p = Perception(hub,SimpleNamespace(observation=None),clock=lambda:10.,camera_geometry=Calibration.pinhole(),
                   sound_direction=True)
    p.bodies.append(Body((0,0,0,0,0,0,0,0,0),9.))
    s = p._snapshot_at(1,1,10.,(1280,720),())
    assert s.body is None and len(s.camera_rays)==3
    assert s.horizontal_ruler and s.vertical_ruler and s.sound_direction
    assert not p._snapshot_at(2,2,10.,(640,360),()).camera_rays
    assert not p._snapshot_at(2,2,10.,(640,360),()).horizontal_ruler


def test_sound_sector_requires_calibration_and_is_suppressed_during_echo():
    source = np.zeros((720,1280,3),np.uint8)
    s = snapshot()
    image, _ = render_dashboard(source,s)
    calibrated = replace(s,calibration=HudCalibration(accepted=True),sound_direction=True)
    active, _ = render_dashboard(source,calibrated)
    echo, _ = render_dashboard(source,replace(calibrated,echo=True))
    disabled, _ = render_dashboard(source,replace(calibrated,sound_direction=False))
    # Direction arc lives on the circle's outer rim, and vanishes on echo/unknown.
    amber = np.array([65,190,250])
    assert np.count_nonzero(np.all(active[490:620,450:610]==amber,axis=2)) > 100
    # Front/back ambiguity: a mirrored amber sector sits opposite the main arc
    # (bearing 30 + head yaw 10 = 40 degrees, mirror at 220 degrees).
    assert np.count_nonzero(np.all(active[500:522,478:500]==amber,axis=2)) > 0
    assert np.count_nonzero(np.all(active[582:604,547:569]==amber,axis=2)) > 0
    assert np.count_nonzero(np.all(image[490:620,450:610]==amber,axis=2)) == 0
    assert np.count_nonzero(np.all(echo[490:620,450:610]==amber,axis=2)) == 0
    assert np.count_nonzero(np.all(disabled[490:620,450:610]==amber,axis=2)) == 0


def test_bottom_strip_shows_raw_sound_bearing_next_to_frame(monkeypatch):
    calls = []
    original = cv2.putText
    def spy(image, value, xy, font, scale, *args, **kwargs):
        calls.append((value, xy))
        return original(image, value, xy, font, scale, *args, **kwargs)
    monkeypatch.setattr(cv2, 'putText', spy)
    s = replace(snapshot(), sound_direction=True)
    render_dashboard(np.zeros((720, 1280, 3), np.uint8), s)
    sound = [item for item in calls if item[0] == 'SOUND LEFT 30 DEG F/B']
    frame = [item for item in calls if item[0].startswith('FRAME 104')]
    assert sound and frame
    assert sound[0][1][1] == frame[0][1][1] == 710
    assert sound[0][1][0] < frame[0][1][0]


def test_dashboard_image_never_announces_missing_sound_or_view(monkeypatch):
    # Absence is shown by drawing nothing; status text stays in operator data.
    calls = []
    original = cv2.putText
    def spy(image, value, xy, font, scale, *args, **kwargs):
        calls.append(value)
        return original(image, value, xy, font, scale, *args, **kwargs)
    monkeypatch.setattr(cv2, 'putText', spy)
    s = replace(snapshot(), sound_direction=True)  # speech present, uncalibrated, no rays withheld below
    render_dashboard(np.zeros((720, 1280, 3), np.uint8), s)
    assert not any(v in ('UNCALIBRATED', 'UNAVAILABLE', 'NO VIEW') for v in calls)
    render_dashboard(np.zeros((720, 1280, 3), np.uint8), replace(s, camera_rays=()))
    assert not any(v in ('UNCALIBRATED', 'UNAVAILABLE', 'NO VIEW') for v in calls)


def test_rulers_follow_camera_geometry_with_five_signed_labels():
    wide = Calibration.pinhole(1280, 960, 90)
    horizontal, vertical = camera_rulers(wide)
    assert [v for v, _ in horizontal] == [-40, -20, 0, 20, 40]
    assert [v for v, _ in vertical] == [30, 15, 0, -15, -30]
    assert horizontal[2][1] == pytest.approx(.5)
    assert vertical[2][1] == pytest.approx(.5)
    assert all(a[1] < b[1] for ruler in (horizontal, vertical) for a,b in zip(ruler,ruler[1:],strict=False))
    # Narrower optics move a given angle farther from center; invisible labels vanish.
    narrow, _ = camera_rulers(Calibration.pinhole(1280, 960, 60))
    assert [v for v,_ in narrow] == [-20, 0, 20]
    assert narrow[-1][1] > horizontal[3][1]
    assert camera_rulers(None) == ((), ())


def test_ruler_row_is_outside_camera_and_sound_labels_are_opt_in(monkeypatch):
    from loopy.perception.dashboard import _rulers, operator_state
    horizontal, vertical = camera_rulers(Calibration.pinhole(1280, 960, 90))
    s = snapshot(horizontal_ruler=horizontal, vertical_ruler=vertical)
    image = np.zeros((768,768,3),np.uint8)
    calls = []
    original = cv2.putText
    def spy(image,value,xy,font,scale,*args,**kwargs):
        calls.append((value,xy))
        return original(image,value,xy,font,scale,*args,**kwargs)
    monkeypatch.setattr(cv2,'putText',spy)
    _rulers(image,s,(0,0,768,432))
    assert [value for value,(_,y) in calls if y==450] == ['-40','-20','0','+20','+40']
    assert [value for value,(x,y) in calls if x==20] == ['+30','+15','0','-15','-30']
    assert not image[:432,140:].any()  # camera stays unchanged outside the left ruler
    assert image[432:476].any()
    calls.clear()
    render_dashboard(np.zeros((720,1280,3),np.uint8),s)
    assert not any('SOUND' in value or 'DIRECTION' in value for value,_ in calls)
    assert 'sound_direction' not in json.loads(context(s,(0,0,768,432)).split('. ',1)[1])
    calls.clear()
    render_dashboard(np.zeros((720,1280,3),np.uint8),replace(s,sound_direction=True))
    assert any(value=='VIEW SOUND' for value,_ in calls)
    state=operator_state(s)
    assert state['sound_direction'] is False and state['sound'] is None


def test_displayed_angles_flip_without_changing_native_measurements(monkeypatch):
    calls=[]
    monkeypatch.setattr('loopy.perception.dashboard.text',lambda image,value,*args,**kwargs:calls.append(value))
    s=snapshot(body=Body((0,-9,10,20,11,-17,0,0,0),10.))
    render_dashboard(np.zeros((720,1280,3),np.uint8),s)
    assert 'HEAD TURN -10 DEG' in calls
    assert 'HEAD TILT +9 DEG' in calls
    assert 'TORSO -20 DEG' in calls
    assert s.body.values[1:4] == (-9,10,20)
