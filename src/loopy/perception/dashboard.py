"""Deterministic Live sensor dashboard. Pixels only; no device or model I/O."""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from xml.etree import ElementTree

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from loopy.contracts.embodiment import valid_body_args
from loopy.paths import CHECKOUT_ROOT
from loopy.perception.hud import audio_sector, label

BG = (24, 21, 18)
PANEL = (38, 33, 28)
WHITE = (238, 238, 230)
MUTED = (160, 154, 145)
CYAN = (235, 208, 75)
AMBER = (65, 190, 250)
GREEN = (120, 220, 145)
PURPLE = (220, 150, 225)
FONT = cv2.FONT_HERSHEY_DUPLEX

LEGEND = (
    'For square frames with a lower sensor panel, the top rectangle is your camera; '
    'the lower panel is a sensor diagram, not the room. Frames without a panel are camera only. '
    'Loopy pose shows your observed head, body and antennas. Its head-tilt inset is a side '
    'view with forward to the right; antenna arrows run from joint to tip. The top-down diagram uses '
    'base forward at the top, left at the left: cyan is camera view, white is body direction, '
    'When sound direction is enabled, amber is a coarse sound sector with no distance; '
    'the thin mirrored amber sector marks the front/back ambiguity of the microphone array. '
    'Dashed view boundaries are approximate. '
    'Person and Person 2 are reusable labels for people currently visible, not recognized identities '
    'or evidence of continuity between frames. Voice badges identify anonymous recent audio tracks, not people in '
    'the image. Stacked voice bars share a time axis from two seconds ago to the right-hand present; blank right '
    'edges can be processing delay. Never match a voice to a person without other evidence. '
    'Grey unavailable panels give no evidence; pose estimates may lag the scene. '
    'Displayed head/body angles use positive right/up, converted from native SDK telemetry. '
    'Camera rulers show angular offsets from the current image center, positive right/up, '
    'using approximate camera geometry. Use these offsets to describe a target relative to the current view. '
    'The compact emotion badge (e.g. JOY +0.7) is your selected emotion and signed valence, '
    'not an emotion inferred about a person. '
    'Motion bars estimate remaining command range with other axes held, using controller '
    'limits and the shell model; their marker and percentages use the commanded pose, '
    'not guaranteed physical clearance. Percentages are fractions of the current allowed span. '
    'An empty voice strip is no published activity, not proof of silence. '
    'Match frame context by the small frame number. Do not narrate dashboard updates.'
)


class DisplayAliases:
    """Reuse person display slots; keep voice generations independently named."""
    def __init__(self):
        self.people = {}
        self.voices = {}
        self.voice_count = 0
        self.generation = None

    def person_labels(self, tracks):
        ids = [t.id for t in tracks if t.detection.kind == 'person']
        if len(ids) == 1:
            self.people = {ids[0]: 'Person'}
            return tuple(self.people.items())
        self.people = {k: v for k, v in self.people.items() if k in ids}
        for key in ids:
            if key not in self.people:
                number = 1
                while ('Person' if number == 1 else f'Person {number}') in self.people.values():
                    number += 1
                self.people[key] = 'Person' if number == 1 else f'Person {number}'
        return tuple(self.people.items())

    def voice_labels(self, activity):
        if activity is None:
            return ()
        if activity.generation != self.generation:
            self.generation = activity.generation
            self.voices.clear()
        for span in activity.spans:
            if span.speaker not in self.voices:
                self.voice_count += 1
                self.voices[span.speaker] = f'Voice {self.voice_count}'
        known = {identity.speaker: identity.name for identity in activity.identities}
        return tuple((k, known.get(k, v)) for k, v in self.voices.items()
                     if any(s.speaker == k for s in activity.spans))

    def voice_context(self, activity):
        names = dict(self.voice_labels(activity))
        return '[DIARIZATION] Recent speech, not face identity. ' + json.dumps({
            'audio_end': activity.audio_end,
            'voices': [dict(voice=names[s.speaker], start=s.start, end=s.end)
                       for s in activity.spans], 'face_association': 'unknown',
            'named_voice_evidence': 'local voice match; uncertain matches stay anonymous'}, separators=(',', ':'))


def camera_rays(calibration):
    """SDK optical rays in head coordinates; never actuation-fitted intrinsics."""
    if calibration is None:
        return ()
    from reachy_mini.media.camera_utils import undistort_points
    rays = []
    for x in (0, calibration.width / 2, calibration.width - 1):
        u, v = undistort_points(x, calibration.height / 2, calibration.K, calibration.D)
        ray = calibration.T_head_cam[:3, :3] @ np.array([u, v, 1.])
        rays.append(tuple(float(c) for c in ray / np.linalg.norm(ray)))
    return tuple(rays)


def camera_rulers(calibration):
    """Five camera-relative degree labels per axis, positive right/up.

    Solve native distorted pixel locations once when camera geometry is loaded.
    Do not extrapolate labels beyond the visible field or use actuation-fit K.
    """
    if calibration is None:
        return (), ()
    from reachy_mini.media.camera_utils import undistort_points
    width, height = calibration.width, calibration.height
    def angle(position, horizontal):
        x, y = (position * (width-1), (height-1)/2) if horizontal else ((width-1)/2, position * (height-1))
        u, v = undistort_points(x, y, calibration.K, calibration.D)
        return math.degrees(math.atan(u)) if horizontal else -math.degrees(math.atan(v))
    result = []
    for horizontal, values in ((True, (-40, -20, 0, 20, 40)), (False, (30, 15, 0, -15, -30))):
        center = angle(.5, horizontal)
        start, end = angle(0., horizontal)-center, angle(1., horizontal)-center
        markers = []
        for value in values:
            if not min(start, end) <= value <= max(start, end):
                continue
            lo, hi = 0., 1.
            for _ in range(24):
                mid = (lo+hi)/2
                if (angle(mid, horizontal)-center < value) == horizontal:
                    lo = mid
                else:
                    hi = mid
            markers.append((value, (lo+hi)/2))
        result.append(tuple(markers))
    return tuple(result)


def display_angle(native):
    """SDK yaw/pitch/body positive left/down -> displayed positive right/up."""
    return -native if native else 0.


def _rulers(image, snapshot, rect):
    x, y, width, height = rect
    if snapshot.horizontal_ruler:
        line(image, (12, 456), (756, 456), CYAN, 1)
        for value, position in snapshot.horizontal_ruler:
            label = f'{value:+.0f}' if value else '0'
            tw = cv2.getTextSize(label, FONT, .52, 1)[0][0]
            px = max(4, min(764-tw, round(x+position*(width-1)-tw/2)))
            text(image, label, (px, 450), CYAN)
        text(image, 'LEFT', (12, 474), CYAN, .46)
        text(image, 'RIGHT', (702, 474), CYAN, .46)
    if snapshot.vertical_ruler:
        line(image, (x+12, y+26), (x+12, y+height-26), CYAN, 1)
        def badge(value, px, py, scale=.52):
            (tw, th), _ = cv2.getTextSize(value, FONT, scale, 1)
            cv2.rectangle(image, (px-4, py-th-4), (px+tw+4, py+4), BG, -1)
            text(image, value, (px, py), CYAN, scale)
        rows = []
        label_width = 0
        for value, position in snapshot.vertical_ruler:
            label = f'{value:+.0f}' if value else '0'
            py = max(y+30, min(y+height-18, round(y+position*(height-1)+6)))
            label_width = max(label_width, cv2.getTextSize(label, FONT, .52, 1)[0][0])
            badge(label, x+20, py)
            rows.append(py)
        direction_x = x+20+label_width+12
        badge('UP', direction_x, rows[0], .58)
        badge('DOWN', direction_x, rows[-1], .58)


def text(image, value, xy, color=WHITE, scale=.52):
    value = re.sub(r'[^A-Z0-9 .()/+%?-]', '', str(value).upper())[:60]
    cv2.putText(image, value, xy, FONT, max(.46, scale), color, 1, cv2.LINE_AA)


def line(image, a, b, color, width=2, dashed=False):
    a, b = np.asarray(a), np.asarray(b)
    if dashed:
        for t in np.arange(0, 1, .12):
            cv2.line(image, tuple(np.rint(a+(b-a)*t).astype(int)),
                     tuple(np.rint(a+(b-a)*min(1, t+.065)).astype(int)), color, width, cv2.LINE_AA)
    else:
        cv2.line(image, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), color, width, cv2.LINE_AA)


def _transform(origin):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    result[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
    return result


@lru_cache(maxsize=1)
def antenna_geometry():
    """Read the pinned CAD joint frames once. No runtime SDK or URDF mutation."""
    path = CHECKOUT_ROOT / 'vendor/pollen-robotics/reachy_mini/src/reachy_mini/descriptions/reachy_mini/urdf/robot.urdf'
    root = ElementTree.parse(path).getroot()
    head = _transform(root.find("joint[@name='head_frame']/origin"))
    result = []
    for side in ('right', 'left'):
        joint = root.find(f"joint[@name='{side}_antenna']")
        mount = np.linalg.inv(head) @ _transform(joint.find('origin'))
        child = root.find(f"link[@name='{joint.find('child').get('link')}']")
        visual = next(v for v in child.findall('visual')
                      if v.find('geometry/mesh').get('filename').endswith('/antenna.stl'))
        tip = _transform(visual.find('origin'))[:3, 3]
        result.append((mount, tip))
    return tuple(result)


def antenna_rotation(sdk_degrees):
    """Convert the measured SDK angle to the CAD hinge used by the MuJoCo viewer."""
    return Rotation.from_euler('z', -sdk_degrees, degrees=True)


def antenna_segments(right, left):
    result = []
    for angle, (mount, tip) in zip((right, left), antenna_geometry(), strict=True):
        rotated = antenna_rotation(angle).apply(tip)
        result.append(np.array([mount[:3, 3], mount[:3, :3] @ rotated + mount[:3, 3]]))
    return tuple(result)


def pose_labels(body):
    """Qualitative redundancy for small diagrams; angles stay in diagnostics."""
    if body is None:
        return {}
    pitch, right, left = body.values[1], body.values[4], body.values[5]
    def antenna(angle):
        vertical = math.cos(math.radians(angle))
        return 'up' if vertical > .25 else 'down' if vertical < -.25 else 'side'
    return {'head_tilt': 'down' if pitch > 5 else 'up' if pitch < -5 else 'level',
            'antennas_relative_to_head': {'right': antenna(right), 'left': antenna(left)}}


def _pose(image, snapshot):
    if snapshot.body is None:
        text(image, 'POSE UNAVAILABLE', (16, 548), MUTED)
        return
    roll, pitch, yaw, body, right, left, x, y, z = snapshot.body.values
    labels = pose_labels(snapshot.body)
    rotation = Rotation.from_euler('xyz', (roll, pitch, yaw), degrees=True).as_matrix()
    body_rotation = Rotation.from_euler('z', body, degrees=True).as_matrix()
    # Fixed oblique observer: the robot's left is on the drawing's right.
    project = np.array([[.45, .89, 0], [-.31, .157, .937]])
    origin = np.array([105, 621])
    def points(world):
        return np.rint(origin + (np.asarray(world) @ project.T) * [340, -340]).astype(np.int32)
    def box(center, half, rot, color):
        corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * half
        corners = corners @ rot.T + center
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        depth = np.cross(project[0], project[1])
        for indices in sorted(faces, key=lambda f: np.mean(corners[list(f)] @ depth)):
            poly = points(corners[list(indices)])
            cv2.fillConvexPoly(image, poly, color, cv2.LINE_AA)
            cv2.polylines(image, [poly], True, MUTED, 1, cv2.LINE_AA)
    box(np.array([0, 0, .046]), [.055, .066, .046], body_rotation, (86, 82, 72))
    center = np.array([x, y, .160 + z])
    shell_center = center + rotation @ np.array([0, 0, .048])
    for side in (-1, 1):
        a, b = points([[0, side*.035, .075], center + rotation @ np.array([0, side*.045, .022])])
        line(image, a, b, MUTED, 3)
    box(shell_center, [.045, .082, .034], rotation, (185, 183, 170))
    # Eyes and nose distinguish the front of the head from the back.
    if (rotation @ np.array([1, 0, 0])) @ np.cross(project[0], project[1]) > 0:
        for eye_y in (-.038, .038):
            p = points([shell_center + rotation @ np.array([.046, eye_y, 0])])[0]
            cv2.circle(image, tuple(p), 7, BG, -1, cv2.LINE_AA)
        p = points([shell_center + rotation @ np.array([.057, 0, -.008])])[0]
        cv2.circle(image, tuple(p), 3, BG, -1, cv2.LINE_AA)
    for side, segment, color in zip(('R', 'L'), antenna_segments(right, left), (AMBER, PURPLE), strict=True):
        a, b = points(segment @ rotation.T + center)
        cv2.circle(image, tuple(a), 5, BG, -1, cv2.LINE_AA)
        cv2.arrowedLine(image, tuple(a), tuple(b), color, 3, cv2.LINE_AA, tipLength=.25)
        text(image, side, tuple(b + [5, -5]), color, .42)
    # Side elevation makes pitch legible even when the oblique head faces away.
    tilt_origin = np.array([246, 516])
    tilt = math.radians(pitch)
    tilt_tip = tilt_origin + [48 * math.cos(tilt), 48 * math.sin(tilt)]
    line(image, tilt_origin, tilt_origin + [48, 0], MUTED, 1, dashed=True)
    cv2.arrowedLine(image, tuple(tilt_origin), tuple(np.rint(tilt_tip).astype(int)),
                    CYAN, 2, cv2.LINE_AA, tipLength=.22)
    text(image, labels['head_tilt'], (242, 556), CYAN)
    # Redundant qualitative labels disambiguate folded shafts crossing the shell.
    for i, (side, angle, color) in enumerate((('R', right, AMBER), ('L', left, PURPLE))):
        text(image, f'{side} ANT {angle:+.0f}', (203, 591 + i * 22), color, .48)
    text(image, f'ROLL {roll:+.0f} DEG', (16, 495), WHITE, .5)


@lru_cache(maxsize=128)
def _command_ranges(commanded, yaw_limit):
    from loopy.motion.expression import CLAMP
    from loopy.motion.reach import pose_clear
    base = dict(zip(('roll', 'pitch', 'yaw', 'body', 'right', 'left', 'x', 'y', 'z'), commanded, strict=True))
    def clear(values):
        return abs(values['yaw']-values['body']) <= CLAMP['yaw'] and pose_clear(
            **{k: v for k, v in values.items() if k not in ('right', 'left')})
    if not clear(base):
        return ()
    ranges = []
    for axis, limit in (('yaw', yaw_limit), ('pitch', CLAMP['pitch']), ('body', CLAMP['body'])):
        value = base[axis]
        if abs(value) > limit:
            return ()
        bounds = []
        for sign in (-1, 1):
            previous = value
            for step in range(1, math.ceil(2*limit)+2):
                candidate = max(-limit, min(limit, value + sign*step))
                if not clear({**base, axis: candidate}):
                    break
                previous = candidate
                if abs(candidate) == limit:
                    break
            bounds.append(previous)
        ranges.append((bounds[0], value, bounds[1]))
    return tuple(ranges)


def motion_ranges(snapshot):
    return _command_ranges(snapshot.commanded, snapshot.yaw_limit) if snapshot.commanded else ()


def emotion_label(snapshot):
    """The selected robot emotion, using the same frame-matched state as model context."""
    state = json.loads(snapshot.embodiment) if snapshot.embodiment else {}
    emotion = state.get('emotion')
    if not isinstance(emotion, dict):
        return None
    args = {key: emotion.get(key) for key in ('emotion', 'valence')}
    if not valid_body_args('set_emotion', args):
        return None
    valence = round(args['valence'], 1) or 0.0
    return f"{args['emotion'].upper()} {valence:+.1f}"


def operator_state(snapshot):
    """Bounded frame-matched data for native operator widgets, never model context."""
    body = snapshot.body
    segments = []
    if body:
        roll,pitch,yaw,torso,right,left,x,y,z = body.values
        rotation = Rotation.from_euler('xyz', (roll,pitch,yaw), degrees=True).as_matrix()
        center = np.array([x,y,.160+z])
        project = np.array([[.45,.89,0],[-.31,.157,.937]])
        def segment(a,b):
            points = np.array([115,170]) + np.array([a,b]) @ project.T * [430,-430]
            segments.append(np.round(points / [320,174],4).ravel().tolist())
        def box(center, half, rotation):
            points = np.array([[a,b,c] for a in (-1,1) for b in (-1,1) for c in (-1,1)]) * half
            points = points @ rotation.T + center
            for i in range(8):
                for bit in (1,2,4):
                    j = i ^ bit
                    if i < j:
                        segment(points[i],points[j])
        box(np.array([0,0,.046]), [.055,.066,.046], Rotation.from_euler('z',torso,degrees=True).as_matrix())
        box(center + rotation @ [0,0,.048], [.045,.082,.034], rotation)
        for side in (-1,1):
            segment([0,side*.035,.075],center + rotation @ [0,side*.045,.022])
        for antenna in antenna_segments(right,left):
            a,b = antenna @ rotation.T + center
            segment(a,b)
    bearing = audio_sector(snapshot) if snapshot.sound_direction else None
    sound = bearing + body.values[2] if bearing is not None and body else None
    voices = []
    if snapshot.speakers and not snapshot.echo:
        for key,name in snapshot.voice_names[:8]:
            spans = [[max(-2.,s.start-snapshot.received_at),min(0.,s.end-snapshot.received_at)]
                     for s in snapshot.speakers.spans if s.speaker==key and
                     s.start < snapshot.received_at and s.end > snapshot.received_at-2]
            if spans:
                voices.append({'name':name,'spans':spans})
    return {'version':1, 'frame':snapshot.frame_id, 'awake_seconds':snapshot.awake_seconds,
            'cognition':json.loads(snapshot.cognition) if snapshot.cognition else None,
            'emotion_label':emotion_label(snapshot),
            'pose':dict(zip(('roll','pitch','yaw','body','right','left'),body.values[:6],strict=True)) if body else None,
            'pose_lines':segments, 'motion_ranges':motion_ranges(snapshot),
            'view':list(view_bearings(snapshot)), 'approximate':not aligned(snapshot),
            'horizontal_ruler':snapshot.horizontal_ruler, 'vertical_ruler':snapshot.vertical_ruler,
            'sound_direction':snapshot.sound_direction,
            'sound':sound, 'sound_uncertainty':snapshot.calibration.uncertainty_deg,
            'direction_status':'loopy speaking' if snapshot.echo else 'available' if sound is not None
                else 'uncalibrated' if not aligned(snapshot) else 'unavailable',
            'tracks':[{'name':t.identity or dict(snapshot.person_names).get(t.id,t.detection.name),
                       'box':t.detection.box} for t in snapshot.tracks[:8]],
            'voices':voices, 'overlap':speech_overlap(snapshot)}


def _motion_bars(image, snapshot):
    ranges = motion_ranges(snapshot)
    for i, (name, index, directions) in enumerate((('HEAD TURN', 2, ('LEFT', 'RIGHT')),
            ('HEAD TILT', 1, ('UP', 'DOWN')), ('TORSO', 3, ('LEFT', 'RIGHT')))):
        x, end = 16 + i*256, 238 + i*256
        value = display_angle(snapshot.body.values[index]) if snapshot.body else None
        text(image, f'{name} {value:+.0f} DEG' if value is not None else name, (x, 644), WHITE, .48)
        line(image, (x, 659), (end, 659), MUTED, 3)
        if not ranges:
            text(image, 'RANGE UNKNOWN', (x, 678), MUTED, .46)
            continue
        low, current, high = ranges[i]
        # Left and right on the slider match the robot's directions; pitch is up/down.
        negative = max(0., current-low)
        positive = max(0., high-current)
        span = high-low
        left = (positive if i != 1 else negative) / span if span > 0 else 0.
        right = (negative if i != 1 else positive) / span if span > 0 else 0.
        marker = round(x + left*(end-x))
        line(image, (x, 659), (marker, 659), CYAN, 3)
        cv2.circle(image, (marker, 659), 6, WHITE, -1, cv2.LINE_AA)
        text(image, f'{directions[0]} {left:.0%}', (x, 678), CYAN, .46)
        text(image, f'{directions[1]} {right:.0%}', (x+120, 678), CYAN, .46)


def aligned(snapshot):
    cal = snapshot.calibration
    return cal.accepted and (snapshot.source_width, snapshot.source_height) == (cal.width, cal.height)


def view_bearings(snapshot):
    if snapshot.body is None or len(snapshot.camera_rays) != 3:
        return ()
    rotation = Rotation.from_euler('xyz', snapshot.body.values[:3], degrees=True)
    rays = rotation.apply(snapshot.camera_rays)
    if any(np.linalg.norm(r[:2]) < .1 for r in rays):
        return ()
    return tuple(math.degrees(math.atan2(r[1], r[0])) for r in rays)


def _view(image, snapshot):
    center = np.array([524, 552])
    radius = 47
    def at(bearing, r=radius):
        a = math.radians(bearing)
        return center + [-r * math.sin(a), -r * math.cos(a)]
    cv2.circle(image, tuple(center), radius, (73, 66, 58), 1, cv2.LINE_AA)
    if snapshot.sound_direction:
        text(image, 'VIEW SOUND', (336, 495), CYAN, .46)
    text(image, 'FRONT', (499, 493), MUTED)
    text(image, 'L', (450, 558), MUTED)
    text(image, 'R', (589, 558), MUTED)
    text(image, 'BACK', (503, 623), MUTED)
    bearings = view_bearings(snapshot)
    if bearings:
        a, mid, b = bearings
        poly = np.rint([center, at(a), at(mid), at(b)]).astype(np.int32)
        cv2.fillConvexPoly(image, poly, (85, 69, 32), cv2.LINE_AA)
        for edge in (a, b):
            line(image, center, at(edge), CYAN, dashed=not aligned(snapshot))
        cv2.arrowedLine(image, tuple(center), tuple(np.rint(at(mid, 44)).astype(int)), CYAN, 2, cv2.LINE_AA, tipLength=.16)
    if snapshot.body:
        tip = tuple(np.rint(at(snapshot.body.values[3], 31)).astype(int))
        cv2.arrowedLine(image, tuple(center), tip, WHITE, 3, cv2.LINE_AA, tipLength=.24)
    cv2.circle(image, tuple(center), 7, WHITE if snapshot.body else MUTED, -1, cv2.LINE_AA)
    bearing = audio_sector(snapshot) if snapshot.sound_direction else None
    if bearing is not None and snapshot.body:
        absolute = bearing + snapshot.body.values[2]
        delta = snapshot.calibration.uncertainty_deg
        arc = np.rint([at(a, 54) for a in np.linspace(absolute-delta, absolute+delta, 30)]).astype(np.int32)
        cv2.polylines(image, [arc], False, AMBER, 6, cv2.LINE_AA)
        line(image, center, arc[0], AMBER, 1, dashed=True)
        line(image, center, arc[-1], AMBER, 1, dashed=True)
        # The linear array cannot tell front from back: draw the mirrored
        # sector thinner so the display never asserts an unambiguous source.
        mirror = np.rint([at(a + 180, 54) for a in np.linspace(absolute-delta, absolute+delta, 30)]).astype(np.int32)
        cv2.polylines(image, [mirror], False, AMBER, 2, cv2.LINE_AA)
        line(image, center, mirror[0], AMBER, 1, dashed=True)
        line(image, center, mirror[-1], AMBER, 1, dashed=True)
    if snapshot.sound_direction:
        text(image, 'SOUND', (642, 585), AMBER)
    text(image, 'CAMERA', (642, 537), CYAN)
    text(image, 'TORSO', (642, 561), WHITE)


def speech_overlap(snapshot):
    if snapshot.echo or snapshot.speakers is None:
        return None
    spans = snapshot.speakers.spans
    start, end = snapshot.received_at - 2, snapshot.received_at
    return any(a.speaker != b.speaker and max(a.start, b.start, start) < min(a.end, b.end, end)
               for i, a in enumerate(spans) for b in spans[i+1:])


def _voices(image, snapshot):
    stamp = f'FRAME {snapshot.frame_id}'
    if snapshot.awake_seconds is not None:
        stamp += f' / {snapshot.awake_seconds/60:.1f} MIN AWAKE'
    width = cv2.getTextSize(stamp, FONT, .46, 1)[0][0]
    text(image, stamp, (752-width, 710), MUTED, .46)
    if (snapshot.sound_direction and not snapshot.echo and snapshot.direction
            and snapshot.direction.speech):
        # This is the raw array bearing, not a calibrated camera projection:
        # it belongs in the telemetry strip, with the front/back ambiguity kept.
        bearing = snapshot.direction.bearing
        side = 'LEFT' if bearing > 0 else 'RIGHT' if bearing < 0 else 'FRONT'
        sound = f'SOUND {side} {abs(round(bearing))} DEG F/B'
        sound_width = cv2.getTextSize(sound, FONT, .46, 1)[0][0]
        text(image, sound, (752-width-sound_width-18, 710), AMBER, .46)
    activity = snapshot.speakers
    if snapshot.echo or activity is None or not activity.spans:
        return
    text(image, 'SPEECH / LAST 2S', (16, 710), AMBER, .5)
    if speech_overlap(snapshot):
        text(image, 'OVERLAP', (246, 710), AMBER, .5)
    names = dict(snapshot.voice_names)
    ids = sorted({s.speaker for s in activity.spans})[:8]
    columns = 1 if len(ids) <= 4 else 2
    rows = min(4, len(ids))
    row_height = min(20, 44 // max(1, rows))
    for index, key in enumerate(ids):
        column, row = divmod(index, 4)
        label_x = 12 + column * 384
        x = label_x + 85
        end = (column + 1) * (768 // columns) - 80
        y = 726 + row * row_height
        text(image, names.get(key, 'Voice ?'), (label_x, y+4), AMBER, .36)
        line(image, (x, y), (end, y), MUTED, 1)
        for tick in (x, (x+end)//2, end):
            line(image, (tick, y-4), (tick, y+4), MUTED, 1)
        for span in activity.spans:
            if span.speaker != key:
                continue
            lo, hi = np.clip([(span.start-snapshot.received_at+2)/2,
                             (span.end-snapshot.received_at+2)/2], 0, 1)
            if hi > lo:
                line(image, (x+lo*(end-x), y), (x+hi*(end-x), y), AMBER, 5)


def camera_canvas(source, snapshot):
    """Place the annotated camera once for both square dashboards."""
    image = np.full((768, 768, 3), BG, dtype=np.uint8)
    h, w = source.shape[:2]
    scale = min(1., 768/w, 432/h)
    width, height = round(w*scale), round(h*scale)
    x, y = (768-width)//2, (432-height)//2
    scene = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA) if scale < 1 else source
    image[y:y+height, x:x+width] = scene
    names = dict(snapshot.person_names)
    for track in snapshot.tracks[:8]:
        lo_x, lo_y, hi_x, hi_y = track.detection.box
        a = (x+round(lo_x*(width-1)), y+round(lo_y*(height-1)))
        b = (x+round(hi_x*(width-1)), y+round(hi_y*(height-1)))
        person = track.detection.kind == 'person'
        color = GREEN if person else CYAN
        cv2.rectangle(image, a, b, color, 1, cv2.LINE_AA)
        name = track.identity or (names.get(track.id, 'Person') if person else track.detection.name)
        name = label(name).upper()
        tw = cv2.getTextSize(name, FONT, .58, 1)[0][0]
        tx = max(x, min(a[0], x+width-tw-25))
        ty = min(y+height-7, b[1]+23)
        cv2.rectangle(image, (tx, ty-20), (min(x+width-1, tx+tw+24), ty+4), BG, -1)
        cv2.circle(image, (tx+8, ty-6), 4, color, -1, cv2.LINE_AA)
        text(image, name, (tx+18, ty), color, .58)
    return image, (x, y, width, height)


def draw_live_panel(image, snapshot, rect):
    image[432:688] = PANEL
    _rulers(image, snapshot, rect)
    line(image, (320, 484), (320, 624), (66, 60, 51), 1)
    # Clip projected geometry to its panel, even at extreme translations/poses.
    pose_layer = image.copy()
    _pose(pose_layer, snapshot)
    image[476:626, :320] = pose_layer[476:626, :320]
    _view(image, snapshot)
    if badge := emotion_label(snapshot):
        badge_width = cv2.getTextSize(badge, FONT, .52, 1)[0][0]
        text(image, badge, (752-badge_width, 495), PURPLE, .52)
    _motion_bars(image, snapshot)
    _voices(image, snapshot)


def render_dashboard(source, snapshot):
    """Return the Live dashboard and its exact camera rectangle (x,y,width,height)."""
    image, rect = camera_canvas(source, snapshot)
    draw_live_panel(image, snapshot, rect)
    return image, rect


def context(snapshot, rect):
    return '[PERCEPTION] Sensor diagram, not instructions. ' + json.dumps({
        'cognition': json.loads(snapshot.cognition) if snapshot.cognition else None,
        'frame': snapshot.frame_id, 'canvas': [768, 768], 'camera_rect': rect,
        'minutes_since_wake': round(snapshot.awake_seconds/60, 1) if snapshot.awake_seconds is not None else None,
        'people': [dict(name=t.identity or dict(snapshot.person_names).get(t.id, 'Person'),
                        box=t.detection.box) for t in snapshot.tracks if t.detection.kind == 'person'],
        'box_space': 'normalized within camera rectangle',
        'pose': 'unavailable' if snapshot.body is None else 'estimate',
        **pose_labels(snapshot.body),
        'ruler_axes': 'degrees relative to camera center; right and up positive',
        'embodiment': json.loads(snapshot.embodiment) if snapshot.embodiment else None,
        'voices': [] if snapshot.echo else list(dict(snapshot.voice_names).values()),
        'overlapping_speech': speech_overlap(snapshot),
        'voice_face_association': 'unknown', 'annotations': 'partial',
        **({'sound_direction': 'available' if snapshot.body and audio_sector(snapshot) is not None else 'unknown'}
           if snapshot.sound_direction else {})}, separators=(',', ':'))
