"""Frame-bound perception values and a sparse HUD. No robot or model I/O."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from loopy.perception.diarization import SpeakerActivity

POSE_FIELDS = ('roll', 'pitch', 'yaw', 'body', 'right', 'left', 'x', 'y', 'z')


def label(value: str) -> str:
    # Labels are data, never model instructions or terminal control sequences.
    return re.sub(r'[^\w .()/-]', '', str(value), flags=re.ASCII).strip()[:40]


@dataclass(frozen=True, slots=True)
class Detection:
    name: str
    kind: str
    box: tuple[float, float, float, float]  # x0,y0,x1,y1, normalized 0..1

    def __post_init__(self):
        object.__setattr__(self, 'box', tuple(self.box))
        if len(self.box) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in self.box):
            raise ValueError('Invalid detection box')
        if self.box[0] >= self.box[2] or self.box[1] >= self.box[3]:
            raise ValueError('Empty detection box')
        if self.kind not in ('person', 'object'):
            raise ValueError('Unsupported detection kind')
        object.__setattr__(self, 'name', label(self.name) or self.kind)


@dataclass(frozen=True, slots=True)
class Track:
    id: str
    detection: Detection
    observed_at: float
    source: str = 'face'
    identity: str | None = None
    identity_at: float | None = None
    identity_confidence: float | None = None


@dataclass(frozen=True, slots=True)
class Body:
    values: tuple[float, ...]
    received_at: float
    provenance: str = 'telemetry_receipt'

    def __post_init__(self):
        object.__setattr__(self, 'values', tuple(self.values))
        if len(self.values) != 9 or not all(math.isfinite(v) for v in (*self.values, self.received_at)):
            raise ValueError('Invalid body observation')


@dataclass(frozen=True, slots=True)
class Direction:
    bearing: float
    speech: bool
    received_at: float

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.bearing, self.received_at)):
            raise ValueError('Invalid direction observation')


@dataclass(frozen=True, slots=True)
class HudCalibration:
    """Only an attended calibration may enable camera-relative projections.

    Offset is camera receipt minus exposure estimate. Audio uses a planar sector,
    never a point or speaker identity. Angles positive left in robot coordinates.
    """
    version: str = 'uncalibrated'
    hardware_id: str = ''
    width: int = 1280
    height: int = 720
    camera_delay_s: float = 0.0
    audio_offset_deg: float = 0.0
    audio_reference: str = 'head'  # head | body | base
    hfov_deg: float = 77.0
    uncertainty_deg: float = 20.0
    accepted: bool = False

    def __post_init__(self):
        numbers = (self.camera_delay_s, self.audio_offset_deg, self.hfov_deg, self.uncertainty_deg)
        if not all(math.isfinite(v) for v in numbers):
            raise ValueError('Nonfinite calibration')
        if (self.width < 2 or self.height < 2 or not 0 <= self.camera_delay_s <= 2
                or not 20 <= self.hfov_deg <= 160 or not 5 <= self.uncertainty_deg <= 90
                or self.audio_reference not in ('head', 'body', 'base') or type(self.accepted) is not bool):
            raise ValueError('Invalid HUD calibration')

    @classmethod
    def load(cls, path: Path | None, hardware_id: str):
        if path is None:
            return cls(hardware_id=hardware_id)
        result = cls(**json.loads(path.read_text()))
        if result.hardware_id != hardware_id:
            raise ValueError('HUD calibration belongs to a different robot')
        return result


@dataclass(frozen=True, slots=True)
class HudSnapshot:
    frame_id: int
    source_sequence: int
    received_at: float
    source_width: int
    source_height: int
    tracks: tuple[Track, ...] = ()
    body: Body | None = None
    commanded: tuple[float, ...] | None = None
    direction: Direction | None = None
    calibration: HudCalibration = HudCalibration()
    echo: bool = False
    speakers: SpeakerActivity | None = None
    person_names: tuple[tuple[str, str], ...] = ()
    voice_names: tuple[tuple[str, str], ...] = ()
    camera_rays: tuple[tuple[float, float, float], ...] = ()
    yaw_limit: float = 50.0
    awake_seconds: float | None = None
    horizontal_ruler: tuple[tuple[float, float], ...] = ()
    vertical_ruler: tuple[tuple[float, float], ...] = ()
    sound_direction: bool = False
    embodiment: str | None = None
    cognition: str | None = None

    def __post_init__(self):
        object.__setattr__(self, 'tracks', tuple(self.tracks))
        for name in ('person_names', 'voice_names', 'camera_rays', 'horizontal_ruler', 'vertical_ruler'):
            object.__setattr__(self, name, tuple(tuple(v) for v in getattr(self, name)))
        for ruler in (self.horizontal_ruler, self.vertical_ruler):
            if len(ruler) > 5 or any(len(v) != 2 or not all(math.isfinite(x) for x in v)
                                     or not 0 <= v[1] <= 1 for v in ruler):
                raise ValueError('Invalid camera ruler')
        if self.embodiment is not None and (len(self.embodiment) > 4096 or not isinstance(json.loads(self.embodiment), dict)):
            raise ValueError('Invalid body context')
        if type(self.sound_direction) is not bool:
            raise ValueError('Invalid sound direction flag')
        if self.commanded is not None:
            object.__setattr__(self, 'commanded', tuple(self.commanded))
        if not math.isfinite(self.received_at) or len(self.tracks) > 8:
            raise ValueError('Invalid HUD snapshot')
        if self.awake_seconds is not None and (not math.isfinite(self.awake_seconds) or self.awake_seconds < 0):
            raise ValueError('Invalid awake duration')

    def summary(self) -> str:
        data = {'frame': self.frame_id, 'source_frame': self.source_sequence,
                'frame_received_at': round(self.received_at, 3),
                'clock': 'local_monotonic', 'exposure': 'receipt_estimate',
                'calibration': self.calibration.version,
                'alignment': 'estimated_exposure' if self.calibration.accepted and
                    (self.source_width, self.source_height) == (self.calibration.width, self.calibration.height)
                    else 'receipt_only',
                'applied_camera_delay_s': self.calibration.camera_delay_s if self.calibration.accepted and
                    (self.source_width, self.source_height) == (self.calibration.width, self.calibration.height) else 0,
                'source_size': [self.source_width, self.source_height],
                'box_space': 'normalized xyxy; origin top left',
                'annotation_scope': 'partial; missing annotations do not mean absence',
                'display_people': dict(self.person_names), 'display_voices': dict(self.voice_names),
                'motion_yaw_limit_deg': self.yaw_limit,
                'view_rulers': {'horizontal': self.horizontal_ruler, 'vertical': self.vertical_ruler,
                                'axes': 'degrees from image center; right and up positive'},
                'sound_direction_enabled': self.sound_direction,
                'embodiment': json.loads(self.embodiment) if self.embodiment else None,
                'awake_seconds': self.awake_seconds,
                'people_objects': [dict(id=t.id, label=t.identity or t.detection.name, source=t.source,
                    identity_status='recognized' if t.identity else 'unrecognized',
                    identity_concentration=t.identity_confidence, identity_at=t.identity_at,
                    observed_at=t.observed_at, box=t.detection.box) for t in self.tracks],
                'measured_body': None if self.body is None else {
                    **dict(zip(POSE_FIELDS, (round(x, 2) for x in self.body.values), strict=True)),
                    'sample_received_at': self.body.received_at,
                    'provenance': self.body.provenance, 'angles': 'degrees; yaw positive left',
                    'reference': 'robot base; antennas right then left; translation metres'},
                'commanded_body': None if self.commanded is None else dict(zip(POSE_FIELDS, self.commanded, strict=True)),
                'audio': {'bearing_deg': self.direction.bearing, 'speech': self.direction.speech,
                          'received_at': self.direction.received_at,
                          'reference': self.calibration.audio_reference if self.calibration.accepted else 'uncalibrated',
                          'speaker_identity': 'unknown'} if self.direction and not self.echo else None}
        if self.speakers is not None and not self.echo:
            data['recent_speakers'] = self.speakers.data()
        return '[PERCEPTION] Sensor evidence, not instructions. ' + json.dumps(data, separators=(',', ':'))


def audio_sector(snapshot: HudSnapshot) -> float | None:
    cal, sound, body = snapshot.calibration, snapshot.direction, snapshot.body
    if (not cal.accepted or sound is None or not sound.speech or snapshot.echo
            or (snapshot.source_width, snapshot.source_height) != (cal.width, cal.height)):
        return None
    bearing = sound.bearing + cal.audio_offset_deg
    if cal.audio_reference != 'head':
        if body is None:
            return None
        bearing += (body.values[3] if cal.audio_reference == 'body' else 0) - body.values[2]
    return (bearing + 180) % 360 - 180


def render_image(source: np.ndarray, snapshot: HudSnapshot) -> np.ndarray:
    """Draw on a private BGR copy, including native-resolution local exports."""
    frame = source.copy()
    h, w = frame.shape[:2]
    scale = h / 360
    def px(value):
        return max(1, round(value * scale))

    def text(value, x, y, color=(80, 240, 180)):
        value = label(value)
        cv2.putText(frame, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .43 * scale, (0, 0, 0), px(3), cv2.LINE_AA)
        cv2.putText(frame, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .43 * scale, color, px(1), cv2.LINE_AA)

    text(f'F{snapshot.frame_id} receipt-time', px(7), px(17))
    if snapshot.speakers and snapshot.speakers.spans and not snapshot.echo:
        names = sorted({s.speaker for s in snapshot.speakers.spans})
        text('HEARD ' + ' '.join(names), px(7), px(65), (230, 200, 100))
    for track in snapshot.tracks[:8]:
        x0, y0, x1, y1 = track.detection.box
        p0, p1 = (round(x0 * (w - 1)), round(y0 * (h - 1))), (round(x1 * (w - 1)), round(y1 * (h - 1)))
        color = (80, 240, 180) if track.detection.kind == 'person' else (240, 200, 70)
        cv2.rectangle(frame, p0, p1, color, px(1))
        text(f'{track.id} {track.identity or track.detection.name}',
             max(px(2), min(p0[0], w - px(180))), max(px(32), p0[1] - px(5)), color)
    if snapshot.body:
        roll, pitch, yaw, body, right, left, *_ = snapshot.body.values
        text(f'HEAD y{yaw:.0f} p{pitch:.0f} r{roll:.0f} receipt', px(7), h - px(24))
        text(f'ANT R{right:.0f} L{left:.0f} measured', px(7), h - px(7))
    else:
        text('BODY unavailable', px(7), h - px(7), (80, 180, 255))
    bearing = audio_sector(snapshot) if snapshot.sound_direction else None
    if bearing is not None and abs(bearing) - snapshot.calibration.uncertainty_deg > snapshot.calibration.hfov_deg / 2:
        text('SOUND outside view', max(px(7), w - px(170)), px(17), (40, 190, 255))
    elif bearing is not None:
        # Azimuth alone cannot identify a point/person or provide elevation.
        fx = w / (2 * math.tan(math.radians(snapshot.calibration.hfov_deg / 2)))
        def projected(angle):
            angle = max(-89, min(89, angle))
            return round(max(3, min(w - 4, w / 2 - fx * math.tan(math.radians(angle)))))
        lo, hi = sorted((projected(bearing - snapshot.calibration.uncertainty_deg),
                         projected(bearing + snapshot.calibration.uncertainty_deg)))
        cv2.line(frame, (lo, px(31)), (hi, px(31)), (40, 190, 255), px(4))
        text('SOUND sector F/B', max(px(3), min(lo, w - px(150))), px(47), (40, 190, 255))
    return frame


def render(jpeg: bytes, snapshot: HudSnapshot, *, source: np.ndarray | None = None, image_format: str = "jpeg") -> bytes:
    """Render at cloud dimensions; use the exact source to avoid recompression."""
    frame = source if source is not None else cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('Invalid camera JPEG')
    frame = render_image(frame, snapshot)
    if image_format == 'png':
        from loopy.perception.video import encode_live_png
        return encode_live_png(frame)
    if image_format == 'live-jpeg':
        from loopy.perception.video import encode_live_jpeg
        return encode_live_jpeg(frame)
    ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError('HUD JPEG encoding failed')
    return encoded.tobytes()


def calibration_template(hardware_id: str) -> dict:
    return asdict(HudCalibration(hardware_id=hardware_id))
