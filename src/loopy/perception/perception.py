"""Optional perception owner. Latest-only workers; no motion authority."""
from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from loopy.contracts.embodiment import HORIZONTAL_MAX
from loopy.perception.dashboard import (
    DisplayAliases,
    camera_canvas,
    camera_rays,
    camera_rulers,
    context,
    draw_live_panel,
    operator_state,
)
from loopy.perception.er_dashboard import render_er_panel
from loopy.perception.hud import (
    Body,
    Detection,
    Direction,
    HudCalibration,
    HudSnapshot,
    render,
    render_image,
)
from loopy.perception.hud_tracks import BoxTracks, overlap, project_detections
from loopy.perception.video import encode_live_jpeg, encode_live_png
from loopy.providers.orientation import hud_projection


async def optional_service(owner, name, factory):
    """Optional perception loss must never terminate the physical host."""
    while True:
        try:
            await factory()
            owner.faults[name] = 'ServiceEnded'
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            owner.faults[name] = type(exc).__name__
        await asyncio.sleep(5)


class Perception:
    @classmethod
    def for_host(cls, host, **options):
        return cls(host.hub, host.motion,
                   active=lambda: host.runtime.snapshot.state == 'engaged',
                   lifecycle=lambda: (host.runtime.snapshot.scope.epoch, host.runtime.snapshot.state == 'engaged'),
                   echo=lambda: host.outputs.speech_audible,
                   cognition=lambda frame_id: hud_projection(host.situation(), frame_id=frame_id), **options)

    def __init__(self, hub, motion, *, mode='preview', calibration=None, active=lambda: True,
                 echo=lambda: False, lifecycle=lambda: 0, identity_reader=None, attention=None,
                 fibo_url='http://127.0.0.1:8092', fibo_harness=None, clock=time.monotonic, camera_geometry=None,
                 sound_direction=False, cognition=lambda frame_id: None, er_dashboard=False):
        if mode not in ('off', 'preview', 'on'):
            raise ValueError('Invalid HUD mode')
        self.hub, self.motion, self.mode = hub, motion, mode
        self.render_live = True
        self.er_dashboard = er_dashboard
        self.hub.hud_mode = mode
        self.calibration = calibration or HudCalibration()
        self.aliases = DisplayAliases()
        self.hub.hud_aliases = self.aliases
        if camera_geometry is not None and hasattr(motion, 'view_optical'):
            motion.view_optical = camera_geometry.T_head_cam[:3, :3].copy()
        self.camera_rays = camera_rays(camera_geometry)
        self.horizontal_ruler, self.vertical_ruler = camera_rulers(camera_geometry)
        self.sound_direction = sound_direction
        self.camera_size = (camera_geometry.width, camera_geometry.height) if camera_geometry else None
        self.active, self.echo, self.clock = active, echo, clock
        self.lifecycle = lifecycle
        self.cognition = cognition
        self._echo_until = -math.inf
        self._awake_since = None
        self.identity_reader, self.attention = identity_reader, attention
        self.fibo_url = fibo_url
        self.fibo_harness = Path(fibo_harness) if fibo_harness else Path.home() / 'loopy-data/models/fibo/harness'
        self.fibo_state = 'waiting_for_wake'
        self.offered = None
        self.ready = asyncio.Event()
        self.tracker = BoxTracks()
        self.bodies = deque(maxlen=1024)
        self.directions = deque(maxlen=100)
        self.operations = deque(maxlen=8)
        self.metrics = {'frames': 0, 'rendered': 0, 'fibo_results': 0, 'discarded': 0}
        self.faults = {}
        self.render_ms = deque(maxlen=300)
        self.delivery_ms = deque(maxlen=300)
        self.latest = None
        self.history_frames = ()
        self.epoch = 0
        self._identity_due = {}

    def offer_frame(self, frame, *, received_at, sequence):
        self._sync_wake(received_at)
        if self.echo():
            self._echo_until = self.clock() + .5
        self.offered = (frame, received_at, sequence)
        self.ready.set()

    def _sync_wake(self, at):
        if not self.active():
            self._awake_since = None
        elif self._awake_since is None:
            self._awake_since = at

    def on_video(self, _frame):
        # JPEG publication can follow the initial raw-frame offer. Wake now,
        # rather than adding a full camera period before rendering this frame.
        self.ready.set()

    def on_direction(self, bearing, speech, *, at=None):
        self.directions.append(Direction(float(bearing), bool(speech), self.clock() if at is None else at))

    def status(self):
        return {'mode': self.mode, 'calibration': self.calibration.version,
                'live_layout': 'dashboard-v3' if self.render_live else None, 'live_size': [768, 768] if self.render_live else None,
                'er_layout': 'er-motion' if self.er_dashboard else None,
                'sound_direction':self.sound_direction,
                'view_geometry': 'sdk' if self.camera_rays else 'unavailable',
                'calibrated': self.calibration.accepted, 'faults': dict(self.faults),
                'identity': 'configured' if self.identity_reader else 'anonymous',
                'fibo': self.fibo_state, 'fibo_assets_present': (self.fibo_harness.parent / 'release.json').is_file(),
                **self.metrics, 'render_p95_ms': float(np.percentile(self.render_ms, 95)) if self.render_ms else None,
                'delivery_p95_ms': float(np.percentile(self.delivery_ms, 95)) if self.delivery_ms else None,
                'preview_frame': self.hub.hud_video.sequence if self.hub.hud_video else None}

    def _process(self, item, operations, observation):
        frame, at, sequence = item
        self.tracker.step(frame, at, sequence)
        if observation is not None:
            detections = []
            for c in observation.candidates:
                try:
                    detections.append(Detection('person', 'person',
                        (max(0., c.x), max(0., c.y), min(1., c.x+c.width), min(1., c.y+c.height))))
                except ValueError:
                    continue
            self.tracker.detections(detections, observation.received_at, observation.sequence, 'face')
        for operation in operations:
            if operation[0] == 'detect':
                _, results, at, sequence, observed_at = operation
                # The fast face detector owns person IDs when enabled. Never use
                # a generative full-body box as a face recognition crop.
                if self.attention is not None:
                    results = tuple(d for d in results if d.kind != 'person')
                self.tracker.detections(results, at, sequence, 'fibo', observed_at)
            else:
                self.tracker.identify(*operation[1:])
        return tuple(self.tracker.tracks.values()), dict(self.tracker.history), tuple(self.tracker.ring.since(0))

    def _snapshot(self, raw, history):
        sequence = raw.source_sequence
        tracks = history.get(sequence, (None, ()))[1]
        pose = raw.pose
        commanded = pose.values if pose and pose.provenance == 'commanded_target' else None
        snapshot = self._snapshot_at(raw.sequence, sequence or raw.sequence, raw.captured_at,
                                     raw.source_size, tracks, commanded)
        if pose and pose.provenance == 'exposure_synchronized' and len(pose.values) == 9:
            return replace(snapshot, body=Body(pose.values, pose.sampled_at, pose.provenance))
        return snapshot

    def _snapshot_at(self, frame_id, sequence, received_at, size, tracks, commanded=None):
        self._sync_wake(received_at)
        # Only receipt-matched telemetry unless a calibrated camera delay exists.
        cal = self.calibration
        matches = size == (cal.width, cal.height)
        at = received_at - (cal.camera_delay_s if cal.accepted and matches else 0)
        body = min(self.bodies, key=lambda b: abs(b.received_at-at), default=None)
        if body is not None and abs(body.received_at-at) > .15:
            body = None
        direction = min(self.directions, key=lambda d: abs(d.received_at-at), default=None)
        if direction is not None and abs(direction.received_at-at) > .25:
            direction = None
        width, height = size or (0, 0)
        if self.echo():
            self._echo_until = self.clock() + .5
        diarization = self.hub.diarization
        speakers = diarization.recent(at) if diarization is not None and (
            diarization.mode == 'on' or self.mode == 'preview') else None
        return HudSnapshot(frame_id, sequence, received_at, width, height,
                           tracks, body, commanded, direction, cal,
                           self.clock() < self._echo_until, speakers,
                           self.aliases.person_labels(tracks), self.aliases.voice_labels(speakers),
                           self.camera_rays if size == self.camera_size else (),
                           HORIZONTAL_MAX if getattr(self.motion, '_view_hold', None) is not None else
                           getattr(getattr(self.motion, 'expression', None), 'yaw_limit', 50.),
                           max(0., received_at-self._awake_since) if self._awake_since is not None else None,
                           self.horizontal_ruler if size == self.camera_size else (),
                           self.vertical_ruler if size == self.camera_size else (), self.sound_direction,
                           json.dumps(self.motion.view_status()) if hasattr(self.motion, 'view_status') else None,
                           self.cognition(frame_id))

    @staticmethod
    def _render_live(raw, snapshot, source, er_dashboard=False):
        if source is None:
            source = cv2.imdecode(np.frombuffer(raw.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if source is None:
            raise ValueError('Invalid source JPEG')
        # Both dashboards use the same annotated camera and frame-matched telemetry.
        jpeg = render(raw.jpeg, snapshot, source=source)
        image, rect = camera_canvas(source, snapshot)
        er_jpeg, er_context = None, ''
        if er_dashboard:
            er_image, er_context = render_er_panel(image, snapshot, rect)
            er_jpeg = encode_live_jpeg(er_image, dashboard=True)
        draw_live_panel(image, snapshot, rect)
        live_jpeg = encode_live_jpeg(image, dashboard=True)
        png = encode_live_png(image, dashboard=True) if raw.png is not None else None
        return jpeg, dict(png=png, live_jpeg=live_jpeg, camera_rect=rect, live_context=context(snapshot, rect),
                          dashboard=json.dumps(operator_state(snapshot), separators=(',', ':')),
                          er_jpeg=er_jpeg, er_context=er_context)

    async def capture_native(self, after=0):
        """Explicit local export from the same camera reader; no cloud publication."""
        if not self.active() or self.latest is None:
            return None
        (frame, at, sequence), tracks = self.latest
        if sequence <= after or not 0 <= self.clock() - at <= .45:
            return None
        lifecycle = self.lifecycle()
        snapshot = self._snapshot_at(sequence, sequence, at,
                                     (frame.shape[1], frame.shape[0]), tracks)
        def encode():
            annotated = render_image(frame, snapshot)
            ok, data = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise ValueError('Native HUD encoding failed')
            return data.tobytes()
        jpeg = await asyncio.to_thread(encode)
        if lifecycle != self.lifecycle() or not self.active() or self.clock() - at > 1:
            return None
        return jpeg, snapshot

    async def run(self):
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='loopy-hud')
        seen_face = seen_video = -1
        lifecycle = self.lifecycle()
        loop = asyncio.get_running_loop()
        try:
            while True:
                await self.ready.wait()
                self.ready.clear()
                current_lifecycle = self.lifecycle()
                if lifecycle != current_lifecycle:
                    self.epoch += 1
                    self.operations.clear()
                    await loop.run_in_executor(executor, self.tracker.clear)
                    self._identity_due.clear()
                    self.latest = None
                    self.history_frames = ()
                    self.hub.hud_video = None
                    seen_face = getattr(self.motion.observation, "sequence", -1)
                lifecycle = current_lifecycle
                item = self.offered
                if item is None or self.clock()-item[1] > .45:
                    continue
                observation = self.motion.observation
                if observation is not None and observation.sequence != seen_face:
                    seen_face = observation.sequence
                else:
                    observation = None
                operations = list(self.operations)
                self.operations.clear()
                try:
                    tracks, history, history_frames = await loop.run_in_executor(executor, self._process, item, operations, observation)
                    if self.lifecycle() != lifecycle:
                        continue
                    self.latest = (item, tracks)
                    self.history_frames = history_frames
                    self.metrics['frames'] += 1
                    if not self.render_live:
                        continue
                    raw = self.hub.video_snapshot(max_age=.45)
                    if raw is None or raw.sequence == seen_video:
                        continue
                    snapshot = self._snapshot(raw, history)
                    start = self.clock()
                    source = (item[0] if raw.source_sequence == item[2] and
                              max(item[0].shape[:2]) <= 1280 else None)
                    jpeg, dashboards = await loop.run_in_executor(
                        executor, self._render_live, raw, snapshot, source, self.er_dashboard)
                    self.render_ms.append((self.clock()-start)*1000)
                    if self.lifecycle() == lifecycle and self.hub.publish_hud(raw, jpeg, snapshot.summary(), **dashboards):
                        self.metrics['rendered'] += 1
                        self.delivery_ms.append((self.clock()-raw.received_at)*1000)
                        seen_video = raw.sequence
                    self.faults.pop('render', None)
                    self.faults.pop('worker', None)
                except Exception as exc:
                    self.faults['render'] = type(exc).__name__
                    self.hub.hud_video = None
        finally:
            self.hub.hud_video = None
            # Join native image work before releasing ownership of its state.
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)

    async def fibo(self):
        from loopy.providers.fibo import FiboClient
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='loopy-fibo')
        loop = asyncio.get_running_loop()
        client = None
        seen = -1
        try:
            while True:
                await asyncio.sleep(2 if client else 5)
                if not self.active() or self.latest is None:
                    self.fibo_state = 'waiting_for_wake'
                    continue
                item, _tracks = self.latest
                frame, at, sequence = item
                if sequence == seen or self.clock()-at > .45:
                    continue
                seen, epoch = sequence, self.lifecycle()
                try:
                    if client is None:
                        self.fibo_state = 'connecting'
                        client = await loop.run_in_executor(executor,
                            lambda: FiboClient(self.fibo_harness, self.fibo_url))
                    # Private downscaled input; raw detector frames remain untouched.
                    small = await loop.run_in_executor(executor,
                        lambda frame=frame: cv2.resize(frame, (640, round(frame.shape[0]*640/frame.shape[1]))))
                    self.fibo_state = 'detecting'
                    results = await loop.run_in_executor(executor, client.detect, small)
                    if epoch == self.lifecycle() and self.active() and self.clock()-at < 8:
                        # Catch up delayed boxes in this worker, not the render
                        # worker. At most three passes catch frames arriving
                        # during propagation, then abstain if still behind.
                        source_at, source_sequence = at, sequence
                        for _ in range(3):
                            frames = self.history_frames
                            index = next((i for i, item in enumerate(frames) if item[1] == source_sequence), None)
                            if index is None or epoch != self.lifecycle():
                                results = ()
                                break
                            results = await loop.run_in_executor(executor, project_detections, results, frames[index:])
                            source_at, source_sequence, _gray = frames[-1]
                            if not results or self.clock()-source_at < .1:
                                break
                        if (results and epoch == self.lifecycle() and self.active()
                                and self.clock()-source_at < .15 and self.clock()-at < 8):
                            self.operations.append(('detect', results, source_at, source_sequence, at))
                        else:
                            self.metrics['discarded'] += 1
                        self.metrics['fibo_results'] += 1
                    else:
                        self.metrics['discarded'] += 1
                    self.faults.pop('fibo', None)
                    self.fibo_state = 'ready'
                except Exception as exc:
                    self.faults['fibo'] = type(exc).__name__
                    self.fibo_state = 'unavailable'
                    client = None
        finally:
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)

    def person_box(self, name):
        """Where in the newest picture the one person of this name is, as the dashboard calls them, or None."""
        if self.latest is None or self.clock() - self.latest[0][1] > 1.:
            return None
        wanted, labels = set(name.casefold().split()), dict(self.aliases.people)
        found = [t.detection.box for t in self.latest[1] if t.detection.kind == 'person' and wanted and (
            wanted <= set((t.identity or '').casefold().split()) or wanted == set(labels.get(t.id, '').casefold().split()))]
        return found[0] if len(found) == 1 else None

    def met(self):
        """[(name, where in the newest picture, when the look was taken that told)] of everybody whose face has been recognised."""
        if self.latest is None or self.clock() - self.latest[0][1] > 1.:
            return []
        return [(t.identity, t.detection.box, t.identity_at) for t in self.latest[1] if t.detection.kind == 'person' and t.identity]

    async def identities(self):
        from loopy.perception.identity import face_jpeg
        while True:
            await asyncio.sleep(.2)
            if not self.active() or self.latest is None or self.identity_reader is None:
                continue
            (frame, at, sequence), tracks = self.latest
            eligible = [t for t in tracks if t.detection.kind == 'person' and t.source == 'face'
                        and self._identity_due.get(t.id, -math.inf) <= self.clock()]
            if not eligible or self.clock()-at > .45:
                continue
            track = min(eligible, key=lambda t: self._identity_due.get(t.id, -math.inf))
            # Never identify a crop that overlaps another person candidate.
            if any(t.id != track.id and t.detection.kind == 'person'
                   and overlap(t.detection.box, track.detection.box) > .05 for t in tracks):
                continue
            epoch = self.lifecycle()
            h, w = frame.shape[:2]
            x0,y0,x1,y1 = (int(v*s) for v,s in zip(track.detection.box, (w,h,w,h), strict=True))
            self._identity_due = {key: value for key, value in self._identity_due.items() if key in {t.id for t in tracks}}
            self._identity_due[track.id] = self.clock()+2
            if x1-x0 < 24 or y1-y0 < 24:
                continue
            try:
                jpeg = await asyncio.to_thread(face_jpeg, frame[y0:y1, x0:x1])
                result = await self.identity_reader.identify(jpeg, sequence=sequence, received_at=at)
                if self.active() and epoch == self.lifecycle() and self.clock()-at < 5:
                    self.operations.append(('identity', track.id, result, sequence))
                self.faults.pop('identity', None)
            except Exception as exc:
                self.faults['identity'] = type(exc).__name__

    async def telemetry(self, host):
        """Passive subscription. No command, motor write, or SDK cache mutation."""
        from scipy.spatial.transform import Rotation
        from websockets.asyncio.client import connect
        while True:
            try:
                async with connect(f'ws://{host}:8000/ws/sdk', max_size=131072, max_queue=4) as ws:
                    head = joints = None
                    head_at = joints_at = -math.inf
                    while True:
                        message = json.loads(await asyncio.wait_for(ws.recv(), 1))
                        now = self.clock()
                        if message.get('type') == 'head_pose':
                            head, head_at = np.asarray(message['head_pose'], dtype=float), now
                        elif message.get('type') == 'joint_positions':
                            joints, joints_at = message, now
                        else:
                            continue
                        if head is None or joints is None or now-min(head_at,joints_at) > .1:
                            continue
                        rpy = Rotation.from_matrix(head[:3,:3]).as_euler('xyz', degrees=True)
                        body = math.degrees(joints['head_joint_positions'][0])
                        antennas = tuple(math.degrees(x) for x in joints['antennas_joint_positions'])
                        self.bodies.append(Body((*rpy, body, *antennas, *head[:3,3]), now))
                        self.faults.pop('telemetry', None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.faults['telemetry'] = type(exc).__name__
                await asyncio.sleep(1)
