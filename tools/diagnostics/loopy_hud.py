#!/usr/bin/env python3
"""Local HUD preview, calibration template, and same-clip replay artifacts."""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from loopy.perception.hud import (  # noqa: E402
    Body,
    Detection,
    Direction,
    HudCalibration,
    calibration_template,
    render,
)
from loopy.perception.hud_tracks import BoxTracks  # noqa: E402


async def preview(socket, output):
    from loopy.operator.sidechannel import request
    async def ask(**fields):
        answer = await request(socket, {'id': uuid.uuid4().hex, 'command': 'hud_preview', **fields})
        if not answer.get('accepted'):
            raise RuntimeError(answer.get('reason', 'preview failed'))
        return answer
    for _ in range(3):
        info = await ask()
        data = bytearray()
        try:
            while len(data) < info['bytes']:
                chunk = await ask(frame=info['frame'], offset=len(data))
                part = base64.b64decode(chunk['jpeg_base64'], validate=True)
                if not part:
                    raise ValueError('Empty preview chunk')
                data.extend(part)
        except RuntimeError as exc:
            if str(exc) == 'preview_changed':
                continue
            raise
        output = output.with_suffix('.png' if info.get('mime_type') == 'image/png' else '.jpg')
        output.write_bytes(data)
        output.chmod(0o600)
        output.with_suffix('.txt').write_text(info['context'] + '\n')
        output.with_suffix('.txt').chmod(0o600)
        print(json.dumps({'frame': info['frame'], 'image': str(output)}))
        return
    raise RuntimeError('Preview changed during download; retry')


async def fetch_native(socket, after=0):
    """Download one pinned native frame; camera updates cannot tear its chunks."""
    from loopy.operator.sidechannel import request
    async def ask(**fields):
        return await request(socket, {'id': uuid.uuid4().hex, 'command': 'hud_capture', **fields})
    info = await ask(after=after)
    if not info.get('accepted'):
        if info.get('reason') in ('preview_busy', 'preview_unavailable'):
            return None
        raise RuntimeError(info.get('reason', 'Native preview failed'))
    if not 0 < info['bytes'] <= 1_000_000:
        raise ValueError('Invalid native preview size')
    data = bytearray()
    while len(data) < info['bytes']:
        answer = await ask(capture=info['capture'], offset=len(data))
        if not answer.get('accepted'):
            return None
        part = base64.b64decode(answer['jpeg_base64'], validate=True)
        if not part or len(data)+len(part) > info['bytes']:
            raise ValueError('Invalid native preview chunk')
        data.extend(part)
    return info, bytes(data)


async def record(socket, output, *, seconds=10., fps=15.):
    """Bounded, explicit local video export. Captures neither audio nor a second camera."""
    import cv2
    import numpy as np

    from loopy.operator.sidechannel import request
    if not math.isfinite(seconds) or not 1 <= seconds <= 30 or not math.isfinite(fps) or not 1 <= fps <= 15:
        raise ValueError('Use 1-30 seconds and 1-15 FPS')
    status = await request(socket, {'id': uuid.uuid4().hex, 'command': 'status'})
    if status.get('status', status).get('state') != 'engaged':
        raise RuntimeError('Loopy is asleep; wake it before recording a camera preview')
    started = time.monotonic()
    deadline = started + seconds
    frames = []
    after = 0
    shape = None
    with tempfile.TemporaryDirectory(prefix='loopy-hud-record-') as folder:
        root = Path(folder)
        while time.monotonic() < deadline and len(frames) <= math.ceil(seconds*fps):
            tick = time.monotonic()
            result = await fetch_native(socket, after)
            if result is not None:
                info, data = result
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError('Invalid native JPEG')
                if shape is not None and image.shape != shape:
                    raise ValueError('Camera resolution changed during recording')
                shape = image.shape
                path = root / f'{len(frames):04d}.jpg'
                path.write_bytes(data)
                after = info['frame']
                frames.append((path, info['at'], after))
            await asyncio.sleep(max(0, 1/fps - (time.monotonic()-tick)))
        if len(frames) < 2:
            raise RuntimeError('No moving camera sequence available; wake Loopy and retry')
        durations = [b[1]-a[1] for a,b in zip(frames, frames[1:], strict=False)]
        if any(d <= 0 for d in durations):
            raise ValueError('Camera timestamps did not advance')
        duration = sum(durations) + 1/fps
        listing = root / 'frames.txt'
        listing.write_text(''.join(f"file '{p}'\nduration {d:.9f}\n" for (p, _, _), d in
                                  zip(frames, durations+[1/fps], strict=True)) +
                           f"file '{frames[-1][0]}'\n")
        # Encode at 30 FPS while retaining capture-time gaps; no invented motion.
        movie = root / 'preview.mp4'
        command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                   '-i', str(listing), '-t', str(duration), '-r', '30', '-c:v', 'libx264', '-crf', '18',
                   '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(movie)]
        await asyncio.to_thread(subprocess.run, command, check=True, timeout=60, capture_output=True)
        output.write_bytes(movie.read_bytes())
        output.chmod(0o600)
    report = {'video': str(output), 'width': shape[1], 'height': shape[0],
              'unique_frames': len(frames), 'source_frames': [f[2] for f in frames],
              'duration_s': duration, 'capture_fps': (len(frames)-1)/sum(durations),
              'max_frame_gap_s': max(durations), 'requested_fps': fps, 'container_fps': 30,
              'timing': 'camera receipt timestamps; held frames preserve capture gaps', 'audio': False}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    output.with_suffix('.json').chmod(0o600)
    print(json.dumps(report))
    return report


def replay(video, events, calibration, output):
    """No cloud requests. Same pixels/timeline in every comparison arm.

    Optional JSONL rows key on source_frame (1-based); detections are normalized
    xyxy boxes. delayed detections also provide source_at/source_sequence. Body
    and direction records contain explicit local receipt times, never inferred
    motor completion. Identity cannot be invented by this replay.
    """
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from loopy.contracts.observations import ObservationHub
    from loopy.perception.perception import Perception

    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = {}
    if events:
        for line in events.read_text().splitlines():
            row = json.loads(line)
            rows[int(row['source_frame'])] = row
    cal = HudCalibration(**json.loads(calibration.read_text())) if calibration else HudCalibration()
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError('Cannot open replay video')
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not 0 < fps <= 240:
        raise ValueError('Invalid video rate')
    width, height = int(capture.get(3)), int(capture.get(4))
    size = (640, round(height*640/width))
    raw_writer = cv2.VideoWriter(str(output/'raw.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    hud_writer = cv2.VideoWriter(str(output/'hud.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not raw_writer.isOpened() or not hud_writer.isOpened():
        raise ValueError('Video encoder unavailable')
    hub = ObservationHub()
    perception = Perception(hub, SimpleNamespace(observation=None), calibration=cal)
    tracks = BoxTracks()
    samples = []
    count = 0
    try:
        with (output/'companion.jsonl').open('w') as stream:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                count += 1
                at = (count-1)/fps
                tracks.step(frame, at, count)
                row = rows.get(count, {})
                if 'detections' in row:
                    tracks.detections(tuple(Detection(**d) for d in row['detections']),
                        row.get('source_at', at), row.get('source_sequence', count), row.get('origin', 'fibo'))
                if 'body' in row:
                    perception.bodies.append(Body(**row['body']))
                if 'direction' in row:
                    perception.directions.append(Direction(**row['direction']))
                small = cv2.resize(frame, size)
                encoded = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY,75])[1].tobytes()
                raw = hub.publish_video(encoded, captured_at=at, source_sequence=count, source_size=(width,height))
                snapshot = perception._snapshot(raw, tracks.history)
                start = time.perf_counter()
                annotated = render(encoded, snapshot)
                samples.append((time.perf_counter()-start)*1000)
                raw_writer.write(cv2.imdecode(np.frombuffer(encoded, np.uint8),1))
                hud_writer.write(cv2.imdecode(np.frombuffer(annotated, np.uint8),1))
                stream.write(json.dumps({'source_frame':count, 'at':at, 'text':snapshot.summary()})+'\n')
    finally:
        capture.release()
        raw_writer.release()
        hud_writer.release()
    if not samples:
        raise ValueError('Empty replay')
    report = {'frames':count, 'fps':fps, 'source_sha256': hashlib.file_digest(video.open('rb'), 'sha256').hexdigest(),
              'calibration':asdict(cal), 'render_p50_ms':float(np.percentile(samples,50)),
              'render_p95_ms':float(np.percentile(samples,95)), 'render_under_50_ms':bool(np.percentile(samples,95)<50),
              'arms':{'raw':'raw.mp4', 'text':'raw.mp4 + companion.jsonl', 'hud':'hud.mp4',
                      'hybrid':'hud.mp4 + companion.jsonl'},
              'model_usefulness':'not_evaluated', 'physical_acceptance':'not_evaluated'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    calibration = sub.add_parser('calibration')
    calibration.add_argument('--hardware-id', default='configure-your-reachy')
    calibration.add_argument('--output', type=Path, required=True)
    view = sub.add_parser('preview')
    view.add_argument('--socket', type=Path, default=Path('/tmp/loopy-1000/control.sock'))
    view.add_argument('--output', type=Path, required=True)
    video = sub.add_parser('record', help='Native-resolution local HUD video from the existing camera reader')
    video.add_argument('--socket', type=Path, default=Path('/tmp/loopy-1000/control.sock'))
    video.add_argument('--seconds', type=float, default=10)
    video.add_argument('--fps', type=float, default=15)
    video.add_argument('--output', type=Path, required=True)
    clip = sub.add_parser('replay')
    clip.add_argument('video', type=Path)
    clip.add_argument('--events', type=Path)
    clip.add_argument('--calibration', type=Path)
    clip.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'calibration':
        args.output.write_text(json.dumps(calibration_template(args.hardware_id), indent=2)+'\n')
    elif args.command == 'preview':
        asyncio.run(preview(args.socket, args.output))
    elif args.command == 'record':
        asyncio.run(record(args.socket, args.output, seconds=args.seconds, fps=args.fps))
    else:
        replay(args.video, args.events, args.calibration, args.output)


if __name__ == '__main__':
    main()
