"""Bounded on-Pi face-detector comparison; no motor or physical audio commands.

Run from an isolated directory containing yunet.onnx, blaze_face.tflite,
portrait.jpg and a temporary localhost TLS certificate/key. Camera frames stay
in memory. Output contains timing/resource statistics, never images or audio.
"""

import argparse
import asyncio
import base64
import hashlib
import importlib.metadata
import json
import platform
import resource
import ssl
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
import cv2
import numpy as np
import psutil
import soxr
from aiohttp import web


def distribution(values):
    if not values:
        return None
    return {k: round(float(v), 3) for k, v in zip(
        ("mean", "p50", "p95", "p99", "max"),
        (np.mean(values), *np.percentile(values, [50, 95, 99]), max(values)), strict=True
    )}


def temperature():
    try:
        return int(Path('/sys/class/thermal/thermal_zone0/temp').read_text()) / 1000
    except OSError:
        return None


def throttled():
    try:
        return subprocess.check_output(['vcgencmd', 'get_throttled'], timeout=2, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


class Camera:
    def __init__(self):
        try:
            import gi
        except ModuleNotFoundError:
            # Reuse the installed Python-3.12 GI binding read-only. Append so
            # our isolated detector dependencies retain import precedence.
            sys.path.append('/venvs/mini_daemon/lib/python3.12/site-packages')
            import gi

        gi.require_version('Gst', '1.0')
        from gi.repository import Gst

        Gst.init(None)
        self.gst = Gst
        self.pipeline = Gst.parse_launch(
            'unixfdsrc socket-path=/tmp/reachymini_camera_socket ! '
            'queue max-size-buffers=1 leaky=downstream ! videoconvert ! videoscale ! '
            'video/x-raw,format=BGR,width=640,height=480 ! '
            'appsink name=frames max-buffers=1 drop=true sync=false'
        )
        self.sink = self.pipeline.get_by_name('frames')
        self.pipeline.set_state(Gst.State.PLAYING)
        self.frame = None
        self.at = 0.0
        self.count = 0

    def grab(self):
        sample = self.sink.emit('try-pull-sample', 100_000_000)
        if sample is not None:
            buffer = sample.get_buffer()
            ok, info = buffer.map(self.gst.MapFlags.READ)
            if ok:
                try:
                    self.frame = np.frombuffer(info.data, np.uint8).reshape(480, 640, 3).copy()
                    self.at = time.monotonic()
                    self.count += 1
                finally:
                    buffer.unmap(info)

    async def run(self):
        while True:
            await asyncio.to_thread(self.grab)
            if self.at and time.monotonic() - self.at > 3:
                raise RuntimeError('Camera stopped producing frames')

    def close(self):
        self.pipeline.set_state(self.gst.State.NULL)


class Detector:
    def __init__(self, kind, width, height):
        self.kind = kind
        self.size = (width, height)
        self.timestamp = 0
        if kind == 'none':
            self.model = None
        elif kind == 'yunet':
            self.model = cv2.FaceDetectorYN.create('yunet.onnx', '', self.size, 0.6, 0.3, 5000)
        else:
            import mediapipe as mp

            self.mp = mp
            self.model = mp.tasks.vision.FaceDetector.create_from_options(
                mp.tasks.vision.FaceDetectorOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path='blaze_face.tflite'),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    min_detection_confidence=0.6,
                )
            )

    def detect(self, frame):
        if self.kind == 'none':
            return 0.0, 0
        begin = time.perf_counter()
        resized = cv2.resize(frame, self.size)
        if self.kind == 'yunet':
            _, faces = self.model.detect(resized)
            count = 0 if faces is None else len(faces)
        else:
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            self.timestamp = max(self.timestamp + 1, int(time.monotonic() * 1000))
            count = len(self.model.detect_for_video(image, self.timestamp).detections)
        return (time.perf_counter() - begin) * 1000, count

    def close(self):
        if self.kind == 'mediapipe':
            self.model.close()


class AppLoad:
    """Synthetic TLS peers run on loopback: includes server CPU, no WAN jitter."""

    def __init__(self, memory_mib):
        self.memory = bytearray(memory_mib * 1024 * 1024)
        self.memory[::4096] = b'\x01' * (len(self.memory) // 4096)
        self.ws_rtt = []
        self.http_rtt = []
        self.audio_ticks = 0
        self.codec_buffers = 0
        self.deadlines = []
        self.tasks = []
        self.runner = None
        self.session = None
        self.pipeline = None

    async def start(self):
        async def websocket(request):
            ws = web.WebSocketResponse(compress=False)
            await ws.prepare(request)
            async for message in ws:
                await ws.send_str(message.data)
            return ws

        async def api(request):
            await request.json()
            await asyncio.sleep(0.1)
            return web.json_response({'text': 'synthetic ' * 6000})

        app = web.Application()
        app.router.add_get('/stream', websocket)
        app.router.add_post('/api', api)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_tls.load_cert_chain('bench-cert.pem', 'bench-key.pem')
        site = web.TCPSite(self.runner, '127.0.0.1', 0, ssl_context=server_tls)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        # Trust only our generated certificate; it names localhost.
        client_tls = ssl.create_default_context(cafile='bench-cert.pem')
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=client_tls),
            timeout=aiohttp.ClientTimeout(total=5),
        )
        self.base = f'https://localhost:{port}'

        from gi.repository import Gst

        self.gst = Gst
        self.pipeline = Gst.parse_launch(
            'appsrc name=pcm is-live=true format=time do-timestamp=true '
            'caps="audio/x-raw,format=F32LE,rate=24000,channels=1,layout=interleaved" ! '
            'queue max-size-time=100000000 max-size-bytes=0 max-size-buffers=0 ! '
            'audioconvert ! opusenc frame-size=20 ! opusdec ! '
            'fakesink name=decoded sync=false signal-handoffs=true'
        )
        self.appsrc = self.pipeline.get_by_name('pcm')
        self.pipeline.get_by_name('decoded').connect('handoff', self.decoded)
        self.pipeline.set_state(Gst.State.PLAYING)
        self.tasks = [asyncio.create_task(self.stream()) for _ in range(2)]
        self.tasks += [asyncio.create_task(self.api()), asyncio.create_task(self.audio())]

    def decoded(self, *_):
        self.codec_buffers += 1

    async def stream(self):
        payload = json.dumps({'type': 'audio', 'audio': base64.b64encode(bytes(960)).decode()})
        async with self.session.ws_connect(self.base + '/stream', compress=0) as ws:
            while True:
                start = time.monotonic()
                await ws.send_str(payload)
                message = await ws.receive_str()
                base64.b64decode(json.loads(message)['audio'])
                self.ws_rtt.append((time.monotonic() - start) * 1000)
                await asyncio.sleep(max(0, 0.02 - (time.monotonic() - start)))

    async def api(self):
        while True:
            start = time.monotonic()
            async with self.session.post(self.base + '/api', json={'context': 'test ' * 12000}) as response:
                response.raise_for_status()
                await response.json()
            self.http_rtt.append((time.monotonic() - start) * 1000)
            # Periodically touch retained memory and perform modest bookkeeping.
            self.memory[::4096] = b'\x02' * (len(self.memory) // 4096)
            await asyncio.sleep(max(0, 0.5 - (time.monotonic() - start)))

    async def audio(self):
        capture = soxr.ResampleStream(16000, 24000, 1, quality='LQ')
        playback = soxr.ResampleStream(24000, 16000, 1, quality='HQ')
        mono = (0.1 * np.sin(np.arange(480, dtype=np.float32) * 0.11)).astype(np.float32)
        deadline = time.monotonic()
        while True:
            now = time.monotonic()
            self.deadlines.append(max(0, now - deadline) * 1000)
            capture.resample_chunk(mono[:320])
            playback.resample_chunk(mono)
            buffer = self.gst.Buffer.new_wrapped(mono.tobytes())
            buffer.duration = 20_000_000
            if self.appsrc.emit('push-buffer', buffer) != self.gst.FlowReturn.OK:
                raise RuntimeError('Synthetic codec pipeline rejected input')
            self.audio_ticks += 1
            deadline += 0.02
            # Don't turn an overloaded producer into an unbounded catch-up loop.
            if now - deadline > 0.1:
                deadline = now + 0.02
            await asyncio.sleep(max(0, deadline - time.monotonic()))

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.pipeline:
            self.pipeline.set_state(self.gst.State.NULL)
        if self.session:
            await self.session.close()
        if self.runner:
            await self.runner.cleanup()
        self.memory = None


async def main(args):
    cv2.setNumThreads(args.threads)
    process = psutil.Process()
    camera = Camera()
    camera_task = asyncio.create_task(camera.run())
    load = None
    detector = None
    health_session = None
    samples, resources, ticker_late = [], [], []
    portrait = cv2.imread('portrait.jpg')
    if portrait is None:
        raise RuntimeError('Public face reference is missing')
    h, w = portrait.shape[:2]
    portrait = cv2.resize(portrait, (round(w * 440 / h), 440))
    reference = np.zeros((480, 640, 3), np.uint8)
    x = (640 - portrait.shape[1]) // 2
    reference[20:460, x:x + portrait.shape[1]] = portrait

    async def monitor():
        process.cpu_percent()
        psutil.cpu_percent()
        while True:
            await asyncio.sleep(1)
            resources.append({
                'elapsed_s': round(time.monotonic() - started, 2),
                'process_cpu_percent_one_core_100': process.cpu_percent(),
                'system_cpu_percent_all_cores': psutil.cpu_percent(),
                'rss_mib': process.memory_info().rss / 1048576,
                'threads': process.num_threads(),
                'available_mib': psutil.virtual_memory().available / 1048576,
                'temperature_c': temperature(),
            })
            async with health_session.get('http://127.0.0.1:8000/api/daemon/status') as response:
                state = await response.json()
            backend = state['backend_status']
            if state['hardware_id'] != 'configure-your-reachy' or not backend['ready'] or backend.get('error'):
                raise RuntimeError('Robot identity or daemon health changed')
            control = backend['control_loop_stats']
            resources[-1].update({
                'daemon_frequency_hz': control['mean_control_loop_frequency'],
                'daemon_max_interval_ms': control['max_control_loop_interval'] * 1000,
                'daemon_errors': control['nb_error'],
            })
            if resources[-1]['temperature_c'] and resources[-1]['temperature_c'] >= 78:
                raise RuntimeError('Benchmark stopped at 78C temperature ceiling')
            camera_task.result() if camera_task.done() else None
            for task in load.tasks if load else []:
                if task.done():
                    task.result()

    async def ticker():
        deadline = time.monotonic()
        while True:
            now = time.monotonic()
            ticker_late.append(max(0, now - deadline) * 1000)
            deadline = max(deadline + 0.02, now)
            await asyncio.sleep(max(0, deadline - time.monotonic()))

    tasks = []
    before = throttled()
    try:
        async with asyncio.timeout(10):
            while camera.frame is None:
                if camera_task.done():
                    camera_task.result()
                await asyncio.sleep(0.05)
        init_started = time.perf_counter()
        detector = Detector(args.detector, args.width, args.height)
        initialization_ms = (time.perf_counter() - init_started) * 1000
        for _ in range(10):
            await asyncio.to_thread(detector.detect, reference)
        if args.load:
            load = AppLoad(args.memory_mib)
            await load.start()
            await asyncio.sleep(2)
            load.ws_rtt.clear()
            load.http_rtt.clear()
            load.deadlines.clear()
            load.audio_ticks = 0
            load.codec_buffers = 0
        health_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2))
        started = time.monotonic()
        frames_before = camera.count
        tasks = [asyncio.create_task(monitor()), asyncio.create_task(ticker())]
        next_frame = started
        while time.monotonic() - started < args.seconds:
            for task in tasks:
                if task.done():
                    task.result()
            # Alternate 2s blocks to exercise face-present and real dark frames.
            source = 'public_portrait' if int((time.monotonic() - started) / 2) % 2 == 0 else 'live_camera'
            frame = reference if source == 'public_portrait' else camera.frame
            queue_start = time.monotonic()
            latency, count = await asyncio.to_thread(detector.detect, frame)
            samples.append({
                'source': source, 'detect_ms': latency,
                'await_ms': (time.monotonic() - queue_start) * 1000,
                'faces': count, 'brightness': float(np.mean(frame)),
            })
            next_frame += 1 / args.fps
            if time.monotonic() - next_frame > 1 / args.fps:
                next_frame = time.monotonic()
            await asyncio.sleep(max(0, next_frame - time.monotonic()))
        elapsed = time.monotonic() - started
        result = {
            'config': vars(args), 'platform': platform.platform(),
            'python': platform.python_version(), 'cpu_count': psutil.cpu_count(),
            'versions': {p: importlib.metadata.version(p) for p in ['opencv-contrib-python', 'mediapipe', 'numpy', 'soxr', 'aiohttp', 'psutil']},
            'initialization_ms': initialization_ms,
            'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            'model_sha256': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['yunet.onnx', 'blaze_face.tflite', 'portrait.jpg']},
            'elapsed_s': elapsed, 'achieved_detector_fps': len(samples) / elapsed,
            'camera_consumed_fps': (camera.count - frames_before) / elapsed,
            'event_loop_50hz_lateness_ms': distribution(ticker_late),
            'sources': {source: {
                'frames': len([s for s in samples if s['source'] == source]),
                'detect_ms': distribution([s['detect_ms'] for s in samples if s['source'] == source]),
                'await_ms': distribution([s['await_ms'] for s in samples if s['source'] == source]),
                'frames_with_face': sum(s['faces'] > 0 for s in samples if s['source'] == source),
                'mean_brightness': float(np.mean([s['brightness'] for s in samples if s['source'] == source])),
            } for source in ['public_portrait', 'live_camera']},
            'resources': resources, 'throttled_before': before, 'throttled_after': throttled(),
            'load': None if load is None else {
                'reserved_memory_mib': args.memory_mib,
                'websocket_echoes': len(load.ws_rtt), 'websocket_rtt_ms': distribution(load.ws_rtt),
                'http_requests': len(load.http_rtt), 'http_rtt_ms': distribution(load.http_rtt),
                'audio_frames': load.audio_ticks, 'audio_deadline_lateness_ms': distribution(load.deadlines),
                'decoded_opus_buffers': load.codec_buffers,
                'description': '2 local TLS websocket echo streams at 50Hz; 2 HTTPS JSON calls/s with 100ms simulated server delay; duplex soxr plus Opus encode/decode; resident memory; camera IPC. Loopback server CPU included; no WAN, real APIs, AEC or physical audio devices.',
            },
        }
        Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: result[k] for k in ['config', 'achieved_detector_fps', 'sources', 'event_loop_50hz_lateness_ms', 'throttled_after']}), flush=True)
    finally:
        for task in tasks + [camera_task]:
            task.cancel()
        await asyncio.gather(*tasks, camera_task, return_exceptions=True)
        if load:
            await load.close()
        if health_session:
            await health_session.close()
        if detector:
            detector.close()
        camera.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detector', choices=['none', 'yunet', 'mediapipe'], required=True)
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=240)
    parser.add_argument('--threads', type=int, choices=[1, 2], default=2)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--fps', type=float, default=15)
    parser.add_argument('--load', action='store_true')
    parser.add_argument('--memory-mib', type=int, default=256)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not 0 < args.seconds <= 120 or not 0 < args.fps <= 120 or not 0 <= args.memory_mib <= 512:
        parser.error('Bounded scan requires 0<seconds<=120, 0<fps<=120 and 0<=memory-mib<=512')
    asyncio.run(main(args))
