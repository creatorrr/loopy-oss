"""Native Mac test partner. Never change system input, output or volume."""
from __future__ import annotations

import ctypes as ct
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

RATE = 24000


def builtin_devices():
    """Resolve AudioDeviceIDs by transport and stream direction, never by default."""
    audio = ct.CDLL('/System/Library/Frameworks/CoreAudio.framework/CoreAudio')
    uint = ct.c_uint32

    def code(text):
        return int.from_bytes(text.encode('ascii'), 'big')

    def values(device, key, scope='glob'):
        address = (uint * 3)(code(key), code(scope), 0)
        size = uint()
        if audio.AudioObjectGetPropertyDataSize(device, address, 0, None, ct.byref(size)):
            return ()
        data = (uint * (size.value // 4))()
        if audio.AudioObjectGetPropertyData(device, address, 0, None, ct.byref(size), data):
            return ()
        return tuple(data)

    devices = [d for d in values(1, 'dev#') if values(d, 'tran') == (code('bltn'),)]
    result = []
    for scope in ('inpt', 'outp'):
        matches = [d for d in devices if values(d, 'stm#', scope)]
        if len(matches) != 1:
            raise RuntimeError(f'Expected one built-in {scope} device, found {len(matches)}')
        result.append(matches[0])
    return tuple(result)


def synthesize(words, *, retry=False):
    import soundfile as sf
    from scipy.signal import resample_poly

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'prompt.aiff'
        # Two independently scored pronunciations. Keep the actual test phrase
        # the same and change only the Mac voice on a retry.
        voice = 'Reed (English (US))' if retry else 'Daniel'
        args = ['-v', voice, '-r', '166'] if words == 'Hey Loopy!' else ['-r', '150']
        subprocess.run(['/usr/bin/say', *args, '-o', str(path), '--', words], check=True, timeout=12)
        audio, rate = sf.read(path, always_2d=True)
    return resample_poly(audio.mean(axis=1), RATE, rate).clip(-1, 1).astype('<f4')


class MacAudio:
    def __init__(self):
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        Gst.init(None)
        self.gst = Gst
        self.mic, self.speaker = builtin_devices()
        self.chunks = []
        self.ready = threading.Event()
        self.caps = f'audio/x-raw,format=F32LE,channels=1,rate={RATE},layout=interleaved'
        self.pipe = Gst.parse_launch(
            f'osxaudiosrc device={self.mic} ! audioconvert ! audioresample ! audio/x-raw,format=F32LE,rate={RATE},layout=interleaved ! '
            'appsink name=capture emit-signals=true sync=false')
        self.pipe.get_by_name('capture').connect('new-sample', self._sample)

    def _sample(self, sink):
        sample = sink.emit('pull-sample')
        # The built-in array can advertise three unpositioned channels, which
        # GStreamer cannot downmix automatically. Select one physical capsule.
        channels = sample.get_caps().get_structure(0).get_value('channels')
        buf = sample.get_buffer()
        self.chunks.append(np.frombuffer(buf.extract_dup(0, buf.get_size()), dtype='<f4')[::channels].copy())
        self.ready.set()
        return self.gst.FlowReturn.OK

    def __enter__(self):
        self.pipe.set_state(self.gst.State.PLAYING)
        if not self.ready.wait(5):
            self.close()
            raise RuntimeError('No built-in microphone samples. Check macOS microphone permission')
        return self

    def play(self, pcm):
        gst = self.gst
        pipe = gst.parse_launch(
            f'appsrc name=prompt format=time caps="{self.caps}" ! audioconvert ! audioresample ! '
            f'osxaudiosink device={self.speaker}')
        try:
            pipe.set_state(gst.State.PLAYING)
            source = pipe.get_by_name('prompt')
            buf = gst.Buffer.new_wrapped(pcm.tobytes())
            buf.pts = 0
            buf.duration = len(pcm) * gst.SECOND // RATE
            source.emit('push-buffer', buf)
            source.emit('end-of-stream')
            msg = pipe.get_bus().timed_pop_filtered(buf.duration + 4 * gst.SECOND,
                                                     gst.MessageType.ERROR | gst.MessageType.EOS)
            if msg is None or msg.type != gst.MessageType.EOS:
                raise RuntimeError('Built-in speaker playback failed')
        finally:
            pipe.set_state(gst.State.NULL)

    def close(self):
        self.pipe.set_state(self.gst.State.NULL)

    def __exit__(self, *args):
        self.close()
