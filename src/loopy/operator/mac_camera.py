"""Optional local side view of the robot for the owner's desk arrangement."""
from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from loopy.paths import CHECKOUT_ROOT


@asynccontextmanager
async def side_view(folder):
    """Use a Terminal-owned capture process for macOS camera consent from OrbStack."""
    camera = folder / 'partner-camera'
    camera.mkdir(mode=0o700)
    launcher = camera / 'record.command'
    settings = [f'{k}={os.environ[k]}' for k in ('PYTHONPATH', 'GI_TYPELIB_PATH') if k in os.environ]
    cmd = shlex.join(['env', *settings, sys.executable, '-m', 'loopy.operator.mac_camera',
                      str(camera), str(os.getpid())])
    launcher.write_text(
        '#!/bin/bash\nset -eu\numask 077\n'
        'echo "Loopy is recording a cropped side view on the built-in Mac camera."\n'
        f'cd {shlex.quote(str(CHECKOUT_ROOT))}\n'
        f'exec {cmd} >{shlex.quote(str(camera / "camera.log"))} 2>&1\n')
    launcher.chmod(0o700)
    try:
        subprocess.run(['/usr/bin/open', '-g', '-a', 'Terminal', str(launcher)], check=True, timeout=5)
        for _ in range(200):
            if (camera / '000000.jpg').exists():
                break
            if (camera / 'done').exists():
                raise RuntimeError(f'Camera failed. Inspect {camera / "camera.log"}')
            await asyncio.sleep(.1)
        else:
            raise RuntimeError('Mac camera did not start. Check Terminal camera access.')
        yield
    finally:
        (camera / 'stop').touch()
        for _ in range(50):
            if (camera / 'done').exists():
                break
            await asyncio.sleep(.1)
        launcher.unlink(missing_ok=True)


def capture(camera: Path, parent: int):
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst

    Gst.init(None)
    monitor = Gst.DeviceMonitor.new()
    monitor.add_filter('Video/Source', None)
    devices = [d for d in monitor.get_devices() if d.get_display_name() == 'MacBook Pro Camera']
    if len(devices) != 1:
        raise RuntimeError('Expected one built-in MacBook Pro Camera')
    source = devices[0].create_element('builtin')
    # Keep only the center strip around Loopy. No audio, no remote sink.
    pipe = Gst.parse_launch(
        'capsfilter name=size caps="video/x-raw,width=1280,height=720" ! '
        'videorate drop-only=true max-rate=15 ! videocrop left=480 right=430 top=140 bottom=30 ! '
        'videoconvert ! jpegenc quality=86 ! appsink name=frames max-buffers=2 drop=true sync=false')
    pipe.add(source)
    if not source.link(pipe.get_by_name('size')):
        raise RuntimeError('Could not connect built-in camera')
    sink = pipe.get_by_name('frames')
    # A cold Play startup, up to seven minutes of conversation, then End.
    deadline = time.monotonic() + 780
    count = 0
    try:
        pipe.set_state(Gst.State.PLAYING)
        with (camera / 'frames.jsonl').open('x') as log:
            while time.monotonic() < deadline and not (camera / 'stop').exists():
                os.kill(parent, 0)
                sample = sink.emit('try-pull-sample', Gst.SECOND // 2)
                if sample is None:
                    error = pipe.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                    if error:
                        raise RuntimeError('Camera stopped. Check access and availability.')
                    continue
                buf = sample.get_buffer()
                name = f'{count:06d}.jpg'
                entry = {'t': time.monotonic(), 'pts_ns': buf.pts, 'file': name}
                (camera / name).write_bytes(buf.extract_dup(0, buf.get_size()))
                print(json.dumps(entry), file=log, flush=True)
                count += 1
    finally:
        pipe.set_state(Gst.State.NULL)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    try:
        capture(folder, int(sys.argv[2]))
    finally:
        (folder / 'done').touch()
