#!/usr/bin/env python3
"""Real Python/Node handshake, isolation, crash recovery and loop timing. Offline."""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from loopy.coordination.coordination_protocol import decode, encode  # noqa: E402
from tests.test_loopy_host import rig, until  # noqa: E402


async def operator(path, command, **fields):
    reader, writer = await asyncio.open_unix_connection(path)
    try:
        writer.write(encode({'id': f'rehearsal-{command}', 'command': command, **fields}, envelope=False))
        await writer.drain()
        async with asyncio.timeout(3):
            size, = struct.unpack('!I', await reader.readexactly(4))
            return decode(await reader.readexactly(size), envelope=False)
    finally:
        writer.close()
        await writer.wait_closed()


async def periods(seconds=2, callback=None):
    values = []
    end = time.monotonic()+seconds
    previous = time.monotonic()
    while time.monotonic() < end:
        if callback is not None:
            callback()
        await asyncio.sleep(.02)
        now = time.monotonic()
        values.append((now-previous)*1000)
        previous = now
    return {'p95_ms': statistics.quantiles(values, n=20)[18], 'max_ms': max(values), 'samples': len(values)}


async def run():
    if not (ROOT / 'coordinator/dist/main.js').exists():
        raise RuntimeError('Build coordinator first: pnpm --dir coordinator build')
    baseline = await periods()
    with tempfile.TemporaryDirectory(prefix='loopy-coordination-') as directory:
        path = Path(directory)
        os.chmod(path, 0o700)
        async with rig(coordination_options={'mode': 'chord', 'path': path/'coord.sock',
                                            'database': path/'state.sqlite'}) as (host, _, motion, _):
            coord = host.coordination
            await until(lambda: coord.policy.healthy, timeout=12)
            first_pid = coord._process.pid
            first_generation = coord.policy.generation
            status = await operator(coord.console_path, 'status')
            assert status['ok'] and host.runtime.snapshot.state == 'asleep'
            # No motion.run or SDK exists in this test; attaching cannot wake.
            loaded = await periods(callback=lambda: coord.observe('user_text', utterance='synthetic', at=time.monotonic(),
                                                                    text='Synthetic rehearsal observation', provisional=True))
            assert coord._process.pid == first_pid and coord.policy.healthy
            coord._process.kill()  # This test owns the child, never a robot process.
            await coord._process.wait()
            await until(lambda: coord.policy.generation > first_generation and coord.policy.healthy, timeout=12)
            assert host.runtime.snapshot.state == 'asleep'
            assert coord._task is not None and not coord._task.done()
            result = await operator(coord.console_path, 'full_stop')
            assert result['ok'] and coord.stop_requested.is_set()
            final = {'baseline': baseline, 'coordinated': loaded,
                     'p95_delta_ms': loaded['p95_ms']-baseline['p95_ms'],
                     'no_new_100ms_stalls': loaded['max_ms'] < 100,
                     'handshake': True, 'read_only_attach': True, 'child_recovery': True,
                     'full_stop': True, 'robot_or_cloud_contact': False,
                     'physical_acceptance': False}
        assert not coord.path.exists()
        assert coord._process.returncode is not None
    return final


if __name__ == '__main__':
    print(json.dumps(asyncio.run(run()), indent=2))
