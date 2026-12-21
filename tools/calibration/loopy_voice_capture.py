#!/usr/bin/env python3
"""Capture an attended enrollment clip from the existing recorder, never a second mic."""
from __future__ import annotations

import argparse
import json
import struct
import time
import wave
from pathlib import Path


def read_pcm(path, offset, samples):
    # Recorder's WAV header length is only finalized on close. Locate the data
    # chunk independently of that length; sample offsets come from its sidecar.
    with path.open('rb') as f:
        header = f.read(12)
        if len(header) != 12 or header[:4] != b'RIFF' or header[8:] != b'WAVE':
            raise ValueError('Expected recorder WAV')
        valid_format = False
        for _ in range(16):
            chunk, size = struct.unpack('<4sI', f.read(8))
            if chunk == b'fmt ':
                fmt = f.read(size)
                valid_format = struct.unpack('<HHIIHH', fmt[:16]) == (1, 1, 16000, 32000, 2, 16)
                if size % 2:
                    f.read(1)
            elif chunk == b'data':
                if not valid_format:
                    raise ValueError('Expected 16 kHz mono PCM16 recorder data')
                f.seek(offset*2, 1)
                pcm = f.read(samples*2)
                if len(pcm) != samples*2:
                    raise EOFError('Recorder data not flushed')
                return pcm
            else:
                f.seek(size + size % 2, 1)
    raise ValueError('Missing WAV data chunk')


class ContinuousClip:
    """Restart after lost continuity; never join audio across missing frames."""
    def __init__(self):
        self.frames, self.data, self.restarts = [], bytearray(), 0

    def add(self, row, pcm):
        previous = self.frames[-1] if self.frames else None
        if previous and (row['sequence'] != previous['sequence']+1 or
                row['file'] != previous['file'] or
                row['offset'] != previous['offset']+previous['samples'] or
                abs(row['captured_at']-previous['captured_at']-previous['samples']/16000) > .08):
            self.frames.clear()
            self.data.clear()
            self.restarts += 1
        self.frames.append(row)
        self.data.extend(pcm)


def capture(session, output, seconds, delay):
    started = time.monotonic() + delay
    clip = ContinuousClip()
    with (session / 'mic_16k.jsonl').open() as index:
        index.seek(0, 2)
        print(json.dumps({'state': 'ready', 'starts_in_seconds': delay, 'capture_seconds': seconds}), flush=True)
        while time.monotonic() < started+seconds+15:
            position = index.tell()
            line = index.readline()
            if not line.endswith('\n'):
                index.seek(position)
                time.sleep(.05)
                continue
            row = json.loads(line)
            if row['captured_at'] < started:
                continue
            audio_path = (session / row['file']).resolve()
            if not audio_path.is_relative_to(session.resolve()):
                raise ValueError('Invalid recorder path')
            try:
                pcm = read_pcm(audio_path, row['offset'], row['samples'])
            except EOFError:
                index.seek(position)
                time.sleep(.05)
                continue
            restarts = clip.restarts
            clip.add(row, pcm)
            if clip.restarts != restarts:
                print(json.dumps({'state': 'retrying_clean_segment', 'restarts': clip.restarts}), flush=True)
            if len(clip.data) >= round(seconds*32000):
                break
        else:
            raise TimeoutError('Recorder did not provide a complete enrollment clip')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as raw:
        with wave.open(raw, 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            wav.writeframes(bytes(clip.data[:round(seconds*32000)]))
    output.chmod(0o600)
    output.with_suffix('.json').write_text(json.dumps({'source_session': str(session),
        'first_frame': clip.frames[0], 'last_frame': clip.frames[-1], 'seconds': seconds,
        'discarded_discontinuous_segments': clip.restarts,
        'condition': 'attended enrollment; operator must confirm single speaker'}, indent=2)+'\n')
    output.with_suffix('.json').chmod(0o600)
    print(json.dumps({'state': 'captured', 'path': str(output), 'seconds': seconds}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=12)
    parser.add_argument('--delay', type=float, default=3)
    args = parser.parse_args()
    if not 9 <= args.seconds <= 30 or not 0 <= args.delay <= 30:
        parser.error('Use 9–30 seconds and 0–30 seconds of setup delay')
    capture(args.session, args.output, args.seconds, args.delay)


if __name__ == '__main__':
    main()
