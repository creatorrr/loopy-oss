"""Score complete windows in the accepted Linux environment on this Mac."""
from __future__ import annotations

import contextlib
import select
import subprocess
import sys
from pathlib import Path

import numpy as np

from loopy.behavior.wake import WINDOW, LivekitDetector
from loopy.paths import CHECKOUT_ROOT


class LocalWakeModel:
    """Fixed-size private pipe, called only from the wake executor."""
    def __init__(self, guest, model, manifest, evaluation):
        paths = [str(Path(p).resolve().relative_to(CHECKOUT_ROOT)) for p in (model, manifest)]
        self.command = ['orb', '-m', guest, 'env', 'PYTHONPATH=src', '.venv/bin/python', '-m',
                        'loopy.behavior.wake_worker', *paths, str(int(evaluation))]
        self.given_up = False
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=CHECKOUT_ROOT)
        if self.given_up:
            self.proc.kill()
        try:
            if self.read(10) != b'READY\n':
                raise RuntimeError('Local wake worker failed to start')
        except BaseException:
            self.close()
            raise

    def revive(self):
        """A new worker for one that died or answered too late, whose late answer would pass for the next one."""
        self.close(wait=0)
        self._start()

    def give_up(self):
        """From another thread, at the end of the app: nobody waits any longer for a worker that is being started."""
        self.given_up = True
        self.proc.kill()

    def read(self, timeout):
        if not select.select([self.proc.stdout], [], [], timeout)[0]:
            raise TimeoutError('Local wake worker timed out')
        return self.proc.stdout.readline(64)

    def predict(self, samples):
        if samples.shape != (WINDOW,):
            raise ValueError('Expected a full wake window')
        self.proc.stdin.write(samples.astype('<f4', copy=False).tobytes())
        self.proc.stdin.flush()
        if not (line := self.read(2)):
            raise EOFError('Local wake worker ended')
        return {'hey_loopy': float(line)}

    def close(self, wait=2):
        with contextlib.suppress(OSError):  # what was written last may still lie there, and nobody reads it any more
            self.proc.stdin.close()
        try:
            self.proc.wait(wait)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


def main():
    detector = LivekitDetector(sys.argv[1], sys.argv[2], evaluation=bool(int(sys.argv[3])))
    print('READY', flush=True)
    while data := sys.stdin.buffer.read(WINDOW * 4):
        if len(data) != WINDOW * 4:
            break
        scores = detector.model.predict(np.frombuffer(data, dtype='<f4'))
        score, = scores.values()
        print(float(score), flush=True)


if __name__ == '__main__':
    main()
