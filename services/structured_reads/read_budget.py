"""Cooperative lifetime for one local read; never reuse a busy model slot."""
from __future__ import annotations

import threading
import time


class ReadExpired(Exception):
    pass


class ReadBudget:
    def __init__(self, seconds: float):
        self.deadline = time.monotonic() + seconds
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()

    def check(self):
        if self.cancelled.is_set() or time.monotonic() >= self.deadline:
            raise ReadExpired('Read cancelled or deadline expired')
