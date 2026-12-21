"""Bounded, reusable read-only HTTP connection to the robot daemon."""

import http.client
import json
import threading
import urllib.error


def verify_mockup(status):
    """Require the v1.11 mockup backend on both the HTTP and SDK connections."""
    if status.get("mockup_sim_enabled") is not True or status.get("simulation_enabled") is not False:
        raise RuntimeError("Simulator mode requires reachy-mini-daemon --mockup-sim")


class RobotHealth:
    def __init__(self, host):
        self.host = host
        self.connection = http.client.HTTPConnection(host, 8000, timeout=2)
        self.lock = threading.Lock()
        self.closed = False

    def get(self, path):
        # A timed-out asyncio caller may leave its bounded worker finishing.
        if not self.lock.acquire(timeout=2):
            raise TimeoutError("Previous robot health request is still finishing")
        try:
            if self.closed:
                raise RuntimeError("Robot health connection is closed")
            try:
                self.connection.request("GET", path)
                response = self.connection.getresponse()
                body = response.read()
                if response.status != 200:
                    raise urllib.error.HTTPError(
                        f"http://{self.host}:8000{path}",
                        response.status,
                        response.reason,
                        response.headers,
                        None,
                    )
                return json.loads(body)
            except urllib.error.HTTPError:
                raise
            except (OSError, http.client.RemoteDisconnected) as exc:
                self.connection.close()
                raise urllib.error.URLError(exc) from exc
            except Exception:
                self.connection.close()
                raise
        finally:
            self.lock.release()

    def reset_connection(self):
        """Start the next GET fresh after an intentionally idle startup phase."""
        if not self.lock.acquire(timeout=2):
            raise TimeoutError("Previous robot health request is still finishing")
        try:
            if self.closed:
                raise RuntimeError("Robot health connection is closed")
            self.connection.close()
        finally:
            self.lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with self.lock:
            self.closed = True
            self.connection.close()
