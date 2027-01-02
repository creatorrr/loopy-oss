"""How Loopy's body is doing, for whoever asks her: what the app knows of it anyway, in plain words, and no more than that.

    body = OwnBody(host.status, health.get, lambda: host.runtime.woke_at)
    await body.run("own_body", dict(about="warmth"))

She can't read her battery: Reachy Mini shows it as a light and tells no program. So she says that, instead of making up a number.
"""

from __future__ import annotations

import asyncio
import time

from loopy.contracts.wall import wall

READS_S = .8  # so long her body may take to say how warm it is
QUICK_MS, SLOW_MS = 60, 250  # there and back over the air
HZ = 50.  # how often her motors want to hear something
LATE = 3  # so often in a visit is nothing
TELL = "‘I’ is you: this is your own body. Say what answers them, short and dry, in your words. A number only if they want one."
NO_BATTERY = "I can't feel my battery, or whether I'm plugged in. There's a small light for it on me: green, orange, and red when I need charging."
ABOUT = "everything", "battery", "warmth", "wifi", "motors", "senses", "hat", "awake"  # what she can be asked for. All of it would not fit into one word to her


class OwnBody:
    era = 0  # nothing of this can be forgotten

    def __init__(self, status, read=None, woke=lambda: None, *, clock=time.monotonic, today=wall):
        self.status, self.read, self.woke, self.clock, self.today = status, read, woke, clock, today

    async def run(self, name, args):
        about = args.get("about", "everything")
        asks = dict(warmth="/api/state/imu", wifi="/api/state/imu", motors="/api/daemon/status").get(about)
        found, way = await self._ask(asks) if asks else (None, None)
        return dict(status="found", text=" ".join(getattr(self, f"_{about}")(self.status(), found if isinstance(found, dict) else {}, way)), tell=TELL)

    async def _ask(self, path):
        """What her body answers and in how many milliseconds, or nothing."""
        if self.read is None:
            return None, None
        began = self.clock()
        try:
            found = await asyncio.wait_for(asyncio.to_thread(self.read, path), READS_S)
        except Exception:  # it says so in the way it has: nothing comes
            return None, None
        return found, 1000 * (self.clock() - began)

    # Each gives plain sentences, as she would say them.

    def _everything(self, status, found, way):
        lost = _of(status, "motion_recovery", "faults")
        return [*(self._wrong(status) or ["Nothing hurts and everything answers."]), *self._awake(status, found, way), *([_lost(lost)] if lost else [])]

    def _battery(self, status, found, way):
        return [NO_BATTERY]

    def _warmth(self, status, found, way):
        degrees = found.get("temperature")
        if not isinstance(degrees, int | float) or not 0 < degrees < 100:
            return ["I can't feel how warm I am just now."]
        return [f"It's {round(degrees)} degrees Celsius inside me."]

    def _wifi(self, status, found, way):
        lost = _of(status, "motion_recovery", "faults")
        here = [_lost(lost)] if lost is not None else []
        if way is None:
            return [*here, "I can't tell how quick it is just now."]
        return [*here, f"A word to my body and back takes {max(1, round(way))} thousandths of a second just now, which is {'quick' if way < QUICK_MS else 'slow, and I feel it' if way > SLOW_MS else 'all right'}."]

    def _motors(self, status, found, way):
        late, pace = _of(status, "body_orders", "late") or 0, _of(found, "backend_status", "control_loop_stats", "mean_control_loop_frequency")
        out = ["My body isn't listening to me just now."] * bool(_of(status, "motion_fault") or _of(status, "health_fault") or _of(status, "local_fault"))
        out += [f"My movements came late {late} times so far, because the computer was busy."] * (late > LATE)
        if isinstance(pace, int | float) and pace > 0:
            out.append("My motors keep their pace." if pace > .9 * HZ else f"My motors are sluggish: {round(pace)} beats a second where it should be {round(HZ)}.")
        return out or ["I can't feel my motors just now."]

    def _senses(self, status, found, way):
        return ["I can't see: my camera has stopped." if _of(status, "camera_fault") else "I see well enough.",
                "I hardly hear anything: no sound is coming in." if _of(status, "robot_link", "microphone") not in (None, "fresh") else "I hear everything."]

    def _hat(self, status, found, way):
        if _of(status, "hat") is None:
            return ["I can't feel whether I've got a hat on."]
        left = _of(status, "hat", "battery")
        return [dict(on="I've got a hat on.", off="I've got no hat on.").get(_of(status, "hat", "state"), "I can't tell whether I've got a hat on."),
                *([f"The little sensor in it has {left} percent left."] if left is not None else [])]

    def _awake(self, status, found, way):
        woke = self.woke()
        return [f"I've been awake for {_span((self.today() - woke).total_seconds())}."] if woke is not None else []

    def _wrong(self, status):
        seen, heard = self._senses(status, {}, None)
        moves = self._motors(status, {}, None)
        return [said for said in (*moves, seen, heard) if said not in ("I see well enough.", "I hear everything.", "I can't feel my motors just now.")]


def _of(found, *path):
    for key in path:
        found = found.get(key) if isinstance(found, dict) else None
    return found


def _lost(times):
    return "I haven't lost my body to the Wi-Fi once." if not times else f"The Wi-Fi has taken my body {'once' if times == 1 else f'{times} times'} so far."


def _span(seconds):
    minutes = max(0, int(seconds // 60))
    hours, rest = divmod(minutes, 60)
    said = [f"{hours} hour{'s' * (hours != 1)}"] * bool(hours) + [f"{rest} minute{'s' * (rest != 1)}"] * bool(rest)
    return " and ".join(said) or "less than a minute"
