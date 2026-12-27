"""Local body trajectories; no SDK, network, torque or sound side effects."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Pose:
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    body: float = 0.0
    right: float = 0.0
    left: float = 0.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


class BodyState(StrEnum):
    AWAKE = "awake"
    WAKING = "waking"
    WINDING_DOWN = "winding_down"
    ASLEEP = "asleep"
    HELD = "held"


# SDK INIT/SLEEP constants, converted to our degree/metre representation.
# These are named trajectories, never additional permission for model offsets.
AWAKE = Pose(right=-9.998113525, left=9.998113525)
SLEEP = Pose(roll=-0.05474914, pitch=24.38697211, yaw=-0.25336384,
             right=-174.752127515, left=174.752127515, x=-0.021, y=0.001, z=-0.044)
BASELINES = MappingProxyType({"neutral": Pose(), "awake": AWAKE, "sleep": SLEEP})
FIELDS = tuple(Pose.__dataclass_fields__)


def wrong_wake_fold(current: Pose) -> tuple[str, ...]:
    """Reject the opposite folded half of a single-turn antenna's range.

    These angles are bounded joint positions, not interchangeable modulo 360.
    Right unfolds by increasing from -175; left by decreasing from +175.
    Near-upright positions and partial-wake reversals remain valid origins.
    """
    return tuple(name for name, wrong in (
        ("right", not -180 <= current.right <= 90),
        ("left", not -90 <= current.left < 180),
    ) if wrong)


@dataclass(frozen=True, slots=True)
class BodySnapshot:
    state: BodyState
    phase: str
    baseline: Pose
    generation: int


@dataclass(frozen=True, slots=True)
class _Segment:
    name: str
    target: Pose
    duration: float
    antenna_delay: float = 0.0


class Body:
    """Overrides the composer only during local lifecycle states.

    Completion means the commanded endpoint was reached. Telemetry/user checks
    establish physical arrival separately. A future local sleep-cue scheduler
    must retain sleep_generation and recheck permits_sleep before each output.
    """

    def __init__(self):
        self.state = BodyState.AWAKE
        self.phase = "awake"
        self.baseline = AWAKE
        self.before = None  # what it was at when it was last held, once it has been woken or laid down
        self.generation = 0
        self._segments: list[_Segment] = []
        self._start = AWAKE
        self._at = 0.0
        self._rates = {}

    @property
    def snapshot(self) -> BodySnapshot:
        return BodySnapshot(self.state, self.phase, self.baseline, self.generation)

    @property
    def sleep_generation(self) -> int | None:
        return self.generation if self.state == BodyState.ASLEEP else None

    def permits_sleep(self, generation: int | None) -> bool:
        return generation is not None and generation == self.sleep_generation

    def request(self, awake: bool, now: float, current: Pose, rates: dict) -> bool:
        if self.state in ((BodyState.AWAKE, BodyState.WAKING) if awake else
                          (BodyState.ASLEEP, BodyState.WINDING_DOWN)):
            return False
        if awake and wrong_wake_fold(current):
            return False
        self.generation += 1
        self._rates = rates
        self.state = BodyState.WAKING if awake else BodyState.WINDING_DOWN
        self.baseline = AWAKE if awake else SLEEP
        # Both ways start the same: the head straightens over the body where it stands
        # (every relative offset shrinks toward neutral together, which widens the gap to
        # the shell), then a turned body comes home with the head facing straight over it.
        # The body still waits until the head is straight, and tuck starts at home.
        # On wake, antennas begin unfolding just after lift starts, before the
        # upright head narrows their clearance against the shell (attended Oct 10).
        straight = [_Segment("lift" if awake else "center",
                             replace(AWAKE, yaw=current.body, body=current.body,
                                     right=AWAKE.right if awake else current.right,
                                     left=AWAKE.left if awake else current.left),
                             2.0 if awake else 1.2,
                             antenna_delay=0.2 if awake else 0.0)]
        if abs(current.body) > 1e-6:
            straight.append(_Segment("home", AWAKE if awake else replace(
                AWAKE, right=current.right, left=current.left), 1.2))
        if awake:
            self._segments = [*straight, _Segment("settle", AWAKE, 0.3)]
        else:
            # A sleep request can reverse a wake while the head is still low: that is the
            # same straightening, back up the tuck line. The head holds while the antennas
            # move to awake angles (0.8 s, the old 0.3 s visibly snapped), then tucks.
            self._segments = [*straight, _Segment("goodnight_hold", AWAKE, 0.8), _Segment("tuck", SLEEP, 2.5)]
        self._begin(now, current)
        return True

    def hold(self, current: Pose) -> None:
        if self.state != BodyState.HELD:
            self.before = self.state if self.generation else None  # a new one says it is awake, and nobody has woken it
        self.generation += 1
        self.state, self.phase = BodyState.HELD, "held"
        self.baseline = current
        self._segments.clear()

    def go_on(self) -> None:
        """Awake again from where it was held, without rising."""
        self.generation += 1
        self.state, self.phase, self.baseline = BodyState.AWAKE, "awake", AWAKE

    def _begin(self, now: float, current: Pose) -> None:
        self._at, self._start = now, current
        segment = self._segments[0]
        # Peak derivative of 10t^3 - 15t^4 + 6t^5 is 1.875.
        duration = max(segment.duration, *(1.875 * abs(
            getattr(segment.target, f) - getattr(current, f)) / self._rates[f]
            + (segment.antenna_delay if f in ("right", "left") else 0.0)
            for f in FIELDS))
        self._segments[0] = replace(segment, duration=duration)
        self.phase = segment.name

    def target(self, now: float, current: Pose) -> Pose | None:
        if self.state == BodyState.AWAKE:
            return None
        if not self._segments:
            return self.baseline
        segment = self._segments[0]
        progress = min(1.0, max(0.0, (now - self._at) / segment.duration))
        if progress == 1.0 and all(abs(getattr(current, f) - getattr(segment.target, f))
                                   < 1e-7 for f in FIELDS):
            self._segments.pop(0)
            if not self._segments:
                self.state = (BodyState.AWAKE if self.state == BodyState.WAKING
                              else BodyState.ASLEEP)
                self.phase = self.state.value
                return segment.target
            self._begin(now, current)
            return current
        weight = progress**3 * (10 - 15 * progress + 6 * progress**2)
        antenna_progress = min(1.0, max(0.0, (now - self._at - segment.antenna_delay)
                                       / (segment.duration - segment.antenna_delay)))
        antenna_weight = antenna_progress**3 * (10 - 15 * antenna_progress + 6 * antenna_progress**2)
        return Pose(*(getattr(self._start, f) + (
            antenna_weight if f in ("right", "left") else weight) * (
            getattr(segment.target, f) - getattr(self._start, f)) for f in FIELDS))
