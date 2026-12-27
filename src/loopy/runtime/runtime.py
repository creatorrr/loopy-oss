"""Local session ownership and cancellation, independent of providers and hardware.

All commands run on one asyncio loop. Adapters own their transports; the existing
motion loop remains the only motor writer. See research/runtime-supervisor.md.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from loopy.contracts.wall import wall


class State(StrEnum):
    ASLEEP = "asleep"
    OPENING = "opening"
    ENGAGED = "engaged"
    CLOSING = "closing"
    FAULT = "fault"


class Attention(StrEnum):
    QUIET = "quiet"
    LISTENING = "listening"
    RESPONDING = "responding"


class Source(StrEnum):
    PRIMARY = "primary"
    BACKGROUND = "background"
    LOCAL_BEHAVIOR = "local_behavior"
    EMBODIED = "embodied"  # Robotics ER; motion only, never preempts PRIMARY


class Channel(StrEnum):
    SPEECH = "speech"
    MOTION = "motion"
    SOUND = "sound"


@dataclass(frozen=True, slots=True)
class Scope:
    epoch: int
    revision: int


@dataclass(frozen=True, slots=True)
class Receipt:
    accepted: bool
    reason: str
    scope: Scope


@dataclass(slots=True)
class _Replacement:
    result: asyncio.Future[Receipt]
    deadline: float


@dataclass(frozen=True, slots=True)
class Effect:
    """A semantic proposal, not audio PCM or a raw SDK target."""

    id: str
    scope: Scope
    source: Source
    channel: Channel
    value: str
    expires_at: float
    start_before: float | None = None  # admission deadline, not performance lifetime


@dataclass(frozen=True, slots=True)
class Snapshot:
    state: State
    scope: Scope
    desired_awake: bool
    attention: Attention
    speech_owner: Source | None
    queued_effects: int
    resources_closed: bool
    fault: str | None
    primary_fault: str | None = None


class Provider(Protocol):
    """Create synchronously without I/O; retain the handle even if open fails.

    open returns only when ready. run supervises provider I/O until cancellation
    or failure. close is idempotent, may race open/run, and confirms all owned
    cloud resources are closed. The supervisor closes again after a late open.
    Adapters must not write to speakers/motors outside the scoped output gate.
    """

    async def open(self) -> None: ...

    async def run(self) -> None: ...

    async def close(self) -> None: ...


def _positive(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _ident(value: str) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 256


class Supervisor:
    def __init__(
        self,
        factory: Callable[[], Provider],
        *,
        open_timeout: float = 20,
        close_timeout: float = 5,
        max_effects: int = 8,
        max_request_ids: int = 1024,
        initial_epoch: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not all(_positive(v) for v in (open_timeout, close_timeout)):
            raise ValueError("Lifecycle timeouts must be finite and positive")
        if any(type(v) is not int or v < 1 for v in (max_effects, max_request_ids)):
            raise ValueError("Queue and deduplication limits must be positive integers")
        if type(initial_epoch) is not int or initial_epoch < 0:
            raise ValueError("Initial epoch must be a nonnegative integer")
        self._factory, self._clock = factory, clock
        self._open_timeout, self._close_timeout = open_timeout, close_timeout
        self._max_effects = max_effects
        self._max_request_ids = max_request_ids
        self._state = State.ASLEEP
        self._scope = Scope(initial_epoch, 0)
        self._desired_awake = False
        self._attention = Attention.QUIET
        self._fault: str | None = None
        self._primary_fault: str | None = None
        self._provider: Provider | None = None
        self._cycle: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._changed = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._disposed = False
        self._effects: deque[Effect] = deque()
        # Conversation IDs reset on interruption; capacity refusal never evicts
        # a replay tombstone.
        self._seen: set[str] = set()
        self._revoked: set[str] = set()
        self._claimed: set[str] = set()
        self._admitted: dict[str, Effect] = {}
        self._output_revoker: Callable[[], None] | None = None
        self._effect_revoker: Callable[[str], None] | None = None
        self._output_stamp = (self._scope, False)
        self._replacement: _Replacement | None = None
        self._replacement_ready = asyncio.Event()
        self._replacing = False
        self._closing_task: asyncio.Task[bool] | None = None

    def bind_output_revoker(self, revoke: Callable[[], None]) -> None:
        """Attach one synchronous, nonblocking consumer invalidation barrier."""
        if self._output_revoker is not None:
            raise RuntimeError("Output revocation already has an owner")
        self._output_revoker = revoke

    def bind_effect_revoker(self, revoke: Callable[[str], None]) -> None:
        """Attach one barrier for selective cancellation, without changing scope.

        Receives an effect ID. The consumer must recheck all its active leases.
        """
        if self._effect_revoker is not None:
            raise RuntimeError("Effect revocation already has an owner")
        self._effect_revoker = revoke

    @property
    def snapshot(self) -> Snapshot:
        return Snapshot(
            self._state, self._scope, self._desired_awake, self._attention,
            Source.PRIMARY if self._state == State.ENGAGED and not self._replacing else None,
            len(self._effects), self._provider is None, self._fault, self._primary_fault,
        )

    @property
    def replacing(self) -> bool:
        """The provider owner is changing while local capture/body loops continue."""
        return self._replacing

    def _finish_replacement(self, accepted: bool, reason: str) -> None:
        self._replacing = False
        if self._replacement is not None and not self._replacement.result.done():
            self._replacement.result.set_result(self._receipt(accepted, reason))

    async def replace_provider(self, *, timeout: float = 8.0) -> Receipt:
        """Replace a drained provider without sleeping or reopening local media.

        The caller owns input buffering and checks the semantic idle boundary.
        This owner fences output immediately and retains failed/slow transports
        until their real close barrier completes. Cancelling the caller closes
        the session; it cannot leave an unobserved replacement becoming active.
        """
        loop = self._on_loop()
        if not _positive(timeout):
            raise ValueError('Replacement timeout must be finite and positive')
        if self._disposed or self._state != State.ENGAGED or not self._desired_awake:
            return self._receipt(False, 'not_engaged')
        if self._replacement is not None:
            return self._receipt(False, 'replacement_pending')
        request = _Replacement(loop.create_future(), loop.time() + timeout)
        self._replacement = request
        self._replacing = True
        self._invalidate()
        self._scope = Scope(self._scope.epoch + 1, 0)
        self._publish()
        if self._state == State.FAULT:
            self._finish_replacement(False, self._fault or 'output_revocation_failed')
        self._replacement_ready.set()

        async def expire():
            await asyncio.sleep(max(0, request.deadline - loop.time()))
            if self._replacement is request and not request.result.done():
                self._fail('replacement_timeout')

        timer = asyncio.create_task(expire(), name='provider-replacement-deadline')
        try:
            return await asyncio.shield(request.result)
        except asyncio.CancelledError:
            if self._replacement is request and not request.result.done():
                self._fail('replacement_cancelled')
            raise
        finally:
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)

    def _on_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is not None and loop is not self._loop:
            raise RuntimeError("A supervisor belongs to exactly one asyncio loop")
        self._loop = loop
        return loop

    def _publish(self) -> None:
        stamp = (self._scope, self._state == State.ENGAGED)
        old = self._output_stamp
        self._output_stamp = stamp
        if self._output_revoker and (stamp[0] != old[0] or old[1] and not stamp[1]):
            try:
                self._output_revoker()
            except (Exception, asyncio.CancelledError) as exc:
                # A broken local flush/hold barrier must close cloud work rather
                # than lose the state notification or recursively retry itself.
                self._invalidate()
                self._desired_awake = False
                self._state = State.FAULT
                self._fault = f"output_revocation_failed:{type(exc).__name__}"
                if self._primary_fault is None:
                    self._primary_fault = self._fault
                self._stop.set()
                self._output_stamp = (self._scope, False)
        previous, self._changed = self._changed, asyncio.Event()
        previous.set()

    def _receipt(self, accepted: bool, reason: str) -> Receipt:
        return Receipt(accepted, reason, self._scope)

    async def wait_for(
        self, predicate: Callable[[Snapshot], bool], *, timeout: float = 5,
    ) -> Snapshot:
        """Observe state without owning/cancelling the lifecycle task."""
        self._on_loop()
        async with asyncio.timeout(timeout):
            while True:
                changed = self._changed
                snapshot = self.snapshot
                if predicate(snapshot):
                    return snapshot
                await changed.wait()

    def wake(self) -> Receipt:
        self._on_loop()
        if self._disposed:
            return self._receipt(False, "supervisor_closed")
        if self._state in (State.OPENING, State.ENGAGED):
            return self._receipt(True, "already_awake")
        if self._cycle is not None and not self._cycle.done():
            return self._receipt(False, "cleanup_pending")
        if not self.snapshot.resources_closed:
            return self._receipt(False, "closure_unconfirmed")
        self._scope = Scope(self._scope.epoch + 1, 0)
        if self._state == State.ASLEEP:
            self.woke_at = wall()  # a connection made again finds her still awake
        self._fault = None
        self._primary_fault = None
        self._desired_awake = True
        self._state = State.OPENING
        self._stop = asyncio.Event()
        try:
            self._provider = self._factory()
            if self._provider is None:
                raise TypeError("Provider factory must return a retained handle")
        except Exception as exc:
            self._fail(f"factory_failed:{type(exc).__name__}")
            return self._receipt(False, "factory_failed")
        self._cycle = asyncio.create_task(self._serve(), name="session-supervisor")
        self._publish()
        return self._receipt(self._state == State.OPENING,
                             "opening" if self._state == State.OPENING else "output_revocation_failed")

    def _invalidate(self) -> None:
        self._scope = Scope(self._scope.epoch, self._scope.revision + 1)
        self._effects.clear()
        self._seen.clear()
        self._revoked.clear()
        self._claimed.clear()
        self._admitted.clear()
        self._attention = Attention.QUIET

    def sleep(self) -> Receipt:
        self._on_loop()
        self._desired_awake = False
        self._finish_replacement(False, 'replacement_cancelled')
        if self._state == State.ASLEEP:
            return self._receipt(True, "already_asleep")
        if self._state == State.CLOSING:
            return self._receipt(True, "already_closing")
        if self._state == State.FAULT:
            if self._cycle is not None and not self._cycle.done():
                return self._receipt(True, "cleanup_pending")
            self._fault = None
            self._primary_fault = None
            if self.snapshot.resources_closed:
                self._state = State.ASLEEP
                self._publish()
                return self._receipt(True, "asleep")
            # Explicit retry closes the retained handle; it never opens another.
            self._state = State.CLOSING
            self._cycle = asyncio.create_task(self._cleanup(()), name="session-cleanup")
            self._publish()
            return self._receipt(True, "retrying_close")
        self._invalidate()
        self._state = State.CLOSING
        self._stop.set()
        self._publish()
        return self._receipt(True, "closing")

    def interrupt(self) -> Receipt:
        """Revoke conversation output without closing the session."""
        self._on_loop()
        if self._state != State.ENGAGED:
            return self._receipt(False, "not_engaged")
        self._invalidate()
        self._attention = Attention.LISTENING
        self._publish()
        return self._receipt(self._state == State.ENGAGED,
                             "interrupted" if self._state == State.ENGAGED else "output_revocation_failed")

    def is_current(self, scope: Scope) -> bool:
        return (self._state == State.ENGAGED and not self._replacing
                and type(scope) is Scope and scope == self._scope)

    def note_speaking(self, scope: Scope, source: Source, speaking: bool) -> Receipt:
        self._on_loop()
        if not self.is_current(scope) or source != Source.PRIMARY:
            return self._receipt(False, "not_owner")
        self._attention = Attention.RESPONDING if speaking else Attention.LISTENING
        self._publish()
        return self._receipt(True, "observed")

    def permits(self, effect: Effect) -> bool:
        """Recheck at the final output boundary, especially after any await."""
        return (
            isinstance(effect, Effect) and _ident(effect.id)
            and self.is_current(effect.scope)
            and ((effect.source == Source.PRIMARY and effect.channel in (Channel.SPEECH, Channel.MOTION, Channel.SOUND))
                 or (effect.source == Source.LOCAL_BEHAVIOR and effect.channel in (Channel.MOTION, Channel.SOUND))
                 or (effect.source == Source.EMBODIED and effect.channel == Channel.MOTION))
            and (effect.start_before is None or (type(effect.start_before) in (int, float)
                 and math.isfinite(effect.start_before)))
            and effect.id not in self._revoked
            and (effect.id not in self._admitted or self._admitted[effect.id] == effect)
            and isinstance(effect.expires_at, (int, float))
            and math.isfinite(effect.expires_at) and effect.expires_at > self._clock()
        )

    def offer(self, effect: Effect) -> Receipt:
        self._on_loop()
        if (not _ident(effect.id) or not isinstance(effect.value, str)
                or len(effect.value) > 4096):
            return self._receipt(False, "invalid_effect")
        key = effect.id
        if key in self._seen:
            return self._receipt(False, "duplicate_effect")
        if not self.permits(effect):
            return self._receipt(False, "stale_expired_or_not_owner")
        # Dead entries must not reserve capacity until the consumer next polls.
        # Retain their IDs so expiration cannot enable a replay.
        self._effects = deque(e for e in self._effects if self.permits(e))
        if len(self._effects) >= self._max_effects or len(self._seen | self._revoked) >= self._max_request_ids:
            return self._receipt(False, "effect_capacity")
        self._seen.add(key)
        self._admitted[key] = effect
        self._effects.append(effect)
        self._publish()
        return self._receipt(True, "queued")

    def claim_effect(self, effect: Effect) -> Receipt:
        """Admit a semantic action exactly once at the consumer boundary.

        Supports both offer/next_effect and direct adapter dispatch. Rejected
        body actions still consume their ID; adapters must report that refusal,
        never silently replay a gesture after readiness changes.
        """
        self._on_loop()
        if (not _ident(effect.id) or not isinstance(effect.value, str)
                or len(effect.value) > 4096):
            return self._receipt(False, "invalid_effect")
        if not self.permits(effect):
            return self._receipt(False, "stale_expired_or_not_owner")
        if effect.id in self._claimed:
            return self._receipt(False, "duplicate_effect")
        if effect.id in self._seen:
            if self._admitted[effect.id] != effect:
                return self._receipt(False, "effect_identity_mismatch")
        elif len(self._seen | self._revoked) >= self._max_request_ids:
            return self._receipt(False, "effect_capacity")
        self._seen.add(effect.id)
        self._admitted[effect.id] = effect
        self._claimed.add(effect.id)
        self._effects = deque(item for item in self._effects if item.id != effect.id)
        self._publish()
        return self._receipt(True, "claimed")

    def can_claim(self, effect: Effect) -> bool:
        """Non-mutating: would claim_effect accept this now? For shadow comparisons."""
        return (self.permits(effect) and effect.id not in self._claimed
                and (effect.id in self._seen or len(self._seen | self._revoked) < self._max_request_ids))

    def next_effect(self) -> Effect | None:
        self._on_loop()
        while self._effects:
            effect = self._effects.popleft()
            self._publish()
            if self.permits(effect):
                return effect
        return None

    def revoke_effect(self, ident: str, *, scope: Scope | None = None) -> Receipt:
        """Prevent future consumption; already executed movement is not undone.

        Tombstones also cover cancellation arriving before tool dispatch. Supply
        the original conversation scope when the provider reuses call IDs.
        """
        self._on_loop()
        if not self.is_current(self._scope if scope is None else scope):
            return self._receipt(False, "stale_effect_cancellation")
        if not _ident(ident):
            return self._receipt(False, "invalid_effect")
        if ident in self._revoked:
            return self._receipt(True, "already_revoked")
        if ident not in self._seen and len(self._seen | self._revoked) >= self._max_request_ids:
            return self._receipt(False, "effect_capacity")
        self._revoked.add(ident)
        self._effects = deque(effect for effect in self._effects if effect.id != ident)
        if not self._revoke_effects(ident):
            return self._receipt(False, "output_revocation_failed")
        self._publish()
        return self._receipt(True, "revoked_future_output")

    def _revoke_effects(self, ident: str) -> bool:
        if self._effect_revoker is not None:
            try:
                self._effect_revoker(ident)
            except (Exception, asyncio.CancelledError) as exc:
                self._fail(f"effect_revocation_failed:{type(exc).__name__}")
                return False
        return True

    def _fail(self, reason: str) -> None:
        if self._primary_fault is None:
            self._primary_fault = reason
        self._invalidate()
        self._desired_awake = False
        self._fault = reason
        self._state = State.FAULT
        self._stop.set()
        self._finish_replacement(False, reason)
        self._publish()

    def fail(self, scope: Scope, reason: str = "provider_failed") -> Receipt:
        """A current adapter can report a fault; old adapters cannot stop a new one."""
        self._on_loop()
        # Transport failure belongs to the session, not a particular user turn.
        if scope.epoch != self._scope.epoch or self._state not in (State.OPENING, State.ENGAGED):
            return self._receipt(False, "stale_fault")
        self._fail(reason)
        return self._receipt(True, "fault")

    async def _serve(self) -> None:
        operations: list[asyncio.Task] = []
        assert self._provider is not None
        stopper = asyncio.create_task(self._stop.wait())
        try:
            if self._stop.is_set():
                return
            opening = asyncio.create_task(self._provider.open(), name="provider-open")
            operations.append(opening)
            done, _ = await asyncio.wait(
                (opening, stopper), timeout=self._open_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if self._stop.is_set():
                return
            if not done:
                self._fail("open_timeout")
                return
            opening.result()
            self._state = State.ENGAGED
            self._attention = Attention.LISTENING
            self._publish()
            while not self._stop.is_set():
                running = asyncio.create_task(self._provider.run(), name="provider-run")
                operations.append(running)
                replacement = asyncio.create_task(self._replacement_ready.wait())
                try:
                    await asyncio.wait((running, stopper, replacement),
                                       return_when=asyncio.FIRST_COMPLETED)
                finally:
                    replacement.cancel()
                    await asyncio.gather(replacement, return_exceptions=True)
                if self._stop.is_set():
                    return
                # An independent provider exit still faults; replacement cannot
                # turn an already-failed transport into a successful handoff.
                if running.done():
                    running.result()
                    self._fail("provider_ended")
                    return
                self._replacement_ready.clear()
                request = self._replacement
                if request is None or request.result.done():
                    continue
                if not await self._replace_current(operations, request, stopper):
                    return
        except asyncio.CancelledError:
            self._fail("supervisor_cancelled")
        except Exception as exc:
            self._fail(f"provider_failed:{type(exc).__name__}")
        finally:
            stopper.cancel()
            await asyncio.gather(stopper, return_exceptions=True)
            await self._cleanup(tuple(operations))
            self._finish_replacement(False, self._fault or 'replacement_cancelled')
            self._replacement = None
            self._replacement_ready.clear()

    async def _replace_current(self, operations, request, stopper) -> bool:
        """Close A, then make at most two fresh B attempts inside one deadline."""
        loop = asyncio.get_running_loop()

        async def close_current():
            for task in operations:
                if not task.done():
                    task.cancel()
            self._closing_task = asyncio.create_task(
                self._close_provider(tuple(operations)), name='provider-replacement-close')
            operations.clear()
            done, _ = await asyncio.wait(
                (self._closing_task, stopper),
                timeout=max(0, request.deadline - loop.time()),
                return_when=asyncio.FIRST_COMPLETED)
            if self._closing_task not in done:
                if not self._stop.is_set():
                    self._fail('replacement_timeout')
                # _cleanup joins this exact owned close; never cancel/reopen it.
                return False
            closed = self._closing_task.result()
            self._closing_task = None
            if closed:
                self._provider = None
            return closed and not self._stop.is_set() and not request.result.done()

        if not await close_current():
            return False
        for attempt in range(2):
            if (self._stop.is_set() or request.result.done()
                    or loop.time() >= request.deadline):
                if not self._stop.is_set():
                    self._fail('replacement_timeout')
                return False
            try:
                self._provider = self._factory()
                if self._provider is None:
                    raise TypeError('Provider factory must return a retained handle')
                opening = asyncio.create_task(self._provider.open(), name='provider-replacement-open')
                operations.append(opening)
                done, _ = await asyncio.wait(
                    (opening, stopper), timeout=max(0, request.deadline - loop.time()),
                    return_when=asyncio.FIRST_COMPLETED)
                if self._stop.is_set():
                    return False
                if opening not in done:
                    self._fail('replacement_timeout')
                    return False
                opening.result()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._stop.is_set():
                    return False
                # A failed candidate can own a partially opened socket. It must
                # close completely before the only permitted retry is made.
                if self._provider is not None and not await close_current():
                    return False
                if attempt == 0:
                    continue
                self._fail(f'replacement_failed:{type(exc).__name__}')
                return False
            self._attention = Attention.LISTENING
            self._finish_replacement(True, 'replaced')
            self._replacement = None
            self._publish()
            return True
        return False

    async def _close_provider(self, operations: tuple[asyncio.Task, ...]) -> bool:
        assert self._provider is not None
        was_pending = any(not task.done() for task in operations)
        closed = False
        try:
            await self._provider.close()
            closed = True
        except (Exception, asyncio.CancelledError) as exc:
            self._fail(f"close_failed:{type(exc).__name__}")
        # Retain ownership even when open/run suppress cancellation. If a late
        # operation allocates a resource after close, make a final idempotent close.
        await asyncio.gather(*operations, return_exceptions=True)
        if was_pending:
            try:
                await self._provider.close()
                closed = True
            except (Exception, asyncio.CancelledError) as exc:
                closed = False
                self._fail(f"close_failed:{type(exc).__name__}")
        return closed

    async def _cleanup(self, operations: tuple[asyncio.Task, ...]) -> None:
        for task in operations:
            if not task.done():
                task.cancel()
        closing = self._closing_task
        if closing is None and self._provider is not None:
            closing = asyncio.create_task(self._close_provider(operations), name="provider-close")
        if closing is None:
            self._state = State.ASLEEP if self._fault is None else State.FAULT
            self._publish()
            return
        _, pending = await asyncio.wait((closing,), timeout=self._close_timeout)
        if pending:
            logging.getLogger("loopy.runtime").warning(
                "Provider cleanup timeout: timeout_s=%s primary_fault=%s phase=%s",
                self._close_timeout, self._primary_fault or "none",
                getattr(self._provider, "close_phase", "unknown"))
            self._fail("close_timeout")
        # Never cancel a partially completed close. The state remains FAULT
        # while this owned cleanup waits in the background.
        await asyncio.gather(closing, return_exceptions=True)
        if closing.result():
            self._provider = None
        self._closing_task = None
        if self._provider is None and self._fault is None:
            self._state = State.ASLEEP
        else:
            self._state = State.FAULT
        self._publish()

    async def aclose(self) -> Snapshot:
        """Dispose locally; return FAULT rather than claim unconfirmed closure.

        Uncooperative adapter tasks stay owned until they settle. A caller must
        inspect resources_closed; a Python task cannot be forcibly terminated.
        """
        self._on_loop()
        self._disposed = True
        self.sleep()
        if self._cycle is not None:
            _, pending = await asyncio.wait((self._cycle,), timeout=self._close_timeout)
            if pending:
                self._fail("close_timeout")
        return self.snapshot

    async def __aenter__(self) -> Supervisor:
        self._on_loop()
        return self

    async def __aexit__(self, *_):
        await self.aclose()
