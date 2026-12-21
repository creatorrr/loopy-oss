"""Lifecycle races with synthetic adapters only; no SDK, media, credentials or API."""

import asyncio
import time
from dataclasses import FrozenInstanceError, replace

import pytest

from loopy.runtime.runtime import (
    Attention,
    Channel,
    Effect,
    Scope,
    Source,
    State,
    Supervisor,
)


class FakeProvider:
    def __init__(self, *, blocked_open=False, stubborn_open=False, blocked_close=False):
        self.open_gate = asyncio.Event()
        self.close_gate = asyncio.Event()
        if not blocked_open:
            self.open_gate.set()
        if not blocked_close:
            self.close_gate.set()
        self.open_started = asyncio.Event()
        self.open_cancelled = asyncio.Event()
        self.run_started = asyncio.Event()
        self.remote_end = asyncio.Event()
        self.close_started = asyncio.Event()
        self.stubborn_open = stubborn_open
        self.active = False
        self.open_count = self.close_count = 0
        self.open_error = self.run_error = self.close_error = None

    async def open(self):
        self.open_count += 1
        self.active = True  # A partially opened transport already needs cleanup.
        self.open_started.set()
        try:
            await self.open_gate.wait()
        except asyncio.CancelledError:
            self.open_cancelled.set()
            if not self.stubborn_open:
                raise
            await self.open_gate.wait()
        if self.open_error:
            raise self.open_error
        self.active = True  # Can allocate after an early close: deliberately hostile.

    async def run(self):
        self.run_started.set()
        await self.remote_end.wait()
        if self.run_error:
            raise self.run_error

    async def close(self):
        self.close_count += 1
        self.close_started.set()
        await self.close_gate.wait()
        if self.close_error:
            raise self.close_error
        self.active = False


class Factory:
    def __init__(self, **kwargs):
        self.created = []
        self.kwargs = kwargs

    def __call__(self):
        provider = FakeProvider(**self.kwargs)
        self.created.append(provider)
        return provider


async def engaged(runtime):
    assert runtime.wake().accepted
    return await runtime.wait_for(lambda s: s.state == State.ENGAGED, timeout=1)


async def asleep(runtime):
    assert runtime.sleep().accepted
    result = await runtime.wait_for(lambda s: s.state == State.ASLEEP, timeout=1)
    assert result.resources_closed
    return result


def effect(runtime, ident="nod", *, scope=None, source=Source.PRIMARY,
           channel=Channel.MOTION, expires_at=None):
    return Effect(ident, scope or runtime.snapshot.scope, source, channel, "nod once",
                  time.monotonic() + 10 if expires_at is None else expires_at)


async def test_repeated_wakes_and_sleep_cycles_have_one_provider_and_fresh_epochs():
    factory = Factory()
    async with Supervisor(factory) as runtime:
        prior = runtime.snapshot.scope
        for _ in range(3):
            assert runtime.wake().accepted
            assert runtime.wake().reason == "already_awake"
            current = await runtime.wait_for(lambda s: s.state == State.ENGAGED)
            assert current.scope.epoch == prior.epoch + 1
            assert runtime.wake().reason == "already_awake"
            assert sum(provider.active for provider in factory.created) == 1
            assert current.speech_owner == Source.PRIMARY
            await asleep(runtime)
            assert not any(provider.active for provider in factory.created)
            assert runtime.snapshot.speech_owner is None
            prior = current.scope
        assert len(factory.created) == 3
        assert all(provider.open_count == 1 for provider in factory.created)
    assert runtime.wake().reason == "supervisor_closed"


async def test_sleep_before_open_task_runs_never_opens_transport():
    factory = Factory()
    async with Supervisor(factory) as runtime:
        runtime.wake()
        runtime.sleep()
        await runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert factory.created[0].open_count == 0
        assert not factory.created[0].active


async def test_sleep_cancels_partial_open_and_closes_its_handle():
    factory = Factory(blocked_open=True)
    async with Supervisor(factory) as runtime:
        runtime.wake()
        provider = factory.created[0]
        await provider.open_started.wait()
        runtime.sleep()
        assert runtime.wake().reason == "cleanup_pending"
        await runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert provider.open_cancelled.is_set()
        assert provider.close_count >= 1
        assert not provider.active
        assert not provider.run_started.is_set()


async def test_late_open_after_sleep_is_retained_and_closed_again():
    factory = Factory(blocked_open=True, stubborn_open=True)
    async with Supervisor(factory, close_timeout=.02) as runtime:
        runtime.wake()
        provider = factory.created[0]
        await provider.open_started.wait()
        runtime.sleep()
        await provider.open_cancelled.wait()
        state = await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert state.fault == "close_timeout"
        assert not state.resources_closed
        assert not runtime.wake().accepted
        assert len(factory.created) == 1
        provider.open_gate.set()
        await runtime.wait_for(lambda s: s.resources_closed)
        assert provider.close_count == 2
        assert not provider.active and not provider.run_started.is_set()
        assert runtime.snapshot.state == State.FAULT  # No automatic recovery.
        await asleep(runtime)


async def test_open_timeout_closes_without_automatic_retry():
    factory = Factory(blocked_open=True)
    async with Supervisor(factory, open_timeout=.01) as runtime:
        runtime.wake()
        state = await runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        assert state.fault == "open_timeout"
        assert len(factory.created) == 1
        assert not factory.created[0].active


async def test_failed_factory_does_not_leave_a_session_or_retry():
    calls = 0

    def fail():
        nonlocal calls
        calls += 1
        raise ValueError("secret must not be copied into state")

    async with Supervisor(fail) as runtime:
        assert not runtime.wake().accepted
        assert runtime.snapshot.state == State.FAULT
        assert runtime.snapshot.resources_closed
        assert runtime.snapshot.fault == "factory_failed:ValueError"
        assert calls == 1


async def test_failed_open_keeps_and_closes_partial_resource():
    provider = FakeProvider()
    provider.open_error = ValueError("secret")
    async with Supervisor(lambda: provider) as runtime:
        runtime.wake()
        state = await runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        assert state.fault == "provider_failed:ValueError"
        assert provider.close_count >= 1 and not provider.active


@pytest.mark.parametrize("error", [None, ValueError("secret")])
async def test_unexpected_provider_exit_revokes_outputs_and_preserves_local_loop(error):
    factory = Factory()
    ticks = 0
    keep_ticking = True

    async def local_idle():
        nonlocal ticks
        while keep_ticking:
            ticks += 1
            await asyncio.sleep(0)

    idle = asyncio.create_task(local_idle())
    try:
        async with Supervisor(factory) as runtime:
            await engaged(runtime)
            queued = effect(runtime)
            assert runtime.offer(queued).accepted
            provider = factory.created[0]
            provider.run_error = error
            provider.remote_end.set()
            state = await runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
            assert state.speech_owner is None and state.attention == Attention.QUIET
            assert runtime.next_effect() is None and not runtime.permits(queued)
            assert ticks > 0 and not idle.done()
            assert not provider.active
            assert len(factory.created) == 1
    finally:
        keep_ticking = False
        await idle


async def test_failed_close_blocks_new_session_until_explicit_cleanup_succeeds():
    factory = Factory()
    async with Supervisor(factory) as runtime:
        await engaged(runtime)
        provider = factory.created[0]
        provider.close_error = ValueError("secret")
        runtime.sleep()
        await runtime.wait_for(lambda s: s.state == State.FAULT)
        # Wait for the failed cleanup task to complete, without clearing its fault.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not runtime.snapshot.resources_closed
        assert not runtime.wake().accepted
        assert provider.active
        provider.close_error = None
        await runtime.wait_for(lambda _: runtime._cycle.done())
        await asleep(runtime)
        assert not provider.active and len(factory.created) == 1
        assert (await engaged(runtime)).scope.epoch == 2


async def test_slow_close_reports_fault_without_cancelling_cleanup():
    factory = Factory(blocked_close=True)
    runtime = Supervisor(factory, close_timeout=.02)
    await engaged(runtime)
    provider = factory.created[0]
    state = await runtime.aclose()
    assert state.state == State.FAULT and not state.resources_closed
    assert not runtime.wake().accepted
    provider.close_gate.set()
    await runtime.wait_for(lambda s: s.resources_closed)
    assert not provider.active
    await runtime.aclose()


async def test_adapter_cancelling_its_own_close_is_not_reported_as_sleep():
    provider = FakeProvider()
    async with Supervisor(lambda: provider) as runtime:
        await engaged(runtime)
        provider.close_error = asyncio.CancelledError()
        runtime.sleep()
        state = await runtime.wait_for(lambda s: s.state == State.FAULT)
        assert state.fault == "close_failed:CancelledError"
        assert not state.resources_closed
        await runtime.wait_for(lambda _: runtime._cycle.done())
        provider.close_error = None
        await asleep(runtime)


async def test_cancelling_aclose_caller_does_not_cancel_owned_cleanup():
    factory = Factory(blocked_close=True)
    runtime = Supervisor(factory)
    await engaged(runtime)
    provider = factory.created[0]
    closing = asyncio.create_task(runtime.aclose())
    await provider.close_started.wait()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert runtime.snapshot.state == State.CLOSING
    assert not runtime.snapshot.resources_closed
    provider.close_gate.set()
    await runtime.wait_for(lambda s: s.state == State.ASLEEP)
    assert not provider.active
    assert runtime.snapshot.resources_closed


async def test_sleep_wins_when_open_completion_is_ready_in_same_tick():
    factory = Factory(blocked_open=True)
    async with Supervisor(factory) as runtime:
        runtime.wake()
        provider = factory.created[0]
        await provider.open_started.wait()
        provider.open_gate.set()
        runtime.sleep()
        await runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert not provider.run_started.is_set()
        assert not provider.active


async def test_cancelled_observer_does_not_cancel_open_or_cleanup():
    factory = Factory(blocked_open=True)
    async with Supervisor(factory) as runtime:
        runtime.wake()
        with pytest.raises(TimeoutError):
            await runtime.wait_for(lambda s: s.state == State.ENGAGED, timeout=.01)
        assert runtime.snapshot.state == State.OPENING
        factory.created[0].open_gate.set()
        await runtime.wait_for(lambda s: s.state == State.ENGAGED)
        await asleep(runtime)


async def test_interruption_revokes_dequeued_effects_and_clears_pending_outputs():
    async with Supervisor(Factory()) as runtime:
        await engaged(runtime)
        old_scope = runtime.snapshot.scope
        old = effect(runtime)
        assert runtime.offer(old).accepted
        handed_off = runtime.next_effect()
        assert runtime.offer(effect(runtime, "speech", channel=Channel.SPEECH)).accepted
        assert runtime.note_speaking(old_scope, Source.PRIMARY, True).accepted
        assert runtime.snapshot.attention == Attention.RESPONDING
        new = runtime.interrupt().scope
        assert new.epoch == old_scope.epoch and new.revision == old_scope.revision + 1
        assert runtime.snapshot.attention == Attention.LISTENING
        assert not runtime.permits(handed_off)
        assert not runtime.offer(old).accepted
        assert runtime.next_effect() is None
        assert not runtime.note_speaking(old_scope, Source.PRIMARY, True).accepted
        assert runtime.offer(effect(runtime, "fresh")).accepted


async def test_background_cannot_claim_speech_or_motion():
    async with Supervisor(Factory()) as runtime:
        state = await engaged(runtime)
        for channel in Channel:
            assert not runtime.offer(effect(runtime, source=Source.BACKGROUND, channel=channel)).accepted
        assert not runtime.note_speaking(state.scope, Source.BACKGROUND, True).accepted
        assert runtime.snapshot.speech_owner == Source.PRIMARY


async def test_effect_queue_deadline_dedup_and_capacity_are_enforced():
    now = [10.0]
    async with Supervisor(Factory(), max_effects=1, max_request_ids=2,
                          clock=lambda: now[0]) as runtime:
        await engaged(runtime)
        first = effect(runtime, "one", expires_at=11)
        assert runtime.offer(first).accepted
        assert runtime.offer(first).reason == "duplicate_effect"
        assert runtime.offer(effect(runtime, "two", expires_at=15)).reason == "effect_capacity"
        now[0] = 12
        assert runtime.next_effect() is None
        second = effect(runtime, "two", expires_at=15)
        assert runtime.offer(second).accepted
        assert runtime.next_effect() == second
        assert runtime.offer(second).reason == "duplicate_effect"
        assert runtime.offer(effect(runtime, "three", expires_at=15)).reason == "effect_capacity"
        runtime.interrupt()  # Deduplication is scoped to the user request.
        assert runtime.offer(effect(runtime, "one", expires_at=15)).accepted


async def test_expired_effect_releases_capacity_on_offer_without_consumer_poll():
    now = [10.0]
    async with Supervisor(Factory(), max_effects=1, clock=lambda: now[0]) as runtime:
        await engaged(runtime)
        first = effect(runtime, "old", expires_at=11)
        assert runtime.offer(first).accepted
        now[0] = 12
        assert runtime.offer(effect(runtime, "fresh", expires_at=15)).accepted
        # Its old request ID is still reserved even with a renewed deadline.
        assert runtime.offer(effect(runtime, "old", expires_at=15)).reason == "duplicate_effect"
        assert runtime.next_effect().id == "fresh"


@pytest.mark.parametrize("expiry", [float("nan"), float("inf"), -1])
async def test_invalid_deadlines_cannot_enter_output_queue(expiry):
    async with Supervisor(Factory()) as runtime:
        await engaged(runtime)
        assert not runtime.offer(effect(runtime, expires_at=expiry)).accepted


async def test_old_session_effect_and_fault_cannot_touch_new_session():
    async with Supervisor(Factory()) as runtime:
        await engaged(runtime)
        old = effect(runtime)
        await asleep(runtime)
        await engaged(runtime)
        assert not runtime.offer(old).accepted
        assert not runtime.fail(old.scope).accepted
        assert runtime.snapshot.state == State.ENGAGED


async def test_transport_fault_still_applies_after_request_revision_changes():
    async with Supervisor(Factory()) as runtime:
        session_scope = (await engaged(runtime)).scope
        runtime.interrupt()
        assert runtime.fail(session_scope).accepted
        state = await runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        assert state.fault == "provider_failed"


async def test_snapshots_and_scope_are_immutable_and_observing_does_not_wake():
    factory = Factory()
    runtime = Supervisor(factory)
    snapshot = runtime.snapshot
    assert snapshot.resources_closed and snapshot.state == State.ASLEEP
    assert not factory.created
    with pytest.raises(FrozenInstanceError):
        snapshot.scope = Scope(999, 999)
    assert not runtime.interrupt().accepted
    await runtime.aclose()


@pytest.mark.parametrize("options", [{"open_timeout": 0}, {"close_timeout": float("inf")},
                                    {"max_request_ids": 0}, {"max_effects": 1.5}])
def test_invalid_limits_rejected(options):
    with pytest.raises(ValueError):
        Supervisor(Factory(), **options)


async def test_revoking_an_effect_covers_queued_dequeued_and_pre_dispatch_cancellation():
    async with Supervisor(Factory()) as runtime:
        await engaged(runtime)
        for stage in ("queued", "dequeued", "not_offered"):
            proposal = effect(runtime, stage)
            if stage != "not_offered":
                assert runtime.offer(proposal).accepted
            if stage == "dequeued":
                assert runtime.next_effect() == proposal
            assert runtime.revoke_effect(proposal.id, scope=proposal.scope).accepted
            assert not runtime.permits(proposal)
            assert not runtime.offer(proposal).accepted
            assert runtime.next_effect() is None
        assert runtime.revoke_effect("queued").reason == "already_revoked"
        assert runtime.offer(effect(runtime, "unrelated")).accepted


async def test_old_effect_cancel_cannot_poison_reused_id_after_barge_in_or_wake():
    async with Supervisor(Factory()) as runtime:
        await engaged(runtime)
        old = effect(runtime)
        runtime.interrupt()
        assert not runtime.revoke_effect(old.id, scope=old.scope).accepted
        assert runtime.permits(effect(runtime))
        await asleep(runtime)
        await engaged(runtime)
        assert not runtime.revoke_effect(old.id, scope=old.scope).accepted
        assert runtime.permits(effect(runtime))


async def test_motion_effect_claim_is_once_only_and_checks_original_admission():
    async with Supervisor(Factory()) as runtime:
        await engaged(runtime)
        direct = effect(runtime, "direct")
        assert runtime.claim_effect(direct).accepted
        assert not runtime.claim_effect(direct).accepted
        queued = effect(runtime, "queued")
        assert runtime.offer(queued).accepted
        assert runtime.next_effect() == queued
        assert not runtime.claim_effect(replace(queued, value="different action")).accepted
        assert runtime.claim_effect(queued).accepted
        assert runtime.next_effect() is None
        assert not runtime.claim_effect(queued).accepted


async def test_missing_factory_handle_fails_without_sticking_in_opening():
    async with Supervisor(lambda: None) as runtime:
        assert not runtime.wake().accepted
        assert runtime.snapshot.state == State.FAULT
        assert runtime.snapshot.resources_closed
        assert runtime.snapshot.fault == "factory_failed:TypeError"
        await asleep(runtime)


@pytest.mark.parametrize("when", ["wake", "interrupt", "selective"])
async def test_failed_output_revocation_barrier_faults_and_closes_cloud(when):
    def broken(*_):
        raise OSError("sensitive exception detail")

    factory = Factory()
    async with Supervisor(factory) as runtime:
        if when == "wake":
            runtime.bind_output_revoker(broken)
            assert not runtime.wake().accepted
        else:
            await engaged(runtime)
            if when == "interrupt":
                runtime.bind_output_revoker(broken)
                assert not runtime.interrupt().accepted
            else:
                runtime.bind_effect_revoker(broken)
                assert not runtime.revoke_effect("queued-nod").accepted
        snapshot = await runtime.wait_for(lambda s: s.state == State.FAULT and s.resources_closed)
        assert snapshot.fault.endswith("revocation_failed:OSError")
        assert "sensitive" not in snapshot.fault
        assert not factory.created[0].active
        assert snapshot.speech_owner is None


async def test_configured_epoch_base_separates_host_incarnations_and_increments_normally():
    factory = Factory()
    async with Supervisor(factory, initial_epoch=120034) as runtime:
        assert runtime.snapshot.scope == Scope(120034, 0)
        assert runtime.snapshot.resources_closed and not factory.created
        await engaged(runtime)
        assert runtime.snapshot.scope == Scope(120035, 0)
        old_boot = effect(runtime, scope=Scope(1, 0))
        assert not runtime.offer(old_boot).accepted
        assert not runtime.fail(old_boot.scope).accepted
        runtime.interrupt()
        assert runtime.snapshot.scope == Scope(120035, 1)
        await asleep(runtime)
        await engaged(runtime)
        assert runtime.snapshot.scope == Scope(120036, 0)


@pytest.mark.parametrize("initial_epoch", [-1, True, False, 1.0, "1", None])
def test_invalid_initial_epoch_is_rejected(initial_epoch):
    with pytest.raises(ValueError, match="Initial epoch"):
        Supervisor(Factory(), initial_epoch=initial_epoch)


async def test_primary_fault_survives_cleanup_timeout_until_acknowledged():
    factory = Factory(blocked_close=True)
    runtime = Supervisor(factory, close_timeout=.02)
    try:
        await engaged(runtime)
        runtime.fail(runtime.snapshot.scope, 'gemini_transport_lost')
        state = await runtime.wait_for(lambda s: s.fault == 'close_timeout')
        assert state.primary_fault == 'gemini_transport_lost'
        factory.created[0].close_gate.set()
        await runtime.wait_for(lambda s: s.resources_closed)
        assert runtime.snapshot.primary_fault == 'gemini_transport_lost'
        await runtime._cycle
        assert runtime.sleep().accepted
        assert runtime.snapshot.primary_fault is None
    finally:
        for provider in factory.created:
            provider.close_gate.set()
        await runtime.aclose()
