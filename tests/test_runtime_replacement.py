"""Provider replacement preserves ownership without device/media restarts."""

import asyncio

import pytest

from loopy.runtime.runtime import State, Supervisor
from tests.test_runtime import FakeProvider, effect, engaged


async def until(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(.001)


def sequence_factory(*providers):
    created = []

    def factory():
        provider = providers[len(created)]
        # Socket ownership is exclusive at construction as well as at open.
        assert not any(p.active for p in created)
        created.append(provider)
        return provider

    return factory, created


async def test_repeated_replacements_keep_engaged_and_fence_old_effects():
    providers = [FakeProvider() for _ in range(4)]
    factory, created = sequence_factory(*providers)
    async with Supervisor(factory) as runtime:
        await engaged(runtime)
        for index in range(3):
            old_scope = runtime.snapshot.scope
            old_effect = effect(runtime)
            assert runtime.offer(old_effect).accepted
            receipt = await runtime.replace_provider()
            assert receipt.accepted and receipt.reason == 'replaced'
            assert not runtime.replacing
            snapshot = runtime.snapshot
            assert snapshot.state == State.ENGAGED and snapshot.desired_awake
            assert snapshot.fault is None and snapshot.scope.epoch == old_scope.epoch + 1
            assert not runtime.permits(old_effect)
            assert not runtime.fail(old_scope, 'late_old_fault').accepted
            assert runtime.next_effect() is None
            assert created[index].close_count and not created[index].active
            assert created[index+1].active


async def test_old_close_is_barrier_and_outputs_remain_fenced():
    old, new = FakeProvider(blocked_close=True), FakeProvider()
    factory, created = sequence_factory(old, new)
    runtime = Supervisor(factory)
    try:
        await engaged(runtime)
        old_scope = runtime.snapshot.scope
        replacement = asyncio.create_task(runtime.replace_provider())
        await old.close_started.wait()
        assert runtime.replacing and len(created) == 1
        assert runtime.snapshot.state == State.ENGAGED
        assert runtime.snapshot.scope.epoch > old_scope.epoch
        assert not runtime.permits(effect(runtime, scope=old_scope))
        assert not runtime.permits(effect(runtime))
        assert runtime.snapshot.speech_owner is None
        assert not (await runtime.replace_provider()).accepted
        old.close_gate.set()
        assert (await replacement).accepted
        assert runtime.permits(effect(runtime))
    finally:
        old.close_gate.set()
        await runtime.aclose()


async def test_sleep_during_old_close_never_constructs_new_provider():
    old = FakeProvider(blocked_close=True)
    factory, created = sequence_factory(old, FakeProvider())
    runtime = Supervisor(factory)
    try:
        await engaged(runtime)
        replacement = asyncio.create_task(runtime.replace_provider())
        await old.close_started.wait()
        runtime.sleep()
        assert not (await replacement).accepted
        assert not runtime.snapshot.resources_closed
        old.close_gate.set()
        await runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert len(created) == 1 and not old.active
    finally:
        old.close_gate.set()
        await runtime.aclose()


async def test_sleep_during_new_open_cancels_and_closes_new_resource():
    old, new = FakeProvider(), FakeProvider(blocked_open=True)
    factory, created = sequence_factory(old, new)
    async with Supervisor(factory) as runtime:
        await engaged(runtime)
        replacement = asyncio.create_task(runtime.replace_provider())
        await new.open_started.wait()
        runtime.sleep()
        assert not (await replacement).accepted
        await runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert len(created) == 2 and new.open_cancelled.is_set()
        assert not new.active and not new.run_started.is_set()


async def test_one_fresh_retry_closes_failed_candidate_before_next_open():
    old, failed, new = FakeProvider(), FakeProvider(), FakeProvider()
    failed.open_error = ValueError('private provider message')
    factory, created = sequence_factory(old, failed, new)
    async with Supervisor(factory) as runtime:
        await engaged(runtime)
        assert (await runtime.replace_provider()).accepted
        assert len(created) == 3
        assert failed.close_count and not failed.active
        assert new.active and runtime.snapshot.fault is None


async def test_failed_retry_faults_without_a_third_attempt():
    providers = [FakeProvider() for _ in range(4)]
    providers[1].open_error = ValueError('private first failure')
    providers[2].open_error = ValueError('private second failure')
    factory, created = sequence_factory(*providers)
    async with Supervisor(factory) as runtime:
        await engaged(runtime)
        receipt = await runtime.replace_provider()
        assert not receipt.accepted and receipt.reason == 'replacement_failed:ValueError'
        await runtime.wait_for(lambda s: s.resources_closed)
        assert len(created) == 3 and not any(p.active for p in created)
        assert runtime.snapshot.state == State.FAULT


async def test_total_deadline_retains_slow_old_close_without_reopening():
    old = FakeProvider(blocked_close=True)
    factory, created = sequence_factory(old, FakeProvider())
    runtime = Supervisor(factory, close_timeout=.02)
    try:
        await engaged(runtime)
        receipt = await runtime.replace_provider(timeout=.01)
        assert not receipt.accepted and receipt.reason == 'replacement_timeout'
        assert runtime.snapshot.state == State.FAULT
        assert not runtime.snapshot.resources_closed
        assert not runtime.wake().accepted and len(created) == 1
        old.close_gate.set()
        await runtime.wait_for(lambda s: s.resources_closed)
        assert not old.active and len(created) == 1
    finally:
        old.close_gate.set()
        await runtime.aclose()


async def test_deadline_in_new_open_closes_partial_transport():
    old, new = FakeProvider(), FakeProvider(blocked_open=True)
    factory, _ = sequence_factory(old, new)
    async with Supervisor(factory) as runtime:
        await engaged(runtime)
        receipt = await runtime.replace_provider(timeout=.02)
        assert not receipt.accepted and receipt.reason == 'replacement_timeout'
        await runtime.wait_for(lambda s: s.resources_closed)
        assert new.open_cancelled.is_set() and not new.active
        assert not new.run_started.is_set()


async def test_late_open_after_deadline_remains_owned_and_is_closed_again():
    old, new = FakeProvider(), FakeProvider(blocked_open=True, stubborn_open=True)
    factory, created = sequence_factory(old, new)
    runtime = Supervisor(factory, close_timeout=.02)
    try:
        await engaged(runtime)
        receipt = await runtime.replace_provider(timeout=.01)
        assert not receipt.accepted
        await new.open_cancelled.wait()
        assert not runtime.snapshot.resources_closed
        assert len(created) == 2 and not runtime.wake().accepted
        new.open_gate.set()
        await runtime.wait_for(lambda s: s.resources_closed)
        assert new.close_count == 2 and not new.active
        assert not new.run_started.is_set()
    finally:
        new.open_gate.set()
        await runtime.aclose()


async def test_output_revocation_failure_prevents_replacement_factory():
    factory, created = sequence_factory(FakeProvider(), FakeProvider())
    fail = False

    def revoke():
        if fail:
            raise ValueError('local consumer barrier failure')

    async with Supervisor(factory) as runtime:
        runtime.bind_output_revoker(revoke)
        await engaged(runtime)
        fail = True
        receipt = await runtime.replace_provider()
        assert not receipt.accepted
        await runtime.wait_for(lambda s: s.resources_closed)
        assert len(created) == 1
        assert runtime.snapshot.state == State.FAULT


async def test_cancelled_caller_cannot_activate_a_later_replacement():
    old, new = FakeProvider(), FakeProvider(blocked_open=True)
    factory, created = sequence_factory(old, new)
    async with Supervisor(factory) as runtime:
        await engaged(runtime)
        replacement = asyncio.create_task(runtime.replace_provider())
        await new.open_started.wait()
        replacement.cancel()
        with pytest.raises(asyncio.CancelledError):
            await replacement
        await runtime.wait_for(lambda s: s.resources_closed)
        assert len(created) == 2 and not new.active
        assert runtime.snapshot.fault == 'replacement_cancelled'
        assert not new.run_started.is_set()


async def test_failed_close_blocks_retry_and_preserves_handle():
    old = FakeProvider()
    old.close_error = ValueError('private close failure')
    factory, created = sequence_factory(old, FakeProvider())
    runtime = Supervisor(factory)
    try:
        await engaged(runtime)
        receipt = await runtime.replace_provider()
        assert not receipt.accepted
        await until(lambda: runtime._cycle.done())
        assert not runtime.snapshot.resources_closed and len(created) == 1
        assert runtime.snapshot.state == State.FAULT
        old.close_error = None
        runtime.sleep()
        await runtime.wait_for(lambda s: s.state == State.ASLEEP)
        assert runtime.snapshot.resources_closed
    finally:
        old.close_error = None
        await runtime.aclose()


async def test_replacement_requires_engaged_and_valid_deadline():
    async with Supervisor(FakeProvider) as runtime:
        assert not (await runtime.replace_provider()).accepted
        await engaged(runtime)
        for value in (0, -1, float('inf'), float('nan')):
            with pytest.raises(ValueError):
                await runtime.replace_provider(timeout=value)
