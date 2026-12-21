"""Every-delta delivery and in-speech reaction boundaries; no network or robot."""
import asyncio

import pytest

from loopy.behavior.behavior import (
    Act,
    CelerisReadGate,
    DeltaReadBroker,
    Evidence,
    Interpretation,
)
from loopy.runtime.runtime import Scope
from tests.test_behavior import policy  # noqa: F401 - shared pytest fixture
from tests.test_outputs import until


async def test_every_delta_is_sent_with_four_concurrent_reads_and_no_coalescing():
    release = asyncio.Event()
    started, done = [], []
    active = peak = 0

    async def read(item):
        nonlocal active, peak
        started.append(item.text)
        active += 1
        peak = max(peak, active)
        try:
            await release.wait()
            return item.text
        finally:
            active -= 1

    broker = DeltaReadBroker(read, lambda e, r: done.append(r), clock=lambda: 100.)
    try:
        for index in range(12):
            broker.submit(Evidence(str(index), Scope(1, 0), 'u', 'user', 'x'*(index+1), 100., 103., True))
        await until(lambda: len(started) == 4)
        release.set()
        await until(lambda: len(done) == 12)
        assert started == ['x'*(i+1) for i in range(12)]
        assert broker.submitted == broker.sent == 12
        assert broker.coalesced == broker.dropped == 0 and peak == 4
    finally:
        await broker.close()


async def test_interrupt_cancels_delta_reads_without_late_callbacks():
    started = asyncio.Event()
    done = []

    async def read(item):
        started.set()
        await asyncio.Future()

    broker = DeltaReadBroker(read, lambda e, r: done.append(r), clock=lambda: 100.)
    broker.submit(Evidence('e', Scope(1, 0), 'u', 'user', 'hello', 100., 103., True))
    await started.wait()
    broker.invalidate()
    await until(lambda: not broker.tasks)
    assert not done
    await broker.close()


@pytest.mark.parametrize('role', ['user', 'assistant'])
async def test_partial_surprise_can_react_before_final_and_final_does_not_duplicate(policy, role):  # noqa: F811
    c, _, _, calls = policy
    c.gate = CelerisReadGate()
    c.streaming_reads = c.expression.streaming_behavior = True
    metrics = (("act.confidence", .8), ("addressed.probability.yes", .8))
    partial = c.observe(role, 'Wow, that is surprising', utterance='u', provisional=True)
    c._read_done(partial, Interpretation(partial, Act.SURPRISE, True, .7, c.clock(), metrics))
    c.opportunity('onset', 'u')
    c.tick()
    assert len(calls) == 1
    final = c.observe(role, 'Wow, that is surprising!', utterance='u')
    c._read_done(final, Interpretation(final, Act.SURPRISE, True, .7, c.clock(), metrics))
    c.opportunity('end', 'u')
    c.tick()
    assert len(calls) == 1


async def test_late_shorter_delta_cannot_replace_newer_interpretation(policy):  # noqa: F811
    c, _, now, _ = policy
    c.streaming_reads = True
    early = c.observe('user', 'It is', utterance='u', provisional=True)
    now[0] += .1
    latest = c.observe('user', 'It is surprising', utterance='u', provisional=True)
    c._read_done(latest, Interpretation(latest, Act.SURPRISE, True, .99, c.clock()))
    c._read_done(early, Interpretation(early, Act.NONE, False, .1, c.clock()))
    assert c.interpretations['u'].evidence == latest


def test_later_user_fragments_do_not_interrupt_the_same_incoming_reaction():
    from loopy.motion.expression import Expression
    expression = Expression()
    expression.streaming_behavior = True
    expression.beats.trigger('surprise', 100., 12., 'local')
    expression.note_user_text(100.1, 'more of the same sentence')
    assert expression.beats.beat is not None


async def test_real_composer_keeps_reacting_while_later_user_deltas_arrive():
    from loopy.behavior.behavior import BehaviorController
    from loopy.devices.audio import AudioBridge
    from loopy.motion.body import BodyState
    from loopy.motion.motion import Motion
    from loopy.motion.outputs import RuntimeOutputs
    from loopy.runtime.runtime import Supervisor
    from tests.test_outputs import Media
    from tests.test_runtime import Factory, engaged

    now = [100.]
    runtime = Supervisor(Factory(), clock=lambda: now[0])
    motion = Motion(track=False)
    audio = AudioBridge(Media(), motion)
    outputs = RuntimeOutputs(runtime, audio, motion)
    await engaged(runtime)
    await audio.finish_flush()
    motion.body.state = BodyState.AWAKE
    for _ in range(120):
        now[0] += .02
        motion.step(now[0], .02)
    c = BehaviorController(runtime, outputs, motion.expression, mode='on',
                           clock=lambda: now[0], gate=CelerisReadGate(), stream_deltas=True)
    motion.performance_listener = c.started
    try:
        motion.expression.note_user_text(now[0], 'Wow')
        item = c.observe('user', 'Wow', utterance='u', provisional=True)
        now[0] += .02
        motion.step(now[0], .02)  # listening edge precedes the async model response
        metrics = (("act.confidence", .8), ("addressed.probability.yes", .9))
        c._read_done(item, Interpretation(item, Act.SURPRISE, True, .7, now[0], metrics))
        baseline = motion.pose.right
        path = []
        for i in range(100):
            now[0] += .02
            if i % 10 == 0:
                motion.expression.note_user_text(now[0], ' more')
                c.observe('user', 'Wow' + ' more'*(i//10+1), utterance='u', provisional=True)
            c.tick()
            path.append(motion.step(now[0], .02))
        assert max(abs(p.right-baseline) for p in path) > 5
        assert len([e for e in c.trace.events if e.get('state') == 'started']) == 1
    finally:
        await c.close()
        await runtime.aclose()
        audio.close()
