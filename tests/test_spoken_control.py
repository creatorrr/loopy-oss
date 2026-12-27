import asyncio
from types import SimpleNamespace

import pytest

from loopy.motion.body import Pose
from loopy.motion.body_policy import ATTEND, BodyPolicy
from loopy.runtime.host import LoopyHost
from loopy.runtime.runtime import Scope


def fixture(read):
    clock = [10.0]
    runtime = SimpleNamespace(snapshot=SimpleNamespace(scope=Scope(3, 1)))
    runtime.is_current = lambda scope: scope == runtime.snapshot.scope
    host = SimpleNamespace(
        clock=lambda: clock[0], runtime=runtime, talk=None, outputs=SimpleNamespace(motion_ready=True),
        motion=SimpleNamespace(_permits=lambda effect: effect.scope == runtime.snapshot.scope),
        coordination=None, embodied=None, behavior=None,
    )
    policy = BodyPolicy(host, SimpleNamespace(
        uses_conversation=True, uses_spoken_control=True, classify_user=read,
    ), Pose)
    host.body_policy = policy
    return host, policy, clock


def transcript(host, n, *, role="user", provisional=False, status="complete", text="Please stay still."):
    scope = host.runtime.snapshot.scope
    LoopyHost.observe_provider(host, role + "_text", at=host.clock(), utterance="provider",
                              text=text, user_utterance=f"{scope.epoch}:{scope.revision}:u:{n}",
                              provisional=provisional, status=status)


async def test_completed_user_request_can_pause_and_release_autonomous_motion():
    results = iter(["hold", "none", "release"])

    async def read(_text):
        return next(results)

    host, policy, clock = fixture(read)
    transcript(host, 1, provisional=True)
    transcript(host, 1, status="truncated")
    transcript(host, 1, status="disconnected")
    transcript(host, 1, role="assistant")
    assert policy.pending_user_text is None
    transcript(host, 1)
    await policy.decide()
    assert policy.spoken_hold and policy.hold_until == clock[0] + 20
    host.runtime.snapshot.scope = Scope(3, 2)
    policy.reset(interrupted_scope=host.runtime.snapshot.scope)
    assert policy.spoken_hold and policy.active()
    transcript(host, 2, text="It's still a nice afternoon.")
    await policy.decide()
    assert policy.spoken_hold
    transcript(host, 3, text="You can move again.")
    await policy.decide()
    assert policy.instruction == ATTEND and not policy.hold_until
    assert policy.last_spoken_control == dict(decision="release", applied=True, latency_s=0.)
    transcript(host, 3)
    assert policy.pending_user_text is None


@pytest.mark.parametrize("replacement", ["directive", "new_words", "interrupt", "expiry", "device"])
async def test_late_read_discards_after_new_authority_or_stale_input(replacement):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def read(_text):
        entered.set()
        await finish.wait()
        return "hold"

    host, policy, clock = fixture(read)
    scope = host.runtime.snapshot.scope
    transcript(host, 1)
    task = asyncio.create_task(policy.decide())
    await asyncio.wait_for(entered.wait(), 1.)
    if replacement == "directive":
        policy.direct(SimpleNamespace(scope=scope), dict(instruction="Turn to the left.", affect="calm"))
    elif replacement == "new_words":
        transcript(host, 2, text="Actually, keep moving.")
    elif replacement == "interrupt":
        host.runtime.snapshot.scope = Scope(3, 2)
        policy.reset(interrupted_scope=host.runtime.snapshot.scope)
    elif replacement == "expiry":
        clock[0] += 2.1
    else:
        host.outputs.motion_ready = False
    finish.set()
    await task
    assert not policy.hold_until and policy.last_spoken_control is None


async def test_user_read_cannot_release_a_system_two_hold():
    async def read(_text):
        pytest.fail("read a user release while System 2 owns the hold")

    host, policy, clock = fixture(read)
    scope = host.runtime.snapshot.scope
    effect = SimpleNamespace(scope=scope, expires_at=clock[0]+20)
    policy.direct(effect, dict(instruction="Stay still.", affect="calm", hold_across_interruptions=True))
    transcript(host, 1, text="You can go back to moving now.")
    await policy.decide()
    host.runtime.snapshot.scope = Scope(3, 2)
    policy.reset(interrupted_scope=host.runtime.snapshot.scope)
    transcript(host, 2, text="You can go back to moving now.")
    await policy.decide()
    assert policy.hold_until == effect.expires_at and not policy.spoken_hold
