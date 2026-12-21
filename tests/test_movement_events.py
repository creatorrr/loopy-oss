from types import SimpleNamespace

import pytest

from loopy.motion.body import Pose
from loopy.motion.movement_events import Movement, MovementEvents, movement_for_plan
from loopy.runtime.runtime import Scope


def plan(**kw):
    args = dict(scope=Scope(3, 0), start=2., samples=[Pose(pitch=5, right=13)]*51,
                origin=Pose(), source='autonomous')
    return movement_for_plan(**(args | kw))


def test_cues_select_requested_or_salient_plans():
    assert not plan()
    assert plan(samples=[Pose(yaw=28)]).label == 'yaw gesture'
    assert plan(source="hand_wave").label == 'hand_wave'
    assert plan(gesture='nod', source="own_speech").axis == 1
    assert plan(directed=True).source == 'autonomous'
    m = plan(request={'movement': 'nod', 'cycles': 2, 'size': 'small'})
    assert m.label == 'nod x2 small normal' and m.axis == 1
    assert not plan(samples=[], directed=True)


def test_only_writer_success_starts_a_pair_and_measurement_is_separate():
    events = MovementEvents()
    m = plan(request={'movement': 'nod'})
    events.expect(m, 2.)
    assert not events.recent
    events.written(m, 2.02)
    events.measure([0.] * 9, 2.04)
    events.measure([0., 7.5] + [0.] * 7, 2.06)
    for i in range(1, 100):
        events.written(m, 2.02 + i * .02)
    events.written(None, 4.1)
    start, end = events.recent
    assert start['id'] == end['id'] and start['phase'] == 'start' and end['phase'] == 'end'
    assert 'observation' not in start and end['observation'] == 'pitch span 7.5 deg'
    assert end['first_change_at'] == 2.06 and 'first_change_at' not in events.pending[-1][-1]
    assert not events.active


@pytest.mark.parametrize('outcome', ['interrupted', 'timeout', 'error'])
def test_one_terminal_instead_of_end_even_if_a_late_sample_arrives(outcome):
    events = MovementEvents()
    m = plan(directed=True)
    events.expect(m, 2.)
    events.written(m, 2.01)
    if outcome == "timeout":
        events.tick(2.95)
    elif outcome == "error":
        events.fail("motor link lost", 2.17)
    else:
        events.written(None, 2.1)
    events.written(m, 3.2)
    assert [e['phase'] for e in events.recent] == ['start', outcome]
    assert events.recent[-1]['reason']


def test_missing_first_packet_never_claims_start_and_stale_peer_never_gets_motion():
    events = MovementEvents()
    events.expect(plan(directed=True), 2.)
    events.tick(3.)
    assert [e['phase'] for e in events.recent] == ['timeout']
    assert 'first' in events.recent[0]['reason']
    seen = []
    provider = SimpleNamespace(movement_updates=True, offer_movement=lambda *args: seen.append(args))
    events.deliver(3., provider, 4)
    assert not seen and not events.pending


def test_backpressure_preserves_order_until_expiry():
    events = MovementEvents()
    m = Movement(Scope(4, 0), "laugh", "performance", 0., .5)
    events.written(m, .1)
    events.written(m, .5)
    provider = SimpleNamespace(movement_updates=True, offer_movement=lambda *_: False)
    events.deliver(1., provider, 4)
    assert len(events.pending) == 2
    seen = []
    provider.offer_movement = lambda e, _: seen.append(e['phase']) is None
    events.deliver(1.5, provider, 4)
    assert seen == ['start', 'end'] and not events.pending


def test_performances_report_the_largest_measured_axis_and_friendly_failure_reason():
    events = MovementEvents()
    m = Movement(Scope(4, 0), "sway", "performance", 0., .5)
    events.written(m, .1)
    for t, roll, right in [(.1, 1., 0.), (.2, 2., 15.), (.3, 17., 16.)]:
        events.measure((roll, 0., 0., 0., right, 0., 0., 0., 0.), t)
    events.written(m, .5)
    assert events.recent[-1]['observation'] == 'roll span 16.0 deg'
    events.reject(m.scope, "wave", "clearance", 2.)
    assert "posture" in events.recent[-1]['reason']


def test_an_incidental_proposal_must_actually_move_before_it_reaches_live():
    events = MovementEvents()
    for amplitude in (4., 39.):
        action = plan(samples=[Pose(yaw=40.)]*21)
        events.written(action, 2.)
        events.measure([0.]*9, 2.05)
        assert not events.pending
        events.measure([0., 0., amplitude]+[0.]*6, 2.25)
        events.written(action, 2.4)
    assert [(e['phase'], e['movement']) for e in events.recent] == [
        ('start', 'yaw gesture'), ('end', 'yaw gesture')]
    assert events.counts['quiet'] == 1


def test_short_action_uses_cached_pose_between_decisions_and_tolerates_missing_state():
    events = MovementEvents()
    m = plan(request={'movement': 'nod'}, samples=[Pose(pitch=5.)]*11)
    states = iter([Pose(), Pose(pitch=float("nan")), Pose(pitch=8.)])
    events.read_pose = lambda: next(states)
    events.expect(m, 2.)
    events.deliver(2., None, 3)
    events.written(m, 2.01)
    for t in (2.02, 2.06, 2.12):
        events.deliver(t, None, 3)
    events.written(m, 2.21)
    assert events.recent[-1]['observation'] == 'pitch span 8.0 deg'
    assert events.counts['measurement_unavailable'] == 1
