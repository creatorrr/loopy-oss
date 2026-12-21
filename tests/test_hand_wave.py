import numpy as np
import pytest

from loopy.perception.hand_wave import WaveReader


def test_wave_requires_new_exposures_and_rearms_after_the_greeting(tmp_path):
    path = tmp_path / "wave-reader.npz"
    np.savez(
        path,
        mean=np.zeros(12),
        scale=np.ones(12),
        w0=np.zeros((24, 12)),
        b0=np.zeros(24),
        w1=np.zeros((1, 24)),
        b1=np.ones(1) * 6,
        threshold=0.97,
    )
    reader = WaveReader(path)
    person = np.array(
        [
            [0.5, 0.3, 1.0],
            [0.4, 0.5, 1.0],
            [0.6, 0.5, 1.0],
            [0.36, 0.6, 1.0],
            [0.68, 0.42, 1.0],
            [0.34, 0.7, 1.0],
            [0.67, 0.28, 1.0],
        ]
    )

    def wave(t):
        return reader.sample(person, t, face=(0.4, 0.2, 0.2, 0.2))

    assert [wave(i / 4) for i in range(9)] == [False] * 4 + [True] + [False] * 4
    assert not wave(2.0)
    assert reader.status() == dict(exposures=9, landmark_windows=6, positive_windows=6, greetings=1)
    for i in range(9, 16):
        assert not reader.sample(person, i / 4, face=(0.1, 0.1, 0.1, 0.1))
    assert [wave(i / 4) for i in range(16, 22)] == [False] * 4 + [True, False]


@pytest.mark.asyncio
async def test_native_wave_waits_for_fresh_body_exposure_and_only_delivers_once():
    from loopy.perception.timed_wave import TimedWaveReader

    reader = TimedWaveReader(None)
    reader.pending = 1.1
    assert await reader.observe({"exposure": [1.0], "time": [1.2]}) is None
    assert await reader.observe({"exposure": [1.25], "time": [1.26]}) == 1.25
    assert await reader.observe({"exposure": [1.25], "time": [1.26]}) is None
    for extra in ({"system2_directed": True}, {"room_onset_age": 0.0}, {"playback_turn": "a"}):
        reader.pending = 2.0
        assert await reader.observe({"exposure": [2.1], "time": [2.1], **extra}) is None
    reader.pending = 3.0
    assert await reader.observe({"exposure": [3.7], "time": [3.7]}) is None
    reader.pending = 4.0
    reader.reset()
    assert await reader.observe({"exposure": [4.1], "time": [4.1]}) is None


@pytest.mark.asyncio
async def test_timed_wave_waits_briefly_for_room_sound_and_interrupts_an_idle_look():
    from loopy.perception.timed_wave import TimedWaveReader

    reader = TimedWaveReader(None)
    busy = {"remaining": [.40], "wave_plan_owner": "room_sound"}
    reader.pending = 10.
    assert await reader.observe(dict(busy, exposure=[10.2], time=[10.2])) is None
    assert reader.last_cue_outcome == "waiting_for_owner"
    assert await reader.observe({"exposure": [10.8], "time": [10.8], "remaining": [0.]}) == 10.8
    assert await reader.observe({"exposure": [10.9], "time": [10.9]}) is None
    reader.pending = 11.
    assert await reader.observe(dict(busy, exposure=[11.2], time=[11.2])) is None
    assert await reader.observe({"exposure": [12.3], "time": [12.3]}) is None
    assert reader.last_cue_outcome == "expired"
    reader.pending = 13.
    assert await reader.observe(dict(busy, wave_plan_owner="moving_object", wave_may_interrupt=True,
                                     exposure=[13.2], time=[13.2])) == 13.2
    assert reader.delivered == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("event", "outcome"), [
    ({"wave_plan_owner": "hand_wave"}, "already_waving"),
    ({"mirroring_face_tilt": True}, "yielded"),
    ({"sound_direction": [1., 1., .4, 0.]}, "yielded"),
])
async def test_timed_wave_during_another_social_event_is_consumed(event, outcome):
    from loopy.perception.timed_wave import TimedWaveReader

    reader = TimedWaveReader(None)
    reader.pending = 1.
    assert await reader.observe(dict(event, exposure=[1.1], time=[1.1], remaining=[.3])) is None
    assert reader.last_cue_outcome == outcome
    assert await reader.observe({"exposure": [1.4], "time": [1.4]}) is None
