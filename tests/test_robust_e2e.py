"""The same operator rehearsal, fully synthetic and reproducible."""
from tools.evaluation.simulate_robust_runtime import simulate


async def test_robust_host_complete_rehearsal():
    result = await simulate(report=False)
    assert len(result["checks"]) == 6
    assert result["sessions"] == 2
    assert result["cloud_closed"]
    assert result["motor_writers"] == ["motor-writer"]
    assert result["synthetic_playback_samples"] > 0
    assert not result["hardware_tested"]
