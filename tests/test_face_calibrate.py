"""Offline calibration selection; no images, network or robot."""
import pytest

from tools.calibration.loopy_face_calibrate import (
    metrics,
    private_output,
    select_threshold,
)


def row(truth, choice, confidence, split='selection', latency=0.2):
    return dict(truth=truth, choice=choice, confidence=confidence,
                split=split, latency_s=latency, error=None)


def test_selection_excludes_validation_and_blocks_false_known():
    selection = [row('Diwank','Diwank',.82), row('unknown','Diwank',.72)]
    threshold, _ = select_threshold(selection + [row('unknown','Diwank',.99,'validation')])
    assert threshold == .725
    assert metrics(selection, threshold)['false_known'] == 0
    assert metrics(selection, threshold)['correct_known'] == 1
    assert metrics([row('unknown','Diwank',.99,'validation')], threshold)['false_known'] == 1


def test_timeout_is_abstention_even_if_result_is_confident():
    stats = metrics([row('Diwank','Diwank',.99,latency=5.1)],.7)
    assert stats['correct_known'] == 0
    assert stats['abstained'] == 1
    assert stats['timeouts_or_errors'] == 1


def test_requires_positive_and_stranger_selection():
    with pytest.raises(ValueError, match='both'):
        select_threshold([row('Diwank','Diwank',.9)])
    assert select_threshold([row('Diwank','Diwank',.6),row('unknown','Diwank',.99)])[0] is None


def test_case_files_must_stay_private(tmp_path):
    from tools.calibration.loopy_face_calibrate import ROOT
    with pytest.raises(ValueError, match='outside'):
        private_output(ROOT/'private-faces')
    folder = private_output(tmp_path/'calibration')
    assert folder.stat().st_mode & 0o777 == 0o700
