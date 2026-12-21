import cv2
import numpy as np
from body_gym.visual_interest import VisualInterest, aligned_pair, displacement_features


def test_static_camera_rotation_excludes_newly_visible_borders():
    rng = np.random.default_rng(52)
    first = rng.integers(0, 256, (180, 320, 3), np.uint8)
    k = np.array([[167.0, 0, 160], [0, 139, 90], [0, 0, 1.0]])
    turn, _ = cv2.Rodrigues(np.array([0, 0.16, 0]))
    after = cv2.warpPerspective(first, k @ turn.T @ np.linalg.inv(k), (320, 180))
    old, current = aligned_pair(first, after, np.eye(3), turn, k)
    assert np.abs(old.astype(float) - current).max() <= 1


def test_displacement_identifies_the_new_patch():
    frame = np.full((96, 160, 3), 128, np.uint8)
    rng = np.random.default_rng(79)
    texture = rng.integers(20, 226, (13, 13, 3), np.uint8)
    current = frame.copy()
    current[44:57, 76:89] = texture
    frame[44:57, 70:83] = texture
    moved = displacement_features(frame, current, 12, 20, 0.8)
    static = displacement_features(current, current, 12, 20, 0.8)
    assert moved[3] >= 0.45 and moved[4] > 0.95
    assert static[3] == 0


def test_quarter_second_visual_pairs_use_corresponding_exposure_poses(monkeypatch):
    import pytest
    from body_gym import visual_interest
    from scipy.spatial.transform import Rotation

    motor = VisualInterest.__new__(VisualInterest)
    obs = dict(
        time=[.75], exposure=[0., .25, .5, .75],
        rgb=np.array([np.full((8, 8, 3), i, np.uint8) for i in range(4)]),
        poses=[[0., 0., i] for i in range(4)],
        visual_camera=dict(k=np.eye(3), mount=np.eye(4)),
    )

    class PairChecked(Exception):
        pass

    def compare(before, after, old_rotation, new_rotation, k):
        for frame, rotation in ((before, old_rotation), (after, new_rotation)):
            index = int(frame[0, 0, 0])
            np.testing.assert_allclose(rotation, Rotation.from_euler("z", index, degrees=True).as_matrix())
        assert int(after[0, 0, 0]) == int(before[0, 0, 0]) + 1
        raise PairChecked

    monkeypatch.setattr(visual_interest, "aligned_pair", compare)
    for offset in (0, 1):
        with pytest.raises(PairChecked):
            motor.locate(obs, offset=offset)
    obs["exposure"][-1] = .60
    assert motor.locate(obs) is None


def test_old_visual_exposure_is_skipped_after_progress_or_directive(monkeypatch):
    from body_gym import visual_interest

    motor = VisualInterest.__new__(VisualInterest)
    motor.revisit_deg = 4.0
    motor.gaze_gain = 0.68
    motor.configs = []
    monkeypatch.setattr(
        motor, "locate", lambda obs, offset=0: (20.0, 7.0) if offset else None
    )
    targets = []
    monkeypatch.setattr(
        visual_interest,
        "inspect_target",
        lambda bank, obs, point, configs: targets.append(point),
    )
    observation = dict(
        remaining=[0.0],
        issued=[0.0],
        exposure=[1.0, 2.0, 3.0],
        poses=[[0.0] * 9] * 3,
        state=[0.0] * 9,
    )
    motor.action(None, observation)
    assert np.allclose(targets.pop(), (13.6, 7.0))
    observation["state"][2] = 5.0
    motor.action(None, observation)
    observation["state"][2] = 0.0
    observation["issued"] = [2.5]
    motor.action(None, observation)
    assert not targets


def test_tracked_face_is_excluded_without_hiding_independent_peripheral_motion(monkeypatch):
    import torch
    from body_gym import visual_interest

    motor = VisualInterest.__new__(VisualInterest)
    logits = torch.full((1, 24, 40), -12.)
    logits[0, 10, 20], logits[0, 8, 35] = 8., 6.
    motor.model = lambda data: logits.clone()
    motor.mean, motor.scale = np.zeros(13), np.ones(13)
    motor.weights, motor.threshold = np.r_[0., np.ones(13)], .5
    chosen = []
    def features(prev, curr, iy, ix, score):
        chosen.append((iy, ix))
        return np.ones(13)
    monkeypatch.setattr(visual_interest, "displacement_features", features)
    obs = dict(time=[.5], exposure=[0., .25, .5], poses=[[0.]*9]*3,
               rgb=np.zeros((3, 96, 160, 3), np.uint8),
               visual_camera=dict(k=np.array([[90.,0.,80.],[0.,90.,48.],[0.,0.,1.]]), mount=np.eye(4)))
    assert motor.locate(obs) is not None and chosen[-1] == (10, 20)
    tracked = obs | dict(tracking_face=True, tracked_face_box=[.4,.3,.2,.3])
    assert motor.locate(tracked) is not None and chosen[-1] == (8, 35)
    assert motor.locate(tracked, offset=1) is None


def test_gemma_processor_receives_tracker_text_separately_from_the_instruction(monkeypatch):
    from types import SimpleNamespace

    import pytest
    from body_gym import policy

    class Captured(Exception):
        pass
    captured = []
    class Processor:
        image_token = "<image>"
        def __call__(self, **kwargs):
            captured.append(kwargs["text"][0])
            raise Captured()
    host = SimpleNamespace(external_audio=True, processor=Processor())
    monkeypatch.setattr(policy, "numeric", lambda obs: [])
    note = "The tracked face moved to Loopy's left."
    obs = dict(rgb=np.zeros((2, 6, 6, 3), np.uint8), audio=np.zeros(32), system="Be playful.",
               instruction="Hold still.", affect="calm", tracker_update=note)
    for ablation in (None, "vision"):
        with pytest.raises(Captured):
            policy.Policy.encode(host, [obs], ablate=ablation)
    assert "Hold still." in captured[0] and "Camera observation: " + note in captured[0]
    assert "Hold still." in captured[1] and note not in captured[1]
