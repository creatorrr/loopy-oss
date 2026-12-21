import json

import pytest
from body_gym.scene import ROOMS, room_splits


def test_legacy_bakes_and_declared_room_splits(tmp_path):
    assert room_splits(tmp_path) == ROOMS
    splits = {"train": ["a", "b"], "validation": ["c"], "test": ["d"]}
    path = tmp_path / "room-splits.json"
    path.write_text(json.dumps(splits))
    assert room_splits(tmp_path) == splits
    splits["test"].append("b")
    path.write_text(json.dumps(splits))
    with pytest.raises(ValueError, match="unique"):
        room_splits(tmp_path)
