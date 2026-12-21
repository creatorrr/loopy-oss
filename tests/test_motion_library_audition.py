"""Audition selection and bookkeeping, on a synthetic library (no dataset or robot needed)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "motion-library"))

import audition as a  # noqa: E402
import motion_library as ml  # noqa: E402

FPS = ml.FPS


def _states(pitch_deg, yaw_deg=None, roll_deg=None, seconds=3.0):
    n = int(seconds * FPS)
    t = np.arange(n) / FPS
    s = np.zeros((n, 9))
    s[:, ml.STATE_NAMES.index("pitch")] = np.radians(pitch_deg(t))
    if yaw_deg is not None:
        s[:, ml.STATE_NAMES.index("yaw")] = np.radians(yaw_deg(t))
    if roll_deg is not None:
        s[:, ml.STATE_NAMES.index("roll")] = np.radians(roll_deg(t))
    return s


class FakeLib:
    def __init__(self, items):
        self.rows = [{"prompt": p, "idea": "", "source": src} for p, src, _ in items]
        self._eps = [st for _, _, st in items]

    def __len__(self):
        return len(self._eps)

    def episode(self, ep):
        return self._eps[ep]


def _profiles(n, **overrides):
    prof = {"usable": np.ones(n, bool), "speed": np.ones(n), "scale": np.ones(n), "fit_err": np.zeros((n, 9)),
            "ears_retargeted": np.zeros(n, bool), "fade_loss": np.zeros(n), "duration": np.full(n, 3.0)}
    prof.update(overrides)
    return prof


def nod(t):
    return 10 * np.sin(2 * math.pi * 1.5 * t)


def shake(t):
    return 18 * np.sin(2 * math.pi * 1.5 * t)


def test_families_need_both_the_gist_words_and_the_shape():
    lib = FakeLib([
        ("a robot saying yes. You nod in clear robot fashion.", "claude", _states(nod)),          # yes + nods
        ("a robot saying yes. Nothing moves.", "claude", _states(lambda t: 0 * t)),              # words only
        ("a quiet shelf. Someone nods yes at you.", "astra", _states(nod)),                    # words only in scene
        ("disagreeing politely. I see it differently.", "claude", _states(lambda t: 0 * t, shake)),
    ])
    members = a.classify(lib, _profiles(len(lib)))
    assert members["yes_nod"] == [0]
    assert members["no_shake"] == [3]


def test_selection_prefers_hand_written_unslowed_clips_and_counts_members():
    items = [(f"a robot saying yes. variant {i}.", "astra", _states(nod)) for i in range(3)]
    items.append(("a robot saying yes. hand-written.", "claude", _states(nod)))
    lib = FakeLib(items)
    speed = np.array([1.0, 1.0, 1.0, 1.0])
    prof = _profiles(len(lib), speed=speed)
    plan = a.select(lib, prof, n_families=15, min_members=3)
    yes = next(e for e in plan if e["family"] == "yes_nod")
    assert yes["members"] == 4 and yes["clips"][0]["episode"] == 3 and yes["clips"][0]["role"] == "primary"
    assert yes["clips"][1]["role"] == "alternate" and yes["clips"][1]["episode"] != 3
    slowed = _profiles(len(lib), speed=np.array([1.0, 1.0, 1.0, 0.5]))
    yes2 = next(e for e in a.select(lib, slowed, 15, 3) if e["family"] == "yes_nod")
    assert yes2["clips"][0]["episode"] != 3  # a half-speed clip loses to full-speed ones despite its source


def test_rate_appends_verdicts_for_primaries_and_alternates(tmp_path):
    plan = [{"family": "yes_nod", "clips": [{"role": "primary", "episode": 10}, {"role": "alternate", "episode": 11}]},
            {"family": "no_shake", "clips": [{"role": "primary", "episode": 20}]}]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    a.rate(tmp_path, ["1=keep", "1b=drop:too stiff", "2=maybe"])
    rows = [json.loads(line) for line in (tmp_path / "ratings.jsonl").read_text().splitlines()]
    assert [(r["family"], r["episode"], r["verdict"], r["note"]) for r in rows] == [
        ("yes_nod", 10, "keep", ""), ("yes_nod", 11, "drop", "too stiff"), ("no_shake", 20, "maybe", "")]


def test_run_without_apply_touches_nothing(monkeypatch, capsys):
    monkeypatch.setattr(a, "load", lambda: (FakeLib([("a robot saying yes. x.", "claude", _states(nod))] * 3),
                                            _profiles(3)))
    monkeypatch.setattr(a, "attended", lambda *args, **kw: (_ for _ in ()).throw(AssertionError("no robot")))
    assert a.main(["run"]) == 0
    assert "preview only" in capsys.readouterr().out
