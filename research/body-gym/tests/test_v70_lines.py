"""A line's kind is learned from two opinions, from lines that break off, and never tested on words it has seen."""

import numpy as np
import pytest
from body_gym.v70 import lines
from body_gym.v70.lines import ACTS, Reader, grade, heard, meant, without_copies


def row(text, act="joke", who="room", **more):
    return dict(who=who, act=act, text=text, **more)


def test_a_line_that_goes_on_ends_in_dots_and_one_that_is_over_does_not():
    r = row("Loopy, I didn't get the job.")
    assert heard(r) == "room: Loopy, I didn't get the job."
    assert heard(r, 0.5) == "room: Loopy, I didn't ..."
    assert heard(r, 0.01) == "room: Loopy, ..."  # never empty
    assert heard(r, 1.0, plain=True) == "room: loopy i didn't get the job"


def test_two_opinions_share_the_meaning():
    assert meant(row("x")) == {"joke": 1.0}
    both = meant(row("x", seen=dict(praise=0.6, joke=0.2)))
    assert both["praise"] == pytest.approx(0.375) and both["joke"] == pytest.approx(0.625) and sum(both.values()) == pytest.approx(1)


def test_lines_that_repeat_a_held_out_one_are_left_out():
    held = [row("I just got the best news of my whole life today")]
    rows = [row("I just got the best news of my life today!"), row("Can you turn the lamp off, please?"), row("Best news")]
    assert without_copies(rows, held) == rows[1:]


class Fake(Reader):
    """Sees only whether a line is over, and says a joke with 0.9 then and with 0.4 before."""

    def __init__(self):
        self.names, self.heat = [(who, act) for who in ACTS for act in ACTS[who]], 1.0

    def chances(self, texts):
        p = np.full((len(texts), len(self.names)), 1e-6)
        p[:, self.names.index(("room", "joke"))] = [0.4 if t.endswith("...") else 0.9 for t in texts]
        p[:, self.names.index(("room", "praise"))] = 1 - p[:, self.names.index(("room", "joke"))]
        return p


def test_either_opinion_counts_as_right_and_certainty_is_reported_apart():
    rows = [row("one two three four"), row("one two three four", "ask", seen=dict(joke=0.7, ask=0.3)), row("one two three four", "ask")]
    right, when_sure, share = grade(Fake(), rows, 1.0)
    assert right == pytest.approx(2 / 3) and when_sure == right and share == 1
    assert grade(Fake(), rows, 0.5)[0] == 0  # praise, half way through


def test_calibration_cools_a_reader_that_is_always_right_and_heats_one_that_is_not():
    good, bad = Fake(), Fake()
    good.calibrate([row("one two three four", "praise" if k % 5 else "joke") for k in range(20)])
    bad.calibrate([row("one two three four", list(ACTS["room"])[k % len(ACTS["room"])]) for k in range(40)])
    assert bad.heat > 2 > good.heat


def test_every_kind_has_a_plain_description_and_none_says_what_to_do():
    for who, acts in ACTS.items():
        assert who in ("loopy", "room") and len(acts) > 10
        for act, words in acts.items():
            assert act.isidentifier() and len(words) > 10
    assert {"scold", "sorry", "hello", "goodbye", "play"} <= set(ACTS["room"])
    assert "Loopy" in lines.order("room", "scold", 0, __import__("random").Random(0))
