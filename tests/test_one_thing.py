"""What she does unasked comes one after the other."""
import math
from dataclasses import replace

import pytest

from loopy.runtime.chest import Facts
from loopy.runtime.one_thing import APART_S, OneThing
from tests.test_chest import Scene


def test_whichever_begins_has_the_moment_to_itself():
    hers = OneThing()
    assert hers.free(0.)
    hers.begins(100., "a question")
    assert not hers.free(100. + APART_S) and hers.free(100.1 + APART_S) and hers.what == "a question"


@pytest.mark.parametrize("taken", [False, True])
async def test_she_proposes_no_game_right_after_something_else_of_hers(taken):
    s = await Scene().go()
    s.chest.message, s.chest.proposes = None, 0.
    await s.go(3, taken=taken)
    s.chest.stands, s.chest.awake_at, s.chest.quiet_at, s.chest.talked_at, s.chest.began_at = ("rest",), -math.inf, -math.inf, s.now, -math.inf
    s.chest.now = replace(s.facts, taken=taken)
    s.chest._propose(s.now)
    assert s.chest.offers == (not taken) and isinstance(s.chest.now, Facts)
