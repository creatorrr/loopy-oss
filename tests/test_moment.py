"""One thing that happened to Loopy, kept with when, where, who and how it felt. Everybody here is made up."""
from datetime import datetime

import pytest

from loopy.book.moment import Moment, Moments
from loopy.book.shelf import Room, Shelf

T = datetime(2026, 5, 4, 18).timestamp()


def test_what_is_not_known_stays_empty_and_is_filled_in_by_whoever_knows_it(tmp_path):
    moments = Moments(Shelf(tmp_path))
    one = moments.add(Moment(began=T, who=("Ada",)))
    assert (one.id, one.where, one.facing, one.pleased, one.what, one.ended, one.weight) == ("m-1", "", None, None, "", T, 0.)
    moments.learn("m-1", where="desk", facing=-40., pleased=.5)
    assert moments.learn("m-1", where="boathouse", pleased=-.5, what="I won.").where == "desk"  # what is known is not written over
    assert moments.learn("m-1", where="boathouse", over=True).where == "boathouse" and moments.learn("m-9", where="desk") is None
    again = Moments(Shelf(tmp_path)).all
    assert again == moments.all and again[0].pleased == .5 and again[0].what == "I won."


def test_they_are_found_by_place_day_person_and_source(tmp_path):
    moments = Moments(Shelf(tmp_path))
    moments.add(Moment(began=T, who=("Ada",), where="desk", of=("c-1",)))
    moments.add(Moment(began=T + 86400, who=("Ada", "Bruno"), where="desk", hear=("Ada",)))
    moments.add(Moment(began=T + 86401, where="shelf", kind="dream"))
    ids = lambda found: [m.id for m in found]  # noqa: E731
    assert ids(moments.here("desk")) == ["m-2", "m-1"] and ids(moments.here("")) == [] and ids(moments.with_("ada")) == ["m-2", "m-1"]
    assert ids(moments.on(datetime.fromtimestamp(T).date())) == ["m-1"] and ids(moments.of("c-1")) == ["m-1"]
    assert ids(moments.tell(Room(frozenset({"Bruno"})))) == ["m-3", "m-1"]


def test_forgetting_takes_the_picture_and_the_number_never_comes_back(tmp_path):
    shelf = Shelf(tmp_path)
    moments = Moments(shelf)
    moments.add(Moment(began=T, picture="a.jpg", of=("c-1", "M-1")))
    moments.add(Moment(began=T, picture="b.jpg"))
    assert moments.forget({"M-1"}) == ["a.jpg"] and [m.id for m in moments.all] == ["m-2"]
    assert moments.forget({"m-2"}) == ["b.jpg"] and moments.forget({"m-2"}) == []
    assert Moments(Shelf(tmp_path)).add(Moment(began=T)).id == "m-3" and "a.jpg" not in (tmp_path / "gone.json").read_text()


@pytest.mark.parametrize("wrong", [dict(began=0.), dict(began=float("nan")), dict(began=T, kind="guess"), dict(began=T, pleased=2.), dict(began=T, stirred=-.1), dict(began=T, facing=270.)])
def test_a_moment_that_cannot_be_is_refused(wrong):
    with pytest.raises(ValueError):
        Moment(**wrong)


def test_a_strong_feeling_weighs_more_than_none():
    assert Moment(began=T, pleased=-1., stirred=1.).weight == 1. > Moment(began=T, pleased=.5).weight > Moment(began=T).weight == 0.
