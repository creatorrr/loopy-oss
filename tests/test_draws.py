"""What she draws for the screen on her chest: that nothing but shapes comes of what a model writes, what leaves the house for it, and when a drawing stands there. Everybody here is made up."""
import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from loopy.operator import chest_cards as cards
from loopy.operator import chest_sketch as sketch
from loopy.providers import draws, gpt_tools
from loopy.providers.gpt_context import APPEND_BYTES, encode
from loopy.runtime import chest as c
from tests.test_chest import ASLEEP, NOON, Scene
from tests.test_snaps import texts

TEAPOT = """paper .9
shape .35 0,520 480,500 480,690 0,690
blob .05 120,300 240,220 360,300 350,500 130,500
oval 240 212 40 16 .05
line 26 .05 355,340 420,330 400,440 345,450
line 10 1 190,380 240,410 290,380
oval 200 340 14 14 1 0
box 260 326 28 28 14 1
loopy 90 600 .5 -8"""


def test_a_drawing_has_the_greys_of_the_paper_and_her_title():
    dots = np.asarray(sketch.drawn(TEAPOT, "No comment"))
    assert dots.shape == (800, 480) and {*np.unique(dots)} <= {0, 85, 170, 255} and cards.greys(dots)
    assert dots[sketch.HIGH:, :20].min() == 255 and (dots[sketch.HIGH:] == 0).sum() > 2000 and not (dots[-1] == 0).any()  # and no letter is cut off
    assert len(cards.packed(sketch.drawn(TEAPOT, "No comment"))) < 80_000
    bare = np.asarray(sketch.drawn(TEAPOT, "ठंडा शहद"))  # which she can't write
    assert (bare[sketch.HIGH + 20:] == 85).mean() > .7  # so the table goes on to the foot of it


def test_whatever_is_no_shape_is_left_out():
    whole = np.asarray(sketch.drawn(TEAPOT, "x")).tobytes()
    noise = ("Here is your picture:\n```\n" + TEAPOT + "\n```\nimport os\noval 1 2\noval nan 3 4 5 .5\noval 1e9 3 4 5 .5\nshape .5 1,2\nline 5 .5 3,4,5 6,7\nrun rm\nblob x 1,2 3,4 5,6\n\n")
    assert np.asarray(sketch.drawn(noise.replace("Here is your picture:\n```\n", ""), "x")).tobytes() == whole
    assert sketch.drawn(noise, "x") is not None
    for nothing in ("", "I can't draw that.", "paper .5", "paper 1\n" + "oval 200 200 90 90 1\n" * 9, "oval 5 5 5 5 .5"):  # white on white shows nothing
        assert sketch.drawn(nothing, "x") is None
    assert sketch.drawn("paper .9\n" + "oval 240 300 90 2900 .2 9\nblob 7 1,1 9,9 3,8\n" * 5000) is not None  # nor does a madman keep it busy


@pytest.mark.parametrize("title, high", [("Boss", 40), ("You, roughly.", 38), ("Quite the captain", 26), ("Much too long a title for so small a glass", 0), ("", 0), (None, 0), ("शहद", 0)])
def test_the_title_is_as_large_as_it_can_be_or_not_there(title, high):
    assert (sketch.title_high(title) >= high) if high else sketch.title_high(title) == 0


class Paints:
    """A model that writes what it is told to."""

    def __init__(self, text=TEAPOT, status=200):
        self.text, self.status, self.asked = text, status, []

    def __call__(self, request):
        self.asked.append(json.loads(request.content))
        return httpx.Response(self.status, json=dict(output=[dict(type="reasoning"), dict(type="message", content=[dict(type="output_text", text=self.text)])],
                                                     usage=dict(input_tokens=1000, output_tokens=900, input_tokens_details=dict(cached_tokens=500))))


def artist(paints, folder=None, **more):
    return draws.Artist("key", folder=folder, names=lambda: ("Ada Lee", "Bruno", "I"), transport=httpx.MockTransport(paints), **more)


async def test_no_name_leaves_the_house_and_no_picture_that_is_not_needed(tmp_path):
    paints = Paints()
    one = artist(paints, tmp_path, glance=lambda: b"jpeg")
    picture = await one.draw("Ada, Bruno's tailor, as I see her", "Ada, roughly")
    asked = json.dumps(paints.asked[0]["input"])
    assert picture is not None and "Ada" not in asked and "Bruno" not in asked and "this person's tailor, as I see her" in asked and "image" not in asked and "roughly" not in asked and paints.asked[0]["store"] is False
    await one.draw("the one before me", seen=True)
    assert base64.b64encode(b"jpeg").decode() in json.dumps(paints.asked[1]) and draws.SEEN.strip()[:40] in json.dumps(paints.asked[1])
    assert abs(one.purse.spent - 2 * (500 * draws.READ_USD + 500 * draws.KEPT_USD + 900 * draws.WRITE_USD)) < 1e-6 and not one.broke
    one.purse.spend(draws.DAY_USD)
    for _ in range(100):  # another thread writes it down
        if (tmp_path / "drawn.json").exists() and max(json.loads((tmp_path / "drawn.json").read_text()).values()) >= draws.DAY_USD:
            break
        await asyncio.sleep(.02)
    assert one.broke and artist(paints, tmp_path).broke  # also after a restart
    await one.close()


def test_her_camera_lends_no_picture_with_somebody_in_it_who_asked_to_be_forgotten(monkeypatch):
    ada = SimpleNamespace(name="Ada", unkept=False, seen=48.)
    host = SimpleNamespace(clock=lambda: 50., keepsake=SimpleNamespace(people=[ada]), hub=SimpleNamespace(video_snapshot=lambda max_age: SimpleNamespace(jpeg=b"jpeg")))
    one = c.easel(host, None, "key", lambda: ("Bruno",))
    assert one.glance() == b"jpeg" and one.names() == {"Ada", "Bruno"}
    ada.unkept = True
    assert one.glance() is None
    ada.seen = 30.
    assert one.glance() is None  # nor once they are out of view: the picture may be the first with them in it again
    ada.unkept, host.hub.video_snapshot = False, lambda max_age: None
    assert one.glance() is None


class Hand:
    """An artist who is in no hurry."""

    def __init__(self, picture="teapot", broke=False):
        self.picture, self.broke, self.asked, self.go = sketch.drawn(TEAPOT, "No comment") if picture else None, broke, [], asyncio.Event()

    async def draw(self, what, title="", *, seen=False):
        self.asked.append((what, title, seen))
        await self.go.wait()
        return self.picture


async def easel(folder=None, **how):
    s = Scene(folder)
    s.chest.artist = Hand(**how)
    return await s.go(20)


async def drawn(s):
    s.chest.artist.go.set()
    await asyncio.gather(s.chest.draws, return_exceptions=True)
    return await s.go()


async def test_a_drawing_comes_up_when_it_is_done_and_she_hears_what_it_became():
    s = await easel()
    answer = s.chest.wish("draw", "a kettle  that holds a grudge", "“No comment”", True)
    assert answer["accepted"] and answer["status"] == "drawing" and s.shows == "rest" and s.chest.wish("draw", "a hat")["result"] == c.DRAWS_ALREADY
    await s.go(5)
    assert s.shows == "rest"  # which stands until then
    await drawn(s)
    assert s.shows == "drawing" and s.glass.has(s.chest.artist.picture) and s.chest.artist.asked == [("a kettle that holds a grudge", "No comment", True)] and not s.glass.kept
    await s.go(10)
    assert "a kettle that holds a grudge. Below it, in your hand: “No comment”. They can all see it and you can't." in s.chest.account()
    assert s.heard("what you have just drawn yourself") == [False] and s.heard("It stands there now") == [True] and not s.heard("game is over")
    assert all(len(encode(content).encode()) < APPEND_BYTES for content, _ in s.told)
    assert s.chest.wish("take_down")["accepted"]
    await s.go()
    assert s.shows == "rest" and s.chest.wish("take_down")["status"] == "nothing_there"


async def test_she_needs_no_occasion_to_speak_if_she_has_said_something_already():
    s = await easel()
    s.chest.wish("draw", "a hat")
    await drawn(s)
    s.says(True, "There. My best kettle.")
    await s.go(20)
    assert not s.heard("It stands there now")


async def test_it_stands_until_the_next_thing_a_game_or_her_sleep(tmp_path):
    for ends, then in ((lambda s: s.chest.wish("write", "Do not polish"), "message"), (lambda s: s.chest.wish("play"), "word"), (lambda s: s.go(awake=False, voice=None), "not in")):
        s = await easel(tmp_path)
        s.chest.wish("draw", "a hat")
        await drawn(s)
        if (left := ends(s)) is not None and asyncio.iscoroutine(left):
            await left
        await s.go()
        assert s.shows == then and s.chest.drawing is None, then
        s.chest.message = None
        await s.go(awake=True, voice=(2, 0))
        assert s.shows in ("rest", "word")


async def test_a_drawing_that_she_was_at_as_she_fell_asleep_is_not_there_when_she_wakes():
    s = await easel()
    s.chest.wish("draw", "a hat")
    await s.go(awake=False, voice=None)
    await s.go(awake=True, voice=(2, 0))
    await drawn(s)
    assert s.chest.drawing is None and s.chest.draws.cancelled()


async def test_a_name_that_is_also_a_word_stays_here():
    one = draws.Artist("key", names=lambda: ("May Lee", "June"), transport=httpx.MockTransport(Paints()))
    assert one.nameless("May and June, who may dance") == "this person and this person, who may dance"
    await one.close()


async def test_what_is_wanted_meanwhile_goes_first(tmp_path):
    s = await easel()
    s.chest.wish("draw", "a hat")
    s.chest.wish("write", "Gone rowing")
    await drawn(s)
    assert s.shows == "message" and s.chest.drawing is None
    s = await easel()
    s.chest.wish("draw", "a hat")
    s.chest.wish("play")
    await drawn(s)
    assert s.shows == "word" and s.chest.secret and s.chest.wish("draw", "a hat")["result"] == c.NOT_IN_A_GAME


async def test_her_own_words_make_room_and_those_of_others_only_if_they_say_so():
    s = await easel()
    s.chest.wish("write", "I distrust all kazoos")
    assert s.chest.message.hers and s.chest.wish("draw", "a hat")["accepted"]
    await drawn(s)
    assert s.shows == "drawing" and s.chest.message is None
    s = await easel()
    s.chest.wish("write", "Soup at eight")
    await s.go()
    assert s.chest.wish("draw", "a hat")["status"] == "ask_first" and not s.chest.artist.asked
    s.now += c.ASKS_S + 1
    s.says(False, "Sure, it may step aside.")
    assert s.chest.wish("draw", "a hat")["accepted"]
    await drawn(s)
    assert s.shows == "drawing"
    s.chest.wish("take_down")
    await s.go()
    assert s.shows == "message" and s.chest.message.text == "Soup at eight"  # it is still theirs


async def test_what_does_not_work_she_says_and_what_stood_there_stays():
    s = await easel(picture="")
    s.chest.wish("write", "I distrust all kazoos")
    await s.go()
    s.chest.wish("draw", "a hat")
    await drawn(s)
    assert s.shows == "message" and s.heard(c.SMUDGED[0]) == [True]
    s = await easel(broke=True)
    assert s.chest.wish("draw", "a hat")["result"] == c.NO_PENCILS and s.chest.wish("draw", " ")["accepted"] is False
    s = await easel()
    s.glass.up = False
    assert s.chest.wish("draw", "a hat")["status"] == "unavailable"


async def test_a_drawing_is_kept_nowhere(tmp_path):
    s = await easel(tmp_path)
    s.chest.wish("draw", "Ada as a lighthouse", "Boss")
    await drawn(s)
    await asyncio.sleep(.05)
    assert "lighthouse" not in "".join(f.read_text() for f in Path(tmp_path).glob("*")) and "lighthouse" not in json.dumps(s.chest.status(), default=str)
    await s.chest._leave()
    assert s.glass.has(cards.rest())
    assert c.Chest(s.glass, lambda: ASLEEP, s.tell, tmp_path, clock=lambda: 0., today=lambda: NOON).drawing is None


def test_only_with_the_switch_is_she_told_that_she_draws():
    off, tools = texts()
    assert "You can't draw on it yet." in off and tools["chest"]["parameters"]["properties"].keys() == {"what", "words"} and "draw" not in tools["chest"]["parameters"]["properties"]["what"]["enum"]
    on, tools = texts(draws=True)
    assert "You can't draw on it yet." not in on and "‘draw me’" in on and "draw" in tools["chest"]["parameters"]["properties"]["what"]["enum"] and tools["chest"]["parameters"]["required"] == ["what"]
    name, args = gpt_tools.Functions(tools.values()).parse(dict(name="chest", arguments=json.dumps(dict(what="draw", words="a hat", title="Boss", in_view=False)))) or (None, None)
    assert name == "chest" and args == dict(what="draw", words="a hat", title="Boss", in_view=False)
