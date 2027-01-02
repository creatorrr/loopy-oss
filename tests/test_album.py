"""Her photo album: what lies on the disk, how a picture is chosen, taken, found and taken out, and its way to her store. Everybody and every picture here is made up."""
import asyncio
import json
import math
import stat
import time
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest

from loopy.book import album as albums
from loopy.book.album import Album, goes, send_pictures, written
from loopy.book.memory import GONE, ON_ITS_WAY
from loopy.book.shelf import ANYONE, Room, Shelf
from loopy.book.store import Lost, Refused, Store
from loopy.perception.best_shot import Seen, Shot, choose
from loopy.providers import gpt_tools
from loopy.providers.gpt_context import APPEND_BYTES
from loopy.providers.gpt_keepsake import Reminder
from loopy.providers.outside import message
from loopy.providers.talk_notes import LOOPY, TalkNotes
from loopy.runtime import album as taking
from loopy.runtime.album import HAT_S, Photographer, line_of, mounted
from loopy.runtime.one_thing import OneThing
from loopy.runtime.runtime import State

ADA, BRUNO, GUEST = Room(frozenset({"Ada"})), Room(frozenset({"Bruno"})), Room(frozenset({"Ada"}), True)
HOME = ("Ada", "Bruno")
DAY = 86400.


def picture(seed=0):
    noise = np.random.default_rng(seed).integers(0, 255, (72, 128, 3), np.uint8)
    return cv2.resize(noise, (1280, 720), interpolation=cv2.INTER_NEAREST)


JPEG = cv2.imencode(".jpg", picture())[1].tobytes()


@pytest.fixture
def album(tmp_path):
    shelf = Shelf(tmp_path / "book")
    shelf.write("book", dict(home=list(HOME), reads=["Bruno"], ids={}, pages=[dict(subject=n, person=True, ask="?") for n in HOME]))
    shelf.load()
    return Album(shelf)


def filled(album):
    rows = [(1, ["Ada"], "She folds, I supervise.", "boat paper fold", HOME), (6, HOME, "Nobody waited for my speech.", "pumpkin candles harvest", HOME),
            (9, ["Ada"], "It played for a second.", "trombone slide tape", ("Ada",)), (12, [], "He sat before anybody asked.", "goose biscuit visit", ANYONE)]
    out = []
    for days, who, line, words, hear in rows:
        one = album.keep(JPEG, began=time.time() - days * DAY, who=who, strangers=not who, hear=hear, words=words.split())
        out.append(album.says(one.id, line))
    return out


# On the disk.


def test_a_picture_is_for_this_user_alone_and_belongs_to_one_moment(album):
    one = album.keep(JPEG, began=time.time(), who=("Ada",), hear=HOME, words=["boat"])
    file = album.file(one)
    assert file.read_bytes() == JPEG and stat.S_IMODE(file.stat().st_mode) == 0o600 and stat.S_IMODE(file.parent.stat().st_mode) == 0o700
    assert album.says(one.id, "Dry.").what == "Dry." and album.says(one.id, "Another.").what == "Dry." and album.says("m-9", "None.") is None
    again = Album(Shelf(album.shelf.folder))
    assert [(m.id, m.what, m.who, m.picture) for m in again] == [(one.id, "Dry.", ("Ada",), file.name)] and again.rows[one.id]["state"] == "waiting"


def test_she_finds_the_picture_that_is_meant_and_only_what_everybody_here_may_hear(album):
    boat, pumpkin, trombone, goose = filled(album)
    find = lambda question, room=ADA: album.find(question, room)  # noqa: E731
    assert find("Do I remember when Ada folded a paper boat?") == boat and find("How many candles were on the pumpkin?") == pumpkin
    assert find("What about the trombone?") == trombone and find("What about the trombone?", BRUNO) is None and find("What about the trombone?", GUEST) is None
    assert find("Do I remember the goose with the biscuit?", GUEST) == goose and find("What was the boat like?", GUEST) is None
    assert find("What is my last picture?") == boat and find("What did I do with Ada yesterday?") is None and find("Who made me?") is None
    album.put_away({boat.id})
    assert find("Do I remember the paper boat?") is None and find("What is my last picture?") == pumpkin
    assert "Your line for it: “Nobody waited for my speech.”" in album.tells(pumpkin) and "Ada and Bruno" in album.tells(pumpkin) and "somebody you don't know" in album.tells(goose)


def test_what_is_taken_out_is_gone_with_its_file_its_moment_and_its_number(album):
    boat, pumpkin, *_ = filled(album)
    assert album.take_out({boat.id, "m-99"}) == 1 and not album.file(boat).exists() and album.file(pumpkin).exists()
    assert boat.id not in {m.id for m in album} and boat.id not in album.rows and not album.shelf.gone.keys() & {"M-1"}
    assert "supervise" not in "".join(f.read_text() for f in album.shelf.folder.glob("*.json"))
    assert album.keep(JPEG, began=time.time()).id not in {boat.id, pumpkin.id}


def test_what_was_forgotten_in_another_way_takes_its_picture_along(album):
    boat, pumpkin, trombone, goose = filled(album)
    with album.change() as rows:
        rows[boat.id].update(state="sent", ids=["M-BOAT"])
    album.shelf.forget({"M-BOAT"}, "because")[0]()
    album.moments.forget({pumpkin.id})
    lonely = album.folder / "20200101-000000-abcd.jpg"
    lonely.write_bytes(JPEG)
    import os
    os.utime(lonely, (1, 1))
    assert album.sweep() == 2 and {m.id for m in album} == {trombone.id, goose.id} and sorted(f.name for f in album.folder.glob("*")) == sorted((trombone.picture, goose.picture))


# To her store.


class Hers:
    """A store that keeps what it is given, or does what it is told to."""

    def __init__(self, *does):
        self.does, self.files, self.memories, self.asked = list(does), {}, {}, []

    async def deposit(self, name, kind, data, key):
        self.files.setdefault(f"memstore://files/{key}", data)
        return f"memstore://files/{key}"

    async def record(self, text, at, files=()):
        self.asked.append((text, at, files))
        how = self.does.pop(0) if self.does else "saved"
        if how != "refused":
            self.memories[f"M-{len(self.memories) + 1}"] = (text, files[0])
        if how == "lost":
            raise Lost("ReadTimeout")
        if how == "refused":
            self.memories = {}
            raise Refused("no")
        if how == "spent":
            raise Refused("daily_cap_reached")
        return [f"M-{len(self.memories)}"] if how == "saved" else None

    async def holders(self, address, about):
        return [i for i, (_, file) in self.memories.items() if file == address]


def night(album, store):
    out = []
    return asyncio.run(send_pictures(Shelf(album.shelf.folder), store, out.append)), Album(Shelf(album.shelf.folder)), out


def test_picture_and_line_become_one_memory_and_what_is_private_stays(album):
    boat, pumpkin, trombone, goose = filled(album)
    store = Hers()
    sent, after, told = night(album, store)
    assert sent == 3 and len(store.files) == 3 and after.rows[trombone.id]["state"] == "waiting" and not any("trombone" in t or "played" in t for t, *_ in store.asked)
    text, at, files = next(row for row in store.asked if "Nobody waited" in row[0])
    assert "In it: Ada and Bruno." in text and "“Nobody waited for my speech.”" in text and store.files[files[0]] == JPEG and at.startswith("20")
    assert after.rows[pumpkin.id]["ids"][0] in next(m for m in after if m.id == pumpkin.id).of and not any("Ada" in line for line in told)
    assert night(album, store)[0] == 0 and len(store.asked) == 3  # and never twice
    after.take_out({pumpkin.id}, "She asked.")
    assert [row["state"] for row in after.shelf._file("gone", []) if row["id"].startswith("M-")] == ["asked"]


@pytest.mark.parametrize("taken_out", [False, True])
def test_a_lost_answer_is_looked_for_by_the_file_and_never_sent_twice(album, taken_out):
    one = album.keep(JPEG, began=time.time(), who=("Ada",), hear=HOME)
    store = Hers("lost")
    assert night(album, store)[0] == 0
    after = Album(Shelf(album.shelf.folder))
    assert after.rows[one.id]["state"] == "sending"
    if taken_out:
        after.take_out({one.id}, "She asked.")
        assert after.rows[one.id]["state"] == "unwanted" and not list(after) and not after.file(one).exists()
    _, after, _ = night(after, store)
    assert len(store.asked) == 1
    if taken_out:
        assert one.id not in after.rows and [row["id"] for row in after.shelf._file("gone", []) if row["id"].startswith("M-")] == ["M-1"]
    else:
        assert after.rows[one.id]["state"] == "sent" and after.rows[one.id]["ids"] == ["M-1"]


def test_an_answer_that_never_came_is_tried_once_more_and_then_left(album):
    one = album.keep(JPEG, began=time.time(), who=("Ada",), hear=HOME)
    store = Hers("lost", "lost")
    for wanted in ("waiting", "here"):
        night(album, store)
        store.memories = {}
        after = Album(Shelf(album.shelf.folder))
        with after.change() as rows:
            rows[one.id]["sent_at"] -= 2 * albums.UNSURE_S
        _look = asyncio.run(albums._look_for(after, one.id, after.rows[one.id], store, lambda text: None))
        assert after.rows[one.id]["state"] == wanted
    assert len(store.asked) == 2


def test_refusals_and_a_day_without_money(album):
    one = album.keep(JPEG, began=time.time(), who=("Ada",), hear=HOME)
    with pytest.raises(Refused, match="daily_cap"):
        night(album, Hers("spent"))
    assert Album(Shelf(album.shelf.folder)).rows[one.id]["state"] == "waiting"
    for _ in range(albums.TRIES):
        night(album, Hers("refused"))
    assert Album(Shelf(album.shelf.folder)).rows[one.id]["state"] == "here"
    other = album.keep(JPEG, began=time.time(), hear=HOME)
    assert night(album, Hers("noop"))[1].rows[other.id]["state"] == "here"


def test_only_what_everybody_who_reads_there_may_hear_goes():
    shelf = SimpleNamespace(book=dict(reads=["Bruno"]))
    m = lambda hear: SimpleNamespace(hear=hear)  # noqa: E731
    assert goes(shelf, m(ANYONE)) and goes(shelf, m(HOME)) and not goes(shelf, m(("Ada",))) and not goes(shelf, m(("Bruno",))) and not goes(shelf, m(()))
    assert not goes(SimpleNamespace(book=dict(reads=None)), m(HOME))


def test_the_file_goes_where_her_store_says_without_her_key_and_nowhere_else():
    seen = []

    def takes(request):
        seen.append((str(request.url), request.headers.get("authorization"), request.content))
        return httpx.Response(200, json={})

    class Session:
        def __init__(self, way):
            self.way = way

        async def call_tool(self, name, args):
            from mcp.types import CallToolResult, TextContent
            row = dict(thread_id="t") if name == "checkin" else dict(uri="memstore://files/1", method="PUT", upload_url=self.way, headers={"Authorization": "Bearer ticket"})
            if name == "recall":
                row = dict(answer="", sources=[dict(id="M-1", files=[dict(uri="memstore://files/1")]), dict(id="M-2", files=[]), dict(id="M-3")])
            return CallToolResult(content=[TextContent(type="text", text=json.dumps(row))])

    def store(way):
        one = Store("a-secret-key", files=httpx.MockTransport(takes))
        one.session = Session(way)
        return one
    assert asyncio.run(store("https://app.mem.store/files/upload/1").deposit("a.jpg", "image/jpeg", b"abc", "k")) == "memstore://files/1"
    assert seen == [("https://app.mem.store/files/upload/1", "Bearer ticket", b"abc")]
    assert asyncio.run(store("https://app.mem.store/x").holders("memstore://files/1", "a boat")) == ["M-1"]
    for wrong in ("http://app.mem.store/x", "https://mem.store.example.com/x", "https://evilmem.store/x"):
        with pytest.raises(Refused):
            asyncio.run(store(wrong).deposit("a.jpg", "image/jpeg", b"abc", "k"))
    assert len(seen) == 1


# Which picture.


def face(x, open_=.3, wide=.2):
    """A row of the worker with eyes that are so far open."""
    marks = [[0., 0.] for _ in range(43)]
    for at, middle in ((0, x + .3 * wide), (19, x + .7 * wide)):
        half, tall = .04 * wide / .2, .04 * wide / .2 * open_ * 1280 / 720
        marks[at:at + 6] = [[middle - half, .4], [middle + half, .4], [middle, .4 + tall], [middle, .4 + tall], [middle, .4 - tall], [middle, .4 - tall]]
    return [x, .2, x + wide, .7, .9, marks, None]


def shots(*rows, seed=0):
    """Each is (blur, degrees a second)."""
    return [Shot(cv2.GaussianBlur(picture(seed), (0, 0), blur) if blur else picture(seed), float(n), pace) for n, (blur, pace) in enumerate(rows)]


def looking(rows, of):
    return lambda frame: dict(faces=rows[next(n for n, s in enumerate(of) if s.frame is frame)])


def test_the_picture_with_open_eyes_and_whole_faces_that_is_sharp_is_the_one():
    few = shots((0, 1.), (0, 1.), (6, 1.), (0, 1.), (0, 60.))
    best, seen = choose(few, looking([[face(.1, .05), face(.6)], [face(.1), face(.9)], [face(.1), face(.6)], [face(.1), face(.6)], [face(.1), face(.6)]], few))
    assert best.at == 3. and len(seen.faces) == 2 and seen.trouble == ""


def test_the_picture_is_from_about_the_shutter_and_from_before_it_if_somebody_blinks_there():
    """The shutter goes at the end of the second that counts, so there is hardly anything after it."""
    second = [s._replace(at=10. + .067 * n) for n, s in enumerate(shots(*[(0, 0.)] * 17))]  # which is as many as she takes, with the shutter at 11
    smile = [[face(.1), face(.6)]] * 17
    assert abs(choose(second, looking(smile, second), clicked=11.)[0].at - 11.) < .04
    startled = [[face(.1), face(.6, .05 if s.at > 10.7 else .3)] for s in second]
    assert 10.6 < choose(second, looking(startled, second), clicked=11.)[0].at < 10.7  # the last one in which nobody blinks
    early = [s._replace(pace=20. if s.at > 10.2 else 0.) for s in second]
    assert choose(early, looking(smile, second), clicked=11.)[0].at < 10.2  # as good as any other, if she moved in those


def test_whoever_has_narrow_eyes_is_not_taken_to_blink_and_a_false_face_does_not_win():
    few = shots((0, 1.), (0, 1.), (0, 1.), (0, 1.), (0, 1.), (0, 1.))
    best, seen = choose(few, looking([[face(.3, .16)], [face(.3, .17)], [face(.3, .05)], [face(.3, .17)], [face(.3, .16)], [face(.1), face(.3), face(.6)]], few))
    assert len(seen.faces) == 1 and best.at != 2. and seen.trouble == ""


@pytest.mark.parametrize(("rows", "paces", "says"), [([[face(.3, .04)]] * 3, 1., "eyes are shut"), ([[face(.9)]] * 3, 1., "partly out"), ([[face(.3)]] * 3, 90., "blurred"), ([[]] * 3, 90., "blurred"), ([[]] * 3, 0., "")])
def test_it_says_what_is_wrong_even_with_the_best(rows, paces, says):
    few = shots(*[(0, paces)] * 3)
    trouble = choose(few, looking(rows, few))[1].trouble
    assert says in trouble and bool(trouble) == bool(says)


def test_without_anybody_to_find_faces_the_sharpest_is_taken():
    few = shots((4, 1.), (0, 1.), (4, 1.))

    def broken(frame):
        raise EOFError
    assert choose(few, broken)[0].at == 1. and choose(few, None)[0].at == 1. and choose(few[:1], None)[0].at == 0.


# What she says about it.


@pytest.mark.parametrize(("said", "line"), [
    ("Three people, four eyes open.", "Three people, four eyes open."), ("[laugh] Ada blinked. Twice.", "Ada blinked. Twice."), ("Look at that. Want another one?", "Look at that."),
    ("Want another one?", ""), ("And here is Carla, squinting.", ""), ("", ""), ("I said cheese. Nobody brought any.", "I said cheese. Nobody brought any.")])
def test_her_line_is_what_she_said_without_questions_and_without_names_that_nobody_told_her(said, line):
    assert line_of(said, ["Ada", "somebody said Cheese"]) == line


def test_a_shown_picture_says_that_it_is_one_and_is_as_large_as_the_cameras(album):
    one = album.keep(JPEG, began=time.time(), who=("Ada",))
    shown = cv2.imdecode(np.frombuffer(mounted(JPEG, one), np.uint8), cv2.IMREAD_COLOR)
    assert shown.shape == (720, 1280, 3) and shown[-50:].max() > 200 and np.median(shown[-50:]) < 20


# Awake.


class Voice:
    def __init__(self, talk):
        self.silent, self.told, self.reminder, self.talk = True, [], Reminder(None, time.monotonic, talk=talk), talk

    @property
    def speaking(self):
        return not self.silent

    def enqueue_context(self, text, **options):
        if not options["applicable"]() or len(text.encode()) > APPEND_BYTES:
            return False
        self.told.append((json.loads(text), options["response"]))
        return True


@pytest.fixture
def there(album, monkeypatch):
    """Loopy awake with Ada before her. Times are short."""
    for name, value in dict(BEGINS_S=.1, COUNTS_S=.5, CLICK_S=.04, ON_S=.02, APART_S=.001, LOST_S=.5, SEES_S=.01, LINE_S=.6).items():
        monkeypatch.setattr(taking, name, value)
    talk = TalkNotes()
    ada = SimpleNamespace(name="Ada", by="gallery", seen=math.inf, unkept=False, met=True, own=False)
    keepsake = SimpleNamespace(people=[ada], unsaid=set(), unspoken={}, denied={}, here=lambda now: keepsake.people)
    memory = SimpleNamespace(secret=(-math.inf, ""), era=0, shelf=album.shelf, room=lambda now: ADA, names=lambda: HOME)

    async def thinks(name, args):
        memory.asked = args
        return dict(status="nothing", text="Nothing has come back.")
    memory.run = thinks
    feel = SimpleNamespace(began={}, t=0.)
    mind = SimpleNamespace(began=-1e9, downcast=False, carried=False, judge=SimpleNamespace(read=SimpleNamespace(watcher=SimpleNamespace(feel=feel))))
    host = SimpleNamespace(hers=OneThing(), clock=time.monotonic, talk=talk, keepsake=keepsake, memory=memory, hats=None, provider=Voice(talk), body_policy=SimpleNamespace(judging=mind, hold_until=0., stream=None),
                           runtime=SimpleNamespace(snapshot=SimpleNamespace(state=State.ENGAGED, scope=SimpleNamespace(epoch=1))))

    class Finder:
        closed = 0

        def open(self):
            pass

        def look(self, frame):
            return dict(faces=[face(.3)])

        def close(self):
            Finder.closed += 1
    return SimpleNamespace(host=host, talk=talk, finder=Finder, feel=feel, mind=mind, ada=ada, keepsake=keepsake, memory=memory, album=album,
                           photographer=Photographer(host, album, exposure=lambda at: (at, (0.,) * 9), finder=Finder, known=lambda: HOME))


async def camera(photographer, seconds=1.):
    until, n = time.monotonic() + seconds, 0
    while time.monotonic() < until:
        n += 1
        photographer.offer_frame(picture(n), received_at=time.monotonic(), sequence=n)
        await asyncio.sleep(.01)


def take(there, *, line="Three people, four eyes open.", called_off=lambda: False, of="people", seconds=2.):
    asked = []

    async def go():
        filming = asyncio.create_task(camera(there.photographer, seconds))
        answer = there.photographer.wish("take", of, body=lambda how, request: asked.append((how, *request)), called_off=lambda by=None: called_off())
        while there.photographer.work is not None and not there.photographer.work.done():
            await asyncio.sleep(.02)
            if there.photographer.mine and line and not any(t.text == line for t in there.talk.turns) and any(c["content"]["kind"] == "your_picture" for c, _ in there.host.provider.told if "content" in c):
                there.talk.hear(time.monotonic(), "a1", LOOPY, line)
                await asyncio.wait([there.photographer.work], timeout=5)
        await asyncio.sleep(.05)
        there.photographer.work.cancel() if there.photographer.work else None
        await asyncio.gather(*filter(None, [there.photographer.work]), return_exceptions=True)
        filming.cancel()
        return answer
    return asyncio.run(go()), asked


def test_she_holds_still_the_usual_way_takes_a_burst_and_says_the_line(there):
    answer, asked = take(there)
    assert answer["accepted"] and [how for how, *_ in asked] == ["still", "goes_on"]
    assert all(name == "direct_body" for _, name, _ in asked) and asked[0][2]["perform"]["steps"][0]["skill"] == "freeze" and asked[1][2]["purpose"] == "release"
    (one,) = there.album
    assert (one.who, one.strangers, one.hear, one.what) == (("Ada",), False, HOME, "Three people, four eyes open.") and there.album.file(one).exists()
    told = [c["content"] for c, response in there.host.provider.told if response]
    assert [c["kind"] for c in told] == ["your_camera", "your_picture"] and told[1]["in_it"] == ["Ada"] and there.photographer.burst is None and there.finder.closed == 1


def test_she_need_not_be_asked_for_a_line_that_she_has_already(there, monkeypatch):
    show = there.photographer._show

    async def shown(jpeg):
        there.talk.hear(time.monotonic(), "a0", LOOPY, "Four eyes, all of them mine.")
        return await show(jpeg)
    there.photographer._show = shown
    take(there, line="")
    (one,) = there.album
    assert one.what == "Four eyes, all of them mine." and [c["content"]["kind"] for c, _ in there.host.provider.told] == ["your_camera"]


def test_nobody_is_named_whom_this_computer_did_not_know_by_the_face(there):
    there.keepsake.people.append(SimpleNamespace(name="Carla", by="said", seen=math.inf, unkept=False, met=True, own=True))
    there.keepsake.unsaid.add("ada")
    take(there)
    (one,) = there.album
    assert one.who == () and one.strangers and one.hear == HOME


def test_a_picture_in_a_confidence_is_for_the_one_who_told_it(there):
    there.memory.secret = (math.inf, "Ada")
    take(there)
    (one,) = there.album
    assert one.hear == ("Ada",) and not goes(there.album.shelf, one)
    there.memory.secret = (math.inf, "voice 2")
    there.photographer.work = None
    take(there)
    assert next(iter(there.album)).hear == ()


@pytest.mark.parametrize(("said", "how"), [("wait", ["still", "goes_on"]), ("stop", ["still"])])
def test_wait_calls_it_off_and_a_stop_is_never_undone(there, said, how):
    answer, asked = take(there, called_off=lambda: said)
    assert answer["accepted"] and not list(there.album) and there.photographer.counts["called_off"] == 1 and there.finder.closed == 1 and not list(there.album.folder.glob("*"))
    assert [h for h, *_ in asked] == how


def test_not_that_one_before_there_is_one_calls_it_off_and_lets_the_body_go(there):
    asked = []

    async def go():
        there.photographer.wish("take", body=lambda how, request: asked.append(how))
        await asyncio.sleep(.05)
        answer = there.photographer.wish("not_that_one")
        await asyncio.gather(there.photographer.work, return_exceptions=True)
        return answer
    assert asyncio.run(go())["status"] == "called_off" and asked == ["still", "goes_on"] and not list(there.album) and there.finder.closed == 1


@pytest.mark.parametrize("withdraw", [False, True])
def test_not_that_one_while_it_is_being_written_leaves_nothing_behind(there, monkeypatch, withdraw):
    keep = Album.keep

    def slowly(self, *args, **parts):
        writing.append(1)
        time.sleep(.2)
        return keep(self, *args, **parts)
    writing = []
    monkeypatch.setattr(Album, "keep", slowly)

    async def go():
        filming = asyncio.create_task(camera(there.photographer, 2.))
        there.photographer.wish("take")
        while not writing:
            await asyncio.sleep(.005)
        if withdraw:
            there.memory.keeps, there.memory.withheld_for_visit = False, True
            there.photographer.withdraw_trial()
            there.photographer.withdraw_trial()
            answer = there.photographer.wish("take")
        else:
            answer = there.photographer.wish("not_that_one")
        await asyncio.gather(there.photographer.work, return_exceptions=True)
        filming.cancel()
        await asyncio.gather(*there.photographer.tasks, filming, return_exceptions=True)
        return answer
    assert asyncio.run(go())["status"] == ("withdrawn" if withdraw else "called_off")
    assert not list(there.album) and not list(there.album.folder.glob("*.jpg")) and not Album(Shelf(there.album.shelf.folder)).rows


def test_one_more_may_come_while_she_still_looks_at_the_last_one(there):
    async def go():
        filming = asyncio.create_task(camera(there.photographer, 3.))
        there.photographer.wish("take")
        assert there.photographer.wish("take")["status"] == "already_handled"
        while not there.photographer.mine:
            await asyncio.sleep(.01)
        again = there.photographer.wish("take")
        while len(there.photographer.mine) < 2:
            await asyncio.sleep(.01)
        there.photographer.work.cancel()
        filming.cancel()
        await asyncio.gather(there.photographer.work, filming, return_exceptions=True)
        return again
    assert asyncio.run(go())["accepted"] and len(list(there.album)) == 2 and there.finder.closed == 2


def test_what_is_between_two_of_them_a_little_later_takes_the_picture_along(there):
    async def go():
        old, new = (there.album.keep(JPEG, began=time.time() - n, who=("Ada",), hear=HOME) for n in (100, 0))
        there.photographer.open = {old.id: (time.monotonic() - 100, old.who), new.id: (time.monotonic(), new.who)}
        there.memory.secret = (math.inf, "Ada")
        there.photographer._between_us(time.monotonic())
        await asyncio.gather(*there.photographer.tasks)
        return {m.id: m.hear for m in there.album} == {old.id: HOME, new.id: ("Ada",)}
    assert asyncio.run(go())


def test_something_that_breaks_is_told_and_nothing_hangs(there, monkeypatch):
    def broken(*_):
        raise RuntimeError
    monkeypatch.setattr(taking, "choose", broken)
    take(there, line="")
    assert not list(there.album) and "went wrong" in json.dumps([c for c, _ in there.host.provider.told]) and there.finder.closed == 1


@pytest.mark.parametrize(("change", "status"), [(lambda t: t.keepsake.people.clear(), "nobody_in_view"), (lambda t: setattr(t.ada, "unkept", True), "not_taken")])
def test_when_there_is_none(there, change, status):
    change(there)
    there.ada.seen = time.monotonic() if there.ada.unkept else there.ada.seen
    answer, asked = asyncio.run(asyncio.sleep(0)) or (there.photographer.wish("take"), [])
    assert not answer["accepted"] and answer["status"] == status and there.photographer.work is None


def test_not_that_one_takes_the_newest_out_and_only_of_this_visit(there):
    old = filled(there.album)

    async def go():
        nothing = there.photographer.wish("not_that_one")
        new = there.album.keep(JPEG, began=time.time())
        there.photographer.mine.append((new.id, time.monotonic()))
        gone = there.photographer.wish("not_that_one")
        while there.photographer.jobs or not all(t.done() for t in there.photographer.tasks):
            await asyncio.sleep(.001)
        return nothing, gone, new
    nothing, gone, new = asyncio.run(go())
    assert not nothing["accepted"] and gone["status"] == "forgotten" and {m.id for m in there.album} == {m.id for m in old} and not there.album.file(new).exists() and there.photographer.revision == 1


def test_forgetting_a_picture_by_what_is_on_it_and_what_forget_me_means(there):
    boat, pumpkin, trombone, goose = filled(there.album)
    with there.album.change() as rows:
        rows[pumpkin.id].update(state="sent", ids=["M-PUMPKIN"])

    async def say(*called):
        out = [there.photographer.forget(c) for c in called]
        at_once = {m.id: there.album.hidden(m) for m in there.album}
        while there.photographer.jobs:
            await asyncio.sleep(.001)
            assert at_once == {m.id: there.album.hidden(m) for m in there.album}  # nothing comes back while the disk is at it
        return out, at_once

    async def go():
        assert (await say("the lamp", "that", "the picture of the zebra"))[0] == [None, None, ("which_one", taking.WHICH)]
        out, left = await say("the picture of the paper boat", "the photo with the pumpkin")
        assert out == [("forgotten", GONE), ("forgotten", ON_ITS_WAY)] and left == {trombone.id: False, goose.id: False}
        new = there.album.keep(JPEG, began=time.time(), who=("Ada",))
        there.photographer.mine.append((new.id, time.monotonic()))
        assert await say("me") == ([None], {trombone.id: True, goose.id: False}) and there.album.rows[trombone.id]["asked"]
    asyncio.run(go())


def test_thinking_back_brings_the_picture_and_asks_her_memory_only_if_it_has_to(there):
    boat, *_ = filled(there.album)

    async def ask(question):
        there.memory.asked = None
        return await there.photographer.run("think_back", dict(question=question))
    found = asyncio.run(ask("Do I have a photo of the paper boat?"))
    assert found["status"] == "found" and "She folds, I supervise." in found["text"] and there.memory.asked is None and there.photographer.counts["shown"] == 1
    assert len(message("think_back", found).encode()) <= APPEND_BYTES and "camera" in message("think_back", found)
    assert there.host.provider.reminder.picture is not None
    asyncio.run(ask("What colour was the boat that Ada made in spring at the mill?"))
    assert there.memory.asked is None  # they are still talking about it
    assert asyncio.run(ask("Who made me?"))["status"] == "nothing" and there.memory.asked is not None and there.photographer.counts["shown"] == 2


def test_a_guest_hears_that_there_is_an_album_and_not_what_is_in_it_and_nobody_at_home_hears_of_a_confidence(there):
    ask = lambda question: asyncio.run(there.photographer.run("think_back", dict(question=question)))  # noqa: E731
    there.memory.room = lambda now: GUEST
    assert ask("Do I have pictures of Ada?")["status"] == "nothing"  # there is none at all
    filled(there.album)
    told = [ask(q) for q in ("Do I have a picture of the paper boat?", "Do I have a photo of a zebra?")]
    assert told[0] == told[1] and told[0]["status"] == "not_for_them" and len(message("think_back", told[0]).encode()) <= APPEND_BYTES
    assert ask("Do I have the photo of the goose with the biscuit?")["status"] == "found"  # which is for anyone
    there.memory.room = lambda now: BRUNO
    assert ask("Do I have a picture of the trombone?")["status"] == "nothing" and there.photographer.counts["shown"] == 1


def test_a_picture_that_was_taken_out_is_not_shown_a_moment_later(there):
    live = SimpleNamespace(sequence=1, jpeg=b"live", context="")

    async def go():
        await there.photographer._show(b"old")
        return there.host.provider.reminder
    reminder = asyncio.run(go())
    there.photographer.revision += 1
    assert reminder.frame(live, time.monotonic()) is live


# Whoever poses, whoever wants none, and what may go wrong.


async def settled(photographer):
    while photographer.jobs or not all(t.done() for t in photographer.tasks):
        await asyncio.sleep(.001)


def newest(there, ago, **parts):
    one = there.album.keep(JPEG, began=time.time() - ago, **parts)
    there.photographer.mine.append((one.id, time.monotonic() - ago))
    return one


def left(there):
    return {m.id for m in there.album}


@pytest.mark.parametrize(("said", "off"), [
    ("Okay everybody, hold still!", False), ("Don't move, Bruno!", False), ("Freeze!", False), ("Stay like that. Cheese!", False), ("Bruno, stop laughing.", False), ("Closer, closer.", False),
    ("Wait, wait, not yet!", "wait"), ("Hold on, my hair!", "wait"), ("Stop!", "stop"), ("Stop it, Loopy.", "stop"), ("No, please don't.", "wait"), ("Not me!", "wait"), ("I don't want to be in your album.", "wait"),
    ("No pictures of me, please.", "wait"), ("Don't take my picture.", "wait"), ("No, no, no!", "wait"), ("I'd rather not.", "wait")])
def test_who_poses_calls_nothing_off_and_who_wants_none_need_not_say_it_to_her(said, off):
    assert gpt_tools.no_picture("Loopy, take a picture of us. ", said, said) == off
    if off == "wait":
        assert gpt_tools.no_picture("Loopy, take a picture of us. ", "", said) == ("wait" if gpt_tools.REFUSES.search(said) else False)


def test_a_no_that_is_written_down_late_still_counts(there):
    def called_off(by=None):
        return "wait" if by is not None and there.photographer.mine else False  # it was said before the picture and has come when that was in the album
    asked = []

    async def go():
        filming = asyncio.create_task(camera(there.photographer, 2.))
        there.photographer.wish("take", body=lambda how, request: asked.append(how), called_off=called_off)
        await there.photographer.work
        await settled(there.photographer)
        filming.cancel()
    asyncio.run(go())
    assert not left(there) and not list(there.album.folder.glob("*.jpg")) and there.photographer.counts["called_off"] == 1 and there.photographer.asked and asked == ["still", "goes_on"]


def test_the_picture_comes_when_she_has_counted_whoever_else_talks_and_whatever_she_said_before(there, monkeypatch):
    voice, photographer = there.host.provider, there.photographer
    monkeypatch.setattr(taking, "BEGINS_S", 1.)
    monkeypatch.setattr(taking, "COUNTS_S", 3.)
    monkeypatch.setattr(type(voice), "speaking", property(lambda self: self.hers))
    voice.silent, voice.hers = False, True  # they talk all the time, and she is still saying "sure"

    async def go():
        filming = asyncio.create_task(camera(photographer, 5.))
        photographer.wish("take")
        for hers, seconds in ((True, .1), (False, .2), (True, .2)):
            voice.hers = hers
            await asyncio.sleep(seconds)
        voice.hers, counted = False, time.monotonic()
        there.talk.hear(counted, "hers", LOOPY, "Three, two, one.")
        while photographer.burst is None:
            assert time.monotonic() < counted + 1.
            await asyncio.sleep(.001)
        since = photographer.since
        photographer.work.cancel()
        filming.cancel()
        await asyncio.gather(photographer.work, filming, return_exceptions=True)
        return since - counted
    assert 0 <= asyncio.run(go()) < .3


def test_only_those_who_were_there_when_it_was_taken_are_in_it(there, monkeypatch):
    bruno = SimpleNamespace(name="Bruno", by="gallery", seen=-math.inf, unkept=False, met=True, own=False)
    there.keepsake.people.append(bruno)
    there.keepsake.here = lambda now: [p for p in there.keepsake.people if now - p.seen < 3.]

    def slowly(shots, look, **more):
        bruno.seen = time.monotonic()  # her head is free again and has turned to Bruno
        return choose(shots, look, **more)
    monkeypatch.setattr(taking, "choose", slowly)
    take(there)
    assert [m.who for m in there.album] == [("Ada",)]


@pytest.mark.parametrize(("ago", "faces", "who"), [(5., 2, HOME), (5., 1, ("Ada",)), (5., 0, ("Ada",)), (1., 0, HOME), (30., 2, ("Ada",))])
def test_a_face_that_was_lost_for_a_moment_still_has_its_name(there, ago, faces, who):
    async def go():
        now = time.monotonic()
        bruno = SimpleNamespace(name="Bruno", by="gallery", seen=now - ago, unkept=False, met=True, own=False)
        there.keepsake.people.append(bruno)
        there.photographer.began = now - 10
        filming = asyncio.create_task(camera(there.photographer, 5.))
        assert await there.photographer._shoot(1, lambda by=None: False, None, True)
        filming.cancel()
        bruno.seen = time.monotonic()
        shot = Shot(picture(), time.monotonic())
        return await there.photographer._keep(shot, Seen(tuple((0, 0, 1, 1) for _ in range(faces))), True)
    one = asyncio.run(go())
    assert one.who == who and one.strangers == (faces > len(who))


def test_a_picture_of_people_is_for_those_at_home_also_when_nobody_was_found_on_it(there):
    there.ada.seen = time.monotonic() - 15  # her face was lost, and she still sits there
    there.finder.look = lambda self, frame: dict(faces=[])
    take(there)
    assert [(m.who, m.hear) for m in there.album] == [((), HOME)] and "nobody can be found on it" in json.dumps([c for c, _ in there.host.provider.told])


def test_whoever_must_not_be_kept_may_walk_in(there):
    async def go():
        filming = asyncio.create_task(camera(there.photographer, 2.))
        there.photographer.wish("take")
        there.keepsake.people.append(SimpleNamespace(name="", by="", seen=math.inf, unkept=True, met=False, own=False))
        await there.photographer.work
        filming.cancel()
    asyncio.run(go())
    assert not left(there) and "asked to be forgotten" in json.dumps([c for c, _ in there.host.provider.told])


@pytest.mark.parametrize(("said", "line"), [("Hold still. Three, two, one.", ""), ("Got it!", ""), ("Okay. Ada kept still.", "Ada kept still."), ("One more. The frog won.", "The frog won."), ("I said cheese.", "I said cheese.")])
def test_what_anybody_says_while_taking_a_picture_is_no_line(said, line):
    assert line_of(said, HOME) == line


def test_a_late_count_is_no_line_and_she_is_asked_for_one(there):
    async def go():
        filming = asyncio.create_task(camera(there.photographer, 5.))
        there.photographer.wish("take")
        while not there.photographer.mine:
            await asyncio.sleep(.001)
        there.host.provider.silent = False
        there.talk.hear(time.monotonic(), "u1", "Bruno", "Did it work?")
        there.talk.hear(time.monotonic(), "a1", LOOPY, "Three, two, one.")
        there.host.provider.silent = True
        while not any(c.get("content", {}).get("delivery") == taking.LOOK for c, _ in there.host.provider.told):
            assert not there.photographer.work.done()
            await asyncio.sleep(.01)
        there.talk.hear(time.monotonic(), "a2", LOOPY, "Three people, four eyes open.")
        await there.photographer.work
        filming.cancel()
    asyncio.run(go())
    assert [m.what for m in there.album] == ["Three people, four eyes open."]


def test_that_picture_is_the_one_they_have_just_looked_at(there):
    boat, pumpkin, trombone, goose = filled(there.album)

    async def go(question, called):
        there.photographer.seen = "", -math.inf
        await there.photographer.run("think_back", dict(question=question)) if question else None
        out = there.photographer.forget(called)
        await settled(there.photographer)
        return out[0], left(there)
    everything = {boat.id, pumpkin.id, trombone.id, goose.id}
    assert asyncio.run(go("", "that picture")) == ("which_one", everything)  # and never the newest for want of a better one
    assert asyncio.run(go("Do I have a photo of the harvest pumpkin?", "the photo of the boat with a zebra, a lamp and two spoons")) == ("which_one", everything)
    assert asyncio.run(go("Do I have a photo of the harvest pumpkin?", "that picture")) == ("forgotten", everything - {pumpkin.id})
    assert asyncio.run(go("", "my last picture")) == ("forgotten", {trombone.id, goose.id})


def test_not_that_one_takes_out_one_and_only_a_new_one(there):
    async def go():
        filled(there.album)
        good, bad = newest(there, 60), newest(there, 5)
        first, second = (there.photographer.wish("not_that_one")["status"] for _ in range(2))
        await settled(there.photographer)
        assert (first, second) == ("forgotten", "already_handled") and good.id in left(there) and bad.id not in left(there)
        there.photographer.out_at, there.photographer.mine = -math.inf, [(good.id, time.monotonic() - 900)]
        assert there.photographer.wish("not_that_one")["status"] == "which_one"
        newer = newest(there, 9)
        await there.photographer.run("think_back", dict(question="Do I have a photo of the harvest pumpkin?"))
        assert there.photographer.wish("not_that_one")["status"] == "which_one" and {good.id, newer.id} <= left(there)
    asyncio.run(go())


def test_forget_that_is_about_what_was_said_and_the_helper_hears_of_the_picture(there):
    async def go():
        one = newest(there, 10)
        assert there.photographer.forget("that") is None and one.id in left(there) and "that picture" in there.photographer.left("that") and not there.photographer.left("the lamp")
        there.photographer.mine = [(one.id, time.monotonic() - 100)]
        assert not there.photographer.left("that")
    asyncio.run(go())


def test_what_her_memory_forgets_takes_its_picture_along_before_the_disk_knows(there):
    boat, pumpkin, *_ = filled(there.album)
    with there.album.change() as rows:
        rows[boat.id].update(state="sent", ids=["M-BOAT"])

    async def go():
        attending = asyncio.create_task(there.photographer.attend())
        await asyncio.sleep(.1)
        write, _ = there.album.shelf.forget({"M-BOAT"}, "because")
        await asyncio.sleep(.6)
        there_still = left(there)
        write()
        attending.cancel()
        await asyncio.gather(attending, return_exceptions=True)
        return there_still
    assert boat.id not in asyncio.run(go()) and pumpkin.id in left(there) and not there.album.file(boat).exists()


def test_what_somebody_takes_back_is_not_kept_with_a_picture_either(there):
    now = time.monotonic()
    there.talk.hear(now - 9, "s1", "Ada", "My cousin was banned from the circus.")
    there.talk.hear(now - 6, "s2", "Ada", "Take one with the teapot.")

    async def go():
        attending = asyncio.create_task(there.photographer.attend())
        await asyncio.sleep(.05)
        around = there.photographer._around()
        one, other = (newest(there, n, words=taking.words_of(around)) for n in (8, 5))
        there.photographer.around |= {one.id: around, other.id: around}
        there.album.says(one.id, "Banned, and still smiling."), there.album.says(other.id, "A teapot with opinions.")
        there.talk.withdraw({"s1"})
        await asyncio.sleep(.4)
        attending.cancel()
        await asyncio.gather(attending, return_exceptions=True)
        again = Album(Shelf(there.album.shelf.folder))
        return [again.rows[i.id]["words"] for i in (one, other)], [m.what for m in again.moments.all]
    words, lines = asyncio.run(go())
    assert all("teapot" in w and not {"circus", "cousin", "banned"} & {*w} for w in words) and lines == ["", "A teapot with opinions."]


@pytest.mark.parametrize(("speaker", "room", "gone", "away"), [("Bruno", Room(frozenset(HOME)), "both bruno", "old"), ("voice 3", Room(frozenset(HOME)), "", "both ada bruno"),
                                                              ("voice 3", Room(frozenset({"Ada"}), True), "guest", ""), ("Ada", Room(frozenset({"Ada"}), True), "both ada", "")])
def test_forget_me_is_about_whoever_says_it(there, speaker, room, gone, away):
    there.memory.room = lambda now: room

    async def go():
        ones = dict(old=there.album.keep(JPEG, began=time.time() - DAY, who=("Bruno",), hear=HOME).id)
        ones |= {name: newest(there, 9, who=who, strangers=name == "guest", hear=HOME).id for name, who in dict(both=HOME, ada=("Ada",), bruno=("Bruno",), guest=()).items()}
        there.talk.hear(time.monotonic(), "u1", speaker, "Can you do me a favour?")
        there.photographer.forget("me")
        await settled(there.photographer)
        return ones
    ones = asyncio.run(go())
    assert {n for n, i in ones.items() if i not in left(there)} == {*gone.split()} and {n for n, i in ones.items() if i in left(there) and there.album.rows[i].get("asked")} == {*away.split()}


def test_a_no_is_one_for_the_whole_visit(there):
    take(there, called_off=lambda: "wait")
    assert there.photographer.asked and any("no picture" in json.dumps(c) and not response for c, response in there.host.provider.told)


def test_who_won_is_a_question_for_her_memory_too(there):
    one = there.album.keep(JPEG, began=time.time() - DAY, who=("Ada",), hear=HOME, words=["won", "game"])
    there.album.says(one.id, "Ada, conceding a historic result.")
    asyncio.run(there.photographer.run("think_back", dict(question="Who won the game?")))
    assert there.memory.asked is not None and there.photographer.counts["shown"] == 1


def test_whoever_cannot_be_seen_is_not_told_that_they_live_elsewhere(there):
    filled(there.album)
    there.memory.room = lambda now: Room()
    told = asyncio.run(there.photographer.run("think_back", dict(question="Do I have a picture of the paper boat?")))
    assert told["status"] == "not_for_them" and "can't tell just now" in told["text"] and "boat" not in json.dumps(told)


def test_whatever_goes_wrong_with_the_album_ends_only_that(there, monkeypatch):
    """A service that ends takes all of Play along, and she would drop where she stands."""
    called = []

    def broken(now):
        called.append(now)
        raise KeyError
    monkeypatch.setattr(there.photographer, "_notice", broken)
    monkeypatch.setattr(Album, "sweep", lambda self: {}["nothing"])

    async def go():
        attending = asyncio.create_task(there.photographer.attend())
        await asyncio.sleep(.8)
        return not attending.done() and len(called) > 1 and (attending.cancel(), await asyncio.gather(attending, return_exceptions=True))
    assert asyncio.run(go())


@pytest.mark.parametrize("name", ["album", "moments"])
@pytest.mark.parametrize("text", ["", "{", "[1]", '[{"id": "m-1"}]', '{"m-1": {}}', "null"])
def test_she_wakes_up_whatever_has_happened_to_its_files(album, name, text):
    from loopy.runtime.app import her_album
    filled(album)
    host = lambda: SimpleNamespace(memory=SimpleNamespace(shelf=Shelf(album.shelf.folder), names=lambda: ()), keepsake=object(), clock=time.monotonic)  # noqa: E731
    body = SimpleNamespace(exposure=lambda at: (at, None))
    assert len([*her_album(host(), body).album]) == 4 and her_album(SimpleNamespace(memory=None), body) is None
    (album.shelf.folder / f"{name}.json").write_text(text)
    assert her_album(host(), body) is None and (album.shelf.folder / f"{name}.json").read_text() == text


def test_a_full_disk_leaves_no_picture_that_nobody_knows_of(there, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Shelf, "write", full)
    take(there, line="")
    assert not left(there) and not list(there.album.folder.glob("*")) and "went wrong" in json.dumps([c for c, _ in there.host.provider.told])


def test_what_is_put_away_stays_here_and_a_lost_answer_ends_no_night(album):
    away, asked, plain = (album.keep(JPEG, began=time.time() - n, hear=ANYONE) for n in (9, 6, 3))
    album.put_away({away.id}, asked=True)
    with album.change() as rows:
        rows[asked.id].update(state="sending", uri="memstore://files/x", sent_at=time.time())

    class Away(Hers):
        async def holders(self, address, about):
            raise Lost("ReadTimeout")
    store = Away()
    sent, now, told = night(album, store)
    assert sent == 1 and [text for text, *_ in store.asked] == [written(plain)] and {i: row["state"] for i, row in now.rows.items()} == {away.id: "waiting", asked.id: "sending", plain.id: "sent"} and "asks again" in told[0]


# Whether she asks.


def worth(there, *turns):
    for n, (who, text) in enumerate(turns):
        there.talk.hear(time.monotonic(), f"u{n}", who, text)
    now = time.monotonic()
    there.photographer.quiet_at = now - 10
    there.photographer._notice(now)
    return there.photographer.worth is not None and there.photographer._good_moment(now)


@pytest.mark.parametrize(("turns", "asks"), [([("Ada", "Okay, you win.")], True), ([(LOOPY, "I win.")], True), ([("Ada", "I win."), (LOOPY, "You win.")], False), ([("Ada", "Nice trumpet.")], False),
                                             ([("Ada", "You won. But please, no pictures today.")], False)])
def test_a_game_she_has_won_is_worth_a_picture(there, turns, asks):
    assert worth(there, *turns) is asks


@pytest.mark.parametrize("wrong", ["sad", "quarrel", "secret", "talking", "asleep", "nobody", "early", "forgotten one", "a sad evening", "after a secret", "in their hands"])
def test_she_never_asks_at_a_bad_moment(there, wrong):
    now = time.monotonic()
    dict(sad=lambda: setattr(there.mind, "downcast", True), quarrel=lambda: there.feel.began.update({("speech", "argue", ""): -30.}), secret=lambda: setattr(there.memory, "secret", (math.inf, "Ada")),
         talking=lambda: setattr(there.host.provider, "silent", False), asleep=lambda: setattr(there.host.runtime.snapshot, "state", State.ASLEEP), nobody=there.keepsake.people.clear,
         early=lambda: setattr(there.mind, "began", now), **{"a sad evening": lambda: there.feel.began.update({("speech", "bad_news", ""): -600.}), "after a secret": lambda: setattr(there.memory, "secret", (now - 400, "Ada")),
         "forgotten one": lambda: setattr(there.ada, "unkept", True), "in their hands": lambda: setattr(there.mind, "carried", True)})[wrong]()
    assert not worth(there, ("Ada", "You win."))


def test_somebody_new_and_a_first_hat_are_worth_one_and_a_second_hat_is_not(there):
    there.keepsake.people.append(SimpleNamespace(name="Carla", by="said", seen=math.inf, unkept=False, met=True, own=True))
    assert worth(there) and there.photographer.worth[0] == "You've just met Carla."
    there.keepsake.people.pop()
    there.host.hats, there.photographer.worth = SimpleNamespace(hat=SimpleNamespace(on=True, since=time.monotonic() - 1.)), None
    assert not worth(there)  # first she says what she makes of it. A question right before that would get no answer
    there.host.hats.hat.since -= HAT_S
    assert worth(there) and "first hat" in there.photographer.worth[0]
    there.host.hats.hat.since = there.photographer.worth = None  # it was on her head already when she woke
    assert worth(there)
    there.album.keep(JPEG, began=time.time(), words=["hat"])
    there.photographer.worth = None
    assert not worth(there)


def test_she_asks_once_in_a_visit_and_never_after_a_picture(there):
    async def go():
        attending = asyncio.create_task(there.photographer.attend())
        there.talk.hear(time.monotonic(), "u1", "Ada", "You win.")
        there.photographer.quiet_at = time.monotonic() - 10
        await asyncio.sleep(.6)
        there.talk.hear(time.monotonic(), "u2", "Ada", "Again. Okay, you win.")
        there.photographer.worth = None
        await asyncio.sleep(.6)
        attending.cancel()
        await asyncio.gather(attending, return_exceptions=True)
    asyncio.run(go())
    assert [c["content"]["kind"] for c, _ in there.host.provider.told] == ["a_picture"] and there.photographer.counts["asked"] == 1


# In the app.


def test_without_the_switch_nothing_is_different():
    from loopy.prompts.play import play_instructions
    from loopy.providers.gpt_live import GPTConfig
    config, names = GPTConfig(), {"runtime_sleep"}
    off, on = (gpt_tools.catalog(config, names, keepsake=True, memory=True, composes=True, album=album) for album in (False, True))
    assert off == gpt_tools.catalog(config, names, keepsake=True, memory=True, composes=True) and [t["name"] for t in on if t not in off] == ["take_picture"]
    say = lambda tools: play_instructions(config, names, functions={t["name"]: None for t in tools}, memory="on")  # noqa: E731
    assert "album" not in say(off).casefold() and "Your album:" in say(on)


def test_the_switch_needs_her_memory_and_a_camera():
    from loopy.runtime.arguments import GPT_LIVE_MODEL, parser, validate_args
    good = ["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--body-controller", "gemma", "--body-checkpoint", "nowhere", "--body-motion", "stream", "--behavior", "off", "--her-memory", "read", "--album", "on"]
    validate_args(parser().parse_args(good))
    assert parser().parse_args([]).album == "off"
    for more in (["--her-memory", "off"], ["--keepsake", "text"], ["--no-camera"]):
        with pytest.raises(ValueError, match="album"):
            validate_args(parser().parse_args([*good, *more]))


def test_a_memory_tells_only_what_was_known(album):
    one = album.keep(JPEG, began=time.time())
    assert "In it" not in written(one) and "Where" not in written(one) and "It has no line." in written(one)
    other = album.keep(JPEG, began=time.time(), strangers=True, where="boathouse")
    assert "In it: somebody I don't know." in written(other) and "Where: boathouse." in written(other)


# The page on this computer.


def command(album, *words):
    from loopy.operator.cli import parser
    return parser().parse_args(["album", "--folder", str(album.shelf.folder), "--no-open", *words])


def test_the_page_has_everything_in_it_the_newest_first_and_no_confidence(album, capsys):
    from loopy.operator.album import main
    boat, pumpkin, trombone, goose = filled(album)
    assert main(command(album)) == 0
    file = album.page
    page = file.read_text()
    assert stat.S_IMODE(file.stat().st_mode) == 0o600 and page.count("data:image/jpeg;base64,") == 3 and page.index(f'id="{boat.id}"') < page.index(f'id="{pumpkin.id}"') < page.index(f'id="{goose.id}"')
    assert f'id="{trombone.id}"' not in page and "It played" not in page and trombone.id in capsys.readouterr().out
    import re
    assert set(re.findall(r'(?:src|href)="([a-z]+):', page)) == {"data"} and set(re.findall(r"https?://[^\s'\"%)]+", page)) <= {"http://www.w3.org/2000/svg"} and "default-src 'none'" in page


def test_a_confidence_is_on_no_page_also_when_nobody_has_said_who_is_at_home(album):
    from loopy.operator.album import shown
    album.keep(JPEG, began=time.time(), who=("Ada",), hear=("Ada",))
    album.shelf.write("book", dict(home=[], reads=None, ids={}, pages=[]))
    assert not shown(Album(Shelf(album.shelf.folder)))


def test_what_stands_under_a_picture_is_text_and_never_a_part_of_the_page(album):
    from loopy.operator.album import page
    one = album.keep(JPEG, began=time.time(), who=("<b>Ada</b>",), hear=ANYONE)
    album.says(one.id, '<script>alert("ह")</script>')
    assert "<script>alert" not in page(album) and "<b>Ada" not in page(album) and "&lt;script&gt;alert(" in page(album)


def test_put_away_struck_out_and_brought_back(album, monkeypatch):
    from loopy.operator.album import main
    boat, pumpkin, trombone, goose = filled(album)
    now = lambda: Album(Shelf(album.shelf.folder))  # noqa: E731
    main(command(album, "--hide", pumpkin.id))
    assert now().hidden(pumpkin) and pumpkin.id not in now().page.read_text() and "1 put away" in now().page.read_text()
    main(command(album, "--all"))
    assert f'id="{pumpkin.id}"' in now().page.read_text()
    main(command(album, "--show", pumpkin.id))
    assert not now().hidden(pumpkin)
    monkeypatch.setattr("builtins.input", lambda _: "")
    with pytest.raises(SystemExit):
        main(command(album, "--strike", boat.id))
    assert album.file(boat).exists()
    monkeypatch.setattr("builtins.input", lambda _: "y")
    main(command(album, "--strike", boat.id, trombone.id))
    assert not album.file(boat).exists() and {m.id for m in now()} == {pumpkin.id, goose.id} and "supervise" not in now().page.read_text()
    with pytest.raises(SystemExit, match="m-99"):
        main(command(album, "--strike", "m-99"))
    with now().shelf.awake(), pytest.raises(SystemExit, match="awake"):
        main(command(album, "--hide", pumpkin.id))


def test_no_page_outlives_a_picture_that_was_on_it(album):
    from loopy.operator.album import write
    boat, pumpkin, *_ = filled(album)
    assert write(album).exists()
    album.take_out({boat.id})
    assert not album.page.exists()
    write(album)
    album.put_away({pumpkin.id})
    assert not album.page.exists()


def test_she_may_take_a_picture_while_the_page_is_being_made(album, monkeypatch):
    from loopy.operator import album as pages
    filled(album)
    made, taken = pages.page, []

    def page(*args):
        taken.append(Album(Shelf(album.shelf.folder)).keep(JPEG, began=time.time(), hear=ANYONE))
        return made(*args)
    monkeypatch.setattr(pages, "page", page)
    assert pages.write(album).read_text().startswith("<!doctype html>") and taken[0].id in Album(Shelf(album.shelf.folder)).rows
    assert not list(album.shelf.folder.glob("*.new"))


def strike(album, monkeypatch, *cards):
    """``python -m loopy.book strike``, and the album as the next program finds it."""
    from loopy.book.__main__ import main
    monkeypatch.setattr("sys.argv", ["book", "--folder", str(album.shelf.folder), "strike", *cards])
    main()
    return Album(Shelf(album.shelf.folder))


@pytest.mark.parametrize("by", ["moment", "card"])
def test_what_is_struck_from_her_book_is_on_no_page_and_in_no_list_any_more(album, monkeypatch, by):
    from loopy.operator.album import write
    boat, pumpkin, *_ = filled(album)
    with album.change() as rows:
        rows[boat.id].update(state="sent", ids=["M-BOAT"])
    album.moments.learn(boat.id, of=("c-1", "M-BOAT"))
    write(album)
    now = strike(album, monkeypatch, dict(moment=boat.id, card="c-1")[by])
    assert not now.page.exists() and not now.file(boat).exists() and now.file(pumpkin).exists() and boat.id not in now.rows and len([*now]) == 3
    assert not {"supervise", "paper"} & {*"".join(f.read_text() for f in now.shelf.folder.glob("*.json")).replace('"', " ").replace(".", " ").split()}
    assert now.shelf.gone["M-BOAT"]["state"] == "asked" and "not a true memory" in now.shelf.gone["M-BOAT"]["why"]  # so the next night asks her store


def test_what_waits_for_a_yes_at_home_waits_for_it_with_its_picture_too(album):
    boat, *_ = filled(album)
    with album.change() as rows:
        rows[boat.id].update(state="sent", ids=["M-BOAT"])
    album.moments.learn(boat.id, of=("c-1", "M-BOAT"))
    album.shelf.forget({"c-1", "M-CARD"}, "because", listed=True)[0]()
    assert {i: row["state"] for i, row in Shelf(album.shelf.folder).gone.items() if i.startswith("M-")} == {"M-CARD": "listed", "M-BOAT": "listed"} and "M-BOAT" in album.shelf.gone


def test_a_picture_on_its_way_that_is_struck_twice_is_still_looked_for(album, monkeypatch):
    boat, *_ = filled(album)
    with album.change() as rows:
        rows[boat.id].update(state="sending", uri="memstore://files/x", sent_at=time.time())
    now = strike(album, monkeypatch, boat.id)
    assert now.rows[boat.id]["state"] == "unwanted" and boat.id not in {m.id for m in now} and "words" not in now.rows[boat.id]
    now.take_out({boat.id})
    assert now.rows[boat.id]["state"] == "unwanted"


def test_an_album_that_cannot_be_read_keeps_nothing_else_from_going(album, monkeypatch):
    from loopy.book.moment import Moments
    from loopy.operator.album import write
    boat, *_ = filled(album)
    write(album)
    (album.shelf.folder / "album.json").write_text("{")
    with pytest.raises(ValueError):
        strike(album, monkeypatch, boat.id)
    assert not album.page.exists() and not album.file(boat).exists() and boat.id not in {m.id for m in Moments(Shelf(album.shelf.folder)).all}


def test_no_page_still_has_what_was_taken_back_or_is_between_two_of_them_by_now(album):
    from loopy.operator.album import write
    boat, pumpkin, _, goose = filled(album)
    write(album)
    album.moments.learn(boat.id, of=("c-7",), pleased=.5)
    assert album.page.exists()  # nothing of that is on it
    album.unsay(goose.id, {"nothing"})
    assert album.page.exists()
    album.unsay(goose.id, {"anybody"})
    assert not album.page.exists() and "before anybody" not in write(album).read_text()
    album.only_for(pumpkin.id, "Ada")
    assert not album.page.exists() and pumpkin.id not in write(album).read_text()


def test_a_picture_from_elsewhere_leaves_where_it_was_taken_behind(album, tmp_path):
    from loopy.operator.album import main
    file = tmp_path / "hat.jpg"
    file.write_bytes(JPEG[:2] + b"\xff\xe1\x00\x16Exif\x00\x00 a secret place" + JPEG[2:])
    main(command(album, "--add", str(file), "--line", "Two eyes too many.", "--when", "2026-05-04 16:30", "--words", "hat"))
    (one,) = Album(Shelf(album.shelf.folder))
    assert one.what == "Two eyes too many." and one.hear == ANYONE and one.day.isoformat() == "2026-05-04" and b"secret" not in album.file(one).read_bytes()
    file.write_text("no picture")
    with pytest.raises(SystemExit):
        main(command(album, "--add", str(file)))


def test_her_hand_writes_the_same_words_the_same_way_and_says_them_to_whoever_cannot_see_them():
    from loopy.operator.handwriting import LETTERS, svg
    assert svg("Three people.") == svg("Three people.") and 'aria-label="It&#x27;s “dry”."' in svg("It's “dry”.") and svg("मेरा") == "" and svg("Café") and svg("") == ""
    paths = svg("ee").split('d="')[1]
    assert paths.count("M") == 2 and paths.split("M")[1] != paths.split("M")[2]  # no two letters are alike
    long, short = (int(svg("one two three four five six", wide=w).split('viewBox="-1 0 ')[1].split()[1].split('"')[0]) for w in (60, 600))
    assert long > short and all(svg(c) for c in LETTERS)


def test_the_page_opens_only_when_somebody_calls_it(album, monkeypatch):
    from loopy.operator import album as pages
    opened = []
    monkeypatch.setattr(pages.subprocess, "run", lambda *a, **k: opened.append(a))
    monkeypatch.setattr(pages.sys, "platform", "darwin")
    pages.main(command(album))
    assert not opened
    args = command(album)
    args.no_open = False
    pages.main(args)
    assert opened and opened[0][0] == ["open", str(album.page)]


def test_photo_can_travel_with_its_answer_without_displacing_the_room(there):
    filled(there.album)
    photos = []

    def attach(jpeg, revision):
        photos.append((jpeg, revision))
        return True

    async def ask(allowed):
        return await there.photographer.run("think_back", dict(question="Do I have a photo of the paper boat?"),
                                            showing=lambda: allowed, attach=attach)

    assert asyncio.run(ask(False))["status"] == "withdrawn" and not photos
    answer = asyncio.run(ask(True))
    assert answer["status"] == "found" and "attached" in answer["tell"]
    assert "picture" not in answer and "inlineData" not in json.dumps(answer)
    (jpeg, revision), = photos
    assert revision == there.photographer.revision and jpeg.startswith(b"\xff\xd8")
    assert not there.photographer.counts["shown"] and there.host.provider.reminder.picture is None


def test_a_picture_cannot_outlive_the_audience_checked_read(there):
    allowed = True
    filled(there.album)

    async def ask():
        return await there.photographer.run("think_back", dict(question="Do I have a photo of the paper boat?"),
                                            showing=lambda: allowed)

    allowed = False
    assert asyncio.run(ask())["status"] == "withdrawn"
    assert not there.photographer.counts["shown"]
    allowed = True
    assert asyncio.run(ask())["status"] == "found"
    assert there.host.provider.reminder.picture is not None
    allowed = False
    live = SimpleNamespace(sequence=1, jpeg=b"live", context="")
    assert there.host.provider.reminder.frame(live, time.monotonic()) is live
