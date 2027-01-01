"""Whose face it is: when a name appears, how long it stays, when it goes, and that no picture of anybody is kept or sent for it."""

import asyncio
import hashlib
import json
import stat
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from loopy.motion.motion import FrameSnapshot
from loopy.perception import faces
from loopy.perception.attention import Candidate, Observation
from loopy.perception.faces import (
    AGREE,
    DOUBTS,
    PICTURES,
    Enrolled,
    Faces,
    Gallery,
)
from loopy.perception.keepsake import Keepsake
from tests.test_keepsake import GREEN, SAND, scene
from tests.test_senses import run  # noqa: F401
from tests.test_voice_view import POSE, sample_host

ADA, BEA, NOBODY, UNLIKE = dict(Ada=.62, Bea=.1), dict(Ada=.08, Bea=.6), dict(Ada=.12, Bea=.2), dict(Ada=.4, Bea=.38)


def unit(k):
    return np.eye(128)[k]


def enrolled(name, k, **how):
    return Enrolled(name, (unit(k).tolist(),), **dict(consent="said yes on 1 May 2026", source="photos", added="2026-05-01") | how)


def two(folder=None):
    return Gallery([enrolled("Ada", 0), enrolled("Bea", 1)], folder)


def knows(**how):
    clock = [0.]
    f = Faces(two(), None, SimpleNamespace(picture=(0, 0., 0., ()), late=0.), clock=lambda: clock[0], **how)

    def see(ident, *views):
        for scores in views:
            clock[0] += .25
            f.see(clock[0], ident, scores)
            f.tracks[ident].seen = clock[0]
        return f.called(ident)
    return f, see


def test_several_clear_views_have_to_agree():
    f, see = knows()
    assert [see("p1", ADA) for _ in range(AGREE)] == [""] * (AGREE - 1) + ["Ada"]
    f, see = knows()
    assert not see("p1", *[ADA, ADA, NOBODY] * 4) and not see("p2", *[UNLIKE] * 9) and not see("p3", *[ADA, BEA] * 5)
    f, see = knows()
    assert not see("p1", *[dict(Ada=.51, Bea=.1)] * 20) and see("p1", ADA, dict(Ada=.7, Bea=.1)) == "Ada"  # a few of ten thousand strangers are that much like her
    f, see = knows()
    see("p1", *[ADA] * (AGREE - 1))
    f.clock = None
    f.see(99., "p1", ADA)  # the others are long ago
    assert not f.called("p1")


def test_a_name_outlasts_a_doubt_and_goes_at_once_when_it_is_somebody_else():
    taken = []
    f, see = knows(mistaken=taken.append)
    see("p1", *[ADA] * AGREE)
    assert see("p1", *[UNLIKE] * 5) == see("p1", ADA, NOBODY) == see("p1", ADA, NOBODY) == "Ada" and not taken  # a bad view now and then
    assert see("p1", BEA) == "" and taken == ["Ada"]
    assert see("p1", *[BEA] * (AGREE - 1)) == "Bea"
    assert see("p1", *[NOBODY] * DOUBTS) == "" and taken == ["Ada", "Bea"]
    assert see("p1", *[NOBODY] * 5) == ""
    see("p1", *[ADA] * AGREE)
    assert see("p1", *[UNLIKE] * 5) == "Ada" and see("p1", UNLIKE) == ""  # somebody a little like her has sat down there


def test_many_views_put_a_face_beyond_doubt_and_a_stranger_never_gets_there():
    f, see = knows()
    see("p1", *[ADA] * (PICTURES - 1))
    assert not f.certain("Ada")
    see("p1", ADA)
    assert f.certain("Ada") and not f.certain("Bea") and not f.certain("")
    see("p1", *[dict(Ada=.8, Bea=.1)] * 9, UNLIKE)
    assert f.certain("Ada")  # she shook her head
    see("p1", NOBODY)
    assert f.called("p1") == "Ada" and not f.certain("Ada")  # a view that speaks against her
    see("p1", *[ADA] * 40)
    assert f.certain("Ada")
    see("p1", *[dict(Ada=.5, Bea=.1)] * 60)
    assert f.certain("Ada")  # she has turned her head aside, and it is still hers
    see("p1", *[NOBODY] * 4, *[dict(Ada=.58, Bea=.1)] * AGREE)
    assert f.called("p1") == "Ada" and not f.certain("Ada")  # another face has taken her place, and what was sure of hers is not of this one
    f, see = knows()  # three lucky views gave a stranger her name, and none of them is much like her afterwards
    see("p1", *[dict(Ada=.58, Bea=.1)] * AGREE, *[dict(Ada=.5, Bea=.1)] * 60)
    assert f.called("p1") == "Ada" and not f.certain("Ada")
    f, see = knows()
    see("p1", *[ADA] * PICTURES)
    see("p2", *[ADA] * AGREE)  # under a new track it takes as many again
    f.tracks["p1"].seen -= 9.
    see("p2", ADA)
    assert f.called("p2") == "Ada" and not f.certain("Ada")


def test_two_never_have_one_name():
    f, see = knows()
    see("p1", *[ADA] * AGREE)
    for _ in range(9):  # her twin, or her picture on the wall
        see("p1", ADA)
        assert see("p2", ADA) == "" and f.called("p1") == "Ada"
    f, see = knows()
    see("p1", *[ADA] * AGREE)
    see("p2", *[BEA] * AGREE)
    for i in range(AGREE):  # they have changed places while one hid the other, and the eyes took each for the other
        for ident, scores in (("p1", BEA), ("p2", ADA)):
            f.tracks[ident].seen = 9.
            see(ident, scores)
        assert sorted(filter(None, map(f.called, ("p1", "p2")))) == ([] if i < AGREE - 1 else ["Ada", "Bea"])
    assert f.called("p1") == "Bea" and f.called("p2") == "Ada"
    f, see = knows()
    see("p1", *[ADA] * AGREE)
    assert see("p5", *[ADA] * AGREE) == "Ada" and not f.called("p1")  # back under a new track


def test_a_photo_in_the_room_gives_the_name_back():
    f, see = knows()
    see("p1", *[ADA] * AGREE)
    see("photo", *[ADA] * AGREE)  # on the laptop, while she looks aside
    f.tracks["p1"].size, f.tracks["photo"].size = .4, .15
    assert f.called("photo") == "Ada"
    for _ in range(AGREE):
        see("photo", ADA)
        f.tracks["p1"].seen = f.tracks["photo"].seen
        see("p1", ADA)
    assert f.called("p1") == "Ada" and not f.called("photo")


def test_somebody_who_does_not_want_the_name_does_not_get_it():
    refused = set()
    f, see = knows(hides=refused.__contains__)
    assert see("p1", *[ADA] * AGREE) == "Ada"
    refused.add("Ada")
    assert not f.called("p1") and not f.met() and "Ada" not in str(f.status())


async def test_a_name_comes_from_the_eyes_picture_and_stays_through_a_turned_head(monkeypatch):
    """The whole of it but for the networks: the head on the right frame, one at a time, and what others ask."""
    now, shown = [100.], []
    def matcher(frame, head):
        shown.append((int(frame[0, 0, 0]), head))
        return None if frame[0, 0, 0] == 9 else unit(1 if head[0] > .5 else 0)
    eyes = SimpleNamespace(picture=(0, 0., 0., ()), late=.36)
    f = Faces(two(), matcher, eyes, clock=lambda: now[0])
    task = asyncio.create_task(f.run())
    left, right = (.2, .2, .35, .5), (.6, .2, .75, .5)
    def picture(n, shade=1, *heads):
        now[0] = 100. + n / 10
        f.offer_frame(np.full((720, 1280, 3), shade, np.uint8), received_at=now[0])
        at = now[0] - .36
        eyes.picture = n, at, 0., tuple(SimpleNamespace(id=i, head=h, seen_at=at) for i, h in heads)
    try:
        for n in range(1, 40):
            picture(n, 1, ("p1", left), ("p2", right))
            await asyncio.sleep(.06)
            if f.called("p1") and f.called("p2"):
                break
        assert (f.called("p1"), f.called("p2")) == ("Ada", "Bea") and n < 25 and {h for _, h in shown} == {left, right}
        seen = Observation(n, now[0], (Candidate(.62, .25, .1, .2, .9, 0., 0.), Candidate(.22, .25, .1, .2, .9, 0., 0.), Candidate(.8, .25, .1, .2, .9, 0., 0.)))
        assert f.of(seen) == ["Bea", "Ada", ""] and sorted(n for n, *_ in f.met()) == ["Ada", "Bea"]
        assert f.of(Observation(n, now[0] - 5, seen.candidates)) == ["", "", ""]
        looks = len(shown)
        for later in range(1, 30):  # both turn away, and no view is clear
            picture(n + later, 9, ("p1", left), ("p2", right))
            await asyncio.sleep(.045)
        assert len(shown) > looks and (f.called("p1"), f.called("p2")) == ("Ada", "Bea")
        now[0] += 9.
        picture(200, 1, ("p7", left))
        await asyncio.sleep(.1)
        assert not f.called("p1") and not f.called("p7")
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_whatever_breaks_costs_the_names_and_nothing_else():
    def matcher(frame, head):
        raise cv2.error("no such layer")
    eyes = SimpleNamespace(picture=(1, 100., 0., (SimpleNamespace(id="p1", head=(.2, .2, .4, .5), seen_at=100.),)), late=0.)
    f = Faces(two(), matcher, eyes, clock=lambda: 100.)
    f.offer_frame(np.zeros((72, 128, 3), np.uint8), received_at=100.)
    task = asyncio.create_task(f.run())
    await asyncio.sleep(.3)
    assert f.status()["fault"] == "error" and not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


# The gallery.

def test_the_gallery_is_for_this_user_alone_without_pictures_and_forgets_for_good(tmp_path):
    folder = tmp_path / "faces"
    g = two(folder)
    g.save()
    file = folder / "faces.json"
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700 and stat.S_IMODE(file.stat().st_mode) == 0o600
    row = json.loads(file.read_text())["people"][0]
    assert set(row) == {"name", "views", "consent", "source", "added"} and "yes" in row["consent"]
    back = Gallery.load(folder)
    assert back.scores(unit(1)) == pytest.approx(dict(Ada=0., Bea=1.))
    Gallery(back.people[1:], folder).save()
    assert "Ada" not in file.read_text() and [f.name for f in folder.iterdir()] == ["faces.json"]
    assert not Gallery.load(tmp_path / "none").people
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError, match="outside"):
        Gallery.load(folder)


@pytest.mark.parametrize("person", [enrolled("Ada", 0, consent=" "), enrolled(" ", 0), Enrolled("Ada", ([1., 2.],), "yes on 1 May", "photos", "2026-05-01"), enrolled("bea", 2)])
def test_nobody_is_in_it_without_a_yes_a_name_and_proper_views(person):
    with pytest.raises(ValueError):
        Gallery([enrolled("Bea", 1), person])


def test_only_the_pinned_networks_are_taken(monkeypatch, tmp_path):
    import huggingface_hub
    file = tmp_path / "net.onnx"
    file.write_bytes(b"something else")
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *_, **__: None)
    assert faces.fetched() is None
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *_, **__: str(file))
    with pytest.raises(ValueError, match="pinned"):
        faces.fetched()
    monkeypatch.setattr(faces, "NETWORKS", {k: (*v[:3], hashlib.sha256(b"something else").hexdigest()) for k, v in faces.NETWORKS.items()})
    assert faces.fetched() == dict(finder=file, knower=file)


def test_the_tool_puts_in_lists_and_takes_out(monkeypatch, tmp_path, capsys):
    from tools.dev import faces as tool
    who = [0]
    class Networks:
        def __init__(self, files): pass
        def heads(self, picture): return [(.1, .1, .4, .5)] * (2 if picture[0, 0, 0] == 200 else 1)
        def __call__(self, picture, head): return None if picture[0, 0, 0] == 100 else unit(5) if picture[0, 0, 0] == 30 else unit(who[0])
    monkeypatch.setattr(tool, "Matcher", Networks)
    monkeypatch.setattr(tool, "fetched", dict)
    photos = tmp_path / "photos"
    photos.mkdir()
    for i, shade in enumerate([60] * 6 + [100, 200, 30]):  # no clear view, two people, and somebody else
        cv2.imwrite(str(photos / f"{i}.png"), np.full((90, 160, 3), shade, np.uint8))
    here = ["--gallery", str(tmp_path / "g")]
    yes = ["--consent", "she said yes on 1 May 2026"]
    assert "consent" in tool.main([*here, "enrol", "Ada", "--consent", "ok", str(photos)])
    assert tool.main([*here, "enrol", "Ada", *yes, str(photos)]) == 0
    ada, = Gallery.load(tmp_path / "g").people
    assert len(ada.views) == 6 and ada.consent == yes[1] and ada.source == "photos" and "1 left out" in capsys.readouterr().out
    assert "too much like Ada" in tool.main([*here, "enrol", "Bea", *yes, str(photos)])
    who[0] = 1
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "camera.jsonl").write_text("".join(json.dumps(dict(received_at=50 + i / 4, file=str(photos / "0.png"))) + "\n" for i in range(80)))
    assert "at least" in tool.main([*here, "enrol", "Bea", *yes, f"{rec}@2-5"]) and tool.main([*here, "enrol", "Bea", *yes, f"{rec}@2-12"]) == 0
    assert [p.name for p in Gallery.load(tmp_path / "g").people] == ["Ada", "Bea"]
    assert tool.main([*here, "remove", "ada"]) == 0 and "Ada" not in (tmp_path / "g/faces.json").read_text()
    assert "Nobody here" in tool.main([*here, "remove", "Ada"])


# What the others make of it.

def test_the_marks_ask_whose_face_it_is():
    from loopy.perception.voice_view import VoiceView
    host = sample_host()
    box, view = (.4, .2, .6, .6), VoiceView(host, None, "line")
    host.faces = SimpleNamespace(called=dict(p1="Ada").get)
    host.body_policy.stream.eyes = SimpleNamespace(fault=None, picture=(1, 9.6, 0., (SimpleNamespace(id="p1", head=box, hands=(), seen_at=9.6, sure=1., contact=None),)))
    view.offer(np.full((720, 1280, 3), 90, np.uint8), 1, 10., (9.6, POSE), True)
    view.draw(*view.pending.get_nowait())
    assert view.ready[2]["labels"] == ["Ada"]
    host.keepsake = SimpleNamespace(revision=0, frame=None, people=[], things=[], hides=lambda now, there, name="": there == box)  # they don't want that
    view.offer(np.full((720, 1280, 3), 90, np.uint8), 2, 10.1, (9.7, POSE), True)
    assert view.pending.get_nowait()[-1] == {}
    host.keepsake.hides, host.keepsake.unspoken = lambda *_: False, {"Ada": 10.}  # nor to be called that, and a tag is read out sooner or later
    view.offer(np.full((720, 1280, 3), 90, np.uint8), 3, 10.2, (9.8, POSE), True)
    assert view.pending.get_nowait()[-1] == {}
    host.keepsake.unspoken.clear()
    view.offer(np.full((720, 1280, 3), 90, np.uint8), 4, 10.3, (9.9, POSE), True)
    assert view.pending.get_nowait()[-1] == dict(p1="Ada")


@pytest.mark.parametrize("by, matched, tag", [("gallery", True, []), ("said", True, ["Ada"]), ("gallery", False, ["Ada"])])
def test_the_place_and_the_clothes_of_somebody_known_make_no_tag(by, matched, tag):
    """Somebody else has sat down there in a shirt like hers and looks aside."""
    from loopy.perception.voice_view import VoiceView
    k, host, frame = Keepsake(), sample_host(), np.full((720, 1280, 3), 90, np.uint8)
    box = (.4, .2, .6, .6)
    for i in range(5):
        k.look(9. + i / 4, frame, [Candidate(.4, .2, .2, .4, .9, 0., 0.)], ["Ada" if by == "gallery" else ""])
    if by == "said":
        k.name(10., "Ada")
    host.keepsake, view = k, VoiceView(host, None, "line")
    if matched:
        host.faces = SimpleNamespace(called=lambda track: "")
    host.body_policy.stream.eyes = SimpleNamespace(fault=None, picture=(1, 9.6, 0., (SimpleNamespace(id="p1", head=box, hands=(), seen_at=9.6, sure=1., contact=None),)))
    view.offer(frame, 1, 10., (9.6, POSE), True)
    view.draw(*view.pending.get_nowait())
    assert view.ready[2]["labels"] == tag


def test_the_last_look_for_a_face_at_the_pictures_of_things(monkeypatch):
    asked = []
    def create(file, config, size, *_):
        asked.append((file, size))
        return SimpleNamespace(detect=lambda picture: (1, np.zeros((1, 15)) if picture.any() else None))
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", create)
    monkeypatch.setattr(faces, "fetched", lambda: dict(finder="net", knower="b"))
    look = faces.face_finder()
    assert look(np.ones((300, 400, 3), np.uint8)) and not look(np.zeros((300, 400, 3), np.uint8)) and asked == [("net", (400, 300))] * 2
    for missing in (lambda: None, lambda: 1 / 0):
        monkeypatch.setattr(faces, "fetched", missing)
        assert not faces.face_finder()(np.ones((300, 400, 3), np.uint8))


@pytest.mark.parametrize("there, provider, motion, local", [(True, "local", "stream", True), (True, "celeris", "stream", False),
                                                            (False, "local", "stream", False), (True, "local", "plans", False)])
def test_the_gallery_on_this_computer_comes_first_with_the_new_body(run, monkeypatch, tmp_path, there, provider, motion, local):  # noqa: F811
    monkeypatch.setattr(faces, "place", lambda: tmp_path / "faces")
    monkeypatch.setattr(faces, "fetched", lambda: dict(finder="a", knower="b"))
    monkeypatch.setattr(faces, "Matcher", lambda files: None)
    monkeypatch.setattr("tests.test_senses.PLAY", f"--mode network --host 127.0.0.2 --body-controller gemma --body-motion {motion} --er off --no-motion-recovery "
                        f"--live-history-mode reconstruct --coordination chord --coordination-database {tmp_path}/c.db --coordination-socket {tmp_path}/c.sock")
    monkeypatch.setattr(faces, "face_finder", lambda: lambda picture: "asked")
    monkeypatch.setattr("loopy.perception.face_pursuit.FacePursuit.from_checkpoint", lambda *_: None)
    if there:
        two(tmp_path / "faces").save()
    seen = []
    async def serve(host):
        f = getattr(host, "faces", None)
        assert host.keepsake.shows_a_face(None) == "asked"  # and "that's not me" holds for the body as well
        assert motion == "plans" or host.keepsake.nameless == host.body_policy.stream.forget_names
        if f is not None:
            assert not f.hides("Ada") and host.keepsake.certain == f.certain
            host.keepsake.unsaid.add("ada")
            assert f.hides("Ada") and not f.hides("Bea")
            host.keepsake = None  # and nobody could say that this is not them
            assert f.hides("Bea")
        seen.append(f is not None and [p.name for p in f.gallery.people] == ["Ada", "Bea"] and "Ada" not in str(host.status()["faces"]))
    run(serve, "--live-model", "gpt-live-1.2", "--body-face-follow", "--body-checkpoint", str(tmp_path), "--identity-provider", provider)
    assert seen == [local]


def test_she_runs_without_the_networks(run, monkeypatch, tmp_path, caplog):  # noqa: F811
    monkeypatch.setattr(faces, "place", lambda: tmp_path / "faces")
    monkeypatch.setattr(faces, "fetched", lambda: None)
    monkeypatch.setattr("tests.test_senses.PLAY", "--mode network --host 127.0.0.2 --body-controller gemma --body-motion stream --er off --no-motion-recovery "
                        f"--live-history-mode reconstruct --coordination chord --coordination-database {tmp_path}/c.db --coordination-socket {tmp_path}/c.sock")
    two(tmp_path / "faces").save()
    seen = []
    async def serve(host):
        seen.append(getattr(host, "faces", None))
    run(serve, "--live-model", "gpt-live-1.2", "--body-checkpoint", str(tmp_path))
    assert seen == [None] and "faces fetch" in caplog.text


async def test_what_the_keepsake_looks_at_is_named_by_the_face(monkeypatch):
    from loopy.perception.keepsake import attend
    monkeypatch.setattr("loopy.perception.keepsake.LOOK_S", .01)
    picture, found = scene((.3, GREEN), (.7, SAND))
    now, state = time.monotonic(), SimpleNamespace(n=0)
    def snapshot(detected=True):
        state.n += 1
        motion.observation = Observation(state.n, now, tuple(found))
        return FrameSnapshot(state.n, now, picture)
    motion, k, asked = SimpleNamespace(observation=None), Keepsake(), []
    task = asyncio.create_task(attend(k, SimpleNamespace(get_snapshot=snapshot), motion, lambda: True, names=lambda seen: asked.append(seen) or ["Ada", None]))
    await asyncio.sleep(.2)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert [p.name for p in k.people] == ["Ada", ""] and isinstance(asked[0], Observation)
