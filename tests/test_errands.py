"""What Loopy set out to find and hasn't yet (``--will on``): it outlives a lost connection and, if it is hers, a nap. It ends with a word, and "forget" ends all of it."""

import asyncio
import json
import stat
from types import SimpleNamespace

import pytest

from loopy.providers import her_will
from loopy.providers.errands import DAYS, MOST, Errands
from loopy.providers.gpt_live import NOBODY
from loopy.runtime.host import LoopyHost
from tests.test_gemini_runtime import until
from tests.test_gpt_live import patient_rig
from tests.test_her_will import Mind, Outside, willing


def heard(peer, words):
    return [e["content"] for e in peer.sent if e["type"] == "session.commentary.append" and words in e["content"]]


class Slow(Outside):
    """Whoever is asked out there answers when somebody says so."""

    def __init__(self, status="found", private=()):
        super().__init__(status, private)
        self.asked, self.answers = [], asyncio.Event()

    async def run(self, name, args):
        self.asked.append((name, args))
        await self.answers.wait()
        return await super().run(name, args)


async def test_an_answer_that_somebody_waits_for_comes_after_the_line_has_broken():
    outside, errands = Slow(), Errands()
    async with patient_rig(outside=outside, errands=errands) as (provider, peer, _):
        peer.user("Which bell rings in the fog?", 1000, 3000)
        await until(lambda: provider._decided_user)
        peer.function("look_up", 3200, question="Which bell rings in the fog?")
        await until(lambda: outside.asked, timeout=3)
        assert [e.hers for e in errands.open] == [False]
    assert len(errands.open) == 1  # the line has broken before anything came
    outside.answers.set()
    async with patient_rig(outside=outside, errands=errands) as (_, peer, _):
        await until(lambda: heard(peer, "bell buoy"), timeout=3)
        assert len(outside.asked) == 2 and "matters" in heard(peer, "bell buoy")[0] and not errands.open


async def test_whoever_wakes_her_after_the_net_was_gone_still_gets_the_answer():
    """Then she falls asleep, so the next connection belongs to another wake. Their question must not be dropped without a word."""
    clock, outside = [1e9], Slow()
    errands = Errands(wall=lambda: clock[0])
    errands.begin("Which bell rings in the fog?", "look_up", dict(question="Which bell?"), hers=False, wake=1)
    clock[0] += 40
    outside.answers.set()
    async with patient_rig(outside=outside, errands=errands) as (_, peer, _):
        await until(lambda: heard(peer, "bell buoy"), timeout=3)
        assert not errands.open
    errands.begin("Which bell rings in the fog?", "look_up", dict(question="Which bell?"), hers=False, wake=2)
    clock[0] += 400
    errands.woke(3)
    assert not errands.open


async def test_an_answer_that_breaks_off_twice_ends_with_a_word():
    outside, errands = Slow(), Errands()
    errands.begin("Which bell rings in the fog?", "look_up", dict(question="Which bell?"), hers=False).tries = 1
    async with patient_rig(outside=outside, errands=errands) as (_, peer, _):
        await until(lambda: heard(peer, NOBODY), timeout=3)
        assert not outside.asked and not errands.open


async def test_never_mind_counts_after_the_line_has_broken_as_well():
    outside, errands = Slow(), Errands()
    errands.begin("Which bell rings in the fog?", "look_up", dict(question="Which bell?"), hers=False)
    async with patient_rig(outside=outside, errands=errands) as (provider, peer, _):
        await until(lambda: outside.asked, timeout=3)
        peer.user("Oh, never mind the bell.", 1000, 2000)
        await until(lambda: provider._decided_user, timeout=3)
        outside.answers.set()
        await until(lambda: not errands.open, timeout=3)
        await asyncio.sleep(.1)
        assert not heard(peer, "bell buoy")


def test_what_is_hers_outlives_a_nap_and_a_night_and_what_others_asked_for_does_not(tmp_path):
    clock = [1e9]
    errands = Errands(tmp_path / "e", lambda: clock[0])
    errands.begin("That foghorn's history.", "look_up", dict(question="How did lighthouses use foghorns?"), hers=True, wake=1)
    errands.begin("What about the tide?", "look_up", dict(question="When does the tide turn?"), hers=False, wake=1)
    file = tmp_path / "e" / "open.json"
    assert stat.S_IMODE(file.stat().st_mode) == 0o600 and "tide" not in file.read_text()
    clock[0] += 400
    errands.woke(2)
    assert [e.wish for e in errands.open] == ["That foghorn's history."] and errands.oldest().far == "the line broke before anything came"
    again = Errands(tmp_path / "e", lambda: clock[0] + 86400)
    assert again.oldest().args == dict(question="How did lighthouses use foghorns?") and again.oldest().done == "she has the answer"
    assert not Errands(tmp_path / "e", lambda: clock[0] + DAYS * 86400 + 1).open


def test_what_is_private_stays_out_of_the_file_and_forgetting_takes_all_of_it(tmp_path):
    errands = Errands(tmp_path)
    errands.begin("Ada's map, what was on it?", "think_back", dict(question="What did Ada's map show?"), hers=True, private=True)
    assert errands.open and not (tmp_path / "open.json").exists()
    errands.begin("That humming.", "look_up", dict(question="Why do old foghorns hum?"), hers=True)
    assert "Ada" not in (tmp_path / "open.json").read_text()
    errands.forget()
    assert not errands.open and not [*tmp_path.iterdir()]


@pytest.mark.parametrize("words", ["not json", '[{"wish": 1, "else": 2}]', "{}", "[" * 100000, '[{"wish": "a", "name": "look_up", "began": "yesterday"}]', '[{"wish": "a", "name": "look_up", "began": null}]',
                                   '[{"wish": "a", "name": "look_up", "began": 1e10, "tries": "2"}]', '[{"wish": "a", "name": "look_up", "began": 1e10, "args": 5}]', '[{"wish": "a", "name": "sing", "began": 1e10}]'])
def test_a_broken_file_keeps_nobody_from_waking_up(tmp_path, words):
    (tmp_path / "open.json").write_text(words)
    assert Errands(tmp_path).open == []


def test_only_a_few_are_open_and_the_same_thing_is_one():
    errands = Errands()
    for n in range(MOST + 2):
        errands.begin(f"wish {n}", "look_up", dict(question=str(n)), hers=True)
    errands.begin("again", "look_up", dict(question=str(MOST)), hers=True)
    assert len(errands.open) == MOST and errands.open[-1].wish == f"wish {MOST + 1}"


def test_forgetting_takes_her_last_wishes_along():
    errands = Errands()
    will = her_will.Will(SimpleNamespace(errands=errands), 0)
    will.did.append("That surprise trombone.")
    errands.forget()
    assert not will.did


async def test_whoever_asks_to_forget_takes_her_errands_along():
    errands = Errands()
    async with patient_rig(errands=errands) as (provider, _, _):
        errands.begin("That humming.", "look_up", dict(question="?"), hers=True)
        host = SimpleNamespace(memory=None, continuity=None, errands=errands, deep=None)
        LoopyHost.withdraw_talk(host, ())
        assert errands.open
        LoopyHost.withdraw_talk(host, {"1:0:u:1"})
        assert not errands.open


async def test_a_quiet_moment_takes_up_what_is_open_and_after_two_tries_she_lets_it_go():
    clock, errands = [1000.], Errands()
    async with willing(clock=lambda: clock[0], errands=errands) as her:
        errand = errands.begin("That rusty oar again.", "find_object", dict(subject="rusty oar"), hers=True)
        errands.missed(errand, "it wasn't to be seen from here")
        said = []
        for _ in range(3000):
            clock[0] += .5
            if text := her.provider.will.offer(clock[0]):
                said.append(text)
            if len(said) == 4:
                break
        assert all("That rusty oar again." in s and "wasn't to be seen" in s for s in said[:3]) and "Delegate it to your helper" in said[1] and "Delegate nothing" in said[2] and "rusty oar" not in said[3]


async def test_a_thing_that_she_looked_for_in_vain_stays_open_until_she_has_done_something_about_it():
    errands = Errands()
    async with willing(errands=errands) as her:
        her.provider.will._private = lambda words: False
        her.peer.emit("output_transcript.delta", delta="That rusty oar again.", start_ms=59000, end_ms=60000)
        await until(lambda: her.provider.will.lines, timeout=3)
        cap = SimpleNamespace(ident="w1", hers="That rusty oar again.")
        call = her_will.Will.tame(("find_object", dict(subject="rusty oar")))
        assert her.provider.will.refused(cap, "Not seen.", call) == her_will.WHERE and errands.oldest().args == dict(subject="rusty oar")
        assert her.provider.will.refused(cap, "Not seen.", call) == her_will.LET_GO and errands.open
        her.provider.will.done(("direct_body", {}), cap, 0.)
        assert not errands.open


@pytest.mark.parametrize("words, minds", [("Loopy, sit still.", True), ("Shh, not now.", True), ("Ha, what was that?", False), ("I don't know where the chisels are.", False)])
async def test_when_somebody_minds_she_does_less_of_it_that_evening(words, minds):
    async with willing() as her:
        will = her.provider.will
        will.done(("direct_body", {}), SimpleNamespace(hers="One little sway."), her.provider.clock())
        her.peer.user(words, 1000, 2000)
        await until(lambda: her.provider._decided_user, timeout=3)
        assert will.patience == (2. if minds else 1.)
        gaps = [will.apart for _ in range(200)]
        assert min(gaps) >= her_will.APART_S[0] * will.patience


async def test_without_a_will_nothing_of_it_is_there():
    async with patient_rig(outside=Outside()) as (provider, peer, _):
        assert provider.errands is None and Mind
        peer.user("Which bell rings in the fog?", 1000, 3000)
        await until(lambda: provider._decided_user)
        peer.function("look_up", 3200, question="Which bell?")
        await until(lambda: heard(peer, "bell buoy"), timeout=3)
        json.dumps(peer.results)
