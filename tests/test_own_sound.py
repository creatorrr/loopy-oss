"""A movement that belongs to a sound of Loopy's own voice begins with that sound, and every stop takes it away."""
import asyncio

import pytest

from loopy.contracts.embodiment import valid_body_args
from loopy.contracts.own_sound import (
    AHEAD_S,
    SOUND_WAIT_S,
    OwnSound,
    WaitingMove,
    valid_sound,
)
from loopy.contracts.playback_words import MarkedPlayback
from loopy.providers import gpt_tools
from loopy.runtime.runtime import State
from tests.test_stops import bundled_dances, tell
from tests.test_stream_body import bank, play, virtual  # noqa: F401

LAUGH = dict(perform=dict(steps=[dict(skill="laugh")]), with_sound="laugh")


def begun(name, *turns, asked=0., gap=.4, until=9.):
    """When the sound is heard, in a voice that says these turns: (start, words)."""
    marked = MarkedPlayback()
    for number, (start, *words) in enumerate(turns):
        for i in range(len(words)):
            marked.words(f"t{number}", " ".join(words[:i + 1]))
            marked.receive(f"t{number}", int(gap * 48000))
            marked.schedule(f"t{number}", start + i * gap, int(gap * 24000))
    sound = OwnSound(name, marked, asked)
    return next((round(k / 100, 2) for k in range(round(asked * 100), round(until * 100)) if sound.begun(k / 100)), None)


@pytest.mark.parametrize("name,turns,at", [
    ("laugh", [(1., "Switching", "moods.", "[laugh]")], 1.8),
    ("my laughter", [(1., "Well.", "Ha", "ha", "ha!")], 1.8),
    ("giggle", [(1., "[soft", "laugh]")], 1.4),
    ("laugh", [(1., "Then", "I", "had", "to", "laugh.")], None),  # saying the word is not laughing
    ("sigh", [(1., "Oh.", "*sigh*")], 1.4),
    ("ta-da", [(1., "And", "now.", "Ta-da!")], 1.8),
    ("now", [(1., "Nowhere", "to", "go.", "Now!")], 2.2),
    ("boo", [(1., "Wait.", "Boo")], 1.9),  # the last word is whole when nothing follows it
    ("voice", [(1., "Hello.")], 1.),
    # As GPT-Live has written them in talks with the app, where the body then came five seconds after the request and without the voice.
    ("sigh", [(1., "Well.", "Hhhhhhhhhh.")], 1.4), ("sigh", [(1., "Hhhhaaaaaah.")], 1.), ("laugh", [(1., "Muahaha ha haaa!")], 1.), ("laugh", [(1., "Ha!", "Happily.")], 1.),
    ("yawn", [(1., "Well.", "Haaaah…", "still", "awake.")], 1.4), ("sneeze", [(1., "Hhh—AAACHOOO!")], 1.), ("sneeze", [(1., "Ah…", "tchoo!")], 1.4), ("ta-da", [(1., "And", "taaa-daaa!")], 1.4),
])
def test_a_named_sound_is_heard_when_the_voice_makes_it(name, turns, at):
    heard = begun(name, *turns)
    assert heard is None if at is None else abs(heard - at) <= .11


def test_what_was_said_before_the_request_is_no_answer_to_it():
    turn = (0., "[laugh]", "Good", "one.", "[laugh]")
    assert begun("laugh", turn, asked=.6) == pytest.approx(1.2, abs=.02)
    assert begun("voice", (0., "Okay", "just", "for", "a", "second."), (4., "Oh."), asked=.6) == pytest.approx(4., abs=.02)


@pytest.mark.parametrize("name,turn,asked", [
    ("laugh", (0., "[laugh]", "", ""), .7),  # the voice laughs .7 s before the request, and the body must not wait 5 s for another laugh
    ("laugh", (0., "Well.", "[laugh]"), .5),
    ("laugh", (0., "[laugh]"), 1.5),  # it has only just ended
    ("ta-da", (0., "And", "now.", "Ta-da!"), 1.),
])
def test_a_sound_that_is_already_on_when_the_request_comes_is_not_waited_for(name, turn, asked):
    assert begun(name, turn, asked=asked) == asked


def heard_without_words(*sounds, asked=0., name="sneeze", words=()):
    """When a sound begins for the body in a voice of which nothing is written down. ``sounds`` are (begin, end), ``words`` are (when they are known, text)."""
    marked = MarkedPlayback()
    begins, chunks = min(asked, *(a for a, _ in sounds)), sorted(sounds)
    sound = None
    for k in range(round(begins * 100), 900):
        now = k / 100
        for at, text in words:
            if abs(now - at) < .001:
                marked.words("a", text)
        while chunks and chunks[0][0] <= now:
            a, b = chunks.pop(0)
            marked.receive("a", int((b - a) * 48000))
            marked.schedule("a", a, int((b - a) * 24000))
        if now >= asked:
            sound = sound or OwnSound(name, marked, asked)
            if sound.begun(now):
                return now


def test_a_sound_that_nobody_writes_down_is_heard_all_the_same():
    """The voice may sneeze just before the request, and the transcript has no word of it. The body must not wait for another one."""
    assert heard_without_words((-.15, .7)) == pytest.approx(.25, abs=.02)
    assert heard_without_words((1., 1.8)) == pytest.approx(1.4, abs=.02)
    assert heard_without_words((-1., -.3)) == 0.  # it has only just ended
    assert heard_without_words((-3., -2.3)) is None
    assert heard_without_words((.7, 1.)) is None  # she draws breath
    assert heard_without_words((1., 1.8), name="going up") is None  # which has words
    assert heard_without_words((1., 1.8), words=[(.2, "Let me see.")]) is None


def test_a_sound_that_is_on_its_way_when_the_wait_is_over_is_waited_for():
    """The words of a reply are known a second before they are heard."""
    def comes(words, name="yawn", known=SOUND_WAIT_S - .3, at=SOUND_WAIT_S + .7):
        marked = MarkedPlayback()
        marked.words("before", "[yawn]")  # of long ago
        waiting = WaitingMove(None, OwnSound(name, marked, 0.), None, SOUND_WAIT_S)
        for k in range(900):
            now = k / 100
            if abs(now - known) < .001:
                marked.words("a", words)
                marked.schedule("a", at, 24000)
            if waiting.due(now):
                return now
    assert comes("[yawn]") == comes("Hello.", "voice") == pytest.approx(SOUND_WAIT_S + .7, abs=.02)
    assert comes("Not today.") == comes("Hello.", "voice", known=8.) == SOUND_WAIT_S
    assert comes("[yawn]", at=20.) == pytest.approx(SOUND_WAIT_S + AHEAD_S)  # nobody waits for ever


def test_a_laugh_of_long_ago_or_before_other_words_is_not_that_sound():
    assert begun("laugh", (0., "[laugh]"), asked=4.) is None
    assert begun("laugh", (0., "[laugh]", "Good", "one."), asked=1.) is None


@pytest.mark.parametrize("name,good", [("laugh", True), ("ta-da", True), ("", False), ("  ", False), ("!?", False), (3, False),
                                       ("x" * 41, False), ("one two three four five six seven", False)])
def test_a_sound_is_short_plain_text(name, good):
    assert valid_sound(name) == good
    assert valid_body_args("direct_body", dict(instruction="Laugh.", purpose="request", performance="laugh", with_sound=name)) == good


@pytest.mark.parametrize("ask", [LAUGH, dict(movement="nod", with_sound="laugh"), dict(performance="torso_twist", with_sound="laugh")],
                         ids=["perform", "move", "dance"])
def test_every_kind_of_movement_waits_for_the_laugh_and_not_for_the_words_before_it(bank, virtual, ask):  # noqa: F811
    async def session():
        async with play(bank) as p:
            p.motion.libraries["pollen_dance"] = bundled_dances()
            await asyncio.sleep(1.)
            going = lambda: p.body.run is not None or p.policy.effect is not None or p.motion.take is not None or p.motion._pending_head is not None  # noqa: E731
            result = p.ask(**ask)
            assert result["status"] == "accepted" and "your laugh" in result["result"]
            p.say("Switching", "moods.", "[laugh]", at=1.)  # the laugh sounds after 1.8 s
            await asyncio.sleep(1.75)
            assert not going() and p.policy.busy()
            await asyncio.sleep(.15)
            assert going() and p.policy.pending_cue is None

    virtual(session())


def test_without_the_sound_it_comes_after_a_while_all_the_same(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            p.ask(**LAUGH)
            p.say("I", "would", "rather", "not.")
            await asyncio.sleep(SOUND_WAIT_S - .1)
            assert p.body.run is None
            await asyncio.sleep(.2)
            assert p.body.run is not None and p.doing == "laugh"

    virtual(session())


@pytest.mark.parametrize("how", ["stop", "hold still", "asked to hold", "interrupted", "asleep", "cut off", "taken back", "another"])
def test_nothing_that_waits_survives_a_stop(bank, virtual, how):  # noqa: F811
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            assert p.ask(**LAUGH)["status"] == "accepted"
            ident = p.policy.pending_cue.effect.id
            p.say("Well,", "well,", "well.", "[laugh]", at=1.)
            await asyncio.sleep(.8)
            if how in ("stop", "hold still"):
                tell(p, how.capitalize() + ".")
            elif how == "asked to hold":
                p.stop()
            elif how == "interrupted":
                p.host.runtime.interrupt()
            elif how == "asleep":
                p.host.runtime.sleep()
                assert p.host.runtime.snapshot.state != State.ENGAGED
            elif how == "cut off":
                p.policy.interrupt_playback()
            elif how == "taken back":
                p.host.runtime.revoke_effect(ident)
            else:
                p.perform(dict(skill="bow"))
            for _ in range(60):
                await asyncio.sleep(.1)
                assert p.body.run is None or p.body.run.plan.steps[0].skill == "bow"
            assert p.policy.pending_cue is None

    virtual(session())


@pytest.mark.parametrize("how", ["stop", "asked to hold", "interrupted"])
@pytest.mark.parametrize("ask", [LAUGH, dict(movement="nod", with_sound="laugh"), dict(performance="torso_twist", with_sound="laugh")],
                         ids=["perform", "move", "dance"])
def test_a_stop_in_the_very_moment_of_the_sound_wins(bank, virtual, ask, how):  # noqa: F811
    async def session():
        async with play(bank) as p:
            p.motion.libraries["pollen_dance"] = bundled_dances()
            await asyncio.sleep(1.)
            started = 0
            for late in range(-4, 9):  # hundredths of a second after the laugh begins to sound
                assert p.ask(**ask)["status"] == "accepted", late
                p.say("[laugh]", at=.5)
                await asyncio.sleep(.5 + late / 100)
                started += p.policy.pending_cue is None
                if how == "stop":
                    tell(p, "Stop.")
                elif how == "asked to hold":
                    p.stop()
                else:
                    p.host.runtime.interrupt()
                for _ in range(25):
                    await asyncio.sleep(.1)
                    assert p.body.run is None and p.motion.take is None and p.motion._pending_head is None and p.policy.precise_request is None, late
                assert p.policy.pending_cue is None
                tell(p, "You can move again.")
                p.ask("Resume.", purpose="release")
                await asyncio.sleep(1.)
            assert 3 <= started <= 10  # both sides of the moment were tried

    virtual(session())


def test_what_cannot_be_played_is_refused_at_once_and_a_late_refusal_is_told(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            await asyncio.sleep(1.)
            missing = dict(perform=dict(steps=[dict(skill="look", target="object", name="drum")]), with_sound="there")
            assert p.ask(**missing)["status"] == "rejected" and p.policy.pending_cue is None
            assert p.ask(performance="torso_twist", with_sound="ta-da")["status"] == "accepted"  # no such recording in this test
            p.say("Ta-da!")
            await asyncio.sleep(1.)
            assert p.events("error") and p.events("error")[-1]["movement"] == "torso_twist"

    virtual(session())


def test_a_step_with_its_own_cue_and_a_stop_do_not_wait_twice():
    boo = [dict(skill="startle", when="word", word="boo")]
    assert "with_sound" not in gpt_tools.normalize("perform", dict(steps=boo, with_sound="boo"))[1]
    assert "with_sound" not in gpt_tools.normalize("body_action", dict(action="stop", with_sound="stop"))[1]
    assert "with_sound" not in gpt_tools.normalize("perform", dict(rules=[dict(when="laugh", skill="giggle")], with_sound="laugh"))[1]
    name, args = gpt_tools.normalize("move", dict(movement="nod", paired=True, with_sound="yes"))
    assert args["with_sound"] == "yes" and "paired" not in args and valid_body_args(name, args)


def test_a_dance_that_waits_heeds_the_stop_before_it_and_ends_a_spoken_hold_only_when_it_begins(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            p.motion.libraries["pollen_dance"] = bundled_dances()
            await asyncio.sleep(1.)
            twist = dict(performance="torso_twist", with_sound="laugh")
            tell(p, "Stop.")
            await asyncio.sleep(.5)
            assert p.ask(**twist)["status"] != "accepted" and p.policy.pending_cue is None  # asked for before the stop, by all one can tell
            await asyncio.sleep(5.)
            tell(p, "Hold still.")
            await asyncio.sleep(5.)
            assert p.policy.spoken_hold and p.ask(**twist)["status"] == "accepted" and p.policy.spoken_hold
            await asyncio.sleep(.5)
            assert p.policy.spoken_hold and p.motion.take is None  # it still waits, and so it still holds
            p.say("[laugh]", at=.2)
            await asyncio.sleep(1.)
            assert not p.policy.spoken_hold and (p.motion.take is not None or p.motion._pending_head is not None)

    virtual(session())
