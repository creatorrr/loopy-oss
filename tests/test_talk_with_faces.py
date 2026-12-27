"""What was said and what was seen go to a forgetful voice through one door. No network, camera or real faces."""
import pytest

from loopy.contracts.observations import ObservationHub
from loopy.perception.keepsake import Keepsake
from loopy.providers.gpt_keepsake import Reminder
from loopy.providers.gpt_live import GPTConfig, GPTLiveProvider
from loopy.providers.talk_notes import LOOPY, TalkNotes
from loopy.runtime.runtime import Supervisor
from tests.test_gemini_runtime import until
from tests.test_gpt_live import rig
from tests.test_keepsake import seen_by_the_app
from tests.test_talk_notes import Forgetful, read, say, step


def test_a_corrected_name_reaches_the_face_and_is_told_once():
    talk, keepsake, now = TalkNotes(), Keepsake(), 100.
    seen_by_the_app(keepsake, lambda: now)
    say(talk, ("voice 1", "It's me, Aida."), (LOOPY, "Hi, Aida."), at=now)
    keepsake.name(now, "Aida", .35)
    read(talk, now, names=[(1, "Aida", True, "")], lines=[(1, "fact", "It's me", "Aida came by")])
    reminder = Reminder(keepsake, lambda: now, talk=talk)
    say(talk, ("voice 1", "Ada!"), (LOOPY, "Ada."), at=now)
    read(talk, now, names=[(3, "Ada", True, "Aida")])
    text = "\n".join(reminder.news(now).values())
    assert "Aida" not in text and "Ada, as somebody here said" in text and "Ada came by" in text and "Person: Ada" not in text


async def test_one_message_holds_both_and_forget_me_empties_both():
    talk, keepsake = TalkNotes(), Keepsake()
    async with rig(talk=talk, keepsake=keepsake) as (provider, peer, _):
        voice = Forgetful(provider, peer)
        seen_by_the_app(keepsake, provider.clock)
        keepsake.name(provider.clock(), "Ada", .35)
        say(talk, ("voice 1.0", "I'm Ada. I bake."), (LOOPY, "Hi, Ada."), ("voice 1.1", "I row."), (LOOPY, "Where to?"), at=provider.clock())
        read(talk, 0., names=[(1, "Ada", True, "")], lines=[(1, "fact", "I bake", "bakes")])
        voice.forget()
        await until(lambda: (voice.hear(), voice.notes)[1])
        text = "\n".join(voice.notes)
        assert "Dark green top" in text and "bakes" in text and text.count("What the app remembers for you") == 1
        talk.hear(provider.clock(), "x", "voice 1.0", "I would like to be forgotten.")  # in words no pattern knows, so the voice's tool does it
        assert "bakes" in str(talk.notes(provider.clock()))
        peer.user("I would like to be forgotten.", 0, 400)
        peer.function("keep_in_mind", 400, action="forget", called="me", x=350)
        await until(lambda: peer.results)
        assert peer.results[-1]["status"] == "forgotten"
        voice.forget()
        await until(lambda: (voice.hear(), voice.notes)[1])
        assert not any(word in "\n".join(voice.notes) for word in ("Ada", "bake", "green"))
        assert "I row." in "\n".join(voice.notes)


@pytest.mark.parametrize("words, left", [("Forget me.", ["Bo"]), ("Forget everything!", [])])
def test_what_one_store_is_asked_to_forget_does_not_come_back_from_the_other(words, left):
    talk, keepsake, now = TalkNotes(), Keepsake(), 100.
    seen_by_the_app(keepsake, lambda: now)
    keepsake.name(now, "Ada", .35)
    now = say(talk, ("voice 1.0", "मैं आदा हूँ।"), (LOOPY, "Hi, Ada."), ("voice 1.1", "I'm Bo."), (LOOPY, "Hi, Bo."), at=now)
    talk.write(step(names=[(1, "आदा", True, "")]), talk.turns[:2])
    read(talk, now, names=[(1, "Ada", True, ""), (3, "Bo", True, "")])
    reminder = Reminder(keepsake, lambda: now, talk=talk)
    assert "Ada" in "\n".join(reminder.news(now).values())
    talk.hear(now, "x", "voice 1.0", words)  # and the voice does not use its tool
    reminder.news(now)
    reminder.due = "compacted"
    assert "Ada" not in "\n".join(reminder.news(now).values()) and not any(p.name for p in keepsake.people)
    assert [n.name for n in talk.names] == left


def test_a_name_in_two_scripts_is_told_once():
    talk, keepsake, now = TalkNotes(), Keepsake(), 100.
    seen_by_the_app(keepsake, lambda: now)
    keepsake.name(now, "Damini", .35)
    say(talk, ("voice 1.0", "मैं दामिनी हूँ।"), (LOOPY, "नमस्ते।"), at=now)
    read(talk, now, names=[(1, "दामिनी", True, "")])
    text = "\n".join(Reminder(keepsake, lambda: now, talk=talk).news(now).values())
    assert "Damini, as somebody here said" in text and "Person: " not in text


@pytest.mark.parametrize("camera", [True, False])
async def test_either_may_be_missing(camera):
    now = 100.
    keepsake = Keepsake()
    seen_by_the_app(keepsake, lambda: now)
    assert "top" in Reminder(keepsake, lambda: now).news(now)["keepsake0"]
    talk = TalkNotes()
    say(talk, ("voice 1", "I'm Ada."), (LOOPY, "Hi, Ada."), at=now)
    reminder = Reminder(None, lambda: now, talk=talk)
    assert "Ada" in reminder.news(now)["keepsake0"] and not reminder.wants_card(now + 9, True)
    async with rig(keepsake=keepsake, talk=talk) as (provider, _, _):
        assert provider.reminder.keepsake is keepsake
    alone = GPTLiveProvider(Supervisor(lambda: None), None, ObservationHub(), None, config=GPTConfig(camera_enabled=camera), keepsake=keepsake)
    assert (alone.reminder is not None) == camera
