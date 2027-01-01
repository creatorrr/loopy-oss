"""What Loopy knows from before today: the shelf, what comes to her mind, and her nights. No network, no real talk: everybody and everything here is made up."""
import asyncio
import json
import time
from datetime import datetime

import httpx
import pytest

from loopy.book import night as nights
from loopy.book.memory import (
    ALONE_S,
    AWAY,
    FOUND,
    GONE,
    LISTED,
    MAYBE,
    NOTHING,
    ON_ITS_WAY,
    STAYS_S,
    WHICH,
    Memory,
    pieces,
)
from loopy.book.shelf import ANYONE, Room, Shelf, strictest
from loopy.book.store import Lost, Refused, Store
from loopy.providers.gpt_context import APPEND_BYTES
from loopy.providers.gpt_keepsake import Reminder
from loopy.providers.talk_notes import LOOPY, TalkNotes

ADA, BRUNO, BOTH, GUEST, NOBODY = Room(frozenset({"Ada"})), Room(frozenset({"Bruno"})), Room(frozenset({"Ada", "Bruno"})), Room(frozenset({"Ada"}), True), Room()


def line(text, *of, hear=ANYONE, bring=False):
    return dict(text=text, of=list(of), hear=hear, bring=bring)


def card(ident, text, state="here", hear=ANYONE, pages=("Ada",), **more):
    return dict(dict(id=ident, text=text, line=text, kind="fact", pages=list(pages), hear=hear, bring=False, at="2026-05-03T18:00:00-07:00", day="d0", state=state), **more)


@pytest.fixture
def shelf(tmp_path):
    shelf = Shelf(tmp_path / "book")
    shelf.write("book", dict(home=["Ada", "Bruno"], reads=["Bruno"], ids={"M-SONG0001": ANYONE, "M-GAME0001": ANYONE, "M-HOME0001": ["Ada", "Bruno"]},
                             pages=[dict(subject="Ada", person=True, ask="Ada?"), dict(subject="Bruno", person=True, ask="Bruno?"), dict(subject="games", ask="Games?")]))
    shelf.write("pages", {"Ada": dict(made=time.time(), lines=[line("Ada paints anchors and hates bagpipes.", "M-HOME0001", hear=["Ada", "Bruno"]), line("Ada calls you the admiral.", "M-SONG0001"),
                                                               line("Ada still owes you a rematch in the marble race.", "M-GAME0001", bring=True)]),
                          "games": dict(made=time.time(), lines=[line("You lost the last riddle to Bruno. It was a weathervane.", "M-RIDDLE01")])})
    shelf.write("cards", [card("c-1", "Ada is building a kite for Bruno's coronation, and he mustn't know.", hear=["Ada"], pages=("Bruno", "Ada")), card("c-2", "Bruno picked a polka.", "waiting", pages=("Bruno",))])
    shelf.load()
    return shelf


class Clock:
    def __init__(self):
        self.now = 1000.

    def __call__(self):
        return self.now


class Asked:
    """A store that answers as it is told to."""

    def __init__(self, answer="", *of, wrong=None, slow=0.):
        self.answer, self.of, self.wrong, self.slow, self.questions = answer, of, wrong, slow, []

    def __call__(self, thread):
        self.thread = thread
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def recall(self, question, context=""):
        self.questions.append((question, context))
        await asyncio.sleep(self.slow)
        if self.wrong:
            raise self.wrong
        return dict(answer=self.answer, sources=[(i, "") for i in self.of])


def minded(shelf, store=None, **more):
    memory = Memory(shelf, store, clock=Clock(), **more)
    return memory


def look(memory, *names, seconds=0., step=.5):
    """The same faces for so many seconds."""
    for _ in range(max(1, round(seconds / step))):
        memory.clock.now += step
        memory.saw(memory.clock.now, names)
    return memory.clock.now


def texts(rows):
    return " ".join(row.text for row in rows)


# Who may hear what.


def test_a_line_is_told_only_while_nobody_else_is_there(shelf):
    assert "bagpipes" in texts(shelf.read("Ada", ADA)) and "bagpipes" in texts(shelf.read("ada", BOTH))
    for room in (GUEST, NOBODY, Room(frozenset({"Ada", "Carla"}))):
        assert "bagpipes" not in texts(shelf.read("Ada", room)) and "admiral" in texts(shelf.read("Ada", room))
    assert "kite" in texts(shelf.read("Bruno", ADA))
    for room in (BRUNO, BOTH, GUEST, NOBODY):
        assert not any("kite" in line.text for subject in ("Ada", "Bruno") for line in shelf.read(subject, room))
        assert not any("kite" in line.text for _, line in shelf.find("Is there a kite for Bruno's coronation?", room))


def test_many_cards_that_stay_here_do_not_push_the_page_out(shelf):
    shelf.cards += [card(f"c-{n}", f"Ada told me thing {n}.", hear=["Ada"]) for n in range(10, 40)]
    lines = texts(shelf.read("Ada", ADA))
    assert "bagpipes" in lines and "thing 39" in lines and "thing 10" not in lines and "thing 10." in shelf.find("What was thing 10?", ADA)[0][1].text


def test_what_is_made_of_several_memories_is_for_whoever_may_hear_all_of_them(shelf):
    assert strictest([ANYONE, ["Ada", "Bruno"], ["Ada"]]) == ("Ada",) and strictest([ANYONE]) == ANYONE and strictest([["Ada"], ["Bruno"]]) == ()
    assert shelf.who_may(["M-SONG0001", "E-ADA00001"]) == ANYONE and shelf.who_may(["M-SONG0001", "M-HOME0001"]) == ("Ada", "Bruno")
    shelf.cards += [card("c-8", "Ada moves into the windmill.", "sent", hear=["Ada", "Bruno"], ids=["M-ONE00001"], sent_at=1), card("c-9", "Ada is busy.", "sent", ids=["M-ONE00001"], sent_at=2)]
    assert shelf.who_may(["M-ONE00001"]) == ("Ada", "Bruno")  # the store has made one of the two
    assert shelf.who_may(["M-NEVERSEEN"]) == shelf.who_may([]) == ("Ada", "Bruno")  # nobody here knows it, so it is not for guests


def test_a_card_counts_until_a_page_has_been_written_from_the_store_that_has_it(shelf):
    shelf.cards.append(card("c-3", "Ada won at marbles.", "sent", ids=["M-MARBL001"], sent_at=time.time() + 5))
    assert "marbles" in texts(shelf.read("Ada", ADA))
    shelf.pages["Ada"]["made"] = time.time() + 9
    assert "marbles" not in texts(shelf.read("Ada", ADA))


# What comes to mind.


def test_a_brief_comes_once_after_three_seconds_and_not_for_somebody_who_passes(shelf):
    memory, told = minded(shelf), {}
    assert not memory.brief(look(memory, "Ada", seconds=2.5), told)
    look(memory, seconds=9)
    began = memory.clock.now
    while not (rows := memory.brief(look(memory, "Ada"), told)):
        pass
    assert 3 <= memory.clock.now - began <= 4
    whole = "\n".join(rows)
    assert "bagpipes" in whole and "kite" in whole and "Worth" not in whole and "one of these at most" in whole and all(len(row.encode()) <= APPEND_BYTES for row in rows)
    assert not memory.brief(look(memory, "Ada", seconds=60), told)


def test_with_a_stranger_there_only_what_anybody_may_hear_and_the_rest_once_they_are_alone(shelf):
    memory, told = minded(shelf), {}
    first = "\n".join(memory.brief(look(memory, "Ada", None, seconds=5), told))
    assert "admiral" in first and "bagpipes" not in first and "kite" not in first
    assert not memory.brief(look(memory, "Ada", seconds=STAYS_S - 5), told)
    assert not memory.brief(look(memory, "Ada", seconds=10), told)  # they have only just gone
    later = "\n".join(memory.brief(look(memory, "Ada", seconds=ALONE_S), told))
    assert "bagpipes" in later and "admiral" not in later


def test_somebody_who_comes_in_later_is_pointed_out_once(shelf):
    memory, told = minded(shelf), {}
    memory.brief(look(memory, "Ada", seconds=5), told)
    assert not memory.brief(look(memory, "Ada", None), told)  # one look may be wrong
    rows = memory.brief(look(memory, "Ada", None, seconds=2), told)
    assert len(rows) == 1 and "whom you don't know" in rows[0] and "Ada" in rows[0]
    assert not memory.brief(look(memory, "Ada", None, seconds=20), told)


def test_a_face_that_nobody_is_sure_of_is_no_stranger(shelf):
    memory, told = minded(shelf), {}
    assert "bagpipes" in "\n".join(memory.brief(look(memory, "Ada", "", seconds=5), told))


def test_whoever_was_somebody_else_takes_their_brief_back(shelf):
    memory, told = minded(shelf), {}
    memory.brief(look(memory, "Ada", seconds=5), told)
    memory.saw(memory.clock.now, [""], denied={"ada"})
    rows = memory.brief(memory.clock.now, told)
    assert len(rows) == 1 and "isn't Ada after all" in rows[0] and not memory.room(memory.clock.now).names


def test_a_doubt_closes_what_is_theirs_and_ends_with_the_next_sure_look(shelf):
    memory, told = minded(shelf), {}
    memory.brief(look(memory, "Ada", seconds=5), told)
    memory.doubt(memory.clock.now, "Ada")
    assert "bagpipes" not in texts(shelf.read("Ada", memory.room(memory.clock.now)))
    assert not memory.brief(look(memory, "", seconds=5), told)
    assert "bagpipes" in texts(shelf.read("Ada", memory.room(look(memory, "Ada")))) and "Ada" in told
    memory.doubt(memory.clock.now, "Ada")
    assert "isn't Ada after all" in "".join(memory.brief(look(memory, "", seconds=12), told))


def test_a_known_voice_is_enough_and_a_voice_with_a_number_is_not(shelf):
    memory = minded(shelf)
    memory.hears(memory.clock.now, "u1", "voice 3.1", "Hello there.")
    assert not memory.brief(memory.clock.now, {})
    memory.hears(memory.clock.now, "u2", "Ada", "Hello, Loopy.")
    assert "bagpipes" in "\n".join(memory.brief(memory.clock.now + 1, {}))


def test_a_strange_voice_closes_the_household(shelf):
    memory = minded(shelf, strange=lambda: True)
    assert "bagpipes" not in "\n".join(memory.brief(look(memory, "Ada", seconds=5), {}))


def test_a_confidence_needs_the_face_of_its_owner_now_and_nobody_without_a_name_beside_them(shelf):
    memory = minded(shelf, Asked(""))
    look(memory, "Ada", seconds=10)
    assert "kite" in asked(memory, "Is Ada building a kite?")["text"]
    look(memory, seconds=3)
    for _ in range(4):  # she has gone, and whoever sits there now is not her because she was here a moment ago
        look(memory, "", seconds=20)
        assert asked(memory, "Is Ada building a kite?") == dict(status="nothing", text=NOTHING)
    look(memory, "Ada", "", seconds=5)  # Bruno, from the side
    assert "kite" not in "\n".join(memory.brief(memory.clock.now, {})) and "bagpipes" in "\n".join(memory.brief(memory.clock.now, {}))
    look(memory, "Ada", seconds=20)
    assert "kite" in "\n".join(memory.brief(memory.clock.now, {}))


def test_a_voice_opens_the_household_but_no_confidence(shelf):
    memory = minded(shelf, Asked(""))
    memory.hears(memory.clock.now, "u1", "Ada", "Hey there.")
    assert "bagpipes" in asked(memory, "Who hates bagpipes?")["text"] and asked(memory, "Is Ada building a kite?")["status"] == "nothing"


def test_a_confidence_says_whose_it_is_and_whoever_of_the_house_comes_in_is_kept_out_of_it(shelf):
    memory, told = minded(shelf), {}
    first = memory.brief(look(memory, "Ada", seconds=6), told)
    assert "- Between you and Ada alone: Ada is building a kite" in "\n".join(first) and "alone: Ada paints" not in "\n".join(first)
    then = memory.brief(look(memory, "Ada", "Bruno", seconds=5), told)
    assert "What is between you and Ada alone is not for Bruno" in then[-1] and "kite" not in "\n".join(then)
    assert not memory.brief(look(memory, "Ada", "Bruno", seconds=60), told)


def test_what_she_has_brought_up_rests_also_after_a_restart(shelf):
    memory, told = minded(shelf), {}
    memory.brief(look(memory, "Ada", seconds=5), told)
    memory.hears(memory.clock.now, "a1", LOOPY, "Good to see you.")
    assert len(memory.offered) == 1
    memory.hears(memory.clock.now, "a2", LOOPY, "That marble race isn't over. You owe me the rematch.")
    assert not memory.offered
    memory.todo.popleft()()
    again = "\n".join(Memory(Shelf(shelf.folder), clock=memory.clock).brief(0, {}) + (new := minded(Shelf(shelf.folder))).brief(look(new, "Ada", seconds=5), {}))
    assert "bagpipes" in again and "rematch" not in again


def test_long_lines_go_out_in_pieces_that_each_say_what_they_are():
    rows = pieces("[YOUR MEMORY] Ada is here.", [f"{n} " + "ऊँट " * 60 for n in range(4)])
    assert len(rows) > 1 and all(row.startswith("[YOUR MEMORY]") and len(row.encode()) <= APPEND_BYTES for row in rows)


# What comes back.


def asked(memory, question):
    return asyncio.run(memory.run("think_back", dict(question=question)))


def test_a_page_that_has_it_answers_at_once_and_her_store_everything_else(shelf):
    store = Asked("Ada's anchor is called Pelican.", "M-HOME0001")
    memory = minded(shelf, store)
    look(memory, "Ada", seconds=4)
    assert "weathervane" in asked(memory, "What was that riddle of Bruno's?")["text"] and not store.questions
    found = asked(memory, "What is the name of the anchor that Ada has at the mill?")
    assert found["status"] == "found" and "Pelican" in found["text"] and "Ada" in store.questions[0][1]


def test_what_her_store_says_is_told_only_if_everybody_there_may_hear_all_it_rests_on(shelf):
    memory = minded(shelf, Asked("Ada's anchor is called Pelican.", "M-SONG0001", "M-HOME0001"))
    look(memory, "Ada", None, seconds=4)
    assert asked(memory, "What is the name of the anchor at the mill?") == dict(status="nothing", text=NOTHING)
    memory = minded(shelf, Asked("You danced a tango.", "M-SONG0001"))
    look(memory, None, seconds=4)
    assert "tango" in asked(memory, "What did I dance in the boathouse?")["text"] and "doesn't know" in memory.store.questions[0][1]


def test_nothing_found_and_nobody_reached_are_two_things_and_neither_is_an_invention(shelf):
    for store, how in ((Asked("I have no record of that."), dict(status="nothing", text=NOTHING)), (Asked(wrong=Refused("daily_cap_reached: tomorrow")), dict(status="no_answer", text=AWAY)),
                       (Asked(wrong=Lost("ReadTimeout")), dict(status="no_answer", text=AWAY))):
        memory = minded(shelf, store)
        look(memory, "Ada", seconds=4)
        assert asked(memory, "Do I remember our trip to the volcano?") == how


def test_what_only_she_has_is_found_in_other_words_and_she_judges_whether_it_is_meant(shelf):
    """Her store never gets a confidence. Other words may fit it a little too badly, and then she has to see it and judge herself."""
    shelf.cards[0]["line"] = "Ada has quit the circus."
    memory = minded(shelf, Asked("I have no record of that."))
    look(memory, "Ada", seconds=4)
    assert (found := asked(memory, "Has Ada left the circus, and what about that anchor?"))["tell"] == MAYBE and "alone: Ada has quit the circus." in found["text"] and "anchors" not in found["text"]
    assert asked(memory, "Where did Carla find the tent?")["status"] == "nothing"
    memory = minded(shelf, Asked(wrong=Refused("daily_cap_reached: tomorrow")))  # and without her store the pages do what they can
    look(memory, "Ada", seconds=4)
    assert "weathervane" in (found := asked(memory, "Which riddle did I lose to Bruno, and when?"))["text"] and found["tell"] in (FOUND, MAYBE)


def test_a_question_about_somebodys_secret_sounds_like_one_about_nothing(shelf):
    memory = minded(shelf, Asked(""))
    look(memory, "Bruno", seconds=4)
    assert asked(memory, "Is Ada building a kite for my coronation?") == asked(memory, "Is Carla knitting a tent for my parade?")


def test_her_store_may_take_too_long(shelf, monkeypatch):
    monkeypatch.setattr("loopy.book.memory.RECALL_S", .05)
    memory = minded(shelf, Asked("too late", "M-SONG0001", slow=1))
    look(memory, "Ada", seconds=4)
    assert asked(memory, "Where was the lighthouse?")["status"] == "no_answer"


# What is let go.


def test_forget_that_is_gone_at_once_everywhere_here_and_asked_of_the_store_later(shelf):
    memory = minded(shelf, Asked("Ada's anchor is called Pelican.", "M-ANCHOR01"))
    look(memory, "Ada", seconds=4)
    asked(memory, "What is the name of the anchor at the mill?")
    assert memory.forget("that") == ("forgotten", ON_ITS_WAY)
    assert asked(memory, "What is the name of the anchor at the mill?")["status"] == "nothing"  # though the store still says it
    memory.todo.popleft()()
    gone = json.loads((shelf.folder / "gone.json").read_text())
    assert [(row["id"], row["state"]) for row in gone] == [("M-ANCHOR01", "asked")] and "Pelican" not in json.dumps(gone)
    assert Shelf(shelf.folder).gone.keys() == {"M-ANCHOR01"}


def test_forget_by_words_takes_the_line_and_the_card_and_nothing_else(shelf):
    memory = minded(shelf)
    look(memory, "Ada", seconds=4)
    assert memory.forget("the zeppelin") is None and memory.forget("that") is None  # nothing came to her mind, and there is no store to ask
    assert memory.forget("the bagpipes") == ("forgotten", ON_ITS_WAY)
    assert memory.forget("the polka") == ("forgotten", GONE)  # that one has not gone anywhere
    while memory.todo:
        memory.todo.popleft()()
    new = Shelf(shelf.folder)
    assert "bagpipes" not in (words := texts(new.lines())) and "polka" not in words and "admiral" in words and "kite" in words
    assert "bagpipes" not in (new.folder / "pages.json").read_text() and "polka" not in (new.folder / "cards.json").read_text()


def test_forget_in_other_words_what_has_just_come_to_mind(shelf):
    """Her helper may ask for it in words that no line has, as if it were a title."""
    memory = minded(shelf, Asked("You were told her cousin's goat is called Brigadier.", "M-GOAT0001"))
    look(memory, "Ada", seconds=4)
    asked(memory, "What is the goat of Ada's cousin called?")
    assert memory.forget("Ada's cousin's goat's name") == ("forgotten", ON_ITS_WAY) and "M-GOAT0001" in shelf.gone


def test_what_is_on_no_page_is_not_told_any_more_and_looked_for_at_night(quiet):
    memory = minded(quiet, Asked("Ada's cousin Wilma has a goat called Brigadier.", "M-GOAT0001"))
    look(memory, "Ada", seconds=4)
    assert memory.forget("that my cousin has a goat") == ("forgotten", ON_ITS_WAY)
    assert asked(memory, "What is the goat of my cousin called?")["status"] == "nothing"
    memory.todo.popleft()()
    store = Kept()

    async def recall(question, context=""):
        return dict(answer="", sources=[("M-GOAT0001", "Ada's cousin has a goat called Brigadier."), ("M-HOME0001", "Bruno juggles."), ("E-ADA00001", "Ada")])
    store.recall = recall
    assert sleep(quiet, store)[0] and [i for i, _ in store.erased] == ["M-GOAT0001"]
    assert "cousin" not in (quiet.folder / "gone.json").read_text()


def test_what_another_memory_says_as_well_does_not_come_back_the_next_day(quiet):
    with quiet.change("pages", dict) as pages:
        pages["Ada"]["lines"] = [line("Ada hates bagpipes.", "M-PIPE0001")]
    quiet.load()
    memory = minded(quiet, Asked("Ada can't stand bagpipes.", "M-PIPE0002"))
    look(memory, "Ada", seconds=4)
    assert memory.forget("that I hate bagpipes") == ("forgotten", ON_ITS_WAY)
    assert asked(memory, "What can't Ada stand at a parade?")["status"] == "nothing"
    while memory.todo:
        memory.todo.popleft()()
    store = Kept()

    async def recall(question, context=""):
        return dict(answer="", sources=[("M-PIPE0001", "Ada hates bagpipes."), ("M-PIPE0002", "Ada left the parade because of the bagpipes."), ("M-PULL0001", "Ada likes pulleys.")])
    store.recall = recall
    sleep(quiet, store)
    gone = {i: row["state"] for i, row in Shelf(quiet.folder).gone.items()}
    assert gone == {"M-PIPE0001": "pending", "M-PIPE0002": "listed"} and "bagpipes" not in (quiet.folder / "gone.json").read_text()  # and what nobody pointed at waits for a yes


def test_what_her_store_does_not_find_at_once_is_looked_for_again_and_stays_closed(quiet):
    """A store may find nothing for a memory that it was given seconds ago. And whose cousin that is it knows only if it hears who says so."""
    memory = minded(quiet, Asked("Ada's cousin has a goat called Brigadier.", "M-GOAT0001"))
    look(memory, "Ada", seconds=4)
    memory.forget("that my cousin has a goat")
    memory.todo.popleft()()
    store = Kept()
    for _ in range(3):
        assert asked(memory, "What is the goat called?")["status"] == "nothing" and any("find" in row for row in Shelf(quiet.folder).gone.values())
        sleep(quiet, store)
    assert "in the words of Ada" in store.questions[0][0] and len(store.questions) == 3 and not Shelf(quiet.folder).gone


def test_a_memory_that_says_only_half_of_it_is_closed_and_not_erased(quiet):
    quiet.forget_about("that my cousin has a goat")()
    store = Kept()

    async def recall(question, context=""):
        return dict(answer="", sources=[("M-SANG0001", "Ada's cousin sang at the regatta."), ("M-GOAT0001", "Ada's cousin has a goat.")])
    store.recall = recall
    sleep(quiet, store)
    assert [i for i, _ in store.erased] == ["M-GOAT0001"] and Shelf(quiet.folder).gone["M-SANG0001"]["state"] == "listed"


def test_what_hangs_together_is_asked_about_and_a_whole_person_waits_for_a_yes_at_the_computer(shelf):
    shelf.pages["games"]["lines"] = [line(f"Riddle {n} was yours.", f"M-R000000{n}") for n in range(5)]
    memory = minded(shelf)
    look(memory, "Ada", seconds=4)
    assert memory.forget("the riddle") == ("which_one", WHICH) and "Riddle" in texts(shelf.lines())
    shelf.pages["Ada"]["lines"] += [line(f"Ada fact {n}.", f"M-A000000{n}") for n in range(5)]
    assert memory.forget("me") == ("forgotten", LISTED) and not shelf.read("Ada", ADA)
    assert {row["state"] for row in shelf.gone.values()} == {"listed"}
    assert memory.forget("everything") is None and "Riddle" in texts(shelf.lines())


def test_somebody_whom_nobody_knows_takes_nothing_out_of_her_past(shelf):
    memory = minded(shelf)
    look(memory, None, seconds=4)
    assert memory.forget("the admiral") is None and "admiral" in texts(shelf.lines())


# The talk of the day.


def test_what_is_told_between_us_is_marked_and_comes_back_after_a_sleep_to_nobody(shelf):
    memory, talk = minded(shelf, keeps=True), TalkNotes()
    now = look(memory, "Ada", seconds=4)
    said = [("u1", "Ada", "I like this buoy."), ("a1", LOOPY, "It has good posture."), ("u2", "Ada", "I'm building a kite for him."), ("a2", LOOPY, "A kite. Good."), ("u3", "Ada", "But that stays between us, okay?"),
            ("a3", LOOPY, "Between us."), ("u4", "Ada", "It has a red tail."), ("u5", "Ada", "Now, what about the harp?")]
    hidden = []
    for (ident, who, text), at in zip(said, (now, now + 1, now + 60, now + 62, now + 64, now + 66, now + 70, now + 200), strict=True):
        talk.hear(at, ident, who, text)
        hidden += memory.hears(at, ident, who, text)
    assert hidden == ["u2", "a2", "u3", "a3", "u4"] and [r["secret"] for r in memory.turns] == [False, False, True, True, True, True, True, False]
    talk.withdraw(hidden)
    assert "kite" not in "\n".join(talk.notes(now + 201)) and "buoy" in " ".join(t.text for t in talk.turns)


def test_who_is_near_has_heard_it_and_who_has_just_left_has_not(shelf):
    """Bruno comes in when Ada has gone. What he says is not hers, and what she said is not his."""
    memory = minded(shelf)
    memory.hears(look(memory, "Ada", seconds=4), "u1", "Ada", "I left the circus. That stays between us.")
    memory.hears(memory.clock.now + 1, "a1", LOOPY, "Between us.")
    memory.hears(look(memory, "Bruno", seconds=20), "u2", "Bruno", "My drum is wet today.")
    memory.hears(memory.clock.now + 1, "a2", LOOPY, "It shows.")
    assert [(r["here"], r["secret"]) for r in memory.turns] == [(["Ada"], True), (["Ada"], True), (["Bruno"], False), (["Bruno"], False)]
    assert memory.room(memory.clock.now).names == {"Ada", "Bruno"}  # and yet she may still be near enough to listen


@pytest.mark.parametrize(("words", "secret"), [("Don't tell Bruno.", True), ("don't tell anybody", True), ("It's a secret.", True), ("Can I tell you a secret?", True), ("Can you tell me a secret?", False), ("Just between you and me, I hate it.", True), ("किसी को मत बताना", True), ("किसी से मत कहना।", True), ("ब्रूनो को मत बताना", True), ("यह हम दोनों के बीच रहे", True), ("Bruno ko mat batana", True), ("kisi se mat kehna", True), ("मुझे मत बताओ कि बारिश है", False),
                                               ("Bruno mustn't know.", True), ("Don't let Bruno know.", True), ("Please don't tell.", True), ("I haven't told Bruno yet.", True), ("Nobody knows about it yet.", True), ("It's a surprise for Bruno.", True), ("Not a word to Bruno.", True),
                                               ("Off the record, I hate it.", True), ("I don't know.", False), ("Bruno doesn't know how to juggle.", False), ("There's a big difference between us.", False), ("What a surprise!", False), ("Don't say that.", False),
                                               ("kisi ko mat batana", True), ("Don't tell me it's raining.", False), ("The secret of good varnish is patience.", False), ("Can you tell us apart?", False)])
def test_how_people_say_that_something_is_in_confidence(shelf, words, secret):
    memory = minded(shelf)
    look(memory, "Ada", seconds=4)
    assert bool(memory.hears(memory.clock.now, "u1", "Ada", words)) == secret


def test_the_talk_is_on_the_disk_soon_without_what_was_taken_back_and_only_if_it_may_be_kept(shelf, monkeypatch):
    monkeypatch.setattr("loopy.book.memory.WRITES_S", 0.)

    async def talk(keeps):
        memory = Memory(shelf, keeps=keeps, clock=time.monotonic)
        memory.saw(time.monotonic(), ["Ada"])
        going = asyncio.create_task(memory.attend())
        memory.hears(time.monotonic(), "u1", "Ada", "I have a duel at the windmill.")
        memory.hears(time.monotonic(), "u2", "Ada", "My number is 555.")
        await asyncio.sleep(.8)
        memory.withdraw(["u2"])
        going.cancel()  # and the end of Play writes the rest
        await asyncio.gather(going, return_exceptions=True)
    asyncio.run(talk(False))
    assert not (shelf.folder / "days").exists()
    asyncio.run(talk(True))
    day = json.loads(next((shelf.folder / "days").glob("*.json")).read_text())
    assert [(t["who"], t["text"], t["here"], t["secret"]) for t in day["turns"]] == [("Ada", "I have a duel at the windmill.", ["Ada"], False)]
    assert (shelf.folder.stat().st_mode & 0o777, next((shelf.folder / "days").glob("*.json")).stat().st_mode & 0o777) == (0o700, 0o600)


def test_a_disk_that_fails_costs_nothing_but_a_line_in_the_log(shelf, monkeypatch):
    def full(*_):
        raise OSError("no space")
    monkeypatch.setattr(shelf, "write", full)
    memory = minded(shelf, keeps=True)
    look(memory, "Ada", seconds=4)
    assert memory.forget("the bagpipes")[0] == "forgotten"
    memory._now(memory.todo.popleft())
    assert memory.counts["faults"] == 1 and "bagpipes" not in texts(shelf.lines())


# What the voice is given.


def test_the_voice_has_its_brief_again_after_a_compaction_and_never_after_forget(shelf):
    memory = minded(shelf)
    reminder = Reminder(None, memory.clock, talk=TalkNotes())
    reminder.memory = memory
    assert not any(k.startswith("memory") for k in reminder.news(memory.clock.now))
    first = {k: v for k, v in reminder.news(look(memory, "Ada", seconds=5)).items() if k.startswith("memory")}
    assert "bagpipes" in " ".join(first.values()) and {k: v for k, v in reminder.news(look(memory, "Ada")).items() if k.startswith("memory")} == first
    reminder.usage(dict(context_window=dict(usage_ratio=.9)))
    reminder.usage(dict(context_window=dict(usage_ratio=.1)))
    assert "bagpipes" in " ".join(reminder.news(look(memory, "Ada", seconds=1)).values())
    memory.forget("the bagpipes")
    assert "bagpipes" not in " ".join(reminder.news(look(memory, "Ada", seconds=1)).values())


# Her nights.


def day(*turns, here=("Ada",), strangers=False, ident="d1"):
    return dict(id=ident, turns=[dict(who=who, at="2026-05-04T12:30:00-07:00", text=text, cut=False, here=list(here), strangers=strangers, secret="between us" in text) for who, text in turns])


def made(turns, text, line="", quote="", kind="fact", private=False, secret=False, bring=False, pages=("Ada",)):
    return dict(turns=turns, quote=quote, kind=kind, text=text, line=line or text, pages=list(pages), private=private, secret=secret, bring=bring)


TALK = day(("Ada", "I finished my raft, with eight barrels."), (LOOPY, "Eight. I'd have sulked at nine."), ("Ada", "And I'm giving Bruno a kite, that stays between us."), (LOOPY, "The lighthouse has a new gull."),
           ("voice 2.1", "I steer the ferry."))


@pytest.mark.parametrize(("row", "why"), [
    (made([1], "Ada finished her raft with 8 barrels.", quote="finished my raft"), None),
    (made([1], "Ada finished her raft.", quote="finished the raft"), "its words"),
    (made([9], "Ada finished her raft.", quote="raft"), "names no turn"),
    (made([1], "Ada finished her raft with Carla.", quote="raft"), "nobody has said"),
    (made([1], "Ada finished her raft with 7 barrels.", quote="raft"), "nobody has said"),
    (made([4], "There is a new gull at the lighthouse.", quote="new gull"), "only Loopy"),
    (made([4], "I told Ada about a gull.", quote="new gull", kind="made_up"), None),
    (made([5], "Somebody steers the ferry.", quote="the ferry", private=True), "whom she does not know"),
])
def test_a_card_has_to_show_who_has_said_it(shelf, row, why):
    card = nights.judge(row, TALK["turns"], TALK, shelf)
    assert card["text"].startswith(row["text"]) if why is None else why in card
    if row["kind"] == "made_up":  # which the second look does not have to find in the talk
        assert "real" not in card["text"] and "It isn't real" in nights.marked(card)["text"] and "made up" in nights.marked(card)["line"]


def test_who_may_hear_a_card_and_whether_it_goes_to_the_store(shelf):
    """Only what those may hear who can read there, here Bruno."""
    def seen(row, talk=TALK):
        card = nights.judge(row, talk["turns"], talk, shelf)
        return card["hear"], card["state"]
    raft = made([1], "Ada finished her raft.", quote="finished my raft", private=True)
    assert seen(raft) == (["Ada"], "here")
    assert seen(raft, dict(TALK, turns=[dict(t, here=["Ada", "Bruno"]) for t in TALK["turns"]])) == (["Ada", "Bruno"], "waiting")  # he was there and has heard it
    assert seen(made([1], "Ada finished her raft.", quote="finished my raft")) == (ANYONE, "waiting")
    assert seen(made([3], "Ada gives Bruno a kite.", quote="a kite")) == (["Ada"], "here")  # whatever the helper makes of it
    shelf.book["reads"] = None  # nobody has said who reads there
    assert seen(raft, dict(TALK, turns=[dict(t, here=["Ada", "Bruno"]) for t in TALK["turns"]]))[1] == "here"
    alone = dict(TALK, turns=[dict(t, who="somebody" if t["who"] != LOOPY else LOOPY, here=[], strangers=True) for t in TALK["turns"]])
    assert "nobody knows by whom" in nights.judge(made([3], "A kite for Bruno.", quote="a kite"), alone["turns"], alone, shelf)


class Helped:
    """The large helper, with the answers it is to give in their order."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    async def __call__(self, instructions, text, schema):
        self.asked.append((instructions, text))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class Kept(Asked):
    """Her store: what it has been given, and what it says to that."""

    def __init__(self, *replies, **more):
        super().__init__(**more)
        self.replies, self.got, self.erased, self.thread, self.states = list(replies), [], [], "th_1", {}

    async def record(self, text, at):
        reply = self.replies.pop(0) if self.replies else None
        if isinstance(reply, Refused):
            raise reply
        self.got.append(text)
        if isinstance(reply, BaseException):
            raise reply
        return reply or [f"M-NEW{len(self.got):05d}"]

    async def forget(self, ident, why):
        self.erased.append((ident, why))
        return self.states.get(ident, "pending"), "it was asked for"


def sleep(shelf, store, *answers, **more):
    said = []
    fine = asyncio.run(nights.night(shelf, Helped(*answers), store, tell=said.append, **more))
    return fine, "\n".join(said)


@pytest.fixture
def quiet(shelf):
    """Without pages to write."""
    with shelf.change("book", dict) as book:
        book["pages"] = [dict(p, ask="") for p in book["pages"]]
    with shelf.change("pages", dict) as pages:
        for page in ("Ada", "Bruno", "games"):
            pages.setdefault(page, dict(lines=[]))["made"] = time.time() + 1e6
    with shelf.change("cards") as cards:
        cards.clear()
    return shelf


def states(shelf):
    return {c["id"]: c["state"] for c in json.loads((shelf.folder / "cards.json").read_text())}


FINE = dict(cards=[dict(number=1, ok=True, why=""), dict(number=2, ok=False, why="teasing")])


def test_a_visit_becomes_cards_that_somebody_has_looked_at_and_its_words_are_gone(quiet):
    quiet.write("days/d1", TALK)
    store = Kept()
    fine, said = sleep(quiet, store, dict(cards=[made([1], "Ada finished her raft.", quote="raft"), made([2], "I'd sulk at nine.", quote="sulked", kind="opinion"), made([1], "Carla finished her raft.", quote="raft"),
                                                 made([1], "I heard that Carla finished.", quote="raft")]), FINE)
    assert fine and store.got == ["Ada finished her raft."] and states(quiet) == {"c-d1-1": "sent"} and not list((quiet.folder / "days").iterdir())
    assert "raft" not in said and "1 cards" in said


def test_the_helper_gets_nobody_elses_confidence(shelf):
    shelf.cards[0]["line"] = "Ada is building a kite."
    ask = Helped(dict(cards=[]), dict(cards=[]))
    for here in (["Bruno"], ["Ada"]):
        asyncio.run(nights.write_cards(shelf, ask, day(("Bruno", "What is Ada up to?"), here=here)))
    assert ["kite" in text for _, text in ask.asked] == [False, True]


def test_a_helper_that_fails_leaves_the_day_for_the_next_night(quiet):
    quiet.write("days/d1", TALK)
    fine, said = sleep(quiet, Kept(), ValueError("no form"))
    assert not fine and "waits" in said and (quiet.folder / "days/d1.json").exists()


def test_a_day_whose_cards_are_written_is_not_read_twice(quiet):
    quiet.write("days/d1", TALK)
    with quiet.change("cards") as cards:
        cards.append(card("c-d1-1", "Ada finished.", "here", day="d1"))
    assert sleep(quiet, Kept())[0] and states(quiet) == {"c-d1-1": "here"} and not list((quiet.folder / "days").iterdir())


def waiting(shelf, *texts_):
    with shelf.change("cards") as cards:
        cards += [card(f"c-{n}", text, "waiting") for n, text in enumerate(texts_, 1)]


def test_when_the_money_of_the_day_is_gone_the_rest_waits_and_each_goes_out_once(quiet):
    waiting(quiet, "One.", "Two.", "Three.")
    store = Kept(["M-ONE00001"], Refused("daily_cap_reached: tomorrow"))
    fine, said = sleep(quiet, store)
    assert not fine and "daily_cap_reached" in said and states(quiet) == {"c-1": "sent", "c-2": "waiting", "c-3": "waiting"} and store.got == ["One."]
    assert "One." in texts(quiet.lines("Ada")) or "Two." in texts(quiet.lines("Ada"))  # and she knows it all the same
    store.replies = []
    assert sleep(quiet, store)[0] and store.got == ["One.", "Two.", "Three."]


def test_a_card_that_her_store_does_not_take_holds_up_no_other_and_two_in_a_row_are_the_store(quiet):
    waiting(quiet, "One.", "Two.", "Three.")
    store = Kept(Refused("this cannot be kept"), None, None)
    assert sleep(quiet, store)[0] and states(quiet) == {"c-1": "waiting", "c-2": "sent", "c-3": "sent"}
    waiting(quiet, *["Four."] * 3)
    store = Kept(*[Refused("not now")] * 9)
    assert not sleep(quiet, store)[0] and len(store.replies) == 7


def test_without_a_net_nothing_is_lost(quiet):
    class Nowhere(Kept):
        async def __aenter__(self):
            raise Refused("not reached (ConnectError)")
    waiting(quiet, "One.")
    fine, said = sleep(quiet, Nowhere())
    assert not fine and "not reached" in said and states(quiet) == {"c-1": "waiting"}


@pytest.mark.parametrize("wrong", [Lost("ReadTimeout"), KeyboardInterrupt()])
def test_an_answer_that_is_lost_is_looked_for_and_never_sent_again_if_it_is_there(quiet, wrong):
    """The same for a crash in the middle of it."""
    waiting(quiet, "Ada painted the anchor blue.")
    store = Kept(wrong)
    try:
        sleep(quiet, store)
    except KeyboardInterrupt:
        pass
    assert states(quiet) == {"c-1": "sending"} and len(store.got) == 1
    store.answer, store.of = "Ada painted her anchor.", ["M-HOME0001", "M-BLUE0001"]

    async def recall(question, context=""):
        return dict(answer="", sources=[("M-HOME0001", "Ada paints anchors."), ("M-BLUE0001", "Ada painted the anchor blue."), ("M-OTHER001", "Bruno juggled a very large pumpkin.")])
    store.recall = recall
    assert sleep(quiet, store)[0] and len(store.got) == 1
    assert json.loads((quiet.folder / "cards.json").read_text())[0]["ids"] == ["M-BLUE0001"]


def test_a_card_like_another_is_not_taken_for_it(quiet):
    waiting(quiet, "Ada told me that she likes copper drums.", "Ada told me that she likes drums without feet.")
    store = Kept(["M-COPPER01"], Lost("ReadTimeout"))
    sleep(quiet, store)
    with quiet.change("cards") as cards:
        cards[0].update(ids=[], state="sending")

    async def recall(question, context=""):
        return dict(answer="", sources=[("M-COPPER01", "Ada likes copper drums.")])
    store.recall = recall
    sleep(quiet, store)
    assert states(quiet) == {"c-1": "sent", "c-2": "sending"}


def test_what_never_arrived_goes_out_again_after_a_day_and_not_before(quiet):
    waiting(quiet, "Ada painted the anchor blue.")
    store = Kept(Lost("ReadTimeout"))
    sleep(quiet, store)
    assert sleep(quiet, store)[0] and states(quiet) == {"c-1": "sending"} and len(store.got) == 1
    with quiet.change("cards") as cards:
        cards[0]["sent_at"] -= 2 * nights.UNSURE_S
    sleep(quiet, store)
    assert states(quiet) == {"c-1": "sent"} and len(store.got) == 2


def test_a_card_goes_out_twice_at_most(quiet):
    """A store may say "partial" to a note and never keep it. Without a limit this would go on for good."""
    waiting(quiet, "Ada painted the anchor blue.")
    store = Kept(*[Lost("partial")] * 9)
    for _ in range(9):
        sleep(quiet, store)
        with quiet.change("cards") as cards:
            cards[0]["sent_at"] -= 2 * nights.UNSURE_S
    assert states(quiet) == {"c-1": "here"} and len(store.got) == 2


def test_what_is_forgotten_while_it_goes_out_is_asked_back(quiet):
    """She was woken again while her night was still going on."""
    waiting(quiet, "Ada painted the anchor blue.")
    store, record = Kept(), Kept.record

    async def meanwhile(text, at):
        memory = minded(Shelf(quiet.folder))
        look(memory, "Ada", seconds=4)
        assert memory.forget("the blue anchor")[0] == "forgotten"
        memory.todo.popleft()()
        return await record(store, text, at)
    store.record = meanwhile
    sleep(quiet, store)
    assert states(quiet) == {"c-1": "unwanted"}
    sleep(quiet, store)
    assert states(quiet) == {} and [i for i, _ in store.erased] == ["M-NEW00001"]


def test_what_was_forgotten_on_its_way_is_not_sent_and_asked_back_if_it_has_arrived(quiet):
    waiting(quiet, "Ada painted the anchor blue.", "Ada likes pulleys.")
    store = Kept(Lost("ReadTimeout"))
    sleep(quiet, store)
    quiet.load()
    memory = minded(quiet)
    look(memory, "Ada", seconds=4)
    assert memory.forget("the anchor blue") == ("forgotten", ON_ITS_WAY)
    memory.todo.popleft()()
    assert "blue" not in texts(Shelf(quiet.folder).lines())

    async def recall(question, context=""):
        return dict(answer="", sources=[("M-BLUE0001", "Ada painted the anchor blue.")])
    store.recall = recall
    sleep(quiet, store)
    sleep(quiet, store)
    assert {ident for ident, _ in store.erased} == {"M-BLUE0001"} and states(quiet) == {"c-2": "sent"} and store.got.count("Ada painted the anchor blue.") == 1


def test_erasure_is_asked_for_in_the_same_words_until_there_is_an_answer(quiet):
    quiet.forget(["M-HOME0001"], "because Ada said so")[0]()
    quiet.forget(["M-SONG0001"], "a lot", listed=True)[0]()
    store = Kept()
    assert "pending" in sleep(quiet, store)[1]
    store.states["M-HOME0001"] = "erased"
    sleep(quiet, store)
    sleep(quiet, store)
    assert store.erased == [("M-HOME0001", "because Ada said so")] * 2
    assert {i: g["state"] for i, g in Shelf(quiet.folder).gone.items()} == {"M-HOME0001": "erased", "M-SONG0001": "listed"}


def test_a_page_has_only_lines_with_a_memory_behind_them_and_an_empty_one_never_replaces_a_good_one(shelf):
    with shelf.change("book", dict) as book:
        book["pages"] = book["pages"][:1]
    with shelf.change("pages", dict) as pages:
        pages["Ada"]["made"] = 0
    with shelf.change("cards") as cards:
        cards.clear()
    store = Kept(answer="Ada paints anchors, hates bagpipes and has 2 camels.")

    async def recall(question, context=""):
        return dict(answer=store.answer, sources=[("E-ADA00001", "Ada"), ("M-HOME0001", "Ada paints anchors."), ("M-SONG0001", "Ada has 2 camels.")])
    store.recall = recall
    row = lambda text, *of, bring=False: dict(text=text, of=list(of), bring=bring)  # noqa: E731
    lines = [row("Ada paints anchors.", "M-HOME0001"), row("Ada has two camels.", "M-SONG0001", bring=True), row("She once met Carla.", "M-SONG0001"), row("She sings.")]
    assert sleep(shelf, store, dict(lines=lines))[0]
    page = Shelf(shelf.folder).pages["Ada"]["lines"]
    assert [(one["text"], one["hear"], one["bring"]) for one in page] == [("Ada paints anchors.", ["Ada", "Bruno"], False), ("Ada has two camels.", ANYONE, True)]
    with shelf.change("pages", dict) as pages:
        pages["Ada"].update(made=0, lines=page * 3)
    sleep(shelf, store, dict(lines=lines[:1]))
    assert len(Shelf(shelf.folder).pages["Ada"]["lines"]) == 6


def test_what_was_forgotten_is_not_shown_to_whoever_writes_the_page(shelf):
    shelf.forget(["M-HOME0001"], "gone")[0]()
    ask, store = Helped(dict(lines=[])), Kept(answer="Ada hates bagpipes.")

    async def recall(question, context=""):
        return dict(answer=store.answer, sources=[("M-HOME0001", "Ada hates bagpipes."), ("M-SONG0001", "Ada calls Loopy the admiral.")])
    store.recall = recall
    asyncio.run(nights.write_page(shelf, store, ask, dict(subject="Ada", ask="Ada?"), lambda *_: None))
    assert "bagpipes" not in ask.asked[0][1] and "admiral" in ask.asked[0][1]


def test_of_the_wiki_only_pages_that_are_hers_alone_and_about_nobody(shelf):
    class Wiki:
        async def wiki(self, action, ids=()):
            rows = [("a", "A loose shelf", ["M-SONG0001"], False), ("b", "Bruno's ferry", ["M-SONG0001"], False), ("c", "Something of his", ["M-HISOWN01"], False), ("d", "Not checked", ["M-SONG0001"], True)]
            return [dict(id=i, title=t, subject=t, needs_review=r, sources={"S-1": dict(handle=of[0])}, answers=[dict(text=f"{t}: tighten it.", sources=["S-1"])]) for i, t, of, r in rows]
    asyncio.run(nights.copy_wiki(shelf, Wiki(), lambda *_: None))
    assert [name for name in shelf.pages if name.startswith("wiki")] == ["wiki: A loose shelf"] and "tighten" in shelf.find("What about the loose shelf?", NOBODY)[0][1].text


def test_nobody_sorts_her_memory_while_she_is_awake(quiet):
    waiting(quiet, "One.")
    store = Kept()
    with quiet.awake() as free:
        fine, said = sleep(Shelf(quiet.folder), store)
    assert free and not fine and "awake" in said and not store.got


def test_two_programs_change_one_file_and_nothing_is_lost(shelf):
    other = Shelf(shelf.folder)
    with shelf.change("said", dict) as said:
        said["M-1"] = 1
    with other.change("said", dict) as said:
        said["M-2"] = 2
    assert Shelf(shelf.folder).said == {"M-1": 1, "M-2": 2}


# The connection.


def server(call):
    """Her store as far as the protocol goes. ``call`` answers a tool, or breaks the line."""
    def answer(request):
        if request.method != "POST":
            return httpx.Response(405 if request.method == "GET" else 200)
        asked = json.loads(request.content)
        if "id" not in asked:
            return httpx.Response(202)
        result = (dict(protocolVersion=asked["params"]["protocolVersion"], capabilities=dict(tools={}), serverInfo=dict(name="made up", version="1")) if asked["method"] == "initialize"
                  else dict(tools=[]) if asked["method"] == "tools/list" else call(asked["params"]))
        return httpx.Response(200, json=dict(jsonrpc="2.0", id=asked["id"], result=result), headers={"mcp-session-id": "s1"})
    return httpx.MockTransport(answer)


@pytest.mark.parametrize("breaks", [httpx.ReadError("gone"), httpx.RemoteProtocolError("gone"), "hangs", None])
def test_a_line_that_breaks_in_the_middle_is_a_lost_answer_and_cancels_nobody_else(breaks, monkeypatch):
    def call(params):
        if isinstance(breaks, Exception):
            raise breaks
        return dict(content=[dict(type="text", text=json.dumps(dict(answer="Pelican.", sources=[dict(id="M-1", gist="an anchor", kind="episode")])))])

    async def slowly(request):
        await asyncio.sleep(5 if b"tools/call" in request.content else 0)
        return server(call).handler(request)
    monkeypatch.setattr("loopy.book.store.WAITS_S", .3)

    async def go():
        async with Store("key", "th_1", transport=httpx.MockTransport(slowly) if breaks == "hangs" else server(call)) as store:
            return await store.recall("What is the anchor called?")

    async def around():
        try:
            return await go()
        except Lost as wrong:
            await asyncio.sleep(.01)  # nobody cancels this task
            return wrong
    found = asyncio.run(asyncio.wait_for(around(), 3))
    assert isinstance(found, Lost) if breaks else found == dict(answer="Pelican.", sources=[("M-1", "an anchor")])


def test_whoever_gives_up_waiting_gets_a_timeout_and_no_lost_answer():
    async def slowly(request):
        await asyncio.sleep(5 if b"tools/call" in request.content else 0)
        return server(dict).handler(request)

    async def go():
        async with asyncio.timeout(.3), Store("key", "th_1", transport=httpx.MockTransport(slowly)) as store:
            await store.recall("What is the anchor called?")
    with pytest.raises(TimeoutError):
        asyncio.run(go())


def test_the_store_tells_a_refusal_from_a_lost_answer_and_never_shows_the_key():
    def answer(request):
        raise httpx.ConnectError(f"no route for {request.headers.get('authorization')}")

    async def go():
        async with Store("a-secret-key", transport=httpx.MockTransport(answer)):
            pass
    with pytest.raises(Refused) as no:
        asyncio.run(go())
    assert "secret" not in str(no.value) and not no.value.spent and Refused("daily_cap_reached: x").spent


@pytest.mark.parametrize(("reply", "wrong"), [(dict(status="recorded", episodes=[dict(id="M-1")]), None), (dict(status="noop"), None), (dict(status="accepted", episodes=[]), Lost), (dict(error="no"), Refused)])
def test_what_her_store_makes_of_a_card(reply, wrong):
    class Session:
        async def call_tool(self, name, args):
            from mcp.types import CallToolResult, TextContent
            calls.append((name, args))
            if name == "checkin":
                return CallToolResult(content=[TextContent(type="text", text=json.dumps(dict(thread_id="th_2")))])
            if args["thread_id"] == "th_old":
                return CallToolResult(content=[TextContent(type="text", text="unknown thread; call checkin first")], isError=True)
            return CallToolResult(content=[TextContent(type="text", text=json.dumps(reply))])
    calls, store = [], Store("key", "th_old")
    store.session = Session()
    if wrong:
        with pytest.raises(wrong):
            asyncio.run(store.record("One.", "2026-05-04"))
    else:
        assert asyncio.run(store.record("One.", "2026-05-04")) == (["M-1"] if reply["status"] == "recorded" else None)
    assert [name for name, _ in calls] == ["record", "checkin", "record"] and store.thread == "th_2"


# In the app.


def test_without_the_switch_nothing_is_different_and_with_it_she_has_one_memory(shelf):
    from loopy.prompts.play import play_instructions
    from loopy.providers import gpt_tools
    from loopy.providers.gpt_live import GPTConfig

    config, names = GPTConfig(gemma_body=True, conversational_body=True), {"runtime_sleep", "remember", "correct_memory", "recall_memory"}
    before = {t["name"] for t in gpt_tools.catalog(config, names, composes=True)}
    assert "think_back" not in before and {t["name"] for t in gpt_tools.catalog(config, names, composes=True, memory=True)} == before | {"think_back"}
    assert "[YOUR MEMORY]" not in play_instructions(config, names, functions=before)
    read, on = (play_instructions(config, {"runtime_sleep"}, functions=before, memory=how) for how in ("read", "on"))
    assert "[YOUR MEMORY]" in read and "won't stay with you" in read and "won't stay with you" not in on and "you'll still know next time" in on
    for text in (read, on):
        assert text.count("\n- ") >= 7 and not any(word in text.casefold() for word in ("memstore", "database", "saved", "briefing", "your notebook"))


@pytest.mark.parametrize("words", [["--talk-notes", "off"], ["--keepsake", "off"], ["--body-motion", "plans"]])
def test_she_needs_to_know_who_is_there(words):
    from loopy.runtime.arguments import GPT_LIVE_MODEL, parser, validate_args

    good = ["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--body-controller", "gemma", "--body-checkpoint", "nowhere", "--body-motion", "stream", "--behavior", "off", "--her-memory", "read"]
    validate_args(parser().parse_args(good))
    with pytest.raises(ValueError, match="her-memory"):
        validate_args(parser().parse_args([*good, *words]))


def test_a_book_that_cannot_be_read_leaves_her_as_she_was(tmp_path, shelf, monkeypatch):
    from types import SimpleNamespace

    from loopy.runtime.app import her_memory
    keys = dict(LOOPY_MEMSTORE_TOKEN="key")

    def wake(folder, how="read"):
        return her_memory(SimpleNamespace(memory_folder=folder, her_memory=how), keys.get)
    assert wake(tmp_path / "nothing") is None
    assert (memory := wake(shelf.folder)).store is not None and not memory.keeps and wake(shelf.folder, "on").keeps
    keys["LOOPY_MEMSTORE_TOKEN"] = "msa_everybody"
    assert wake(shelf.folder).store is None
    for broken in ("{broken", "[1]", '{"Ada": {"lines": [{"text": "x"}]}}'):
        (shelf.folder / "pages.json").write_text(broken)
        assert wake(shelf.folder) is None


def begins(monkeypatch, folder, *words):
    """``python -m loopy.book`` with these words."""
    from loopy.book.__main__ import main
    monkeypatch.setattr("sys.argv", ["book", "--folder", str(folder), *words])
    return main()


def test_a_new_book_fills_by_itself_once_somebody_has_said_who_is_at_home(tmp_path, monkeypatch, caplog, capsys):
    """Her store may be as empty as the book is. Without this nothing would ever be written."""
    from types import SimpleNamespace

    from loopy.runtime.app import her_memory
    folder = tmp_path / "book"
    caplog.set_level("INFO", "loopy.app")

    def wake(how):
        caplog.clear()
        return her_memory(SimpleNamespace(memory_folder=folder, her_memory=how), {}.get)
    assert wake("read") is None and "seed" in caplog.text and wake("on") is None and "seed" in caplog.text  # nobody has been asked yet, so nothing is kept
    begins(monkeypatch, folder, "show")
    assert "no book" in capsys.readouterr().out
    begins(monkeypatch, folder, "seed", "--home", "Ada, Bruno")
    assert wake("read") is None and "--her-memory on" in caplog.text
    memory = wake("on")
    assert memory.keeps and memory.store is None and memory.shelf.book["home"] == ["Ada", "Bruno"] and "LOOPY_MEMSTORE_TOKEN" in caplog.text
    assert memory.shelf.called("ada") == "Ada" and not memory.brief(1., {})


def test_whoever_reads_in_her_store_is_named_or_nothing_about_a_life_goes_there(tmp_path, monkeypatch):
    for words, reads in (([], None), (["--reads", ""], []), (["--reads", "Ada, Carla"], ["Ada", "Carla"])):
        begins(monkeypatch, tmp_path / "book", "seed", "--home", "Ada", *words)
        assert Shelf(tmp_path / "book").book["reads"] == reads


def test_a_night_without_a_key_says_which_one_and_does_the_rest(quiet, monkeypatch):
    waiting(quiet, "One.")
    quiet.write("days/d1", TALK)
    said = []
    assert not asyncio.run(nights.night(quiet, None, None, tell=said.append))  # neither
    assert "OPENAI_API_KEY" in said[0] and "LOOPY_MEMSTORE_TOKEN" in said[1] and states(quiet) == {"c-1": "waiting"} and (quiet.folder / "days/d1.json").exists()
    said.clear()
    store = Kept()
    with monkeypatch.context() as m:
        m.setattr(nights, "write_page", None)
        assert not asyncio.run(nights.night(quiet, None, store, tell=said.append, every=True))  # what waits for her store goes there, and no page is written
    assert "OPENAI_API_KEY" in said[0] and store.got == ["One."] and states(quiet) == {"c-1": "sent"} and (quiet.folder / "days/d1.json").exists()
    said.clear()
    answers = dict(cards=[made([1], "Ada finished her raft.", quote="raft")]), dict(cards=[dict(number=1, ok=True, why="")])
    assert asyncio.run(nights.night(quiet, Helped(*answers), None, tell=said.append))  # and without her store she still keeps what is worth it
    assert states(quiet) == {"c-1": "sent", "c-d1-1": "waiting"} and not list((quiet.folder / "days").iterdir()) and "raft" in texts(quiet.lines("Ada"))


def test_the_key_of_a_whole_organization_is_not_hers(tmp_path, monkeypatch, capsys):
    keys, asked = dict(OPENAI_API_KEY="", LOOPY_MEMSTORE_TOKEN="msa_everybody", LOOPY_WIKI_TOKEN=""), []

    async def night(shelf, ask, store, **more):
        asked.append((ask, store, more["wiki"]))
        return True
    monkeypatch.setattr("loopy.book.__main__.key", keys.get)
    monkeypatch.setattr(nights, "night", night)
    begins(monkeypatch, tmp_path / "book", "night")
    assert asked == [(None, None, None)] and "not her own" in capsys.readouterr().out
    keys.update(OPENAI_API_KEY="a", LOOPY_MEMSTORE_TOKEN="hers")
    begins(monkeypatch, tmp_path / "book", "night")
    assert asked[1][0] is not None and asked[1][1]("th_1").key == "hers" and asked[1][2] is None


async def test_what_comes_back_goes_to_the_voice_by_itself_and_forgetting_says_how_far_it_is(shelf):
    from loopy.perception.keepsake import Keepsake
    from tests.test_gemini_runtime import until
    from tests.test_gpt_live import rig
    from tests.test_play_tools import composing

    memory = Memory(shelf, Asked("Ada's anchor is called Pelican.", "M-ANCHOR01"))
    memory.saw(time.monotonic() - 4, ["Ada"])
    memory.saw(time.monotonic(), ["Ada"])
    async with rig(capabilities=composing(), keepsake=Keepsake(), talk=TalkNotes(), memory=memory, body_context=lambda now: {}) as (provider, peer, _):
        assert "think_back" in provider.functions.validators and "remember" not in provider.functions.validators
        peer.user("What is my anchor called, the one at the mill?", 0, 900)
        peer.function("think_back", 900, question="What is the anchor of Ada at the mill called?")
        await until(lambda: any("Pelican" in str(e.get("content")) for e in peer.sent), 5)
        answer = peer.results[-1]
        assert answer["status"] == "pending" and "still thinking back" in answer["result"] and "Pelican" not in json.dumps(peer.results)
        sent = next(e for e in peer.sent if "Pelican" in str(e.get("content")))
        assert sent["type"] == "session.commentary.append" and json.loads(sent["content"])["content"]["status"] == "found"
        noted = lambda: any("[YOUR MEMORY] Ada is here" in str(e.get("content")) for e in peer.sent)  # noqa: E731
        assert not noted()  # or it falls into the middle of her hello
        provider._told_time = datetime.now()  # which she is told once she has said it, or somebody speaks
        await until(noted, 3)
        peer.user("Forget that, please.", 3000, 3900)
        peer.function("keep_in_mind", 3900, action="forget", called="that")
        await until(lambda: len(peer.results) > 1, 5)
        assert peer.results[-1]["status"] == "forgotten" and ON_ITS_WAY.startswith(peer.results[-1]["result"]) and "M-ANCHOR01" in shelf.gone


async def test_what_was_told_in_confidence_is_not_in_the_history_of_the_next_connection(tmp_path, shelf):
    """Before, whoever woke her after a nap got the last words of the talk, whatever they were."""
    from loopy.providers.gpt_live import GPTConfig, GPTLiveProvider
    from tests.test_gemini_runtime import until
    from tests.test_gpt_live import FakePeer
    from tests.test_live_history_integration import live_host

    memory = Memory(shelf, clock=time.monotonic)
    talk = TalkNotes()
    async with live_host(tmp_path, transport=FakePeer, adapter=lambda *args, **kwargs: GPTLiveProvider(*args, talk=talk, memory=memory, **kwargs), config=GPTConfig()) as session:
        host = session.host
        host.talk, host.memory = talk, memory

        async def exchange(at, words, reply):
            peer, number = session.sockets[-1], host.provider._utterance_number
            memory.saw(host.clock(), ["Ada"])
            peer.user(words, at, at + 300)
            peer.emit("output_transcript.delta", delta=reply, start_ms=at + 400, end_ms=at + 700)
            await until(lambda: host.provider._utterance_number > number and host.provider.replacement_ready, timeout=4)
        await exchange(0, "I collect ladders.", "Tall ones, I hope.")
        memory.turns[-1]["at"] -= 100
        memory.turns[-2]["at"] -= 100
        await exchange(1000, "I have left the circus.", "Oh.")
        await exchange(2000, "Keep that between us.", "Between us.")
        assert [t["secret"] for t in memory.turns] == [False, False, True, True, True, True]
        assert "circus" not in str(talk.notes(host.clock())) and "ladders" in str(talk.notes(host.clock()))
        assert (await host.request_history_handoff(force=True))["accepted"]
        said = json.dumps(session.sockets[-1].session["input"])
        assert "ladders" in said and "circus" not in said and "etween us" not in said
