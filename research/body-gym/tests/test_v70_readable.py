import json

from body_gym.v70.contract import HZ, MOODS, SKILLS
from body_gym.v70.readable import (
    AIMED,
    ANSWERS,
    BEFORE_S,
    BRIEF,
    JOLTED,
    MEANT,
    VIEWER,
    show,
    tally,
)


def test_every_gesture_can_be_answered_and_no_answer_gives_one_away():
    assert all(skill in SKILLS and mood in MOODS for skill, mood in MEANT)
    assert all(word in ANSWERS for right in MEANT.values() for word in right.split())
    brief = BRIEF.format(answers=", ".join(ANSWERS))
    assert "answers.json" in brief and "Loopy" not in brief


def test_the_tally_counts_what_viewers_said(tmp_path, capsys):
    key = {"01": dict(skill="droop", mood="sad", seed=0), "02": dict(skill="nod", mood="calm", seed=0)}
    (tmp_path / "key.json").write_text(json.dumps(key))
    said = [dict(film="01", first="sad", second="tender", sure=.8, strength=.6, words="sinks"), dict(film="02", first="nothing", second="yes", sure=.3, strength=.1, words="hardly moves")]
    (tmp_path / "a.json").write_text(json.dumps(said))
    rows = tally(tmp_path / "key.json", [tmp_path / "a.json"])
    assert rows["droop", "sad"]["first"] == 1 and rows["nod", "calm"]["first"] == 0 and rows["nod", "calm"]["either"] == 1
    assert "read as meant 0.50" in capsys.readouterr().out


def test_what_is_done_to_somebody_is_done_to_the_viewer_and_a_fright_begins_with_its_reflex():
    assert AIMED | JOLTED <= {skill for skill, _ in MEANT}
    begins = round(BEFORE_S * HZ)
    greeting, nod, start = (show(((skill, mood), 0)) for skill, mood in (("greet", "delighted"), ("nod", "calm"), ("startle", "startled")))
    assert abs(greeting[begins - 5, 2] - VIEWER) < 5 and abs(nod[begins - 5, 2]) < 3
    ears = start[:, 5] - start[begins - 5, 5]
    assert ears[begins + 18] > 25  # .36 s later they are out, which a gesture alone would not manage
