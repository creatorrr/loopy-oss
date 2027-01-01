"""A line's kind is learned from two opinions, from lines that break off, and never tested on words it has seen."""

import numpy as np
import pytest
from body_gym.v70 import lines
from body_gym.v70.lines import (
    ACTS,
    GROUPS,
    Reader,
    believable,
    exam,
    exam_lines,
    grade,
    heard,
    meant,
    pack,
    rows_of,
    stumble,
    without_copies,
)


def row(text, act="joke", who="room", **more):
    return dict(who=who, act=act, text=text, **more)


def test_a_line_that_goes_on_ends_in_dots_and_one_that_is_over_does_not():
    r = row("Loopy, I didn't get the job.")
    assert heard(r) == "room: Loopy, I didn't get the job."
    assert heard(r, 0.5) == "room: Loopy, I didn't ..."
    assert heard(r, 0.01) == "room: Loopy, ..."  # never empty
    assert heard(r, 1.0, plain=True) == "room: loopy i didn't get the job"


def test_two_opinions_share_the_meaning():
    assert meant(row("x")) == {"joke": 1.0}
    both = meant(row("x", seen=dict(praise=0.6, joke=0.2)))
    assert both["praise"] == pytest.approx(0.375) and both["joke"] == pytest.approx(0.625) and sum(both.values()) == pytest.approx(1)


def test_every_opinion_has_one_vote():
    three = meant(row("x", seen=dict(praise=1.0, joke=0.6, tease=0.4)))  # two models have heard it
    assert three["praise"] == pytest.approx(1 / 3) and three["joke"] == pytest.approx(1.6 / 3) and sum(three.values()) == pytest.approx(1)


def test_the_writer_counts_twice_where_only_the_writer_knows():
    assert meant(row("The goat is on the roof.", "whisper", seen=dict(chat=1.0))) == {"whisper": pytest.approx(2 / 3), "chat": pytest.approx(1 / 3)}


def test_a_line_that_only_its_writer_understands_is_left_out():
    missed, meant_so = row("Two all.", "won", seen=dict(chat=0.99)), row("I give up.", "won", seen=dict(won=0.4, chat=0.6))
    called = row("Loopy, what time is it?", "call", seen=dict(ask=1.0))  # whom it calls is hidden behind what it asks
    assert believable([missed, meant_so, called]) == [meant_so, called]


def test_somebody_who_stumbles_leaves_no_word_out():
    rng, line = np.random.default_rng(0), "No, I was asking about the tide."
    lines = {stumble(line, rng) for _ in range(50)}
    assert len(lines) > 20 and line not in lines
    for text in lines:
        words = iter(w.strip(".,") for w in text.split())
        assert all(any(w == said for said in words) for w in ("No", "I", "was", "asking", "about", "the", "tide"))


def test_hindi_keeps_its_vowels_without_marks():
    assert heard(row("नहीं, मेरा मतलब था कल।"), plain=True) == "room: नहीं मेरा मतलब था कल"


def test_lines_that_repeat_a_held_out_one_are_left_out():
    held = [row("I just got the best news of my whole life today")]
    rows = [row("I just got the best news of my life today!"), row("Can you turn the lamp off, please?"), row("Best news")]
    assert without_copies(rows, held) == rows[1:]


class Fake(Reader):
    """Sees only whether a line is over, and says a joke with 0.9 then and with 0.4 before."""

    def __init__(self):
        self.names, self.heat = [(who, act) for who in ACTS for act in ACTS[who]], 1.0

    def chances(self, texts):
        p = np.full((len(texts), len(self.names)), 1e-6)
        p[:, self.names.index(("room", "joke"))] = [0.4 if t.endswith("...") else 0.9 for t in texts]
        p[:, self.names.index(("room", "praise"))] = 1 - p[:, self.names.index(("room", "joke"))]
        return p


def test_either_opinion_counts_as_right_and_certainty_is_reported_apart():
    rows = [row("one two three four"), row("one two three four", "ask", seen=dict(joke=0.7, ask=0.3)), row("one two three four", "ask")]
    right, when_sure, share = grade(Fake(), rows, 1.0)
    assert right == pytest.approx(2 / 3) and when_sure == right and share == 1
    assert grade(Fake(), rows, 0.5)[0] == 0  # praise, half way through


def test_calibration_cools_a_reader_that_is_always_right_and_heats_one_that_is_not():
    good, bad = Fake(), Fake()
    good.calibrate([row("one two three four", "praise" if k % 5 else "joke") for k in range(20)])
    bad.calibrate([row("one two three four", list(ACTS["room"])[k % len(ACTS["room"])]) for k in range(40)])
    assert bad.heat > 2 > good.heat


class Unfolds(Reader):
    """Takes every line for a scolding until it has heard four words."""

    def __init__(self):
        self.names, self.heat = [(who, act) for who in ACTS for act in ACTS[who]], 1.0

    def chances(self, texts):
        p = np.full((len(texts), len(self.names)), 1e-6)
        for i, t in enumerate(texts):
            who = t.split(":")[0]
            p[i, self.names.index((who, "lost" if who == "loopy" else "correction" if len(t.split()) > 5 else "scold"))] = 0.9
        return p


def test_the_exam_counts_what_was_believed_half_way_through(tmp_path):
    (tmp_path / "exam.txt").write_text("# a remark\nright\tNo, that is my cousin.\nhindi_right\tNahi.\nown_no_loss\tI won!\n")
    assert exam(Unfolds(), tmp_path / "exam.txt") == dict(right=(1, 1, 1), hindi_right=(1, 0, 1), own_no_loss=(1, 0, 1))


def test_every_line_of_the_exam_is_in_a_known_group_and_is_never_learned():
    rows = exam_lines(lines.EXAM)
    assert len(rows) > 100 and {g.removeprefix("hindi_") for g, _ in rows} == set(GROUPS)
    for who, may, never in GROUPS.values():
        assert set(may.split()) | set(never.split()) <= set(ACTS[who])
    assert without_copies([row(text) for _, text in rows], [row(text) for _, text in rows]) == [row(t) for _, t in rows if not lines.words_of(t)]


def test_a_book_with_splits_is_learned_from_and_tested_on_without_mixing(tmp_path):
    import json
    (tmp_path / "b.json").write_text(json.dumps([row("a", split="train"), row("b", split="dev"), row("c", split="dev", usable=False)]))
    (tmp_path / "o.json").write_text(json.dumps([row("d")]))
    paths = [tmp_path / "b.json", tmp_path / "o.json"]
    assert [r["text"] for r in rows_of(paths)] == ["a", "d"] and [r["text"] for r in rows_of(paths, held=True)] == ["b", "d"]


@pytest.fixture
def tiny(tmp_path):
    """An encoder with a few words and random weights, saved like those one can download."""
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    torch.manual_seed(0)
    words = "[PAD] [UNK] [CLS] [SEP] [MASK] room loopy : ... . you lose i win no the other one thanks not now".split()
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]").save_pretrained(tmp_path / "base")
    config = transformers.ModernBertConfig(vocab_size=4000, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                                           pad_token_id=0, bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3)
    transformers.AutoModelForMaskedLM.from_config(config).save_pretrained(tmp_path / "base")
    return tmp_path / "base"


TOY = [row("you lose .", "lost"), row("no the other one .", "correction"), row("no thanks not now .", "decline"), row("i lose .", "lost", "loopy")]


def test_a_reader_learns_and_is_the_same_when_it_is_packed_and_in_its_worker(tiny, tmp_path):
    from loopy.judgment.lines_worker import Lines

    reader = Reader(tiny, "cpu")
    reader.fit(TOY * 40, epochs=16, rate=2e-3)
    assert grade(reader, TOY, 1.0)[0] == 1
    asked = [heard(r) for r in TOY]
    first, lost = reader.chances(asked), reader.names.index(("room", "lost"))
    reader.expect({("room", "lost"): 0.1})
    p = reader.chances(asked)[0]
    assert p[lost] / (1 - p[lost]) == pytest.approx(0.1 * first[0, lost] / (1 - first[0, lost]), rel=1e-3)

    (tmp_path / "whole").mkdir()
    reader.save(tmp_path / "whole", "tiny")
    size = {"whole": (tmp_path / "whole/model.safetensors").stat().st_size}
    for bits, off in ((8, 0.01), (4, 0.15)):
        pack(tmp_path / "whole", tmp_path / f"{bits}", bits)
        assert (tmp_path / f"{bits}/packed.safetensors").stat().st_size < size["whole"] * (bits + 3) / 32
        worker = Lines(tmp_path / f"{bits}")
        assert [tuple(n) for n in worker.names] == reader.names
        assert np.abs(np.array(worker(asked)) - reader.chances(asked)).max() < off
        assert np.abs(Reader(tmp_path / f"{bits}", "cpu").chances(asked) - reader.chances(asked)).max() < off


def test_a_reader_learns_from_another_what_its_lines_do_not_say(tiny):
    knows = Reader(tiny, "cpu")
    knows.fit(TOY * 40, epochs=16, rate=2e-3)
    wrong = [dict(r, act="chat" if r["who"] == "room" else "plain") for r in TOY]
    learns = Reader(tiny, "cpu")
    learns.fit(wrong * 40, epochs=16, rate=2e-3, teachers=[knows])
    assert [learns.names[k][1] for k in learns.chances([heard(r) for r in TOY]).argmax(1)] == [r["act"] for r in TOY]


def test_every_kind_has_a_plain_description_and_none_says_what_to_do():
    for who, acts in ACTS.items():
        assert who in ("loopy", "room") and len(acts) > 10
        for act, words in acts.items():
            assert act.isidentifier() and len(words) > 10
    assert {"scold", "sorry", "hello", "goodbye", "play", "decline", "lost", "won"} <= set(ACTS["room"]) and "lost" in ACTS["loopy"]
    assert set(lines.WAYS) <= {(who, act) for who in ACTS for act in ACTS[who]}
    assert "Loopy" in lines.order("room", "scold", 0, __import__("random").Random(0))
