"""Her own small model behind the same door as Gemini Decision: nothing leaves the house, asking never waits, and neither its death nor its silence holds anything up."""

import asyncio
import json
import logging
import sys
import textwrap
import time

import pytest

from loopy.judgment.decide import (
    HER_QUESTIONS,
    QUESTIONS,
    Decision,
    Quick,
    moment,
    read,
    read_hers,
)
from loopy.judgment.decide_worker import LENGTHS, NAMES, SIZES, written
from loopy.judgment.meant import LOOPY, OTHERS, UNCLEAR, Line, Meant, answered
from loopy.providers.decide_own import OwnDecider
from loopy.runtime.arguments import GPT_LIVE_MODEL, parser, validate_args
from tests.test_decide import goes, room

FAKE = textwrap.dedent('''
    import json, sys, time
    names = json.loads(sys.argv[1])
    print(json.dumps({"names": names, "device": "cpu"}), flush=True)
    for line in sys.stdin:
        ask = json.loads(line); words = ask["state"]["last_line"]["words"]
        if "die" in words: sys.exit(1)
        if "stall" in words: time.sleep(60)
        time.sleep(.05)
        sure = {"for_whom": "others" if "glue" in words else "loopy", "verb": "look" if "left" in words else "none", "her_verb": "look", "way": "left", "her_way": "left", "far": "1"}
        first = {}
        for q, o in names: first.setdefault(q, o)
        row = [.9 * (q == "plain") + .02 if o == "yes" else float(o == sure.get(q, first[q])) for q, o in names]
        print(json.dumps({"id": ask["id"], "p": row[:-1] if "half" in words else row}), flush=True)
''')
PAIRS = [(name, option) for name, options in NAMES.items() for option in options]


async def until(ready, seconds=8.):
    async with asyncio.timeout(seconds):
        while not ready():
            await asyncio.sleep(.01)


@pytest.fixture
def own(tmp_path):
    (tmp_path / "fake.py").write_text(FAKE)
    return OwnDecider("", "", command=[sys.executable, "-I", "-u", str(tmp_path / "fake.py"), json.dumps(PAIRS)])


def said(words, **more):
    return moment([("Loopy", "Hello")], words, who="person 1", **more)


def test_it_was_taught_the_questions_that_are_asked():
    for questions, begins in ((QUESTIONS, ""), (HER_QUESTIONS, "her_")):
        for name, q in questions.items():
            assert set(NAMES[begins + name]) == ({"yes"} if q["type"] == "noul" else set(q["criteria"]) if q["type"] == "choice" else {str(i) for i in range(len(q["criteria"]))})
    assert len(NAMES) == len(QUESTIONS) + len(HER_QUESTIONS) and sum(SIZES) == len(PAIRS)


def test_it_reads_what_the_other_one_is_told_and_a_line_that_goes_on_ends_in_dots():
    state = moment([("person 2", "Is it on")], "turn a bit", who="person 1", over=False, looks=0., bearing=-40., people=2, facing=0., lately=[("ears", "music plays")])
    assert written(state) == ("person 2: Is it on\nnow: people in view: 2; voice comes from: 40 degrees to her right; speaker looks: elsewhere; loopy looks: straight ahead; just happened: ears music plays\n"
                              "last line, not finished: person 1: turn a bit ...")
    assert written(said("Hi")).endswith("\nlast line: person 1: Hi")


async def test_an_answer_is_as_from_the_other_one_and_only_the_newest_words_of_a_line_wait(own):
    assert not own.ask("one", "x", said("x"), QUESTIONS) and not own.up  # there is nobody yet
    await own.start()
    await until(lambda: own.fault is None)
    assert not own.up  # not before it has answered once
    began = time.perf_counter()
    assert own.ask("one", "look", said("look"), QUESTIONS)
    await asyncio.sleep(.02)  # this one is being thought about
    for words in ("look to", "look to your", "look to your left"):
        assert own.ask("one", words, said(words), QUESTIONS)
    assert own.ask("hers", "Left it is", said("Left it is"), HER_QUESTIONS)
    assert time.perf_counter() - began < .05
    await until(lambda: len(own.found) == 3)
    (_, first, _, _), (key, words, hers, ms), (_, last, theirs, _) = own.answers()
    assert (first, key, words, last) == ("look", "hers", "Left it is", "look to your left") and own.answers() == [] and own.up
    d = read(theirs)
    assert (d.kind, d.loopy, d.verb, d.way, d.degrees, d.takes_back) == (LOOPY, 1., "look", "left", 14., False) and read_hers(hers).verb == "look"
    assert 40 < ms < 2000 and own.status()["asked"] == 3 and own.status()["usd"] == 0 and own.status()["ms"]["p50"] >= 50
    await own.close()
    assert own.process is None


@pytest.mark.parametrize("how", ["die", "stall", "half"])
async def test_a_worker_that_dies_hangs_or_talks_nonsense_comes_back_and_nobody_waits(own, how, caplog):
    own.ANSWER_S = .3
    await own.start()
    await until(lambda: own.fault is None)
    own.ask("one", "hello", said("hello"), QUESTIONS)
    await until(lambda: own.up)
    with caplog.at_level(logging.ERROR, "loopy.lines"):
        own.ask("two", how, said(how), QUESTIONS)
        for _ in range(200):
            began = time.perf_counter()
            own.ask("two", how, said(how), QUESTIONS)
            assert time.perf_counter() - began < .01
            await asyncio.sleep(.01)
            if own.fault:
                break
        assert not own.up and not own.ask("three", "hello", said("hello"), QUESTIONS)
        await until(lambda: own.fault is None)
    assert "quick decision stopped" in caplog.text and how not in caplog.text
    own.answers()
    own.ask("four", "look left", said("look left"), QUESTIONS)
    await until(lambda: own.found)
    assert own.answers()[0][:2] == ("four", "look left") and own.up and own.status()["faults"] == 1
    await own.close()


async def test_a_worker_that_dies_while_nobody_speaks_is_replaced_before_somebody_does(own):
    own.LOOKS_S = .05
    await own.start()
    await until(lambda: own.fault is None)
    own.ask("one", "hello", said("hello"), QUESTIONS)
    await until(lambda: own.up)
    first = own.process
    first.kill()
    await until(lambda: not own.up)
    await until(lambda: own.up)
    assert own.process is not first and own.status()["faults"] == 1
    await own.close()


@pytest.mark.parametrize("mode", ["shadow", "on"])
async def test_behind_the_same_door_it_judges_only_when_it_is_on(own, mode):
    await own.start()
    await until(lambda: own.fault is None)
    quick = Quick(own, mode)
    ears = room("Loopy, pass me the glue", second=quick.meant if mode == "on" else None, looks=1.)
    rules = ears.lines[1.].meant
    assert answered(ears.lines[1.])
    room("now look left a bit", ears=ears, began=3., ended=3.6, second=ears.second)
    deeds = goes(quick, ears, 4.4)
    await until(lambda: len(own.found) == 2)
    deeds += goes(quick, ears, 4.7)
    room("Loopy, pass me the glue", ears=ears, second=ears.second, looks=1.)
    assert [d.what for d in deeds] == (["left"] if mode == "on" else []) and own.up
    glue = ears.lines[1.]
    assert (glue.meant == rules) == answered(glue) == (mode == "shadow")
    await own.close()


def test_its_doubt_weighs_more_than_that_of_the_other_one(own):
    line, unsure = Line(1., 2., "Is it that bad"), Meant(UNCLEAR, 0., ())
    for decider, kept in ((own, True), (object(), False)):
        quick = Quick(decider, "on")
        quick.known["room", 1.] = Decision(OTHERS, .22), line.words, 20., 1., True
        assert (quick.meant(line, unsure) != unsure) == kept


def test_it_needs_no_google_and_no_paid_tier_but_its_model_and_leaves_her_feelings_alone():
    base = ["--live-model", GPT_LIVE_MODEL, "--host", "127.0.0.2", "--behavior", "off", "--er", "off", "--body-controller", "gemma", "--body-checkpoint", "c", "--body-motion", "stream", "--decide", "shadow"]
    assert parser().parse_args(base).decider == "gemini"
    with pytest.raises(ValueError, match="^--decide needs --er-paid-tier. .*LOOPY_ER_PAID_TIER=1"):
        validate_args(parser().parse_args(base))
    with pytest.raises(ValueError, match="--decider own needs .*not supplied.* the rules judge alone"):
        validate_args(parser().parse_args([*base, "--decider", "own"]))
    own = [*base, "--decider", "own", "--decider-model", "m", "--line-reader-python", "p"]
    validate_args(parser().parse_args(own))
    with pytest.raises(ValueError, match="--feel needs --decider gemini"):
        validate_args(parser().parse_args([*own, "--feel", "shadow"]))


async def test_without_the_model_she_says_once_what_is_missing_and_the_rules_judge_alone(tmp_path, caplog):
    """It is not supplied, so this is how most people find it."""
    absent = OwnDecider(tmp_path / "own", tmp_path / "python")
    with caplog.at_level(logging.WARNING):
        await absent.start()
        await asyncio.sleep(.05)
    told, = (r.getMessage() for r in caplog.records)
    assert all(word in told for word in ("about.json", "model.safetensors", "the Python", "not supplied", "The rules judge alone"))
    assert absent.task is None and not absent.up and not absent.ask("one", "x", said("x"), QUESTIONS) and absent.status()["fault"] == "no model"
    quick = Quick(absent, "on")
    ears = room("Loopy, pass me the glue", second=quick.meant, looks=1.)
    assert goes(quick, ears, 2.4) == [] and answered(ears.lines[1.])
    await absent.close()


def test_play_goes_on_without_the_model_and_tells_what_is_missing(monkeypatch, tmp_path):
    from loopy.runtime import config
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("LOOPY_ER_PAID_TIER", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(key, "")
    folder = tmp_path / "own"
    chosen = config.validate(config.play_defaults() | dict(body_motion="stream", decide="on", decider="own", inner="write", decider_model=str(folder), line_reader_python=sys.executable))
    missing = config.readiness(chosen)
    assert "not supplied" in missing["decide"]["remedy"] and "about.json" in missing["decide"]["remedy"] and "GEMINI" not in missing["decide"]["remedy"]
    without = config.effective(chosen, missing)
    assert (without["decide"], without["inner"], without["decider_model"]) == ("off", "off", None) and config.validate(without)
    folder.mkdir()
    for name in ("about.json", "model.safetensors"):
        (folder / name).write_text("{}")
    there = config.readiness(chosen)
    assert not {"decide", "decider_model"} & set(there) and config.effective(chosen, there)["decide"] == "on"


def test_the_real_worker_answers_with_a_model_of_any_size(tmp_path, monkeypatch):
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    tokenizers, save_file = pytest.importorskip("tokenizers"), pytest.importorskip("safetensors.torch").save_file
    from loopy.judgment.decide_worker import Decision, network
    words = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *sorted(set(written(said("look left please")).split()))])}
    transformers.PreTrainedTokenizerFast(tokenizer_object=(lambda t: (setattr(t, "pre_tokenizer", tokenizers.pre_tokenizers.WhitespaceSplit()), t)[1])(
        tokenizers.Tokenizer(tokenizers.models.WordLevel(words, "[UNK]"))), pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]").save_pretrained(tmp_path)
    config = transformers.ModernBertConfig(vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, pad_token_id=0, bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3)
    config.save_pretrained(tmp_path)
    torch.manual_seed(1)
    save_file({k: v.half().contiguous() for k, v in network(transformers.AutoModel.from_config(config)).state_dict().items()}, tmp_path / "model.safetensors")
    (tmp_path / "about.json").write_text("{}")
    monkeypatch.setattr(transformers.PreTrainedModel, "initialize_weights", lambda _: pytest.fail("numbers by chance, which the file writes over, cost most of the start"))
    decide = Decision(tmp_path)
    short, long = decide(said("look left please")), decide(moment([("person 1", "look left please " * 80)] * 8, "look left please"))
    assert len(short) == len(long) == len(PAIRS) and short != long and sum(short[:3]) == pytest.approx(1, abs=1e-4)
    assert decide(said("look left please"), length=LENGTHS[-1]) == pytest.approx(short, abs=2e-3)  # what it is filled up with says nothing
