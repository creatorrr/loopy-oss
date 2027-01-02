"""Who answers for a model. Without LOOPY_BACKEND nothing is other than before, and a converted model says what the first one says."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from loopy.judgment import decide_worker, lines, looks
from loopy.judgment.lines import LineReader
from loopy.judgment.looks import LookReader
from loopy.judgment.meant import OTHERS
from loopy.providers.decide_own import OwnDecider
from loopy.runtime import backends
from loopy.sound import words
from loopy.sound.words import QuickWords

READERS = [(LineReader, lines.WORKER), (OwnDecider, decide_worker.__file__), (LookReader, looks.WORKER)]


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"")
    return tmp_path


@pytest.mark.parametrize("system", [("darwin", "arm64"), ("linux", "x86_64"), ("win32", "AMD64")])
def test_without_a_wish_everybody_starts_as_before_whatever_lies_in_the_folder(folder, monkeypatch, system):
    monkeypatch.delenv("LOOPY_BACKEND", raising=False)
    monkeypatch.setattr(sys, "platform", system[0])
    monkeypatch.setattr(backends.platform, "machine", lambda: system[1])
    for reader, worker in READERS:
        assert reader(folder, "/env/bin/python").command == ["/env/bin/python", "-I", "-u", str(worker), str(folder)]
    assert QuickWords("/a/env/bin/python").command == ["/a/env/bin/python", "-I", "-u", str(words.WORKER), str(Path("/a/models") / words.MODEL)]


def test_the_folder_and_the_computer_decide_when_they_may(folder, tmp_path, monkeypatch, caplog):
    converted = str(backends.HERE / "judgment/onnx_worker.py")
    monkeypatch.setenv("LOOPY_BACKEND", "auto")
    monkeypatch.setattr(sys, "platform", "linux")
    assert [reader(folder, "p").command[3] for reader, _ in READERS] == [converted, converted, str(looks.WORKER)]
    assert "nothing converted for the looks" in caplog.text
    (tmp_path / "gguf").mkdir()
    (tmp_path / "gguf/model.gguf").write_bytes(b"")
    assert [reader(tmp_path / "gguf", "p").command[3] for reader, _ in READERS] == [str(backends.HERE / "judgment" / w) for w in ("gguf_worker.py", "gguf_worker.py", "looks_worker.py")]
    assert QuickWords("p", tmp_path).command[3] == str(words.WORKER)
    (tmp_path / "encoder.onnx").write_bytes(b"")
    assert QuickWords("p", tmp_path).command[3] == str(backends.HERE / "sound/words_onnx.py")
    assert LineReader(tmp_path / "elsewhere", "p").command[3] == str(lines.WORKER)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(backends.platform, "machine", lambda: "arm64")
    assert LineReader(folder, "p").command[3] == str(lines.WORKER)
    monkeypatch.setenv("LOOPY_BACKEND", "onnx")  # asked for by name it also runs on a Mac
    assert LineReader(folder, "p").command[3] == converted
    monkeypatch.setenv("LOOPY_BACKEND", "onyx")
    with pytest.raises(ValueError, match="auto or onnx or gguf, and not onyx"):
        LineReader(folder, "p")
    assert "auto or onnx or gguf, and not onyx" in caplog.records[-1].getMessage()  # the app itself says only what kind of error ended it


def test_no_worker_gets_a_key_and_on_windows_each_gets_what_a_program_needs_there(monkeypatch):
    for name in ("OPENAI_API_KEY", "SYSTEMROOT", "LD_LIBRARY_PATH"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setattr(backends.os, "name", "posix")
    assert not {"OPENAI_API_KEY", "SYSTEMROOT", "LD_LIBRARY_PATH"} & set(backends.around()) and "PATH" in backends.around()
    assert "LD_LIBRARY_PATH" in backends.around("LD_LIBRARY_PATH")
    monkeypatch.setattr(backends.os, "name", "nt")
    assert backends.around()["SYSTEMROOT"] == "x" and "OPENAI_API_KEY" not in backends.around()


def network(file, chances, more=()):
    """The smallest thing with the right doors. It says the same of every line."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto as T
    from onnx import helper as h

    nodes = [h.make_node("Gather", ["input_ids", "first"], ["word"], axis=1), h.make_node("Cast", ["word"], ["real"], to=T.FLOAT), h.make_node("Mul", ["real", "none"], ["zero"]),
             h.make_node("Add", ["zero", "row"], ["chances"])]
    into = [h.make_tensor_value_info(n, T.INT64, ["b", "n"]) for n in ("input_ids", "attention_mask")] + [h.make_tensor_value_info(n, T.INT64, ["b"]) for n in more]
    graph = h.make_graph(nodes, "small", into, [h.make_tensor_value_info("chances", T.FLOAT, ["b", len(chances)])],
                         [h.make_tensor("first", T.INT64, [1], [0]), h.make_tensor("none", T.FLOAT, [1], [0.]), h.make_tensor("row", T.FLOAT, [len(chances)], chances)])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 20)], ir_version=10), file)


def words_of(folder, texts):
    """A word is a number. Written down here, since every release of the library has its own way of making one."""
    pytest.importorskip("tokenizers")
    known = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *sorted({w for t in texts for w in t.split()})])}
    mark, text = (lambda m: dict(SpecialToken=dict(id=m, type_id=0))), (lambda x: dict(Sequence=dict(id=x, type_id=0)))
    ends = dict(type="TemplateProcessing", single=[mark("[CLS]"), text("A"), mark("[SEP]")], pair=[mark("[CLS]"), text("A"), mark("[SEP]"), text("B"), mark("[SEP]")],
                special_tokens={m: dict(id=m, ids=[known[m]], tokens=[m]) for m in ("[CLS]", "[SEP]")})
    (folder / "tokenizer.json").write_text(json.dumps(dict(version="1.0", truncation=None, padding=None, added_tokens=[], normalizer=None, pre_tokenizer=dict(type="WhitespaceSplit"),
                                                           post_processor=ends, decoder=None, model=dict(type="WordLevel", vocab=known, unk_token="[UNK]"))))
    (folder / "config.json").write_text('{"pad_token_id": 0}')


async def ready(reader):
    await reader.start()
    async with asyncio.timeout(30):
        while reader.fault:
            await asyncio.sleep(.02)


async def found(reader):
    async with asyncio.timeout(5):
        while not reader.found:
            await asyncio.sleep(.01)
    return reader.answers()


async def test_a_line_is_read_through_the_same_door_by_a_converted_reader(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOPY_BACKEND", "onnx")
    network(tmp_path / "model.onnx", [.5, .3, .7], ("who",))
    words_of(tmp_path, ["room: Hello loopy: Hi"])
    (tmp_path / "reader.json").write_text(json.dumps(dict(heat=1., names=[["loopy", "joke"], ["room", "joke"], ["room", "ask"]])))
    reader = LineReader(tmp_path, sys.executable)
    await ready(reader)
    assert reader.device == "onnx cpu" and reader.names == [("loopy", "joke"), ("room", "joke"), ("room", "ask")]
    reader.ask("a", own=False, words="Hello", over=True)
    reader.ask("b", own=True, words="Hi", over=True)
    assert await found(reader) == [("a", dict(joke=.3, ask=.7)), ("b", dict(joke=.5))]
    await reader.close()


async def test_a_quick_decision_is_too_and_has_every_option_in_its_place(tmp_path, monkeypatch):
    from loopy.judgment.decide import QUESTIONS, moment, read

    monkeypatch.setenv("LOOPY_BACKEND", "auto")
    monkeypatch.setattr(sys, "platform", "linux")
    sure = dict(for_whom="others", verb="look", way="left", far="2", tone="praise")
    network(tmp_path / "model.onnx", [float(option == sure.get(name, options[0])) if len(options) > 1 else .1 for name, options in decide_worker.NAMES.items() for option in options])
    state = moment([("Loopy", "Hello")], "look left", who="person 1")
    words_of(tmp_path, [decide_worker.written(state)])
    (tmp_path / "about.json").write_text("{}")
    own = OwnDecider(tmp_path, sys.executable)
    await ready(own)
    assert own.ask("one", "look left", state, QUESTIONS)
    (key, said, answers, ms), = await found(own)
    d = read(answers)
    assert (key, said, d.kind, d.verb, d.way, d.tone) == ("one", "look left", OTHERS, "look", "left", "praise") and own.up and ms > 0 and own.status()["device"] == "onnx cpu"
    await own.close()


@pytest.mark.parametrize("release", ["as it is here", "1.0, where only a compiled one can read"])
def test_a_text_that_is_too_long_loses_what_the_first_worker_leaves_out(tmp_path, monkeypatch, release):
    from loopy.judgment import onnx_worker

    said = [f"w{i}" for i in range(500)]
    words_of(tmp_path, [" ".join(said)])
    import tokenizers

    if release != "as it is here":
        there = tokenizers.Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
        there = there.compile() if hasattr(there, "compile") else there
        monkeypatch.setattr(tokenizers, "Tokenizer", type("Tokenizer", (), dict(from_file=classmethod(lambda cls, file: cls()), compile=lambda self: there)))
    (tmp_path / "about.json").write_text("{}")
    first, *middle, last = onnx_worker.Words(tmp_path).rows([" ".join(said)])[0]
    assert (first, last, len(middle)) == (2, 3, onnx_worker.KEPT - 2)  # of a talk the end stays
    row = onnx_worker.Words(tmp_path).rows([" ".join(said[-382:])])[0]
    assert row == [first, *middle, last]
    (tmp_path / "reader.json").write_text('{"names": []}')
    assert onnx_worker.Words(tmp_path).rows([" ".join(said)]) == onnx_worker.Words(tmp_path).rows([" ".join(said[:94])])  # and of a line the beginning


def test_what_stands_on_the_encoder_is_worked_out_as_by_pytorch(monkeypatch):
    """llama.cpp gives a row for each word, and numpy the rest."""
    import types

    torch = pytest.importorskip("torch")
    from loopy.judgment import gguf_worker as G
    from loopy.judgment.decide import moment

    torch.manual_seed(3)
    rows, wide = torch.randn(9, 32), 32
    state = moment([("Loopy", "Hello")], "look left", who="person 1")

    class Encoder(torch.nn.Module):
        config = types.SimpleNamespace(hidden_size=wide)

        def forward(self, input_ids, attention_mask):
            return types.SimpleNamespace(last_hidden_state=rows[None])

    class Tok:
        pad_token_id = 0

        def __call__(self, *_, **__):
            return dict(input_ids=[1] * 9)

    def worker(kind, head, **about):
        w = object.__new__(kind)
        w.head, w.about, w.names, w.wide = {k: v.detach().numpy() for k, v in head.items()}, about, about.get("names"), wide
        w.rows, w.states = lambda texts: [[1] * 9 for _ in texts], lambda ids: rows.numpy()
        return w

    net, heat = decide_worker.network(Encoder()).eval(), dict(verb=1.3, plain=.7)
    want = decide_worker.Decision.__new__(decide_worker.Decision)
    want.torch, want.heat, want.lean, want.device, want.net = torch, heat, .4, "cpu", net
    want.tok = Tok()
    monkeypatch.setattr(decide_worker, "LENGTHS", (9,))
    assert worker(G.Decision, net.state_dict(), heat=heat, lean=.4)(state) == pytest.approx(want(state), abs=1e-5)

    names = [["loopy", "a"], ["room", "a"], ["room", "b"]]
    dense, norm, out = torch.nn.Linear(wide, wide, bias=False), torch.nn.LayerNorm(wide, bias=False), torch.nn.Linear(wide, 3)
    y = out(norm(torch.nn.functional.gelu(dense(rows.mean(0))))) / .9
    reader = worker(G.Lines, {"head.dense.weight": dense.weight, "head.norm.weight": norm.weight, "classifier.weight": out.weight, "classifier.bias": out.bias}, heat=.9, names=names)
    assert reader(["loopy: Hi", "room: Hi"]) == [pytest.approx([1, 0, 0], abs=1e-6), pytest.approx([0, *y[1:].softmax(0).tolist()], abs=1e-5)]


def test_every_worker_that_can_be_chosen_is_there():
    assert all((backends.HERE / worker).is_file() for parts in backends.OTHERS.values() for _, worker in parts.values())
