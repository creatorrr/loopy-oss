"""The look reader from GGUF files. With LOOPY_LOOKS_GGUF, a folder as ``looks_worker`` wants it, the real thing answers too."""

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from loopy.judgment import looks_worker as W
from loopy.judgment.looks import AUDIO, IMAGE, question

MODEL = os.environ.get("LOOPY_LOOKS_GGUF")


def test_a_picture_is_cut_as_before():
    picture = np.random.default_rng(0).integers(0, 256, (180, 320, 3), np.uint8)
    rows, places = W.patches(picture)
    big = W.fitted(picture)
    assert W.grid(180, 320) == (6, 11) and big.shape == (288, 528, 3) and rows.shape == (18 * 33, 768)
    assert np.array_equal(rows[33 * 2 + 5].reshape(16, 16, 3), big[32:48, 80:96] / np.float32(255)) and places[33 * 2 + 5].tolist() == [5, 2]


def test_the_question_has_as_many_marks_as_there_are_tokens():
    text = W.framed(question([(0., 0., 0.)] * 6), 3, 2)
    assert text.count(IMAGE) == 18 and text.count(AUDIO) == 4 and text.count(f"<|image>{IMAGE * 3}<image|>") == 6 and text.count(f"<|audio>{AUDIO * 2}<audio|>") == 2


def test_the_structures_are_those_of_the_release():
    """As sizeof and offsetof say with its headers. Another release may differ, and would be handed nonsense."""
    assert [ctypes.sizeof(x) for x in (W._Model, W._Context, W._Senses, W._Text, W._Row)] == [80, 200, 96, 24, 24]
    assert (W._Model.vocab_only.offset, W._Context.pooling.offset, W._Context.embeddings.offset, W._Context.other.offset, W._Senses.most.offset) == (72, 44, 168, 192, 52)


def test_a_folder_of_gguf_files_without_llama_cpp_says_so(tmp_path):
    (tmp_path / "model.gguf").touch()
    (tmp_path / "reader.json").write_text(json.dumps(dict(names=["pet"])))
    np.savez(tmp_path / "heads.npz", none=0)
    done = subprocess.run([sys.executable, "-I", W.__file__, str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert done.returncode and "ggml-base" in done.stderr and not done.stdout


@pytest.mark.skipif(not MODEL, reason="needs the converted model and llama.cpp")
def test_the_real_one_answers_and_knows_its_pictures():
    first, second = (np.random.default_rng(k).integers(0, 256, (180, 320, 3), np.uint8) for k in (0, 1))
    poses, size = [(0., 0., 0.)] * 6, dict(size=(180, 320), samples=64000, text=question([(0., 0., 0.)] * 6))
    silence = bytes(4 * 64000)
    asks = [dict(size, pictures=[1.] * 6, new=[1.], gone=[]), dict(size, pictures=[1.] * 5 + [2.], new=[2.], gone=[]), dict(size, pictures=[1.] * 6, new=[], gone=[2.])]
    sent = b"".join(json.dumps(ask).encode() + b"\n" + b"".join({1.: first, 2.: second}[n].tobytes() for n in ask["new"]) + silence for ask in asks)
    done = subprocess.run([sys.executable, "-I", "-u", W.__file__, str(Path(MODEL)), "cpu"], input=sent, capture_output=True, timeout=300)
    head, *answers = map(json.loads, done.stdout.splitlines())
    assert len(poses) == 6 and len(head["names"]) == 32 and len(answers) == 3
    assert answers[0] == answers[2] != answers[1] and all(0 <= p <= 1 for a in answers for p in a["p"])
