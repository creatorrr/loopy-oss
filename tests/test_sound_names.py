"""A sound gets a name only when it is likely, from the last seconds alone, out of a process that answers every question in turn."""

import json
import subprocess
import sys

import huggingface_hub
import numpy as np
import pytest

import loopy.sound.names as names
from loopy.sound.hearing import RATE
from loopy.sound.names import ASK, LAYER, NAMES, UNSURE, Namer, fetched, spectrum

ENCODER = fetched()
encoder = pytest.mark.skipif(ENCODER is None, reason="run python -m loopy.sound.names fetch")


def noise(seconds, seed=0, level=2000):
    return np.random.default_rng(seed).normal(0, level, int(seconds * RATE)).astype(np.int16)


def test_a_download_that_is_not_the_pinned_encoder_is_refused(tmp_path, monkeypatch):
    (tmp_path / "model.safetensors").write_bytes(b"something else")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *_, **__: str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="pinned"):
        names.fetch()


def test_an_encoder_that_was_never_fetched_is_missing_and_not_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: huggingface_hub.file_download.try_to_load_from_cache(*a, cache_dir=tmp_path, **k))
    assert fetched() is None


@encoder
def test_unlikely_names_are_not_given(tmp_path):
    size = 512 * len(names.HEARD)
    flat = dict(look=np.zeros(size), new=np.zeros((size, len(NAMES))), before=np.zeros((size, len(NAMES))), bias=np.zeros(len(NAMES)))
    np.savez(tmp_path / "names.npz", **flat)
    got = Namer(tmp_path / "names.npz", ENCODER)(noise(4), 0.5)
    assert got.what == UNSURE and got.sure == pytest.approx(0.1) and set(got.chances) == set(NAMES)
    flat["bias"][NAMES.index("clap")] = 4
    np.savez(tmp_path / "names.npz", **flat)
    assert Namer(tmp_path / "names.npz", ENCODER)(noise(4), 0.5).what == "clap"


def test_only_the_last_four_seconds_count_and_less_will_do():
    long = noise(6)
    assert np.array_equal(spectrum(long), spectrum(long[-4 * RATE :]))
    assert spectrum(long[-RATE:]).shape == spectrum(long).shape
    assert np.array_equal(names.fresh(0.5), np.arange(16) > 10)
    assert names.fresh(0).sum() == 2 and names.fresh(30).all()


@encoder
def test_the_worker_answers_every_question_with_the_two_likeliest_names():
    asked = [(7, 0.5, noise(4)), (8, 1.0, noise(1, seed=1))]
    pipe = b"".join(ASK.pack(n, since, 2 * len(pcm)) + pcm.tobytes() for n, since, pcm in asked)
    done = subprocess.run([sys.executable, "-m", "loopy.sound.names", str(LAYER), str(ENCODER)], input=pipe, stdout=subprocess.PIPE, check=True, timeout=60)
    ready, *answers = map(json.loads, done.stdout.splitlines())
    assert ready == {"ready": True} and [a["n"] for a in answers] == [7, 8]
    name = Namer(LAYER, ENCODER)
    for (_, since, pcm), answer in zip(asked, answers, strict=True):
        chances = name(pcm, since).chances
        assert [k for k, _ in answer["what"]] == sorted(chances, key=chances.get, reverse=True)[:2]
        assert answer["what"][0][1] == pytest.approx(max(chances.values()), abs=2e-3)
