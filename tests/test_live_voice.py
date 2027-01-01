"""Whose voice she has: Marin as ever, another of GPT-Live's own, or one designed for her that lies on this computer."""
import json

import numpy as np
import pytest

from loopy.providers.gpt_live import GPTConfig
from loopy.providers.gpt_media import playback_pcm
from loopy.providers.live_voice import LiveVoice, chosen
from loopy.runtime.arguments import parser


def test_marin_stays_as_she_was(tmp_path):
    marin = chosen("marin", tmp_path)
    assert marin == LiveVoice() == GPTConfig().voice and marin.asked == "marin" and not marin.sound and marin.gain_db == 0
    assert marin.is_it("marin") and not marin.is_it("willow") and not marin.is_it({"id": "voice_12345"}) and not marin.is_it(None)
    assert parser().parse_args(["--run"]).voice == "marin"
    samples = np.arange(-32768, 32768, 7, dtype=np.int16)
    assert playback_pcm(samples) == playback_pcm(samples, 0.)


def test_a_designed_voice_is_asked_for_by_its_id_and_played_as_loud_as_marin(tmp_path):
    (tmp_path / "foghorn.json").write_text(json.dumps(dict(id="voice_abc123", prompt="A foghorn\n  with very good manners.", gain_db=-3)))
    horn = chosen("foghorn", tmp_path)
    assert horn.asked == {"id": "voice_abc123"} and horn.sound == "A foghorn with very good manners."
    assert horn.is_it({"id": "voice_abc123", "type": "prompt"}) and not horn.is_it("marin") and not horn.is_it({"id": "voice_other"}) and not horn.is_it(None)
    quiet = np.full(400, 1000, np.int16)
    assert np.frombuffer(playback_pcm(quiet, horn.gain_db), "<i2")[0] == pytest.approx(1000 * 10 ** (5 / 20), abs=1)
    loud = np.abs(np.frombuffer(playback_pcm(np.arange(-32768, 32768, dtype=np.int16), 15.), "<i2").astype(int))
    assert loud.max() <= 29500  # and never clips


@pytest.mark.parametrize("name, text", [("nobody", None), ("../marin", None), ("Marin", None), ("a", "{"), ("b", "[]"), ("c", '{"id": "voice_abc123"}'),
                                        ("d", '{"id": "marin", "prompt": "x"}'), ("e", '{"id": "voice_abc123", "prompt": "x", "gain_db": 40}'),
                                        ("f", '{"id": "voice_abc123", "prompt": "x", "gain_db": NaN}'), ("g", '{"id": "voice_abc123", "prompt": 3}')])
def test_a_voice_that_is_none_is_refused_before_she_should_speak(tmp_path, name, text):
    if text is not None:
        (tmp_path / f"{name}.json").write_text(text)
    with pytest.raises(ValueError):
        chosen(name, tmp_path)
