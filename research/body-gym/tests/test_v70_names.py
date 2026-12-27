"""A sound's name comes from the audio alone, is given only when it is likely, and no clip, author or sealed sound leaks into its score."""

import numpy as np
import pytest
from body_gym.v70 import names, soundscape
from body_gym.v70.contract import RATE
from body_gym.v70.soundscape import Library, Placed, mix

from loopy.sound.names import (
    LAYER,
    NAMES,
    PLACES,
    Encoder,
    Namer,
    _softmax,
    _tensors,
    fetched,
    fresh,
    spectrum,
)

ENCODER = fetched()
encoder = pytest.mark.skipif(ENCODER is None, reason="run python -m loopy.sound.names fetch")
packed = pytest.mark.skipif(not (soundscape.HOME / "catalog.json").exists(), reason="sound catalog is not installed")


@pytest.fixture(scope="module")
def library():
    return Library()


def noise(seconds, seed=0, level=2000):
    return np.random.default_rng(seed).normal(0, level, int(seconds * RATE)).astype(np.int16)


@encoder
def test_the_encoder_is_whispers():
    transformers, torch = pytest.importorskip("transformers"), pytest.importorskip("torch")
    config = transformers.WhisperConfig(vocab_size=51864, d_model=512, encoder_layers=6, encoder_attention_heads=8, encoder_ffn_dim=2048, max_source_positions=PLACES)
    theirs = transformers.models.whisper.modeling_whisper.WhisperEncoder(config).eval()
    w = {k: torch.from_numpy(v) for k, v in _tensors(ENCODER).items()}
    w["embed_positions.weight"] = w["embed_positions.weight"][:PLACES]
    theirs.load_state_dict(w)
    mel = spectrum(noise(4))
    with torch.no_grad():
        want = theirs(torch.from_numpy(mel.T[None]), output_hidden_states=True).hidden_states
    for ours, layer in zip(Encoder(ENCODER).states(mel), want[1:-1], strict=False):  # they report the last one after a further norm
        assert np.abs(ours - layer[0].numpy()).mean() < 0.01  # they use the exact gelu


@encoder
def test_naming_without_torch_gives_the_scores_of_the_trained_network(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = names.network(Encoder(ENCODER)).eval()
    with torch.no_grad():
        for p in [*net.up.values(), net.look, net.new.weight, net.before.weight]:
            p.normal_(0, 0.02)
        net.even.running_mean.normal_(0, 0.3)
        net.even.running_var.uniform_(0.5, 2)
        net.heat.fill_(1.7)
    np.savez(tmp_path / "names.npz", **net.export())
    mel, since = spectrum(noise(4)), 0.7
    want = names.answers(net, mel[None], fresh(since)[None], np.arange(1))[0]
    np.testing.assert_allclose(Namer(tmp_path / "names.npz", ENCODER).scores(mel, since), want, atol=1e-2)


@packed
def test_every_catalogued_sound_has_a_name_and_no_sealed_or_dev_sound_trains(library):
    assert {names.name_of(r["kind"], r["family"]) for r in library.rows.values()} == set(NAMES)
    split = {f"fsd/{i}": r["split"] for i, r in library.rows.items()}
    for part in ("train", "dev"):
        used = [c for c in names.clips(library, part) if c["asset"]]
        assert {split.get(c["asset"], part) for c in used} == {part}
        assert all(library.songs[a[5:]]["generated"] for a in names.songs(library, part) if a.startswith("song/") and part == "train")


@packed
def test_nobody_is_on_both_sides_of_a_fold(library):
    rows = [c for c in names.clips(library, "train")]
    y = np.array([NAMES.index(c["name"]) for c in rows])
    for by, key in (("author", "author"), ("kind", "kind")):
        fold = names.folds(rows, y, by)
        seen = {}
        for r, f in zip(rows, fold, strict=True):
            if by == "author" or r["name"] == "odd":
                assert seen.setdefault(r[key], f) == f
        assert all(len(set(fold[y == NAMES.index(n)])) == 5 for n in ("laugh", "clap", "bang", "odd"))


@packed
def test_a_scene_is_the_same_each_time_and_starts_its_sound_on_time(library):
    clip = next(c for c in names.clips(library, "dev") if c["name"] == "laugh")
    a, row, _ = names.play((clip, 0), "dev")
    b, _, _ = names.play((clip, 0), "dev")
    assert np.array_equal(a.room, b.room) and row["name"] == "laugh"
    start = round(names.BEGIN * 50)
    assert a.levels[-1, : start - 1].max() == 0 and a.levels[-1, start : start + 10].max() > 0


def test_heat_makes_wild_chances_believable():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 4000)
    honest = rng.normal(0, 1, (4000, 10)) + 2.0 * np.eye(10)[y]
    wild = 2 * honest * 2.0
    before, after = _softmax(wild), _softmax(wild * names.heat(wild, y))
    assert names.off_by(after, y) < 0.03 < names.off_by(before, y)


@encoder
@packed
def test_dev_laughs_are_laughter_and_talk_is_not(library):
    namer = Namer(LAYER, ENCODER)
    laughs = [c for c in names.clips(library, "dev") if c["name"] == "laugh"]
    found = 0
    for i, clip in enumerate(laughs):
        room = mix([Placed(4.0, library.load(clip["asset"]), 30.0)], 5.2, room=f"r{i}", seed=i).room
        found += namer(room[: 5 * RATE], 1.0).what == "laugh"
    assert found >= 9
    lines = [r["id"] + ".wav" for r in library.voiced.values() if r["split"] == "dev" and r["who"] == "room" and r["usable"]][:24]
    said = []
    for i, line in enumerate(lines):
        room = mix([Placed(4.0, library.load(line), -20.0, speech=True)], 5.2, room=f"t{i}", seed=i).room
        said += [namer(room[: int((4 + age) * RATE)], age).what for age in names.AGES]
    assert "laugh" not in said and said.count("speech") > 40
