"""Only sound is saved as sound, and word times come from the audio's own frames, in order, for long lines too."""

import io
import struct
import wave

import numpy as np
from body_gym.v70.generate_voices import drop_twins, samples, viterbi


def test_alignment_recovers_known_symbol_times_in_a_long_line():
    rng = np.random.default_rng(0)
    target = [int(v) for v in rng.integers(1, 9, 220)]
    frames, truth = [], []
    for symbol in target:
        frames += [0] * int(rng.integers(1, 4))
        truth.append((len(frames), len(frames) + 1))
        frames += [symbol] * 2
    logp = np.full((len(frames) + 2, 9), np.log(0.01))
    logp[np.arange(len(frames)), frames] = np.log(0.92)
    logp[-2:, 0] = np.log(0.92)
    spans, score = viterbi(logp, target)
    assert [tuple(s) for s in spans] == truth and score > -0.2


def test_a_wav_reply_is_unpacked_and_its_other_chunks_are_not_played():
    tone = (8000 * np.sin(np.arange(4800) / 9)).astype("<i2")
    file = io.BytesIO()
    with wave.open(file, "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(24000)
        f.writeframes(tone.tobytes())
    note = bytes(range(256)) * 30  # providers append provenance data, which is loud noise if played
    raw = file.getvalue() + b"C2PA" + struct.pack("<I", len(note)) + note
    assert np.array_equal(samples(raw), tone / np.float32(32768))
    assert np.array_equal(samples(tone.tobytes()), tone / np.float32(32768))


def test_a_held_out_line_that_repeats_a_training_line_is_set_aside():
    line = lambda text, split, who="room": dict(who=who, text=text, split=split, usable=True)  # noqa: E731
    rows = [line("They'd finally approved our mortgage this morning!", "train"), line("They would finally approved our mortgage this morning!", "dev"),
            line("Could you turn around, please?", "dev"), line("They'd finally approved our mortgage this morning!", "dev", "loopy")]
    assert drop_twins(rows) == 1 and [r["usable"] for r in rows] == [True, False, True, True]
