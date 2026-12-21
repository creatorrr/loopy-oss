"""Locate an opening phrase in the already processed speech. No motion state here."""

import re

import torch

if __package__:
    from body_gym.speech_stance import encode_words, stance_features
else:
    from speech_stance import encode_words, stance_features


def opening(obs):
    prior = obs.get("playback_prior_words", "").rstrip()
    if (
        not prior
        or not prior.endswith((".", "!", "?"))
        or re.search(r"[.!?]\s", prior)
        or len(prior.split()) > 12
        or not 1 <= len(obs["playback_words"].split()) <= 5
        or not 0 <= obs.get("playback_phrase_age", 2) <= 1
        or obs.get("playback_previous_gesture")
        or obs.get("playback_gesture_done")
        or obs.get("playback_words_tail")
        or obs.get("system2_directed")
    ):
        return None
    return prior


def locate(tokenizer, observation, words, mask):
    prefix = opening(observation)
    if not prefix or tokenizer is None or not words.startswith(prefix):
        return mask, False

    def tokens(text):
        return encode_words(
            tokenizer, [(observation["system"], text)], "cpu", locate_words=True
        )

    full, expected = tokens(words)
    if not torch.equal(expected, mask.cpu()):
        raise ValueError("Inconsistent audible speech mask")
    first, part = tokens(prefix)
    if not part.any():
        return mask, False
    end = int(torch.where(part[0])[0][-1]) + 1
    if not torch.equal(
        full["input_ids"][:, :end], first["input_ids"][:, :end]
    ) or not torch.equal(expected[:, :end], part[:, :end]):
        return mask, False
    focused = mask.clone()
    focused[:, end:] = False
    return focused, True


def features(tokenizer, obs, words, sequence, mask):
    partial, used = locate(tokenizer, obs, words, mask)
    return stance_features(sequence, partial)[:, 1:].flatten(1), used
