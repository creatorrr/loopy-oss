"""Private stdin/stdout worker that says what the newest pictures and sounds show. No camera, microphone, robot or network, and no files but its model.

    python -I -u looks_worker.py MODEL_FOLDER

A question is one line of JSON and the bytes it speaks of. ``pictures`` names six, the oldest first, and ``new`` those of them
that follow as RGB of ``size`` (height, width). A picture need not come again until it is among those that are ``gone``. After them come the
room and Loopy's own voice, ``samples`` int16 at 16 kHz each. ``text`` holds a mark for every picture and sound. The answer
is {"p": [..]}: the chance of each kind in the order of ``names`` in the first line it prints. It needs mlx-vlm.
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

IMAGE, AUDIO = "<|image|>", "<|audio|>"
PATCH, POOL, MOST = 16, 3, 70  # pixels, patches along one side of a token, tokens in a picture
KEEP_GB = 1  # what MLX may hold on to between questions


def grid(high, wide):
    """Tokens down and across: as many as fit without changing the shape of the picture much."""
    scale = math.sqrt(MOST / (high * wide))
    return math.floor(scale * high), math.floor(scale * wide)


def patches(picture):
    """One RGB picture as rows of 16 by 16 pixels, 0 to 1, and the place of each, across and down."""
    from PIL import Image

    down, across = (POOL * n for n in grid(*picture.shape[:2]))
    big = np.asarray(Image.fromarray(picture).resize((across * PATCH, down * PATCH), Image.Resampling.BICUBIC), np.float32) / 255
    rows = big.reshape(down, PATCH, across, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(down * across, -1)
    return rows, np.stack(np.meshgrid(np.arange(across), np.arange(down)), -1).reshape(-1, 2)


class Looks:
    def __init__(self, folder):
        import mlx.core as mx
        from mlx_vlm.models.gemma4.audio_feature_extractor import (
            Gemma4AudioFeatureExtractor,
        )
        from mlx_vlm.utils import load_model
        from tokenizers import Tokenizer

        folder = Path(folder)
        self.mx, self.names = mx, json.loads((folder / "reader.json").read_text())["names"]
        self.model, self.tokens = load_model(folder), Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.mel = Gemma4AudioFeatureExtractor()
        with np.load(folder / "heads.npz") as f:
            self.heads = {k: f[k] for k in f.files}
        mx.set_cache_limit(KEEP_GB << 30)
        self.see, self.hear, self.known = mx.compile(self._see), mx.compile(self._hear), {}

    def _see(self, pixels, places):
        """The library's picture encoder for one picture without padding, which can be compiled whole."""
        tower, none = self.model.vision_tower, self.mx.zeros(places.shape[:2], dtype=self.mx.bool_)
        h = tower.patch_embedder.embed_patches(pixels, places, none)
        for layer in tower.encoder.layers:
            h = layer(h, places, None)
        return self.model.embed_vision(tower.pooler(h, places, none, output_length=pixels.shape[1] // POOL**2)[0])

    def _hear(self, mel):
        return self.model.embed_audio(self.model.audio_tower(mel, self.mx.zeros(mel.shape[:2], dtype=self.mx.bool_))[0])

    def __call__(self, pictures, new, sounds, text):
        """Chances from pictures by name, with {name: RGB} of those not shown before, two sounds from -1 to 1, and the text."""
        mx, model = self.mx, self.model
        for name, picture in new.items():
            pixels, places = (mx.array(x[None]) for x in patches(picture))
            self.known[name] = self.see(pixels.astype(mx.bfloat16), places)
        seen = mx.concatenate([self.known[name] for name in pictures], 1)
        heard = self.hear(mx.array(np.stack(self.mel(list(sounds))["input_features"])).astype(mx.bfloat16))
        ids = self._ids(text, seen.shape[1] // len(pictures), heard.shape[1])
        config, language = model.config, model.language_model
        image, audio = ids == config.image_token_id, ids == config.audio_token_id
        h = language.embed_tokens(mx.array(np.where(image | audio, 0, ids))[None]) * config.text_config.hidden_size**0.5
        for where, more in ((image, seen), (audio, heard)):
            h[0, mx.array(np.flatnonzero(where))] = more.reshape(-1, h.shape[-1]).astype(h.dtype)
        h = np.array(language(h, mx.ones((1, len(ids)), mx.int32))[0].astype(mx.float32))
        return self._chances(np.concatenate([_level(h[part].mean(0)) for part in (image | True, image, audio, ~image & ~audio)]))

    def _ids(self, text, a_picture, a_sound):
        for mark, n in ((IMAGE, a_picture), (AUDIO, a_sound)):  # as the model's own processor writes them: <|image> .. <image|>
            text = text.replace(mark, f"<|{mark[2:-2]}>{mark * n}<{mark[2:-2]}|>")
        return np.array(self.tokens.encode(text).ids)

    def _chances(self, state):
        w = self.heads
        now = w["now.weight"] @ np.tanh(w["squeeze.weight"] @ state + w["squeeze.bias"]) + w["now.bias"]
        return 1 / (1 + np.exp(-now))


def _level(x):
    return (x - x.mean()) / np.sqrt(x.var() + 1e-5)


def main():
    pipe, size, samples = sys.stdin.buffer, (180, 320), 64000
    read, quiet = Looks(sys.argv[1]), [np.zeros(samples, np.float32)] * 2
    for _ in range(3):  # the first passes are slow
        read([""] * 6, {"": np.zeros((*size, 3), np.uint8)}, quiet, 6 * IMAGE + 2 * AUDIO)
    print(json.dumps({"names": read.names}), flush=True)
    for line in pipe:
        ask = json.loads(line)
        for name in ask["gone"]:
            read.known.pop(name, None)
        new = {name: np.frombuffer(pipe.read(3 * math.prod(ask["size"])), np.uint8).reshape(*ask["size"], 3) for name in ask["new"]}
        sounds = [np.frombuffer(pipe.read(2 * ask["samples"]), "<i2").astype(np.float32) / 32768 for _ in range(2)]
        print(json.dumps({"p": [round(float(p), 4) for p in read(ask["pictures"], new, sounds, ask["text"])]}), flush=True)


if __name__ == "__main__":
    main()
