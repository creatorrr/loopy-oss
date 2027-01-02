"""Private stdin/stdout worker that says what the newest pictures and sounds show. No camera, microphone, robot or network, and no files but its model.

    python -I -u looks_worker.py MODEL_FOLDER [cpu]

A question is one line of JSON and the bytes it speaks of. ``pictures`` names six, the oldest first, and ``new`` those of them
that follow as RGB of ``size`` (height, width). A picture need not come again until it is among those that are ``gone``. After them come the
room and Loopy's own voice, ``samples`` int16 at 16 kHz each. ``text`` holds a mark for every picture and sound. The answer
is {"p": [..]}: the chance of each kind in the order of ``names`` in the first line it prints.

A folder with ``model.gguf`` and ``mmproj.gguf`` is read by llama.cpp, on Linux, Windows and Macs, with numpy and Pillow alone. What
the official release ``LLAMA`` of llama.cpp unpacks to is in the folder ``llama.cpp`` beside them, or in ``SHARED``. It takes the
graphics card that this release was built for, or the processor if there is none, or if ``cpu`` is asked for. Any other folder needs
mlx-vlm and a Mac.
"""

import ctypes
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # else numpy keeps every core busy waiting for the small sum at the end

import numpy as np  # noqa: E402

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

IMAGE, AUDIO = "<|image|>", "<|audio|>"
PATCH, POOL, MOST = 16, 3, 70  # pixels, patches along one side of a token, tokens in a picture
KEEP_GB = 1  # what MLX may hold on to between questions
LLAMA, VERSION = "b13837", "1.2."  # its release, and what it calls itself. The structures below are those of this one
SHARED = Path("~/.local/share/loopy/llama.cpp")
LONGEST = 1536  # tokens in a question, of which the pictures and sounds take about 600


def grid(high, wide):
    """Tokens down and across: as many as fit without changing the shape of the picture much."""
    scale = math.sqrt(MOST / (high * wide))
    return math.floor(scale * high), math.floor(scale * wide)


def fitted(picture):
    """One RGB picture as large as the model wants it."""
    from PIL import Image

    down, across = (POOL * PATCH * n for n in grid(*picture.shape[:2]))
    return np.asarray(Image.fromarray(picture).resize((across, down), Image.Resampling.BICUBIC))


def patches(picture):
    """One RGB picture as rows of 16 by 16 pixels, 0 to 1, and the place of each, across and down."""
    big = fitted(picture).astype(np.float32) / 255
    down, across = (n // PATCH for n in big.shape[:2])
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
        return np.array(self.tokens.encode(framed(text, a_picture, a_sound)).ids)

    def _chances(self, state):
        w = self.heads
        now = w["now.weight"] @ np.tanh(w["squeeze.weight"] @ state + w["squeeze.bias"]) + w["now.bias"]
        return 1 / (1 + np.exp(-now))


class _Model(ctypes.Structure):
    _fields_ = [("devices", ctypes.c_void_p), ("overrides", ctypes.c_void_p), ("gpu_layers", ctypes.c_int32), ("split", ctypes.c_int), ("load", ctypes.c_int), ("lazy", ctypes.c_int),
                ("main_gpu", ctypes.c_int32), ("tensor_split", ctypes.c_void_p), ("progress", ctypes.c_void_p), ("progress_data", ctypes.c_void_p), ("kv", ctypes.c_void_p),
                *((name, ctypes.c_bool) for name in ("vocab_only", "check", "extra", "no_host", "no_alloc", "mtp"))]


class _Context(ctypes.Structure):
    _fields_ = [*((name, ctypes.c_uint32) for name in ("n_ctx", "n_batch", "n_ubatch", "n_seq_max", "n_rs_seq", "n_outputs_max", "n_outputs_max_per_seq")),
                *((name, ctypes.c_int32) for name in ("threads", "threads_batch", "kind", "rope", "pooling", "attention", "flash")),
                *((name, ctypes.c_float) for name in ("rope_base", "rope_scale", "yarn_ext", "yarn_attn", "yarn_fast", "yarn_slow")), ("yarn_ctx", ctypes.c_uint32),
                ("eval", ctypes.c_void_p), ("eval_data", ctypes.c_void_p), ("type_k", ctypes.c_int), ("type_v", ctypes.c_int), ("type_act", ctypes.c_int),
                ("moe_cache", ctypes.c_size_t), ("moe_share", ctypes.c_float), ("moe_host", ctypes.c_size_t), ("kv_dir", ctypes.c_char_p), ("abort", ctypes.c_void_p), ("abort_data", ctypes.c_void_p),
                *((name, ctypes.c_bool) for name in ("embeddings", "offload_kqv", "no_perf", "op_offload", "swa_full", "kv_unified")),
                ("samplers", ctypes.c_void_p), ("n_samplers", ctypes.c_size_t), ("other", ctypes.c_void_p)]


class _Senses(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_bool), ("device", ctypes.c_void_p), ("timings", ctypes.c_bool), ("threads", ctypes.c_int), ("image_marker", ctypes.c_char_p), ("marker", ctypes.c_char_p),
                ("flash", ctypes.c_int), ("warmup", ctypes.c_bool), ("least", ctypes.c_int), ("most", ctypes.c_int), ("eval", ctypes.c_void_p), ("eval_data", ctypes.c_void_p),
                ("batch", ctypes.c_int32), ("progress", ctypes.c_void_p), ("progress_data", ctypes.c_void_p)]


class _Text(ctypes.Structure):
    _fields_ = [("text", ctypes.c_char_p), ("length", ctypes.c_size_t), ("special", ctypes.c_bool), ("parse", ctypes.c_bool)]


class _Row(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("rows", ctypes.c_size_t), ("width", ctypes.c_size_t)]


def llama(folder):
    """The functions of the llama.cpp in ``folder``, of its language and of its picture and sound library, and whether it can use a graphics card."""
    folder, P, N, Z, B = Path(folder).resolve(), ctypes.c_void_p, ctypes.c_int32, ctypes.c_size_t, ctypes.c_bool
    before, after = ("", ".dll") if os.name == "nt" else ("lib", ".dylib" if sys.platform == "darwin" else ".so")
    if os.name == "nt":
        os.add_dll_directory(str(folder))
    lib = {name: ctypes.CDLL(str(folder / f"{before}{name}{after}"), ctypes.RTLD_GLOBAL) for name in ("ggml-base", "ggml", "llama", "mtmd")}
    for where, name, gives, *takes in (  # Windows finds each only in the library that holds it
        ("ggml", "ggml_backend_load_all_from_path", None, ctypes.c_char_p), ("ggml", "ggml_backend_dev_count", Z), ("ggml", "ggml_backend_dev_get", P, Z), ("ggml-base", "ggml_backend_dev_type", ctypes.c_int, P),
        ("llama", "llama_version", ctypes.c_char_p), ("llama", "llama_backend_init", None), ("llama", "llama_model_default_params", _Model), ("llama", "llama_context_default_params", _Context),
        ("llama", "llama_model_load_from_file", P, ctypes.c_char_p, _Model), ("llama", "llama_init_from_model", P, P, _Context), ("llama", "llama_model_get_vocab", P, P), ("llama", "llama_free", None, P), ("llama", "llama_model_free", None, P),
        ("llama", "llama_model_n_embd_inp", N, P), ("llama", "llama_model_n_embd_out", N, P), ("llama", "llama_tokenize", N, P, ctypes.c_char_p, N, P, N, B, B),
        ("llama", "llama_batch_ext_init", P, P), ("llama", "llama_batch_ext_free", None, P), ("llama", "llama_batch_ext_clear", None, P), ("llama", "llama_batch_ext_add_token", N, P, N, N), ("llama", "llama_batch_ext_add_embd", N, P, N, _Row),
        ("llama", "llama_batch_ext_set_pos", B, P, N, P), ("llama", "llama_batch_ext_set_output_embd", B, P, N, B), ("llama", "llama_process", N, P, ctypes.c_int, P), ("llama", "llama_get_embeddings", P, P),
        ("mtmd", "mtmd_context_params_default", _Senses), ("mtmd", "mtmd_init_from_file", P, ctypes.c_char_p, P, _Senses), ("mtmd", "mtmd_free", None, P), ("mtmd", "mtmd_default_marker", ctypes.c_char_p),
        ("mtmd", "mtmd_bitmap_init", P, ctypes.c_uint32, ctypes.c_uint32, P), ("mtmd", "mtmd_bitmap_init_from_audio", P, Z, P), ("mtmd", "mtmd_bitmap_free", None, P),
        ("mtmd", "mtmd_input_chunks_init", P), ("mtmd", "mtmd_input_chunks_size", Z, P), ("mtmd", "mtmd_input_chunks_get", P, P, Z), ("mtmd", "mtmd_input_chunks_free", None, P),
        ("mtmd", "mtmd_input_chunk_get_type", ctypes.c_int, P), ("mtmd", "mtmd_input_chunk_get_n_tokens", Z, P), ("mtmd", "mtmd_tokenize", N, P, P, P, P, Z),
        ("mtmd", "mtmd_encode_chunk", N, P, P), ("mtmd", "mtmd_get_output_embd", P, P)):
        call = getattr(lib[where], name)
        call.restype, call.argtypes = gives, takes
        setattr(lib[where], name, call)
    said = lib["llama"].llama_version().decode()
    if not said.startswith(VERSION):
        raise RuntimeError(f"this is llama.cpp {said}, and the look reader was tried with {LLAMA}")
    lib["ggml"].ggml_backend_load_all_from_path(os.fsencode(folder))
    lib["llama"].llama_backend_init()
    card = any(lib["ggml-base"].ggml_backend_dev_type(lib["ggml"].ggml_backend_dev_get(i)) in (1, 2) for i in range(lib["ggml"].ggml_backend_dev_count()))
    return lib["llama"], lib["mtmd"], card


class LooksAnywhere(Looks):
    """The same from GGUF files, in llama.cpp."""

    def __init__(self, folder, cpu=False, threads=None):
        folder = Path(folder)
        self.names = json.loads((folder / "reader.json").read_text())["names"]
        with np.load(folder / "heads.npz") as f:
            self.heads = {k: f[k] for k in f.files}
        self.llama, self.mtmd, card = llama(folder / "llama.cpp" if (folder / "llama.cpp").is_dir() else SHARED.expanduser())
        cpu = cpu or not card
        threads = threads or max(1, min(8, (os.cpu_count() or 2) // 2))
        how, none = self.llama.llama_model_default_params(), (ctypes.c_void_p * 1)()
        if cpu:
            how.gpu_layers, how.devices = 0, ctypes.addressof(none)
        self.model = self._there(self.llama.llama_model_load_from_file(os.fsencode(folder / "model.gguf"), how))
        how = self.llama.llama_context_default_params()
        how.n_ctx = how.n_batch = how.n_ubatch = LONGEST  # everything is read at once, forward and backward
        how.n_seq_max, how.pooling, how.embeddings, how.threads, how.threads_batch, how.flash = 1, 0, True, threads, threads, 0 if cpu else -1  # flash attention takes a processor three times as long
        self.context = self._there(self.llama.llama_init_from_model(self.model, how))
        how = self.mtmd.mtmd_context_params_default()
        how.gpu, how.threads, how.warmup, how.least, how.most, how.flash = not cpu, threads, False, 1, MOST, 0 if cpu else -1
        self.senses = self._there(self.mtmd.mtmd_init_from_file(os.fsencode(folder / "mmproj.gguf"), self.model, how))
        self.vocab, self.batch = self.llama.llama_model_get_vocab(self.model), self.llama.llama_batch_ext_init(self.context)
        self.wide, self.out, self.mark = self.llama.llama_model_n_embd_inp(self.model), self.llama.llama_model_n_embd_out(self.model), self.mtmd.mtmd_default_marker()
        self.known, (self.image, self.audio) = {}, (self.tokenize(mark, special=False)[0] for mark in (IMAGE, AUDIO))

    def close(self):
        """Some drivers fall over if the program ends before this."""
        self.llama.llama_batch_ext_free(self.batch)
        self.mtmd.mtmd_free(self.senses)
        self.llama.llama_free(self.context)
        self.llama.llama_model_free(self.model)

    @staticmethod
    def _there(pointer):
        if not pointer:
            raise RuntimeError("llama.cpp could not load the look reader")
        return pointer

    def tokenize(self, text, special=True):
        said = text.encode()
        ids = np.zeros(len(said) + 8, np.int32)
        n = self.llama.llama_tokenize(self.vocab, said, len(said), ids.ctypes.data, len(ids), special, True)
        if n < 0:
            raise ValueError("this text cannot be read")
        return ids[:n]

    def _encode(self, bitmap):
        """What the language layers are given for one picture or sound."""
        chunks, marker = self.mtmd.mtmd_input_chunks_init(), _Text(self.mark, len(self.mark), False, True)
        try:
            if self.mtmd.mtmd_tokenize(self.senses, chunks, ctypes.byref(marker), ctypes.byref(ctypes.c_void_p(bitmap)), 1):
                raise ValueError("a picture or sound cannot be read")
            rows = []
            for i in range(self.mtmd.mtmd_input_chunks_size(chunks)):
                chunk = self.mtmd.mtmd_input_chunks_get(chunks, i)
                if self.mtmd.mtmd_input_chunk_get_type(chunk):  # the others are text, which the question brings itself
                    if self.mtmd.mtmd_encode_chunk(self.senses, chunk):
                        raise RuntimeError("llama.cpp could not look or listen")
                    n = self.mtmd.mtmd_input_chunk_get_n_tokens(chunk)
                    rows.append(np.ctypeslib.as_array((ctypes.c_float * (n * self.wide)).from_address(self.mtmd.mtmd_get_output_embd(self.senses))).reshape(n, -1).copy())
            return np.concatenate(rows)
        finally:
            self.mtmd.mtmd_input_chunks_free(chunks)
            self.mtmd.mtmd_bitmap_free(bitmap)

    def see(self, picture):
        big = np.ascontiguousarray(fitted(picture))
        return self._encode(self.mtmd.mtmd_bitmap_init(big.shape[1], big.shape[0], big.ctypes.data))

    def hear(self, sound):
        x = np.ascontiguousarray(sound, np.float32)
        return self._encode(self.mtmd.mtmd_bitmap_init_from_audio(len(x), x.ctypes.data))

    def __call__(self, pictures, new, sounds, text):
        self.known |= {name: self.see(picture) for name, picture in new.items()}
        seen, heard = np.concatenate([self.known[name] for name in pictures]), [self.hear(x) for x in sounds]
        ids = self._ids(text, len(seen) // len(pictures), len(heard[0]))
        return self._chances(self.state(ids, seen, np.concatenate(heard)))

    def _ids(self, text, a_picture, a_sound):
        return self.tokenize(framed(text, a_picture, a_sound))

    def state(self, ids, seen, heard):
        """The four averages of what comes out."""
        if len(ids) > LONGEST:
            raise ValueError(f"a question of {len(ids)} tokens")
        image, audio = ids == self.image, ids == self.audio
        given = np.zeros((len(ids), self.wide), np.float32)
        given[image], given[audio] = seen, heard
        add, embed, place, keep, batch = self.llama.llama_batch_ext_add_token, self.llama.llama_batch_ext_add_embd, self.llama.llama_batch_ext_set_pos, self.llama.llama_batch_ext_set_output_embd, self.batch
        self.llama.llama_batch_ext_clear(batch)
        at, row, stride = ctypes.c_int32(), given.ctypes.data, given.strides[0]
        for i, (token, media) in enumerate(zip(ids.tolist(), (image | audio).tolist(), strict=True)):
            at.value = i
            if (embed(batch, 0, _Row(row + i * stride, 1, self.wide)) if media else add(batch, 0, token)) != i or not place(batch, i, ctypes.byref(at)) or not keep(batch, i, True):
                raise RuntimeError("llama.cpp did not take the question")
        if self.llama.llama_process(self.context, 0, batch):
            raise RuntimeError("llama.cpp could not answer")
        h = np.ctypeslib.as_array((ctypes.c_float * (len(ids) * self.out)).from_address(self.llama.llama_get_embeddings(self.context))).reshape(len(ids), -1)
        return np.concatenate([_level(h[part].mean(0)) for part in (image | True, image, audio, ~image & ~audio)])


def framed(text, a_picture, a_sound):
    """The question as the model's own processor writes it: <|image> .. <image|> around as many marks as the picture has tokens."""
    for mark, n in ((IMAGE, a_picture), (AUDIO, a_sound)):
        text = text.replace(mark, f"<|{mark[2:-2]}>{mark * n}<{mark[2:-2]}|>")
    return text


def _level(x):
    return (x - x.mean()) / np.sqrt(x.var() + 1e-5)


def main():
    pipe, size, samples = sys.stdin.buffer, (180, 320), 64000
    read = LooksAnywhere(sys.argv[1], "cpu" in sys.argv[2:]) if (Path(sys.argv[1]) / "model.gguf").is_file() else Looks(sys.argv[1])
    quiet = [np.zeros(samples, np.float32)] * 2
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
    if isinstance(read, LooksAnywhere):
        read.close()


if __name__ == "__main__":
    main()
