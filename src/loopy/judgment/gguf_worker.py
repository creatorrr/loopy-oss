"""The line reader or her own quick decision from GGUF files, in llama.cpp, for a graphics card of any maker. It is asked and answers as ``onnx_worker`` is and does.

    python -I -u gguf_worker.py MODEL_FOLDER [cpu]

``model.gguf`` is the encoder, which says something of every word, and ``head.npz`` what stands on it, which numpy works out. llama.cpp is
the one of ``looks_worker``, in the same place. It needs tokenizers and numpy as well.
"""

import atexit
import ctypes
import math
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import decide_worker
import looks_worker
import numpy as np
import onnx_worker


def softmax(x, axis=-1):
    x = np.exp(x - x.max(axis, keepdims=True))
    return x / x.sum(axis, keepdims=True)


def level(x, weight, bias=0.):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * weight + bias


class Encoder(onnx_worker.Words):
    def __init__(self, folder):
        super().__init__(folder)
        folder, L = Path(folder), looks_worker
        with np.load(folder / "head.npz") as f:
            self.head = {k: f[k] for k in f.files}
        self.llama, _, card = L.llama(folder / "llama.cpp" if (folder / "llama.cpp").is_dir() else L.SHARED.expanduser())
        card = card and "cpu" not in sys.argv[2:]
        how, none = self.llama.llama_model_default_params(), (ctypes.c_void_p * 1)()
        if not card:
            how.gpu_layers, how.devices = 0, ctypes.addressof(none)
        self.model = L.LooksAnywhere._there(self.llama.llama_model_load_from_file(os.fsencode(folder / "model.gguf"), how))
        how = self.llama.llama_context_default_params()
        how.n_ctx = how.n_batch = how.n_ubatch = onnx_worker.KEPT
        how.n_seq_max, how.pooling, how.embeddings, how.threads, how.threads_batch, how.flash = 1, 0, True, self.threads, self.threads, -1 if card else 0
        self.context = L.LooksAnywhere._there(self.llama.llama_init_from_model(self.model, how))
        self.batch, self.wide = self.llama.llama_batch_ext_init(self.context), self.llama.llama_model_n_embd_out(self.model)
        self.device = "gguf " + ("card" if card else "cpu")
        atexit.register(self.close)

    def close(self):
        """Some drivers fall over if the program ends before this."""
        self.llama.llama_batch_ext_free(self.batch)
        self.llama.llama_free(self.context)
        self.llama.llama_model_free(self.model)

    def states(self, ids):
        """A row of numbers for each token."""
        llama, batch, at = self.llama, self.batch, ctypes.c_int32()
        llama.llama_batch_ext_clear(batch)
        for i, token in enumerate(ids):
            at.value = i
            if llama.llama_batch_ext_add_token(batch, 0, token) != i or not llama.llama_batch_ext_set_pos(batch, i, ctypes.byref(at)) or not llama.llama_batch_ext_set_output_embd(batch, i, True):
                raise RuntimeError("llama.cpp did not take the line")
        if llama.llama_process(self.context, 0, batch):
            raise RuntimeError("llama.cpp could not answer")
        return np.ctypeslib.as_array((ctypes.c_float * (len(ids) * self.wide)).from_address(llama.llama_get_embeddings(self.context))).reshape(len(ids), -1).copy()


class Lines(Encoder):
    def __call__(self, texts):
        out, w = [], self.head
        for text, ids in zip(texts, self.rows(texts), strict=True):
            x = w["head.dense.weight"] @ self.states(ids).mean(0)
            x = level(x * .5 * (1 + np.array([math.erf(v) for v in x / math.sqrt(2)])), w["head.norm.weight"])
            may = np.array([who == text.split(":")[0] for who, _ in self.names])
            out.append(softmax(np.where(may, (w["classifier.weight"] @ x + w["classifier.bias"]) / self.about["heat"], -1e4)).tolist())
        return out


class Decision(Encoder):
    def __call__(self, state, length=0):
        """Each question looks at the words in its own way, and its answer comes from what it saw."""
        h, w, row, at = self.states(self.rows([decide_worker.written(state)])[0]), self.head, [], 0
        each = level(softmax(h @ w["look"].T / math.sqrt(self.wide), 0).T @ h, w["norm.weight"], w["norm.bias"])
        for (name, options), seen in zip(decide_worker.NAMES.items(), each, strict=True):
            mine, at = slice(at, at + len(options)), at + len(options)
            y = (w["out.weight"][mine] @ seen + w["out.bias"][mine]) / self.about.get("heat", {}).get(name, 1.)
            if name == "for_whom":
                y[0] += self.about.get("lean", 0.)
            row += (1 / (1 + np.exp(-y)) if len(options) == 1 else softmax(y)).tolist()
        return row


if __name__ == "__main__":
    onnx_worker.main(Lines, Decision)
