"""Small local sentence embedder: BERT WordPiece in pure Python plus ONNX Runtime on CPU.

No torch, no transformers, no tokenizers wheel: onnxruntime and numpy are
already in the app venv. Model files live under ~/loopy-data/external/models/
(override with LOOPY_EMBED_MODELS) and are fetched once from the Hugging Face
Hub with ``ensure_model``.
"""

from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_ROOT = Path(os.environ.get("LOOPY_EMBED_MODELS", "~/loopy-data/external/models")).expanduser()


@dataclass(frozen=True)
class ModelInfo:
    repo: str
    pooling: str            # "cls" or "mean"
    max_len: int
    query_prefix: str = ""
    onnx: str = "onnx/model.onnx"
    license: str = ""


MODELS = {
    # MIT. 33M params, 12 layers, 384-d, CLS pooling. Query instruction per the model card.
    "bge-small-en-v1.5": ModelInfo("BAAI/bge-small-en-v1.5", "cls", 512,
                                   "Represent this sentence for searching relevant passages: ", license="MIT"),
    # Apache-2.0. 22M params, 6 layers, 384-d, mean pooling, trained max 256 tokens.
    "all-MiniLM-L6-v2": ModelInfo("sentence-transformers/all-MiniLM-L6-v2", "mean", 256, license="Apache-2.0"),
    "all-MiniLM-L6-v2-q8": ModelInfo("sentence-transformers/all-MiniLM-L6-v2", "mean", 256,
                                     onnx="onnx/model_quint8_avx2.onnx", license="Apache-2.0"),
}
DEFAULT_MODEL = "bge-small-en-v1.5"


def model_dir(name: str, root: Path = MODEL_ROOT) -> Path:
    return Path(root) / name.removesuffix("-q8")


def ensure_model(name: str, root: Path = MODEL_ROOT) -> Path:
    """Download vocab and ONNX weights once (network only when missing)."""
    info = MODELS[name]
    out = model_dir(name, root)
    missing = [f for f in ("vocab.txt", info.onnx) if not (out / f).exists()]
    if missing:
        from huggingface_hub import hf_hub_download

        for filename in missing:
            hf_hub_download(info.repo, filename, local_dir=out)
    return out


# --------------------------------------------------------------------------- tokenizer


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF
            or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


class WordPiece:
    """bert-base-uncased tokenization (BasicTokenizer + greedy WordPiece)."""

    def __init__(self, vocab_path: Path, *, lower: bool = True, max_chars: int = 100):
        with open(vocab_path, encoding="utf-8") as fh:
            self.vocab = {line.rstrip("\n"): i for i, line in enumerate(fh)}
        self.lower = lower
        self.max_chars = max_chars
        self.cls, self.sep, self.unk = self.vocab["[CLS]"], self.vocab["[SEP]"], self.vocab["[UNK]"]
        self._cache: dict[str, list[int]] = {}

    def _clean(self, text: str) -> str:
        out = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD:
                continue
            cat = unicodedata.category(ch)
            if ch in "\t\n\r" or cat == "Zs":
                out.append(" ")
            elif cat in ("Cc", "Cf"):
                continue
            elif _is_cjk(cp):
                out.append(f" {ch} ")
            else:
                out.append(ch)
        return "".join(out)

    def basic(self, text: str) -> list[str]:
        words = []
        for token in self._clean(text).split():
            if self.lower:
                token = token.lower()
                token = "".join(c for c in unicodedata.normalize("NFD", token)
                                if unicodedata.category(c) != "Mn")
            current = []
            for ch in token:
                if _is_punctuation(ch):
                    if current:
                        words.append("".join(current))
                        current = []
                    words.append(ch)
                else:
                    current.append(ch)
            if current:
                words.append("".join(current))
        return words

    def wordpiece(self, word: str) -> list[int]:
        hit = self._cache.get(word)
        if hit is not None:
            return hit
        if len(word) > self.max_chars:
            return [self.unk]
        ids, start = [], 0
        while start < len(word):
            end, cur = len(word), None
            while start < end:
                piece = word[start:end] if start == 0 else "##" + word[start:end]
                if piece in self.vocab:
                    cur = self.vocab[piece]
                    break
                end -= 1
            if cur is None:
                ids = [self.unk]
                break
            ids.append(cur)
            start = end
        self._cache[word] = ids
        return ids

    def encode(self, text: str, max_len: int = 512) -> list[int]:
        ids = [i for word in self.basic(text) for i in self.wordpiece(word)]
        return [self.cls, *ids[:max_len - 2], self.sep]


# --------------------------------------------------------------------------- encoder


class Embedder:
    """Normalized sentence vectors from a BERT-family ONNX export."""

    def __init__(self, name: str = DEFAULT_MODEL, *, root: Path = MODEL_ROOT, threads: int | None = None):
        import onnxruntime as ort

        self.name, self.info = name, MODELS[name]
        folder = ensure_model(name, root)
        self.tokenizer = WordPiece(folder / "vocab.txt")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(folder / self.info.onnx), opts,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.dim = int(self.session.get_outputs()[0].shape[-1])

    def encode(self, texts: list[str] | str, *, query: bool = False, batch: int = 64) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        prefix = self.info.query_prefix if query else ""
        out = []
        # Length-sorted batches keep padding small; results are restored to input order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for b in range(0, len(order), batch):
            chunk = order[b:b + batch]
            ids = [self.tokenizer.encode(prefix + texts[i], self.info.max_len) for i in chunk]
            width = max(len(x) for x in ids)
            input_ids = np.zeros((len(ids), width), dtype=np.int64)
            mask = np.zeros_like(input_ids)
            for r, row in enumerate(ids):
                input_ids[r, :len(row)] = row
                mask[r, :len(row)] = 1
            feed = {"input_ids": input_ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(input_ids)
            hidden = self.session.run(None, feed)[0]
            if self.info.pooling == "cls":
                vec = hidden[:, 0]
            else:
                m = mask[:, :, None].astype(hidden.dtype)
                vec = (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)
            vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
            out.append((chunk, vec.astype(np.float32)))
        result = np.empty((len(texts), self.dim), dtype=np.float32)
        for chunk, vec in out:
            result[chunk] = vec
        return result
