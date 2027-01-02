"""The two small models that turn words and pictures into vectors, on this computer. What they are given stays here.

    words = Words(folder)          multilingual-e5-small (MIT), 118 MB, 384 numbers, about 2 ms for a line. English and Hindi lie in the same space
    pictures = Pictures(folder)    SigLIP 2 base (Apache 2.0), 380 MB, 768 numbers, about 50 ms for a picture. A picture and what it shows lie near each other
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HUB = "https://huggingface.co/{}/resolve/{}/{}"
SIGLIP, E5, E5_ONNX = (("onnx-community/siglip2-base-patch16-224-ONNX", "dedd1e35000301332db9d8d769b3c0f9d5af72ad"), ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"),
                       ("Xenova/multilingual-e5-small", "761b726dd34fb83930e26aab4e9ac3899aa1fa78"))
FILES = {  # where each comes from, and what it has to be
    "words/model.onnx": (*E5_ONNX, "onnx/model_quantized.onnx", "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
    "words/tokenizer.json": (*E5, "tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
    "pictures/text.onnx": (*SIGLIP, "onnx/text_model_quantized.onnx", "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400"),
    "pictures/vision.onnx": (*SIGLIP, "onnx/vision_model_quantized.onnx", "5f2b401c1a4fc095702a5d45348e17ad46c4f87064085365b43c6e8eaa5c0070"),
    "pictures/tokenizer.json": (*SIGLIP, "tokenizer.json", "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322")}
NEEDS = "duckdb>=2,<3", "tokenizers>=0.22,<2"  # beside what Loopy has anyway, in a folder of their own
SIDE, LONG = 224, 64  # a picture's side, and the tokens that go with one


def _session(file, threads=4):
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads, options.log_severity_level = threads, 3
    options.enable_cpu_mem_arena = False  # it keeps nothing back for a next time, beside a robot that needs the memory more
    return onnxruntime.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])


def _tokens(file):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(file))
    return tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer  # since 1.0 only a compiled one can read


def _unit(vectors):
    return (vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)).astype(np.float32)


class Words:
    def __init__(self, folder):
        folder = Path(folder) / "models/words"
        self.model, self.tokens = _session(folder / "model.onnx"), _tokens(folder / "tokenizer.json")

    def __call__(self, texts, kind="passage"):
        """A question is told apart from what may answer it."""
        out = []
        for start in range(0, len(texts), 32):
            rows = [self.tokens.encode(f"{kind}: {text}").ids[:256] for text in texts[start:start + 32]]
            ids = np.ones((len(rows), max(map(len, rows))), np.int64)  # 1 stands for nothing
            for n, row in enumerate(rows):
                ids[n, :len(row)] = row
            mask = (np.arange(ids.shape[1]) < np.array([[len(row)] for row in rows])).astype(np.int64)
            states = self.model.run(None, dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids)))[0]
            out.append((states * mask[..., None]).sum(1) / mask.sum(1, keepdims=True))
        return _unit(np.concatenate(out)) if out else np.zeros((0, 384), np.float32)


class Pictures:
    """Each half is loaded when it is needed: only a building looks at pictures."""

    def __init__(self, folder):
        self.folder, self.text, self.vision, self.tokens = Path(folder) / "models/pictures", None, None, None

    def like(self, text):
        """Where a picture of this would lie."""
        if self.text is None:
            self.text, self.tokens = _session(self.folder / "text.onnx"), _tokens(self.folder / "tokenizer.json")
        ids = self.tokens.encode(f"a photo of {text}".lower()).ids[:LONG]
        return _unit(self.text.run(["pooler_output"], dict(input_ids=np.array([ids + [0] * (LONG - len(ids))], np.int64)))[0])[0]

    def __call__(self, images):
        if self.vision is None:
            self.vision = _session(self.folder / "vision.onnx", 6)
        out = []
        for start in range(0, len(images), 8):
            pixels = np.stack([np.asarray(image.convert("RGB").resize((SIDE, SIDE), 2), np.float32) for image in images[start:start + 8]])
            out.append(self.vision.run(["pooler_output"], dict(pixel_values=(pixels / 127.5 - 1).transpose(0, 3, 1, 2)))[0])
        return _unit(np.concatenate(out)) if out else np.zeros((0, 768), np.float32)
