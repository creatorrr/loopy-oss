"""The line reader or her own quick decision, from ``model.onnx``, on any computer. It is asked and answers as ``lines_worker`` and ``decide_worker`` are and do.

    python -I -u onnx_worker.py MODEL_FOLDER

A folder with ``reader.json`` is a line reader, one with ``about.json`` the quick decision. It needs onnxruntime, tokenizers and numpy, no
PyTorch. The file holds everything from the numbers of the words to the chances.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))  # which ``-I`` leaves out. Last, so that nothing here stands before a library

import decide_worker
import lines_worker

THREADS = 4  # and never more than half of what there is: her eyes and ears need the rest
LINE, KEPT = 96, decide_worker.LENGTHS[-1]  # tokens. Of a line that is too long the beginning stays, of a talk the end


class Words:
    """What stands beside a model: what it is, and the words as the numbers that it takes."""

    def __init__(self, folder):
        from tokenizers import Tokenizer

        folder = Path(folder)
        self.lines = (folder / "reader.json").is_file()
        self.about = json.loads((folder / ("reader.json" if self.lines else "about.json")).read_text(encoding="utf-8"))
        tok, self.names = Tokenizer.from_file(str(folder / "tokenizer.json")), self.about.get("names")
        self.tok = tok.compile() if hasattr(tok, "compile") else tok  # since 1.0 only a compiled one can read
        self.threads = max(1, min(THREADS, (os.cpu_count() or 2) // 2))

    def rows(self, texts):
        """Cut here and not by the library, whose way of asking for it has changed. The first and the last mark always stay."""
        rows = [self.tok.encode(t).ids for t in texts]
        return [ids[: LINE - 1] + ids[-1:] if self.lines and len(ids) > LINE else ids[:1] + ids[1 - KEPT :] if len(ids) > KEPT else ids for ids in rows]


class Model(Words):
    def __init__(self, folder):
        import onnxruntime as ort

        super().__init__(folder)
        self.pad, how = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))["pad_token_id"], ort.SessionOptions()
        how.intra_op_num_threads, how.log_severity_level = self.threads, 3
        how.add_session_config_entry("session.intra_op.allow_spinning", "0")  # a thread that waits by going round and round takes the time of the others
        self.net = ort.InferenceSession(str(Path(folder) / "model.onnx"), how, providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()])
        self.device = "onnx " + self.net.get_providers()[0].removesuffix("ExecutionProvider").lower()

    def answers(self, texts, length=0, **more):
        rows = self.rows(texts)
        if self.device != "onnx cpu" and not self.lines:  # a graphics card is slow with every length that is new to it, and a processor is not
            length = length or next(n for n in decide_worker.LENGTHS if n >= len(rows[0]))
        x = np.full((len(rows), max(length, *map(len, rows))), self.pad, np.int64)
        for row, ids in zip(x, rows, strict=True):
            row[: len(ids)] = ids
        there = np.arange(x.shape[1]) < np.array([[len(ids)] for ids in rows])
        return self.net.run(None, dict(input_ids=x, attention_mask=there.astype(np.int64), **more))[0].tolist()


class Lines(Model):
    def __call__(self, texts):
        return self.answers(texts, who=np.array([("loopy", "room").index(t.split(":")[0]) for t in texts], np.int64))


class Decision(Model):
    def __call__(self, state, length=0):
        return self.answers([decide_worker.written(state)], length)[0]


def main(lines, decision):
    if (Path(sys.argv[1]) / "reader.json").is_file():
        lines_worker.main(lines)
    else:
        decide_worker.main(decision)


if __name__ == "__main__":
    main(Lines, Decision)
