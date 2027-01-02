"""Which program answers for a model: today's worker, or one that runs a converted file of the same model on any computer.

    command("lines", python, WORKER, folder)     what starts the worker of a model, here the line reader's. ``WORKER`` is today's
    around()                                     what a worker gets of this process's environment: nobody's keys

``LOOPY_BACKEND`` picks. Without it everything is as on the Mac: PyTorch for the line reader and her own quick decision, MLX for the
look reader and the quick words. "onnx" wants the model's folder to hold it for onnxruntime (not the look reader), and "gguf" for
llama.cpp (not the quick words). "auto" is today's worker on a Mac with Apple silicon, and elsewhere whatever the folder holds, ONNX first. Whoever answers is
asked the same and says the same.
"""

from __future__ import annotations

import logging
import os
import platform
import sys
from pathlib import Path

LOG = logging.getLogger("loopy.backends")
HERE = Path(__file__).parents[1]
TEXT = {name: (f"model.{name}", f"judgment/{name}_worker.py") for name in ("onnx", "gguf")}
OTHERS = {  # for each part the file by which a folder shows that it is there, and who reads it
    "onnx": dict(lines=TEXT["onnx"], decide=TEXT["onnx"], words=("encoder.onnx", "sound/words_onnx.py")),
    "gguf": dict(lines=TEXT["gguf"], decide=TEXT["gguf"], looks=("model.gguf", "judgment/looks_worker.py")),
}


def chosen(part, folder):
    """The name of who answers for ``part``, or None for today's worker, who also steps in where there is nothing converted."""
    want = os.environ.get("LOOPY_BACKEND", "")
    if not want or want == "auto" and sys.platform == "darwin" and platform.machine() == "arm64":
        return None
    if want not in (*OTHERS, "auto"):
        why = f"LOOPY_BACKEND can be auto or {' or '.join(OTHERS)}, and not {want}"
        LOG.error("%s", why)  # the app says only what kind of error ended it
        raise ValueError(why)
    for name in OTHERS if want == "auto" else [want]:
        if part in OTHERS[name] and (Path(folder) / OTHERS[name][part][0]).is_file():
            return name
    LOG.warning("There is nothing converted for the %s in %s. The usual worker tries", part, folder)
    return None


def command(part, python, worker, folder):
    name = chosen(part, folder)
    return [str(python), "-I", "-u", str(HERE / OTHERS[name][part][1] if name else worker), str(folder)]


def around(*more):
    names = ("PATH", "HOME", "LANG", *more)
    if os.name == "nt":  # where a program without these opens no socket and finds no place for what is temporary
        names += "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA"
    return {k: os.environ[k] for k in names if k in os.environ}
