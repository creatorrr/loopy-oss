"""The quick decision by a small model of her own, in a process on this computer. Nothing that anybody says leaves the house for it, and it costs nothing.

    decider = OwnDecider(model_folder, python)     then as with ``decide.Decider``: ``ask``, ``answers``, ``up`` and ``status``
    await decider.start()                          does not wait for the model. Until that is there ``up`` is false, and the rules judge alone

A worker that dies or hangs is replaced, as that of the line reader is. No such model is supplied. Without one she says once what is missing, and it stays with the rules.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import time
from pathlib import Path

from loopy.judgment import decide_worker
from loopy.judgment.lines import LineReader
from loopy.providers.decide import normalize
from loopy.runtime import backends

LOG = logging.getLogger("loopy.decide")


def lacking(model, python):
    """What is not there of her small model and of the Python that runs it, in words. A converted one (``runtime.backends``) has other files."""
    folder = Path(model or "nowhere").expanduser()
    try:
        files = {"onnx": ["model.onnx"], "gguf": ["model.gguf", "head.npz"]}.get(backends.chosen("decide", folder), ["model.safetensors"])
    except ValueError as why:  # LOOPY_BACKEND names nobody
        return [str(why)]
    return [f"{name} in {folder}" for name in ("about.json", *files) if not (folder / name).is_file()] + (
        [] if python and shutil.which(Path(python).expanduser()) else [f"the Python {python}"])


class OwnDecider(LineReader):
    NAME = "quick decision"
    READY_S = 120.
    LOOKS_S = 1.  # so often, while nothing is asked, whether the worker is still there
    MANY = 4
    # A smaller lead for her than Gemini needs, see ``decide.FOR_HER``: this one seldom says no to a line of hers. In 5,200 lines by two writers that taught it nothing
    # it let 14 of 100 for others through and not 18, and held back no more of hers
    FOR_HER = .85

    def __init__(self, model, python, *, command=None):
        super().__init__(model, python, command=command or backends.command("decide", python, decide_worker.__file__, model))
        self.lacks = [] if command else lacking(model, python)
        self.asked = self.faults = 0

    async def start(self):
        if self.lacks:
            self.fault = "no model"
            LOG.warning("Her own small model for the quick decision is missing (%s). It is not supplied. The rules judge alone whom a line is for, and a plain look takes as long as without --decide", ", ".join(self.lacks))
            return
        await super().start()

    @property
    def up(self):
        return self.fault is None and bool(self.took)

    def ask(self, key, words, state, questions):
        """Whether the question was taken. Only the newest about a line waits, and the newest line goes first."""
        if self.fault:
            return False
        self.waiting.pop(key, None)
        self.waiting[key] = words, state, questions
        while len(self.waiting) > self.MANY:
            del self.waiting[next(iter(self.waiting))]
        self.more.set()
        return True

    async def _answer(self):
        while not self.waiting:
            self.more.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.more.wait(), self.LOOKS_S)
            if self.process.returncode is not None:  # nobody would know until somebody speaks, and that line would then wait for twenty seconds of loading
                raise EOFError
        key = next(reversed(self.waiting))
        words, state, questions = self.waiting.pop(key)
        self.asked += 1
        hers, began, era = "for_whom" not in questions, time.monotonic(), self.era
        row = await self._reply(dict(id=self.asked, state=state))
        took = time.monotonic() - began
        chances = {}
        for (name, option), p in zip(self.names, row, strict=True):
            if hers == name.startswith("her_"):
                chances.setdefault(name.removeprefix("her_"), {})[option] = p
        answers = normalize(dict(answers={n: dict(type=q["type"], **(dict(noul=chances[n]["yes"]) if q["type"] == "noul" else dict(probabilities=chances[n]))) for n, q in questions.items()}), questions)
        if answers is None:
            raise ValueError("an answer that is not whole")
        self.took.append(took)
        if era == self.era:
            self.found.append((key, words, answers, 1000 * took))

    def forget(self):
        self.faults += self.fault is not None  # it is called when the worker has stopped
        super().forget()

    def status(self):
        return dict(asked=self.asked, faults=self.faults, up=self.up, usd=0., **super().status())
