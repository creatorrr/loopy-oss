"""Warm matched native CPU costs, excluding Gemma, I/O and OS scheduler delays."""

import argparse
import json
import os
import sys
from dataclasses import astuple
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

if sdk := os.environ.get("LOOPY_SDK_PACKAGES"):
    sys.path.append(sdk)

from loopy.motion.reach import WriterCheck

from ..evaluate import label
from ..runtime import rehearse
from .fit_codec import factory
from .motion_check import pilot
from .perform import ACTS, Hearing
from .repertoire import plan
from .spline import checked
from .stream_codec import Aligned, stats


class Codec:
    def __init__(self, root):
        from transformers import MimiModel

        model = MimiModel.from_pretrained(
            str(root / "mimi"), local_files_only=True, attn_implementation="sdpa"
        ).eval()
        self.active = Aligned(model.encoder)
        self.head = factory("context")
        self.head.load_state_dict(
            torch.load(
                root / "gpu/expanded/mimi.pt", map_location="cpu", weights_only=True
            )["model"]
        )
        self.head.eval()


class Encoded:
    """Adapt the raw streaming PCM frontend to emit Mixture input rows."""

    def __init__(self, frontend, codec):
        self.small = frontend
        self.active = codec.active

    def push(self, pcm):
        raw = self.small.push(pcm)
        z = self.active.push(pcm)
        return np.concatenate((raw, np.zeros_like(z), z), -1)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    root = args.root
    trials = list(pilot(root.parent / "loopy-ab-20261221"))
    if len(trials) != 43:
        raise ValueError("Unexpected reference count")
    with np.load(root / "library.npz") as z:
        bank = {k: z[k] for k in z.files}
    rng = np.random.default_rng(731)
    reach = WriterCheck("refined")
    ears = Hearing(root, expanded="distilled" if args.stop else True)
    if args.phrasing and not args.stop:
        raise ValueError("Use --stop for the interruptible gesture benchmark")
    if args.codec:
        adapter = Codec(root)
        ears.front = Encoded(ears.front, adapter)
        ears.net = adapter.head
    samples = []
    for i in range(12 + len(trials) * args.repeats):
        key, pose, action = trials[i % len(trials)]
        intent = label(action)
        if intent not in ACTS:
            raise ValueError(intent)
        x = rng.standard_normal((3840, 2)).astype(np.float32) * np.array(
            [0.0001, 0.03], np.float32
        )
        anchor = np.asarray(astuple(pose))
        result = dict(key=key, intent=intent)
        for tag in rng.permutation(["baseline", "matched", "retarget"]):
            start = perf_counter()
            if tag == "baseline":
                rehearse(action, pose, pose, reach)
                result["baseline"] = (perf_counter() - start) * 1e3
                continue
            if tag == "matched":
                path, packet = rehearse(action, pose, pose, reach)
                if args.stop:
                    from .writer_curve import checked as ranked

                    ranked(
                        path, packet, pose, reach, command=(3,) if args.phrasing else ()
                    )
                else:
                    checked(path, packet, pose, reach, 4.0)
                result["matched"] = (perf_counter() - start) * 1e3
                continue
            for chunk in np.split(x, 12):
                ears.append(chunk)
            ears.update((i + 1) * 0.24)
            sensed = perf_counter()
            proposed, scale = plan(
                bank,
                intent,
                anchor,
                pose,
                pose,
                reach,
                0.95,
                responsive=True,
                stop=args.stop,
                template=action,
                preflight=not args.stop,
                crossing=args.phrasing,
                inflection=args.inflection,
                recovery=args.recovery,
            )
            if proposed is None:
                raise ValueError((intent, scale))
            prepared = perf_counter()
            path, packet = rehearse(proposed, pose, pose, reach)
            approved = perf_counter()
            if args.stop:
                if args.phrasing:
                    from .continuous import checked as bounded
                else:
                    from .brake import checked as bounded

                bounded(path, packet, pose, reach, 4.0, np.tile(anchor, (3, 1)))
            else:
                checked(path, packet, pose, reach, 4.0)
            end = perf_counter()
            result.update(
                retarget=(end - start) * 1e3,
                forecast=(sensed - start) * 1e3,
                prepare=(prepared - sensed) * 1e3,
                arbiter=(approved - prepared) * 1e3,
                shape=(end - approved) * 1e3,
            )
        result["retarget_delta"] = result["retarget"] - result["baseline"]
        result["matched_delta"] = (
            result["matched"] + result["forecast"] - result["baseline"]
        )
        if i >= 12:
            samples.append(result)
    keys = (
        "baseline",
        "retarget",
        "forecast",
        "prepare",
        "arbiter",
        "shape",
        "matched_delta",
        "retarget_delta",
    )
    info = dict(
        n=len(samples),
        threads=args.threads,
        codec=args.codec,
        timing_ms={k: stats([s[k] for s in samples]) for k in keys},
    )
    print(info)
    label_name = "codec" if args.codec else "small"
    if args.stop:
        label_name += "-stop"
    if args.phrasing:
        label_name += "-phrasing"
    if args.inflection:
        label_name += "-inflection"
    if args.recovery:
        label_name += "-recovery"
    (root / f"latency-{label_name}-{args.threads}.json").write_text(
        json.dumps(dict(info, measurements=samples), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--codec", action="store_true")
    p.add_argument("--stop", action="store_true")
    p.add_argument("--phrasing", action="store_true")
    p.add_argument("--inflection", action="store_true")
    p.add_argument("--recovery", action="store_true")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    run(p.parse_args())
