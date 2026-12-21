"""Synchronize trailing-window teacher scores, light detectors, and ambiguous timestamps.

Build AMI feature arrays only. The reserved transfer meetings have different
speakers from the three laughter splits. They share teams with the *timing*
transfer experiment and must never be used for threshold or fit selection.
"""

import argparse
import json
from pathlib import Path
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

import numpy as np
import torch
from scipy.io import wavfile

if __package__:
    from .ami_laughter import ARCHIVE, BASE, fetch
    from .embed import level
    from .fit_laugh import files
    from .laugh import HISTORY, Laugh, mel
    from .yam import SAMPLES, Yam
    from .yam_readout import get_prob
    from .zen import probabilities, session
else:
    from ami_laughter import ARCHIVE, BASE, fetch
    from embed import level
    from fit_laugh import files
    from laugh import HISTORY, Laugh, mel
    from yam import SAMPLES, Yam
    from yam_readout import get_prob
    from zen import probabilities, session

TRANSFER = ("ES2004b", "ES2008b", "IS1002c", "IS1005b", "TS3004b", "TS3007b")
STEP = 3840


def rows(root):
    base = files(root)
    with ZipFile(Path(ARCHIVE).name) as z:
        meetings = {
            m.get("observation"): m
            for m in fromstring(z.read("corpusResources/meetings.xml"))
        }
        people = {
            s.get("global_name")
            for r in base
            for s in meetings[r["name"]]
            if s.tag == "speaker"
        }
        for r in base + [dict(name=n, split="transfer") for n in TRANSFER]:
            name = r["name"]
            transfer = r["split"] == "transfer"
            intervals = []
            points = []
            for s in meetings[name]:
                if s.tag != "speaker":
                    continue
                if transfer and s.get("global_name") in people:
                    raise ValueError("Shared speaker")
                agent = s.get("nxt_agent")
                for w in fromstring(z.read(f"words/{name}.{agent}.words.xml")):
                    if w.tag != "vocalsound" or w.get("type") != "laugh":
                        continue
                    if w.get("starttime") and w.get("endtime"):
                        a, b = float(w.get("starttime")), float(w.get("endtime"))
                        if b > a:
                            intervals.append([a, b])
                        elif b == a:
                            points.append(a)
            if transfer:
                file = f"{name}.Mix-Headset.wav"
                r.update(url=f"{BASE}/{name}/audio/{file}", intervals=sorted(intervals))
            if sorted(intervals) != r["intervals"]:
                raise ValueError("Annotation mismatch")
            r["points"] = sorted(points)
            yield r


def past(w, n):
    return np.lib.stride_tricks.sliding_window_view(np.pad(w, (n - STEP, 0)), n)[::STEP]


@torch.inference_mode()
def run(args):
    root = args.root
    out = args.out
    table = list(rows(root))
    dest = out / "evidence"
    dest.mkdir(exist_ok=True)
    if args.rank == 0:
        (dest / "catalog.json").write_text(json.dumps(table, indent=2))
    net = Laugh.load(out / "laugh/selected.pt").cuda()
    yam = Yam.load(out / "yam/yam.pt").cuda().to(memory_format=torch.channels_last)
    probes = torch.load(out / "yam/probes.pt", map_location="cuda", weights_only=True)
    teacher = session(out / "zen", gpu=True)
    for r in table[args.rank :: args.jobs]:
        name = r["name"]
        folder = dest / (name + ".npz")
        if folder.exists():
            continue
        file = root / Path(r["url"]).name
        digest = fetch(r["url"], file)
        if digest != r.get("sha256", digest):
            raise ValueError("Changed audio")
        fs, w = wavfile.read(file)
        assert fs == 16000 and w.ndim == 1
        x = w.astype(np.float32) / 32768
        t = np.arange(STEP, len(w) + 1, STEP) / fs
        indices = torch.arange(11, 12 * len(t), 12, device="cuda")
        if r["split"] == "transfer":
            step = 320 * 4096
            features = np.concatenate(
                [
                    mel(x[max(0, i - 320) : i + step])[int(i > 0) :]
                    for i in range(0, len(x), step)
                ]
            )
        else:
            features = np.load(root / (name + ".npz"))["x"]
        arr = torch.from_numpy(features).cuda()
        arr = torch.nn.functional.pad(
            arr, (0, 0, HISTORY - 1, 0), value=float((np.log(1e-8) + 7) / 4)
        )
        logits = torch.cat(
            [
                net(arr[j[:, None] + torch.arange(HISTORY, device="cuda")])[:, -1]
                for j in indices.split(256)
            ]
        )
        values = [logits.sigmoid().cpu().numpy()[:, None]]
        clips = past(x, SAMPLES)
        small = []
        for i in range(0, len(t), 256):
            p, h = yam(level(torch.from_numpy(clips[i : i + 256].copy()).cuda()))
            fitted = get_prob(
                torch.cat((p[:, :22], h), 1), "logistic", probes["0.0002"]
            )
            small.append(torch.stack((p[:, 13], fitted), 1).cpu().numpy())
        values.append(np.vstack(small))
        for n in [10, 24]:
            clips = past(x, 2560 * n)
            p = np.vstack(
                [
                    probabilities(teacher, clips[j : j + 96], n)
                    for j in range(0, len(t), 96)
                ]
            )
            values.append(p[:, -6:])
        power = (x[: len(t) * STEP].reshape(-1, STEP) ** 2).mean(1) ** 0.5
        values.append(power[:, None])
        z = np.column_stack(values)
        if not np.isfinite(z).all():
            raise ValueError("invalid scores")
        np.savez(folder, z=z, t=t, digest=digest)
        print(name, r["split"], len(t), len(r["points"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("rank", type=int)
    p.add_argument("jobs", type=int)
    run(p.parse_args())
