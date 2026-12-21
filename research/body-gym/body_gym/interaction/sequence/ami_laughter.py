"""Prepare mono laughter labels from AMI's public manual annotations, v1.6.2.

Download only the mixed audio of first project meetings. Exclude the entire
teams used to evaluate the timing network. No transcribed words are exported.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile

if __package__:
    from .make_audio import BASE, MEETINGS
else:
    from make_audio import BASE, MEETINGS

ARCHIVE = (
    "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
)


def fetch(url, dst):
    if not dst.exists():
        tmp = dst.with_suffix(".partial")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--limit-rate",
                "5M",
                "--max-time",
                "240",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
        tmp.replace(dst)
    with dst.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def annotations(z):
    meetings = fromstring(z.read("corpusResources/meetings.xml"))
    excluded = {
        s.get("global_name")
        for m in meetings
        if m.get("observation") in MEETINGS
        for s in m
        if s.tag == "speaker"
    }
    used = {}
    for m in meetings:
        name = m.get("observation")
        if m.get("type") != "scenario" or not name.endswith("a"):
            continue
        speakers = [s for s in m if s.tag == "speaker"]
        if any(s.get("global_name") in excluded for s in speakers):
            continue
        split = {"training": "train", "development": "dev", None: "test"}[
            m.get("seen_type")
        ]
        intervals = []
        for s in speakers:
            agent = s.get("nxt_agent")
            identity = s.get("global_name")
            if not identity or used.setdefault(identity, split) != split:
                raise ValueError("Overlapping AMI speakers")
            track = fromstring(z.read(f"words/{name}.{agent}.words.xml"))
            for word in track:
                if (
                    word.tag == "vocalsound"
                    and word.get("type") == "laugh"
                    and word.get("starttime")
                    and word.get("endtime")
                ):
                    a, b = float(word.get("starttime")), float(word.get("endtime"))
                    if np.isfinite(a + b) and b > a:
                        intervals.append((a, b))
        yield dict(name=name, split=split, intervals=sorted(intervals))


def main(dst):
    dst.mkdir(parents=True, exist_ok=True)
    f = Path(ARCHIVE).name
    archive_hash = fetch(ARCHIVE, Path(f))
    with ZipFile(f) as z:
        entries = list(annotations(z))
    for row in entries:
        name = row["name"]
        fname = f"{name}.Mix-Headset.wav"
        file = dst / fname
        url = f"{BASE}/{name}/audio/{fname}"
        row.update(url=url, sha256=fetch(url, file))
        sr, x = wavfile.read(file, mmap=True)
        if sr != 16000 or x.ndim != 1 or x.dtype != np.int16:
            raise ValueError(fname)
        row["seconds"] = len(x) / 16000
        print(
            name, row["split"], round(len(x) / 16000), len(row["intervals"]), flush=True
        )
    manifest = dict(annotations=ARCHIVE, sha256=archive_hash, meetings=entries)
    (dst / "ami-laughter.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dst", type=Path)
    main(p.parse_args().dst)
