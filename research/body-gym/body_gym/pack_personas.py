"""Create a self-contained archive and share byte-identical media across matched episodes."""

import argparse
import json
import os
import subprocess
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def pack(corpus, bakes, voices, candidates, audit, out):
    # Stage on the corpus filesystem so repeated PCM and camera exposures can be hardlinked.
    result = json.loads(audit.read_bytes())
    actual = len(list(corpus.glob("*/*/episode.json")))
    if result["episodes"] != actual or actual != len(
        json.loads((corpus / "design.json").read_bytes())["episodes"]
    ):
        raise ValueError("archive input does not match the audited design")
    with TemporaryDirectory(dir=corpus.parent) as work:
        stage = Path(work)
        unique = {}
        for f in sorted(p for p in corpus.rglob("*") if p.is_file()):
            target = stage / "corpus" / f.relative_to(corpus)
            target.parent.mkdir(parents=True, exist_ok=True)
            origin = (
                unique.setdefault(digest(f), f) if f.suffix in (".png", ".wav") else f
            )
            os.link(origin, target)
        (stage / "audit.json").write_bytes(audit.read_bytes())
        cmd = ["tar", "--sort=name", "--zstd", "-cf"]
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(out.suffix + ".partial")
        cmd += [
            str(partial.absolute()),
            "-C",
            str(stage.absolute()),
            "corpus",
            "audit.json",
        ]
        for path in (bakes, voices, candidates):
            cmd += ["-C", str(path.parent.absolute()), path.name]
        subprocess.run(cmd, check=True)
        partial.replace(out)
    out.with_name(out.name + ".sha256").write_text(f"{digest(out)}  {out.name}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "bakes", "voices", "candidates", "audit", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    pack(**vars(args))
