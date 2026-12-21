"""Assemble the v48 timing-only or v50 run 2 release from verified local artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def assemble(parent, output, readout):
    recipe = Path(__file__).resolve().parent
    manifest = json.loads((recipe / "manifest.json").read_text())
    inputs = {
        name: (parent / name, sha) for name, sha in manifest["inherited_sha256"].items()
    }
    if readout is None:
        inputs["slow-tilts.json"] = (
            recipe / "slow-tilts.json",
            inputs["slow-tilts.json"][1],
        )
    else:
        inputs["tilt-language.pt"] = (readout, manifest["readout_sha256"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        for name, (source, expected) in inputs.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            with target.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
        stage.rename(output)
    print(f"Verified {len(inputs)} files in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--v50-readout", type=Path)
    args = parser.parse_args()
    assemble(args.parent, args.output, args.v50_readout)
