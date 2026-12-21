"""Isolated view of v62 with a new readout. Run staging on the Mac."""

import os
import shutil
import sys
from pathlib import Path


def stage(root, source, name="readout"):
    if name not in (
        "readout",
        "mix",
        "clause",
        "paired",
        "paired-pause",
        "shared",
        "focus",
    ):
        raise ValueError("Unknown experimental overlay")
    folder = Path.home() / "loopy-data/experiments" / root.name / name
    if folder.is_symlink():
        raise ValueError("Expected an isolated experiment folder")
    folder.mkdir(exist_ok=True, parents=True)
    head = folder / "speech-motor"
    if head.is_symlink():
        raise ValueError("Refuse to follow a symlink for mutable weights")
    head.mkdir(exist_ok=True)
    exclude = {
        "sequence-style.npz",
        "sequence-focus.npz",
        "speech-commit.pt",
        "epistemic.npz",
        "positive-delivery.npz",
    }
    top = {"speech-motor"}
    if name in ("clause", "paired", "shared", "focus"):
        top.add("speech-beats.json")
    for here, there, skip in (
        (source, folder, top),
        (source / "speech-motor", head, exclude),
    ):
        for path in here.iterdir():
            if path.name in skip:
                continue
            target = there / path.name
            if not target.is_symlink():
                target.symlink_to(path)
            elif target.resolve() != path.resolve():
                raise ValueError("Source checkpoint mismatch")
    for entry in exclude:
        if (head / entry).is_symlink():
            raise ValueError("Refuse to write through a symlink")
    temporary = head / "speech-commit.tmp"
    if temporary.is_symlink():
        raise ValueError("Refuse to write through a symlink")
    filename = (
        "gate.pt"
        if name.startswith("paired") or name in ("shared", "focus")
        else "speech-commit.pt"
        if name == "readout"
        else "mix.pt"
    )
    shutil.copyfile(root / filename, temporary)
    os.replace(temporary, head / "speech-commit.pt")
    if name == "shared":
        shutil.copyfile(root / "variety" / "speech" / "style.npz", temporary)
        os.replace(temporary, head / "sequence-style.npz")
    if name == "focus":
        shutil.copyfile(root / "variety" / "focus" / "style.npz", temporary)
        os.replace(temporary, head / "sequence-focus.npz")
    print(folder)


if __name__ == "__main__":
    stage(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        "focus"
        if "--focus" in sys.argv
        else "shared"
        if "--shared" in sys.argv
        else "paired-pause"
        if "--paired-pause" in sys.argv
        else "paired"
        if "--paired" in sys.argv
        else "clause"
        if "--clause" in sys.argv
        else "mix"
        if "--mix" in sys.argv
        else "readout",
    )
