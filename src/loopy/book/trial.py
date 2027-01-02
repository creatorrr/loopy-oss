"""Gemini Live 1 only reads her book. It works on a private copy, which is gone when the app ends."""

import hashlib
import logging
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from loopy.book.store import Refused, Store

LOG = logging.getLogger("loopy.book")


class RecallOnly(Store):
    """Keep even a misplaced operation from calling a mutating remote tool."""

    async def _call(self, name, wait, **asked):
        if name not in {"checkin", "recall"}:
            raise Refused("her book is only read")
        return await super()._call(name, wait, **asked)


def simulated_folders(args):
    """Never let a made-up visitor inherit the installed book or search index."""
    from loopy.book.shelf import place
    from loopy.history import place as history

    folders = [("memory", args.memory_folder)]
    if args.history == "on":
        folders.append(("history", args.history_folder))
    originals = place().resolve(), history().resolve()
    for name, path in folders:
        if path is None or any(path.resolve().is_relative_to(root) for root in originals):
            raise ValueError(f"Gemini Live 1 in the simulator needs a --{name}-folder of its own, and not the one of the robot")


def _copy(source, target):
    """Copy regular files independently. Never follow or reproduce a link to a live store."""
    if source.is_symlink():
        raise ValueError("there is a link in what she remembers")
    if source.is_dir():
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        for child in source.iterdir():
            _copy(child, target / child.name)
    elif source.is_file():
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        copyfile(source, target)
        target.chmod(0o600)


def _fingerprint(*roots):
    """Only what she knows, without the models. Never log names, contents or digests."""
    state = {}

    def visit(path):
        if path.is_symlink():
            raise ValueError("there is a link in what she remembers")
        if path.is_file():
            with path.open("rb") as source:
                state[path] = hashlib.file_digest(source, "sha256").digest()
        elif path.is_dir():
            for child in path.iterdir():
                visit(child)

    for root in roots:
        visit(root)
    return state


@contextmanager
def snapshot(args):
    """Before opening any shelf, worker or camera. The app may forget within this session, and all of hers on the disk stays as it was.

    What isn't there is not copied, and the app says so in the same words as with the other voice.
    """
    from argparse import Namespace

    from loopy.book.shelf import place
    from loopy.history import place as history
    from loopy.perception import home, room

    with TemporaryDirectory(prefix="loopy-read-") as private:
        root = Path(private)
        trial = Namespace(**vars(args))
        trial.memory_folder = root / "book"
        source = args.memory_folder or place()
        if source.is_symlink() or source.exists() and not source.is_dir():
            raise ValueError("her book has to be a folder and no link to one")
        archive = args.history_folder or history()
        room_source = args.room_file or room.private_place()
        places = args.places_folder or home.private_place()

        def originals():
            # Exclude the immutable history runtime and ONNX model weights.
            data = [source, room_source]
            if args.history == "on":
                if archive.is_symlink() or archive.exists() and not archive.is_dir():
                    raise ValueError("the folder of her history has to be a folder and no link to one")
                data.extend(p for p in (archive.iterdir() if archive.is_dir() else ()) if p.name not in {"lib", "models"})
            if args.places != "off":
                data.append(places)
            return _fingerprint(*data)

        before = originals()
        for page in source.glob("*.json"):
            _copy(page, trial.memory_folder / page.name)
        if args.album == "on":
            _copy(source / "album", trial.memory_folder / "album")
        trial.history_folder = root / "history" if archive.is_dir() else archive  # which the app names if it isn't there
        if args.history == "on":
            # The history server runs tidy even on reads, so it needs its own database.
            _copy(archive, trial.history_folder)
        trial.room_file = root / "room.npz"
        _copy(room_source, trial.room_file)
        trial.places_folder = root / "places"
        if args.places != "off":
            _copy(places, trial.places_folder)
        trial.coordination_database = root / "state.sqlite"
        trial.coordination_promote = [k for k in args.coordination_promote if k not in {"memory", "autonomy"}]
        trial.memstore = False
        try:
            yield trial
        finally:
            if originals() != before:
                LOG.error("Her book or something beside it was changed meanwhile. Look whether a night or another app was still at work on it")
                raise RuntimeError("Her book or something beside it was changed during a talk that only reads it")
            LOG.info("Her book was only read, and nothing in it has changed")
