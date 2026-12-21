"""Manifest-only view of Loopy's sound-emoji library. No audio decode."""

from __future__ import annotations

import json
from pathlib import Path

from loopy.paths import CHECKOUT_ROOT

ABOUT = ("self", "situation", "person")
NEGATIVE = frozenset({"sadness", "disgust", "anger", "fear"})
HERO = frozenset({"womp-womp", "snore", "drumroll"})
BEAT = "beat"


def library_root() -> Path:
    here = CHECKOUT_ROOT
    bundled = here / "library"
    if (bundled / "manifest.json").is_file():
        return bundled
    return here / "research/personality/sound-emoji/library2"


def load_manifest(root: Path | None = None) -> list[dict]:
    path = (root or library_root()) / "manifest.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Sound library manifest is empty: {path}")
    names = [entry["name"] for entry in entries]
    if len(names) != len(set(names)):
        raise ValueError("Sound library manifest has duplicate names")
    return entries


def by_name(manifest: list[dict] | None = None) -> dict[str, dict]:
    return {entry["name"]: entry for entry in (manifest or load_manifest())}


def names(manifest: list[dict] | None = None) -> tuple[str, ...]:
    return tuple(entry["name"] for entry in (manifest or load_manifest()))


def ironic_names(manifest: list[dict] | None = None) -> tuple[str, ...]:
    return tuple(
        entry["name"] for entry in (manifest or load_manifest()) if entry.get("ironic")
    )
