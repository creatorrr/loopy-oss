"""Fill the kit's run_manifest.json from the machine actually running the test.

Only facts observed here are written. Anything this code cannot see (camera
rate, network, clock calibration) stays null until the operator supplies it;
a null is honest, a guessed value is not.
"""
from __future__ import annotations

import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .paths import KIT, REPO, repo_imports

# Accepted audio settings, read back from the code where they live. The kit froze a
# 1600 ms reserve; since 2026-09-27 the app takes --playback-reserve-ms (user-selected
# default 800), so the reserve is the app's parser default unless a run overrides it.
BASELINE_SOURCES = {
    "sdk_queue_ms": ("src/loopy/devices/media.py", "PLAYBACK_QUEUE_NS = 3_000_000_000", 3000),
    "admission_cap_ms": ("src/loopy/devices/media.py", "MAX_SCHEDULED_AHEAD_MS = 2500", 2500),
}


def app_audio_defaults() -> dict:
    """The playback reserve and Live end-of-speech silence a run gets unless its flags override them."""
    repo_imports()
    import loopy.runtime.app as loopy_app
    parser = loopy_app.parser()
    reserve, vad = parser.get_default("playback_reserve_ms"), parser.get_default("vad_silence_ms")
    if reserve is None:  # before the flag existed the reserve was hard-coded in run_connected
        text = (REPO / "src/loopy/__main__.py").read_text(encoding="utf-8")
        reserve = 1600 if "playback_lead_ms=1600" in text else None
    return {"playback_reserve_ms": reserve, "vad_silence_ms": vad}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=True,
                              timeout=20).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return None


def working_tree() -> dict:
    """Commit plus a hash of every uncommitted change, so a dirty run is reproducible."""
    commit = (_git("rev-parse", "HEAD") or "").strip() or None
    diff = _git("diff", "HEAD", "--binary") or ""
    untracked = [p for p in (_git("ls-files", "--others", "--exclude-standard") or "").splitlines()
                 if not p.startswith("research/feasibility/runs/")]
    h = hashlib.sha256(diff.encode("utf-8"))
    for name in sorted(untracked):
        h.update(name.encode("utf-8"))
        try:
            h.update(hashlib.sha256((REPO / name).read_bytes()).digest())
        except OSError:
            pass
    dirty = bool(diff) or bool(untracked)
    return {"repo_commit": commit, "working_tree_patch_hash": h.hexdigest() if dirty else None,
            "working_tree_dirty": dirty, "untracked_files": len(untracked)}


def _meminfo_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        return None
    return None


def _gpu() -> list[str]:
    found = []
    for tool, args in (("nvidia-smi", ["--query-gpu=name,memory.total", "--format=csv,noheader"]),
                       ("rocm-smi", ["--showproductname"])):
        if shutil.which(tool):
            try:
                out = subprocess.run([tool, *args], capture_output=True, timeout=10).stdout.decode()
                found += [f"{tool}: {line.strip()}" for line in out.splitlines() if line.strip()][:4]
            except (OSError, subprocess.SubprocessError):
                found.append(f"{tool}: unavailable")
    return found


def host_hardware() -> dict:
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "cpu": cpu or platform.processor() or None, "logical_cpus": os.cpu_count(),
            "memory_gib": _meminfo_gib(), "gpu": _gpu(),
            "wsl": "microsoft" in platform.release().lower()}


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def baseline_configuration() -> dict:
    """The accepted audio settings, checked against the source rather than assumed."""
    defaults = app_audio_defaults()
    found = {"audio_reserve_ms": defaults["playback_reserve_ms"],
             "audio_reserve_ms_verified_in": "loopy.runtime.app.py --playback-reserve-ms default; a run may override it "
                                             "(app-trace records the app args)",
             "live_vad_silence_ms": defaults["vad_silence_ms"]}
    for key, (name, needle, value) in BASELINE_SOURCES.items():
        try:
            present = needle in (REPO / name).read_text(encoding="utf-8")
        except OSError:
            present = False
        found[key] = value if present else None
        found[key + "_verified_in"] = f"{name}: {needle}" if present else f"NOT FOUND in {name}"
    found["motion_envelope"] = "record actual accepted config (tracking speed flag, brake 60 deg/s^2)"
    return found


def build(experiment_id: str, run_id: str, **fields) -> dict:
    """Kit template + observed facts + caller fields. Unknown keys are rejected."""
    manifest = json.loads((KIT / "templates/run_manifest.json").read_text(encoding="utf-8"))
    tree = working_tree()
    manifest.update({
        "status": "IN PROGRESS", "experiment_id": experiment_id, "run_id": run_id,
        "date_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "repo_commit": tree["repo_commit"], "working_tree_patch_hash": tree["working_tree_patch_hash"],
        "host_hardware": host_hardware(),
        "runtime_versions": {"python": sys.version.split()[0], "sdk": _version("reachy-mini"),
                             "local_model_build": None, "openai": _version("openai"),
                             "httpx": _version("httpx"), "numpy": _version("numpy")},
        "baseline_configuration": baseline_configuration(),
        "kit_version_sha256": sha256_file(KIT / "SHA256SUMS"),
        "working_tree": tree,
    })
    unknown = set(fields) - set(manifest) - {"hashes", "operator", "robot", "attended"}
    if unknown:
        raise KeyError(f"unknown manifest fields: {sorted(unknown)}")
    manifest.update(fields)
    return manifest


def write(path: Path, manifest: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def finish(path: Path, status: str, **fields) -> dict:
    """Close a manifest: COMPLETED, FAILED or BLOCKED, with any measured fields."""
    if status not in ("COMPLETED", "FAILED", "BLOCKED", "INCOMPLETE"):
        raise ValueError(status)
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest.update(fields)
    manifest["status"] = status
    manifest["finished_utc"] = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    write(path, manifest)
    return manifest
