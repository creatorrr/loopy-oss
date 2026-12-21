"""Embedding index and per-episode screening cache for the motion library.

    python research/motion-library/index.py build [--model bge-small-en-v1.5] [--text prompt+idea]
    python research/motion-library/index.py bench [--model ...] [--threads 1 4 0]

Artifacts go to ~/loopy-data/external/motion-library-index/ (override with
LOOPY_MOTION_INDEX), never into git.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import motion_library as ml  # noqa: E402
from embedder import DEFAULT_MODEL, MODELS, Embedder  # noqa: E402

INDEX_ROOT = Path(os.environ.get("LOOPY_MOTION_INDEX", "~/loopy-data/external/motion-library-index")).expanduser()
TEXT_MODES = ("prompt", "prompt+idea", "prompt+idea+motion")
DEFAULT_TEXT = "prompt+idea+motion"
PROFILE_FILE = "profiles.npz"
PROFILE_KEYS = {"peaks", "vels", "end", "lo", "hi", "raw_err", "fit_err", "duration", "fit", "scale", "speed",
                "fade_loss", "near_empty", "material_raw", "fits", "long", "persona", "usable", "motion",
                "ears_retargeted"}


def episode_text(row: dict, mode: str = DEFAULT_TEXT, motion: str = "") -> str:
    """Indexed text: the prompt, optionally the teacher's idea and the kinematic descriptor."""
    if mode not in TEXT_MODES:
        raise ValueError(f"text mode must be one of {TEXT_MODES}")
    parts = [row["prompt"]]
    if mode != "prompt":
        parts.append(row.get("idea") or "")
    if mode == "prompt+idea+motion":
        parts.append(motion)
    return " ".join(p for p in parts if p).strip()


# --------------------------------------------------------------------------- profiles


def compute_profiles(lib: ml.Library) -> dict[str, np.ndarray]:
    n = len(lib)
    out = {k: np.zeros((n, 9)) for k in ("peaks", "vels", "end", "lo", "hi", "raw_err", "fit_err")}
    for k in ("duration", "fit", "scale", "speed", "fade_loss"):
        out[k] = np.zeros(n)
    for k in ("near_empty", "material_raw", "fits", "long", "persona", "usable", "ears_retargeted"):
        out[k] = np.zeros(n, dtype=bool)
    motion = []
    for ep in range(n):
        p = ml.profile_episode(lib.episode(ep), lib.fps)
        motion.append(ml.describe(ml.relative_offsets(lib.episode(ep)), lib.fps))
        for k in ("peaks", "vels", "end"):
            out[k][ep] = [p[k][f] for f in ml.FIELDS]
        out["lo"][ep] = [p["ranges"][f][0] for f in ml.FIELDS]
        out["hi"][ep] = [p["ranges"][f][1] for f in ml.FIELDS]
        out["raw_err"][ep] = [p["raw_distortion"]["per_field"][f] for f in ml.FIELDS]
        out["fit_err"][ep] = [p["fitted_distortion"]["per_field"][f] for f in ml.FIELDS]
        for k in ("duration", "fit", "scale", "speed", "fade_loss", "near_empty", "material_raw", "fits", "long",
                  "ears_retargeted"):
            out[k][ep] = p[k]
        out["persona"][ep] = ml.persona_flag(lib.rows[ep])
        out["usable"][ep] = ml.usable(p, lib.rows[ep])
    out["motion"] = np.array(motion)
    return out


def load_profiles(lib: ml.Library | None = None, root: Path = INDEX_ROOT) -> dict[str, np.ndarray]:
    path = Path(root) / PROFILE_FILE
    if path.exists():
        with np.load(path) as data:
            cached = {k: data[k] for k in data.files}
        if PROFILE_KEYS <= cached.keys():
            return cached
    lib = lib or ml.load_library()
    t0 = time.perf_counter()
    prof = compute_profiles(lib)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **prof)
    print(f"profiled {len(lib)} episodes in {time.perf_counter() - t0:.1f} s -> {path}", file=sys.stderr)
    return prof


# --------------------------------------------------------------------------- index


@dataclass
class Index:
    model: str
    text: str
    vectors: np.ndarray          # (episodes, dim) float32, unit norm
    rows: list[dict]
    profiles: dict[str, np.ndarray]
    manifest: dict

    def scores(self, qvec: np.ndarray) -> np.ndarray:
        # einsum, not BLAS gemv: multi-threaded OpenBLAS wakes its pool and costs
        # ~4 ms per query on this WSL box, against ~0.3 ms single-threaded.
        return np.einsum("ij,j->i", self.vectors, qvec.reshape(-1).astype(np.float32))


def _paths(model: str, text: str, root: Path):
    stem = f"{model}__{text.replace('+', '-')}"
    return Path(root) / f"{stem}.npy", Path(root) / f"{stem}.json"


def build_index(model: str = DEFAULT_MODEL, text: str = DEFAULT_TEXT, *, root: Path = INDEX_ROOT,
                lib: ml.Library | None = None, threads: int | None = None) -> Index:
    lib = lib or ml.load_library()
    profiles = load_profiles(lib, root)
    t0 = time.perf_counter()
    embedder = Embedder(model, threads=threads)
    load_s = time.perf_counter() - t0
    texts = [episode_text(r, text, str(m)) for r, m in zip(lib.rows, profiles["motion"], strict=True)]
    t1 = time.perf_counter()
    vectors = embedder.encode(texts, batch=64)
    build_s = time.perf_counter() - t1
    vec_path, man_path = _paths(model, text, root)
    vec_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, vectors)
    manifest = {"dataset": ml.DATASET, "episodes": len(lib), "model": model, "repo": MODELS[model].repo,
                "text": text, "dim": int(vectors.shape[1]), "model_load_s": round(load_s, 3),
                "build_s": round(build_s, 2), "threads": threads or "ort default",
                "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return Index(model, text, vectors, [dict(r) for r in lib.rows], profiles, manifest)


def load_index(model: str = DEFAULT_MODEL, text: str = DEFAULT_TEXT, *, root: Path = INDEX_ROOT) -> Index:
    vec_path, man_path = _paths(model, text, root)
    if not vec_path.exists():
        print(f"no index for {model}/{text}; building it once", file=sys.stderr)
        return build_index(model, text, root=root)
    rows_path = ml.DATA_ROOT / "meta/teacher_rows.jsonl"
    with open(rows_path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return Index(model, text, np.load(vec_path), rows, load_profiles(root=root),
                 json.loads(man_path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- search


def search(index: Index, embedder: Embedder, query: str, k: int = 5, *, usable_only: bool = False,
           dedupe: bool = True) -> list[dict]:
    """Top-k episodes by cosine similarity; ``dedupe`` keeps the best episode per prompt."""
    q = embedder.encode(query, query=True)[0]
    scores = index.scores(q)
    if usable_only:
        scores = np.where(index.profiles["usable"], scores, -np.inf)
    order = np.argsort(-scores)
    hits, seen = [], set()
    for ep in order:
        if not np.isfinite(scores[ep]):
            break
        prompt = index.rows[ep]["prompt"]
        if dedupe and prompt in seen:
            continue
        seen.add(prompt)
        hits.append(hit(index, int(ep), float(scores[ep])))
        if len(hits) >= k:
            break
    return hits


def hit(index: Index, ep: int, score: float) -> dict:
    p, row = index.profiles, index.rows[ep]
    i = ml.IDX
    rng = {f: (float(p["lo"][ep, i[f]]), float(p["hi"][ep, i[f]])) for f in ml.FIELDS}
    flags = [name for name, on in (("near-empty", p["near_empty"][ep]), ("long", p["long"][ep]),
                                   ("persona", p["persona"][ep]), ("unfittable", not p["fits"][ep]),
                                   ("writer-bends-raw", p["material_raw"][ep]),
                                   ("ears-squeezed", p["ears_retargeted"][ep])) if on]
    return {"episode": ep, "score": score, "id": row["id"], "source": row["source"], "prompt": row["prompt"],
            "idea": row.get("idea") or "", "motion": str(p["motion"][ep]),
            "duration": float(p["duration"][ep]), "ranges": rng,
            "fit": float(p["fit"][ep]), "scale": float(p["scale"][ep]), "speed": float(p["speed"][ep]),
            "usable": bool(p["usable"][ep]), "flags": flags}


# --------------------------------------------------------------------------- CLI


BENCH_QUERIES = (
    "startled by a loud noise", "curious tilt toward the left", "happy wiggle", "nod yes", "shake no",
    "look up thinking", "sad droop", "sleepy and drowsy", "excited antennas", "shrug",
    "small acknowledgement nod", "proud and pleased", "confused head tilt", "bored sigh", "shy peek",
)


def bench(model: str, threads: int | None, n: int = 200) -> dict:
    t0 = time.perf_counter()
    emb = Embedder(model, threads=threads)
    load_s = time.perf_counter() - t0
    index = load_index(model)
    for q in BENCH_QUERIES[:3]:
        emb.encode(q, query=True)  # warm-up
    enc, total = [], []
    for j in range(n):
        q = BENCH_QUERIES[j % len(BENCH_QUERIES)]
        a = time.perf_counter()
        v = emb.encode(q, query=True)[0]
        b = time.perf_counter()
        s = index.scores(v)
        np.argpartition(-s, 10)[:10]
        c = time.perf_counter()
        enc.append((b - a) * 1000)
        total.append((c - a) * 1000)
    return {"model": model, "threads": threads or "default", "model_load_s": round(load_s, 3),
            "encode_ms_p50": round(float(np.percentile(enc, 50)), 2),
            "encode_ms_p95": round(float(np.percentile(enc, 95)), 2),
            "query_ms_p50": round(float(np.percentile(total, 50)), 2),
            "query_ms_p95": round(float(np.percentile(total, 95)), 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    b.add_argument("--text", default=DEFAULT_TEXT, choices=TEXT_MODES)
    b.add_argument("--threads", type=int, default=None)
    r = sub.add_parser("bench")
    r.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    r.add_argument("--threads", type=int, nargs="+", default=[1, 4, 0])
    r.add_argument("-n", type=int, default=200)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        index = build_index(args.model, args.text, threads=args.threads)
        print(json.dumps(index.manifest, indent=2))
    else:
        for t in args.threads:
            print(json.dumps(bench(args.model, t or None, args.n)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
