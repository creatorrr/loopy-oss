"""Quality check: Gemini-style expression queries against the library, plus library-wide screening.

    python research/motion-library/quality.py [--out research/motion-library/quality-results.md]

The summary (screening, duplicates, model comparison) goes to ``--out``; the
per-query top-5 listings quote dataset prompts, so they go next to the index
under ~/loopy-data/external/motion-library-index/quality-listing.md, outside git.

Every query's top 5 (one episode per prompt) is listed with its flags. Where
a query names a checkable motion (nod, shake, tilt side, look direction,
droop, ear flurry ...), a kinematic predicate on the clip's relative
trajectory says whether the retrieved motion actually does it; precision@5
over those queries compares embedding models and indexed text. Predicates
use the dataset's own direction words, which match the SDK frame: pitch + is
down, yaw + is left, roll + tilts right.
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import motion_library as ml  # noqa: E402
from embedder import Embedder  # noqa: E402
from index import INDEX_ROOT, load_index, search  # noqa: E402

IX = ml.IDX
swings = ml.swings


def feats(rel: np.ndarray, fps: float = ml.FPS) -> dict:
    p, y, r = rel[:, IX["pitch"]], rel[:, IX["yaw"]], rel[:, IX["roll"]]
    back = (rel[:, IX["left"]] - rel[:, IX["right"]]) / 2  # both ears swinging back/down
    head_speed = np.abs(np.diff(rel[:, [IX["roll"], IX["pitch"], IX["yaw"]]], axis=0)).max(1) * fps
    return {"p": p, "y": y, "r": r, "back": back, "z": rel[:, IX["z"]] * 1000,
            "right": rel[:, IX["right"]], "left": rel[:, IX["left"]],
            "prange": np.ptp(p), "yrange": np.ptp(y), "rrange": np.ptp(r),
            "head_speed": float(head_speed.max()), "dur": (len(rel) - 1) / fps,
            "ear_speed": float(np.abs(np.diff(rel[:, [IX["right"], IX["left"]]], axis=0)).max() * fps)}


def nod(f):
    return swings(f["p"], 4) >= 2 and f["prange"] >= 6 and f["prange"] >= 1.2 * f["yrange"]


def shake(f):
    return swings(f["y"], 5) >= 3 and f["yrange"] >= 10 and f["yrange"] >= 1.2 * f["prange"]


def tilt_left(f):
    return f["r"].min() <= -8 and -f["r"].min() >= f["r"].max()


def tilt_right(f):
    return f["r"].max() >= 8 and f["r"].max() >= -f["r"].min()


def look_up(f):
    return f["p"].min() <= -8 and -f["p"].min() >= f["p"].max()


def look_down(f):
    return f["p"].max() >= 10 and f["p"].max() >= -f["p"].min()


def look_left(f):
    return f["y"].max() >= 15 and f["y"].max() >= -f["y"].min()


def look_right(f):
    return f["y"].min() <= -15 and -f["y"].min() >= f["y"].max()


def droop(f):
    return f["p"].max() >= 8 and f["back"].max() >= 40


def sleepy(f):
    return f["p"].max() >= 10 and f["head_speed"] <= 90


def ear_flurry(f):
    return swings(f["right"], 20) >= 3 or swings(f["left"], 20) >= 3


def bounce(f):
    return (swings(f["z"], 3) >= 3 or swings(f["p"], 4) >= 3) and f["back"].max() < 60


def micro_nod(f):
    return 3 <= f["p"].max() <= 14 and swings(f["p"], 2) >= 1 and f["dur"] <= 4 and f["yrange"] < 10


def wiggle(f):
    return swings(f["r"], 4) >= 3 or swings(f["y"], 4) >= 3


QUERIES: tuple[tuple[str, object], ...] = (
    ("nod yes", nod),
    ("shake head no", shake),
    ("curious tilt toward the left", tilt_left),
    ("curious head tilt to the right", tilt_right),
    ("look up, thinking", look_up),
    ("startled by a loud noise", None),
    ("happy bounce", bounce),
    ("sad droop", droop),
    ("sleepy, dozing off", sleepy),
    ("excited antennas", ear_flurry),
    ("shrug, I don't know", None),
    ("small acknowledgement micro-nod", micro_nod),
    ("look to the left", look_left),
    ("look to the right", look_right),
    ("look down at the table", look_down),
    ("confused", None),
    ("laugh at a joke", None),
    ("proud and pleased with itself", None),
    ("shy peek", None),
    ("bored sigh", None),
    ("surprised gasp", None),
    ("listening attentively", None),
    ("greeting, hello!", None),
    ("goodbye, see you later", None),
    ("embarrassed oops", None),
    ("relieved exhale", None),
    ("politely disagree", shake),
    ("celebrate a success", None),
    ("scared and trembling", None),
    ("thinking hard about a problem", None),
    ("happy wiggle", wiggle),
    ("wake up and stretch", None),
)

# Paraphrase set for the model comparison: several phrasings per checkable motion.
EVAL: tuple[tuple[str, object], ...] = tuple(
    (q, pred) for pred, qs in (
        (nod, ("nod yes", "nod in agreement", "a quick yes nod", "nodding along")),
        (shake, ("shake head no", "no, no, no", "refuse by shaking the head", "shake your head")),
        (tilt_left, ("curious tilt toward the left", "tilt head to the left", "cock your head left")),
        (tilt_right, ("curious head tilt to the right", "tilt head to the right", "puzzled tilt to the right")),
        (look_up, ("look up, thinking", "gaze up at the ceiling", "look upward while pondering")),
        (look_down, ("look down at the table", "glance down at the floor", "lower your head to look down")),
        (look_left, ("look to the left", "turn to look left", "glance left")),
        (look_right, ("look to the right", "turn to look right", "glance right")),
        (droop, ("sad droop", "droop with sadness", "dejected, head hanging")),
        (sleepy, ("sleepy, dozing off", "drowsy and nodding off", "falling asleep")),
        (ear_flurry, ("excited antennas", "wiggle your antennas excitedly", "ears twitching with excitement")),
        (bounce, ("happy bounce", "bounce with joy", "bouncy excitement")),
        (micro_nod, ("small acknowledgement micro-nod", "tiny nod of acknowledgement", "a slight nod: got it")),
        (wiggle, ("happy wiggle", "wiggle with delight", "a playful little wiggle")),
    ) for q in qs)

CONFIGS = (("bge-small-en-v1.5", "prompt+idea+motion"), ("bge-small-en-v1.5", "prompt+idea"),
           ("bge-small-en-v1.5", "prompt"), ("all-MiniLM-L6-v2", "prompt+idea+motion"),
           ("all-MiniLM-L6-v2", "prompt+idea"), ("all-MiniLM-L6-v2", "prompt"),
           ("all-MiniLM-L6-v2-q8", "prompt+idea+motion"))


def check(lib, ep, query, pred) -> tuple[bool, bool]:
    """(passes as retrieved, passes after mirroring toward the side the query names)."""
    states = lib.episode(ep)
    raw = bool(pred(feats(ml.relative_offsets(states))))
    oriented, _ = ml.orient_for_query(states, query)
    return raw, bool(pred(feats(ml.relative_offsets(oriented))))


def evaluate(lib, model, text, k=5, usable_only=False, queries=EVAL):
    index = load_index(model, text)
    emb = Embedder(model, threads=4)
    rows, hits_all = [], {}
    for query, pred in queries:
        hits = search(index, emb, query, k, usable_only=usable_only)
        hits_all[query] = hits
        if pred is None:
            continue
        rows.append((query, [check(lib, h["episode"], query, pred) for h in hits]))
    total = sum(len(ok) for _, ok in rows)
    raw = sum(r for _, ok in rows for r, _ in ok) / total
    oriented = sum(o for _, ok in rows for _, o in ok) / total
    return {"model": model, "text": text, "p_at_5": raw, "p_at_5_oriented": oriented,
            "per_query": rows, "hits": hits_all}


def near_duplicates(lib, profiles, *, points: int = 48, rms_deg: float = 2.0) -> dict:
    """Resample each clip's head/body/ear path to a fixed length and count near-identical pairs."""
    cols = [IX[f] for f in ("roll", "pitch", "yaw", "body", "right", "left")]
    weight = np.array([1, 1, 1, 1, 1 / 3, 1 / 3])  # ears move ~3x further than the head
    vecs = np.zeros((len(lib), points * len(cols)), dtype=np.float32)
    for ep in range(len(lib)):
        rel = ml.relative_offsets(lib.episode(ep))[:, cols] * weight
        u = np.linspace(0, len(rel) - 1, points)
        vecs[ep] = np.column_stack([np.interp(u, np.arange(len(rel)), rel[:, j])
                                    for j in range(len(cols))]).ravel()
    sq = (vecs ** 2).sum(1)
    thr = (rms_deg ** 2) * vecs.shape[1]
    pairs = 0
    dup_of = np.full(len(lib), -1)
    for s in range(0, len(lib), 1024):
        d = sq[s:s + 1024, None] + sq[None, :] - 2 * vecs[s:s + 1024] @ vecs.T
        for i, row in enumerate(d):
            ep = s + i
            close = np.flatnonzero(row[:ep] < thr)
            pairs += len(close)
            if len(close):
                dup_of[ep] = close[0]
    rows = lib.rows
    same_prompt = sum(1 for ep in np.flatnonzero(dup_of >= 0) if rows[ep]["prompt"] == rows[dup_of[ep]]["prompt"])
    # astra vs astra_lively performances of the same prompt
    by_prompt: dict[str, dict[str, int]] = {}
    for ep, r in enumerate(rows):
        by_prompt.setdefault(r["prompt"], {})[r["source"]] = ep
    gaps = [np.sqrt(((vecs[v["astra"]] - vecs[v["astra_lively"]]) ** 2).mean())
            for v in by_prompt.values() if "astra" in v and "astra_lively" in v]
    return {"pairs": int(pairs), "episodes_with_earlier_twin": int((dup_of >= 0).sum()),
            "twins_sharing_prompt": int(same_prompt), "rms_deg": rms_deg,
            "astra_vs_lively_rms_median": float(np.median(gaps)) if gaps else None,
            "astra_vs_lively_pairs": len(gaps), "unique_prompts": len(by_prompt)}


def pct(x) -> str:
    return f"{100 * float(np.mean(x)):.1f}%"


def library_summary(lib, prof) -> list[str]:
    src = np.array([r["source"] for r in lib.rows])
    out = ["| source | episodes | median s | near-empty | persona flag | > 8 s | writer bends raw | fits after scale/slow | usable |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s in ("astra", "astra_lively", "claude", "claude_events", "seed", None):
        m = np.ones(len(src), bool) if s is None else src == s
        out.append(f"| {s or '**all**'} | {m.sum()} | {np.median(prof['duration'][m]):.1f} | {pct(prof['near_empty'][m])} | "
                   f"{pct(prof['persona'][m])} | {pct(prof['long'][m])} | {pct(prof['material_raw'][m])} | "
                   f"{pct(prof['fits'][m])} | {pct(prof['usable'][m])} |")
    return out


def screening_details(prof) -> list[str]:
    raw, fit = prof["raw_err"], prof["fit_err"]
    head = raw[:, [IX["roll"], IX["pitch"], IX["yaw"]]].max(1)
    ears = raw[:, [IX["right"], IX["left"]]].max(1)
    fhead = fit[:, [IX["roll"], IX["pitch"], IX["yaw"]]].max(1)
    q = [.5, .75, .9, .95]
    use = prof["usable"]
    lines = [
        f"- Raw playback (scale 1, speed 1) head-path error quantiles {q}: "
        f"{', '.join(f'{v:.1f}' for v in np.quantile(head, q))} deg; ears "
        f"{', '.join(f'{v:.0f}' for v in np.quantile(ears, q))} deg.",
        f"- After fitting, head error quantiles: {', '.join(f'{v:.1f}' for v in np.quantile(fhead, q))} deg.",
        f"- Fitted speed among fitting clips: median {np.median(prof['speed'][prof['fits']]):.2f}, "
        f"{pct(prof['speed'][prof['fits']] < 0.8)} need < 0.8; scale median "
        f"{np.median(prof['scale'][prof['fits']]):.2f}.",
        f"- analyze_move fit >= 0.25 (Loopy's auto gate for Pollen clips): {pct(prof['fit'] >= 0.25)} of the library.",
        f"- Fade-in hides >= 5 deg of the opening head motion in {pct(prof['fade_loss'] >= 5)} of clips.",
        f"- Ears retargeted (relative excursion > {ml.EAR_KNEE_DEG:.0f} deg, soft-limited toward "
        f"{ml.EAR_LIMIT_DEG:.0f}): {pct(prof['ears_retargeted'])} of clips.",
        f"- Usable clips: {int(use.sum())} ({pct(use)}); usable unique prompts are counted in the duplicate section.",
    ]
    return lines


def render_hits(query, hits, pred, lib) -> list[str]:
    tag = "" if pred is None else f" (check: {pred.__name__})"
    out = [f"**{query}**{tag}", ""]
    for h in hits:
        r = h["ranges"]
        check_tag = ""
        if pred is not None:
            ok = pred(feats(ml.relative_offsets(lib.episode(h["episode"]))))
            _, oriented = check(lib, h["episode"], query, pred)
            check_tag = " PASS" if ok else (" PASS-after-mirror" if oriented else " FAIL")
        flags = f" [{', '.join(h['flags'])}]" if h["flags"] else ""
        out.append(f"- {h['score']:.3f} ep {h['episode']} `{h['source']}` {h['duration']:.1f}s{check_tag}{flags}: "
                   f"{h['prompt'][:110]} | pitch {r['pitch'][0]:+.0f}..{r['pitch'][1]:+.0f} "
                   f"yaw {r['yaw'][0]:+.0f}..{r['yaw'][1]:+.0f} roll {r['roll'][0]:+.0f}..{r['roll'][1]:+.0f} "
                   f"ears R {r['right'][0]:+.0f}..{r['right'][1]:+.0f} L {r['left'][0]:+.0f}..{r['left'][1]:+.0f} "
                   f"| fit {h['scale']:.2f}/{h['speed']:.2f} | {h['motion']}")
    out.append("")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "quality-results.md")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    lib = ml.load_library()
    rss_lib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    primary = load_index(*CONFIGS[0])
    prof = primary.profiles
    lines = ["# Motion library quality check (generated by quality.py)", "",
             f"Library: {len(lib)} episodes, {lib.states.shape[0]} frames. Primary index "
             f"{primary.model} over {primary.text}.", "", "## Screening", ""]
    lines += library_summary(lib, prof) + [""] + screening_details(prof) + [""]
    dup = near_duplicates(lib, prof)
    lines += ["## Duplicates", "",
              f"- {dup['unique_prompts']} unique prompts over {len(lib)} episodes "
              f"({dup['astra_vs_lively_pairs']} prompts performed twice, astra and astra_lively).",
              f"- Same prompt, two styles: median path difference {dup['astra_vs_lively_rms_median']:.1f} deg RMS "
              "(different performances, not copies).",
              f"- Near-identical trajectories (< {dup['rms_deg']} deg RMS on a 48-point resample, ears weighted 1/3): "
              f"{dup['pairs']} pairs; {dup['episodes_with_earlier_twin']} episodes have an earlier twin, "
              f"{dup['twins_sharing_prompt']} of them with the same prompt.", ""]
    usable_prompts = len({lib.rows[ep]["prompt"] for ep in np.flatnonzero(prof["usable"])})
    lines += [f"- Unique prompts with at least one usable episode: {usable_prompts}.", ""]
    results = []
    for model, text in CONFIGS:
        results.append(evaluate(lib, model, text))
        results.append({**evaluate(lib, model, text, usable_only=True), "usable_only": True})
    lines += ["## Model and text comparison (kinematic precision@5 over checkable queries)", "",
              f"{len(EVAL)} paraphrased queries over 14 checkable motions, top 5 each (one episode per prompt).",
              "'Oriented' mirrors a clip whose dominant side contradicts the side the query names.", "",
              "The motion descriptor is built from the same kinematics the checks read, so its rows are",
              "partly circular: they show that motion words in a query now reach clips that do that motion.",
              "Judge the unchecked queries by eye in the listings below.", "",
              "| model | indexed text | all episodes | oriented | usable only | usable, oriented |",
              "|---|---|---|---|---|---|"]
    for a, b in zip(results[::2], results[1::2], strict=True):
        lines.append(f"| {a['model']} | {a['text']} | {a['p_at_5']:.2f} | {a['p_at_5_oriented']:.2f} | "
                     f"{b['p_at_5']:.2f} | {b['p_at_5_oriented']:.2f} |")
    lines += ["", "Per-query passes for the primary index, usable only (raw / oriented):", ""]
    for q, ok in results[1]["per_query"]:
        lines.append(f"- {q}: {sum(r for r, _ in ok)}/5, {sum(o for _, o in ok)}/5")
    shown = [evaluate(lib, *CONFIGS[0], queries=QUERIES), evaluate(lib, *CONFIGS[0], usable_only=True, queries=QUERIES)]
    listing = ["# Top 5 per query (generated by quality.py; quotes dataset prompts, keep out of git)", "",
               "## Primary index, all episodes, one per prompt", ""]
    for query, pred in QUERIES:
        listing += render_hits(query, shown[0]["hits"][query], pred, lib)
    listing += ["## Primary index, usable only", ""]
    for query, pred in QUERIES:
        listing += render_hits(query, shown[1]["hits"][query], pred, lib)
    listing_path = INDEX_ROOT / "quality-listing.md"
    listing_path.write_text("\n".join(listing), encoding="utf-8")
    shown_path = str(listing_path).replace(str(Path.home()), "~")
    lines += ["", f"The {len(QUERIES)}-query top-5 listings are in `{shown_path}` (outside git; they quote "
              "dataset prompts). Selected examples are in README.md.", ""]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    lines += [f"_Run took {time.perf_counter() - t0:.0f} s; peak RSS {rss:.0f} MB "
              f"(library arrays alone {rss_lib:.0f} MB)._", ""]
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
