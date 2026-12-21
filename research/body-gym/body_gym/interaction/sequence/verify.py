"""Verify an archived study and reproduce its quantitative gates without a worker."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .forecast import Projection
from .frontend import DIM
from .gate import Gate
from .patience import adjacent, effect
from .score import compare, measure, statistics

PANELS = dict(
    turns=11,
    chain=3,
    review=9,
    fresh=36,
    clauses=36,
    heldout=48,
    duet=36,
    stress=36,
    validation=60,
    test=77,
    prospective=24,
)
BATCHES = ("SHA256SUMS", "HINTSUMS", "HOLDSUMS", "PATIENCESUMS")


def check(success, message):
    if not success:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def audit_sums(root, names):
    paths = set()
    for name in names:
        for line in (root / name).read_text().splitlines():
            digest, filename = line.split(maxsplit=1)
            path = root / filename
            check(path.resolve().is_relative_to(root.resolve()), "Path outside archive")
            check(
                path not in paths and sha(path) == digest,
                "Checksum mismatch or duplicate " + filename,
            )
            paths.add(path)
    check(paths, "Empty manifest")
    return len(paths)


def validate_speakers(audio):
    check(
        Counter(r["split"] for r in audio) == {"train": 66, "dev": 18, "test": 13},
        "Unexpected speaker split",
    )
    seen = {}
    for r in audio:
        check(len(set(r["persons"])) == 2, "Expected two speakers")
        for person in r["persons"]:
            if seen.setdefault(person, r["split"]) != r["split"]:
                raise ValueError("Person present in multiple splits")
    return len(seen)


def training(root):
    g = root / "gpu"
    counts = audit_sums(g, BATCHES)
    audio = read(g / "audio.json")
    speakers = validate_speakers(audio)
    aux = read(g / "expanded/aux.json")
    check(
        len(aux) == 1531
        and all(
            len({r[k] for r in aux}) == len(aux) for k in ("key", "parent", "original")
        ),
        "Repeated synthetic session",
    )
    all_audio = audio + aux + read(g / "ami.json") + read(g / "expanded/external.json")
    check(len({r["key"] for r in all_audio}) == len(all_audio), "Repeated audio key")
    prefix = read(g / "codec/prefix.json")
    check(
        len(prefix) == 7
        and all(r["error"] <= 1e-6 and r["future_change"] > 0 for r in prefix),
        "Codec prefix failure",
    )
    selected = {}
    for folder, file, prefix in (
        ("forecast", "selected", ""),
        ("codec", "selected", ""),
        ("expanded", "small", "small-"),
        ("expanded", "mimi", "mimi-"),
        ("expanded/distillation", "selected", ""),
        ("expanded/lagged", "selected", ""),
        ("expanded/hints", "challenger", ""),
    ):
        path = g / folder
        choice = read(path / (prefix + "dev.json"))["selected"]
        check(
            sha(path / choice / "model.pt") == sha(path / (file + ".pt")),
            "Selected weights mismatch",
        )
        result = read(path / (prefix + "test.json"))
        check(result["selected"] == choice, "Test used a different checkpoint")
        selected[choice] = result["results"][choice]["primary"]
    model = Projection.load(g / "expanded/distillation/selected.pt")
    with torch.inference_mode():
        y = model(torch.zeros(1, 80, 2, DIM))
    check(y.shape == (1, 80, 2, 4, 6) and y.isfinite().all(), "Bad student output")
    for item in ("activation", "v5"):
        with np.load(root / (item + ".npz")) as f:
            n, parts, width = f["x"].shape
            check(
                parts == 3 and f["valid"].all() and len(f["train"]) == n,
                "Incomplete embeddings",
            )
    gate = Gate.load(root / "gate.pt", width)
    check(
        gate.rule == read(root / "gate-validation.json")["choice"]["rule"],
        "Gate choice",
    )
    with np.load(root / "library.npz") as bank:
        expected = read(root / "library.json")
        check(
            len(expected) == 21 and set(bank.files) == {r["name"] for r in expected},
            "Repertoire",
        )
        check(all(np.isfinite(bank[k]).all() for k in bank.files), "Nonfinite motion")
    results = read(g / "expanded/patience/metrics.json")
    for split, arms in results.items():
        with np.load(g / "expanded/patience" / (split + ".npz")) as data:
            y = data["y"]
            for key, r in arms.items():
                check(
                    all(r[k] == v for k, v in effect(y, data[key]).items()),
                    "Incorrect return report",
                )
                check(
                    adjacent(y, data[key]) == r["adjacent_expected"],
                    "Mismatched control delay",
                )
    return dict(
        files=counts,
        speakers=speakers,
        seconds=sum(r["seconds"] for r in audio),
        aux_seconds=sum(r["seconds"] for r in aux),
        chosen_test_loss=selected,
        student=read(g / "expanded/distillation/test.json")["comparisons"],
    )


def fixtures(folder, *, extras=False, palette=False, registers=False):
    counts = {}
    groups = ("stimuli", "heldout", "clauses", "prefix", "brief", "story")
    if registers:
        groups += ("registers",)
    if palette:
        groups += ("palette",)
    for group in groups + (("extras", "other") if extras else ()):
        root = folder / group
        rows = read(root / "catalog.json")
        check(len({r["id"] for r in rows}) == len(rows), "Duplicate speech clip")
        for row in rows:
            check(
                sha(root / (row["id"] + ".wav")) == row["sha256"],
                "Modified speech clip",
            )
        counts[group] = len(rows)
    return counts


def replay(folder, arm, report, panels, *, device="mac"):
    decisions = 0
    for panel, n in panels.items():
        delay = {"brief-200": 10, "brief-360": 18}.get(panel, 6)
        directory = folder / panel / arm
        paths = sorted(directory.glob("*.json"))
        check(len(paths) == n, f"Missing {panel}/{arm}")
        expected = report["rows"][panel][arm]
        check(len(expected) == n, "Incomplete score")
        for path, expected_row in zip(paths, expected, strict=True):
            case = read(path)
            check(
                case["id"] == path.stem
                and case.get("forward", "mac") == device
                and case["delay"] == delay
                and case["frames"] > 0,
                "Scene mismatch",
            )
            for event in case["events"]:
                decisions += 1
                wait = event.get("wait_ms", 0)
                check(
                    0 <= wait <= 240
                    and wait % 20 == 0
                    and event["start"] - event["t"] == delay + wait // 20,
                    "Changed proposal latency",
                )
                check(
                    event["status"] in ("admitted", "rejected", "continue", "stale"),
                    "Unknown event",
                )
            row = measure(path)
            check(row == expected_row, "Stale score " + str(path))
        if panel not in ("stress", "duet", "chain", "review"):
            scored = [r for r in expected if r["role"] in ("own", "room")]
            summary = report["summary"][panel][arm]
            check(
                all(summary[k] == v for k, v in statistics(scored).items()),
                "Bad summary " + panel + "/" + arm,
            )
            if arm != "v62":
                base = [
                    r
                    for r in report["rows"][panel]["v62"]
                    if r["role"] in ("own", "room")
                ]
                check(compare(base, scored) == summary["paired"], "Bad paired score")
    return decisions


def timing_gate(root, arm):
    suffix = "-recovery" if arm == "resolved" else ""
    sample = read(
        root / ("latency-small-stop-phrasing-inflection" + suffix + "-1.json")
    )
    delta = [r["retarget_delta"] for r in sample["measurements"]]
    p95 = float(np.percentile(delta, 95))
    check(
        abs(p95 - sample["timing_ms"]["retarget_delta"]["p95"]) < 1e-4,
        "Bad timing percentile",
    )
    return p95


def gates(root, folder, arm, score, learning):
    before = score["summary"]["test"]["v62"]
    after = score["summary"]["test"][arm]
    common = after["paired"]["ratios"]
    folder_name = "moving-resolved" if arm == "resolved" else "moving-chosen"
    stops = read(folder / folder_name / ("results-" + arm + ".json"))["scores"]
    check(
        set(stops) == {"cut", "hold", "pending"}
        and all(v["n"] > 0 for v in stops.values()),
        "Missing active checks",
    )
    p95 = timing_gate(root, arm)
    gates = dict(
        forecast=learning["student"]["energy"]["reduction"] >= 0.15,
        false_starts=after["false"] <= 0.7 * before["false"],
        coverage=after["started"] / after["positives"]
        >= before["started"] / before["positives"] - 0.05,
        command_and_linkage_jerk=all(
            common[k][1] <= 0.8 for k in ("command", "measured")
        ),
        movement_size=0.9 <= common["amplitude"][1] <= 1.10,
        zero_writer_rejections=after["rejected_cases"] == 0,
        moving_checks=all(v["passed"] == v["n"] for v in stops.values()),
        incremental_p95=p95 < 50,
    )
    return dict(checks=gates, qualifies=all(gates.values()), p95=p95)


def same_report(path, actual):
    check(
        read(path) == json.loads(json.dumps(actual, allow_nan=False)),
        "Derived report differs " + str(path),
    )


def synth_styles(b, mac):
    from . import delivery, devices, generated, interpretations

    sizes = {name: info[2] for name, info in generated.FILES.items()}
    sessions = read(b / "generated.json")
    gpu_arms = "v62 inflection resolved tempo style shared context context40 expressive pickup".split()
    counts = {a: replay(b, a, sessions, sizes, device="cuda") for a in gpu_arms}
    summaries = {}
    for name, source in generated.FILES.items():
        generated.check(*source)
        compared = {a: devices.compare(mac, b, name, a) for a in ("v62", "inflection")}
        same_report(b / f"devices-{name}.json", compared)
        summaries[name] = {k: v["summary"] for k, v in compared.items()}
    stops = {}
    for group in (
        "revise",
        "style",
        "shared",
        "context-context40",
        "focus",
        "focus-public",
        "expressive-palette",
        "expressive-extras",
        "pickup-palette",
        "pickup-extras",
        "vivid-palette",
        "vivid-extras",
    ):
        arm, _, panel = group.rpartition("-")
        if panel in ("palette", "extras"):
            batch = {arm: interpretations.stops(b, arm, panel)}
        else:
            arms = (
                ("context", "context40") if group == "context-context40" else (group,)
            )
            batch = {arm: interpretations.stops(b, arm) for arm in arms}
        same_report(b / ("stops-" + group + ".json"), batch)
        for arm, data in batch.items():
            check(data["same"] == data["n"] > 0, "Mismatched initial motion " + group)
            stops[arm + ("-" + panel if panel in ("palette", "extras") else "")] = {
                k: v for k, v in data.items() if k != "rows"
            }
    generated_arms = "tempo style shared context context40 expressive pickup"
    generated_delivery = "v62 inflection resolved tempo expressive pickup"
    comparisons = {
        "palette": (
            "tempo shared style context context40 focus focus-public expressive pickup",
            "tempo focus focus-public expressive pickup",
        ),
        "registers": ("tempo context40 focus-public expressive pickup",) * 2,
        **{key: (generated_arms, generated_delivery) for key in sizes},
    }
    totals = {}
    for name, (models, timings) in comparisons.items():
        styles = interpretations.compare(b, name, models.split())
        same_report(b / f"styles-{name}.json", styles)
        clock = delivery.compare(b, name, timings.split())
        same_report(b / f"delivery-{name}.json", clock)
        totals[name] = {
            key: dict(style=styles[key]["summary"], timing=clock[key]["summary"])
            for key in ("expressive", "pickup")
        }
    return dict(decisions=counts, backend=summaries, stops=stops, results=totals)


def synthetic(root):
    from . import brief, conversation, devices, extras, interruption, release_score

    mac = root / "pin" / root.name
    b = root / "synthetic" / root.name
    result = dict(clips=fixtures(b, extras=True, palette=True, registers=True))
    for group in ("clauses", "prefix", "brief", "story"):
        check(
            sha(mac / group / "catalog.json") == sha(b / group / "catalog.json"),
            "Mismatched stimuli " + group,
        )
    both = {
        arm: devices.compare(mac, b, "prefix", arm) for arm in ("v62", "deliberate")
    }
    same_report(b / "devices-prefix.json", both)
    result["device"] = {key: val["summary"] for key, val in both.items()}
    report = read(b / "scores.json")
    story = conversation.results_by_clock(b)
    same_report(b / "story.json", story)
    arms = {
        "v62",
        "resolved",
        "settle",
        "phrase",
        "tempo",
        "repair",
        "boundary",
        "revise",
        "expressive",
        "pickup",
    }
    check(
        len(story) == 8 and all(set(pair) == arms for pair in story.values()),
        "Incomplete clock comparison",
    )
    result["story"] = len(story) * len(arms)
    decisions = {}
    sizes = {
        "prefix": 52,
        "clauses": 36,
        "brief": 40,
        "brief-200": 40,
        "brief-360": 40,
        "extras": 88,
    }
    matrix = {
        "v62": set(sizes),
        "resolved": set(sizes),
        "tempo": set(sizes),
        "phrase": {"prefix", "clauses", "brief", "extras"},
        "settle": {"prefix", "clauses", "brief"},
        "word": {"prefix", "brief", "brief-200", "brief-360", "extras"},
        "repair": {"clauses", "extras"},
        "revise": {"clauses", "extras"},
        "expressive": {"prefix", "brief", "clauses", "extras"},
        "pickup": {"prefix", "brief", "clauses", "extras"},
        "boundary": {"prefix", "clauses", "extras"},
        "closed": {"prefix", "brief"},
        "late": {"prefix", "brief"},
        "deliberate": {"prefix"},
    }
    for name, required in matrix.items():
        actual = {k: sizes[k] for k in sizes if name in report["rows"][k]}
        check(required.issubset(actual), "Incomplete arm " + name)
        decisions[name] = replay(b, name, report, actual, device="cuda")
    result["decisions"] = decisions
    contrast = extras.compare(
        b,
        (
            "v62",
            "resolved",
            "phrase",
            "word",
            "tempo",
            "repair",
            "boundary",
            "revise",
            "expressive",
            "pickup",
        ),
    )
    same_report(b / "transfer.json", contrast)
    pauses = release_score.compare(b)
    check(len(pauses["rows"]) == 32, "Missing listener case")
    same_report(b / "release.json", pauses)
    result["pauses"] = len(pauses["rows"])
    result["words"] = {}
    for arm in ("word", "tempo"):
        rows = brief.measure_words(b, arm)
        suffix = "" if arm == "word" else "-" + arm
        same_report(b / ("word-stops" + suffix + ".json"), rows)
        check(
            rows
            and all(
                x["same_prefix"]
                and x["drift"] == 0
                and x["accepted"] == x["rejected"] == 0
                for x in rows
            ),
            "Changed command after word stop",
        )
        result["words"][arm] = len(rows)
    result["interruptions"] = {}
    for arm in (
        "phrase",
        "reflection",
        "tempo",
        "repair",
        "revise",
        "expressive",
        "pickup",
        "vivid",
    ):
        suffix = "" if arm == "phrase" else "-" + arm
        rows = interruption.measure(b, arm)
        same_report(b / ("story-stops" + suffix + ".json"), rows)

        def select(tag, cases=rows):
            return [v for v in cases if v["name"].endswith("-" + tag)]

        # Pickup chose the positive beat after the phrase boundary.
        # Only test interruptions of gestures actually carried across it.
        carried = ["uncertain", "delivery-disappointment", "nod"]
        if arm != "pickup":
            carried.append("delivery-delight")
        expected = sorted(
            f"{act}-{kind}"
            for act in carried
            for kind in ("cut", "hold", "voice", "echo")
        )
        check(
            sorted(v["name"] for v in rows) == expected
            and all(v["matched"] for v in rows),
            "Mismatched interruptions " + arm,
        )
        result["interruptions"][arm] = dict(
            stopped=sum(v["change"] == 0 for v in select("cut") + select("hold")),
            copied=sum(v["deviation"] == 0 for v in select("echo")),
            yielded=sum(v["stopped_ms"] is not None for v in select("voice")),
        )
    from . import vivid_report

    vivid = vivid_report.compare(b, vivid_report.SINGLE + vivid_report.STORIES)
    same_report(b / "vivid-motion.json", vivid)
    same_report(b / "vivid-transfer.json", extras.compare(b, ["expressive", "vivid"]))
    result["vivid"] = {panel: x["quality"] for panel, x in vivid["panels"].items()}
    result["style"] = synth_styles(b, mac)
    return result


def cpu_reports(root):
    out = {}
    for tag in ("isolated", "concurrent"):
        pipe = read(root / ("pipeline-" + tag + ".json"))
        rows = pipe["measurements"]
        check(
            pipe["forced_gap_fallback"]
            and len(rows) == pipe["decisions"] == 128
            and sum(r["fallback"] for r in rows) == pipe["misses"],
            "Pipeline drops",
        )
        out[tag] = {"misses": pipe["misses"]}
        for name in ("recovery", "inflection"):
            box = read(root / f"boxes-{name}-{tag}.json")
            rows = box["measurements"]
            check(
                box["tag"] == tag
                and box["recovery"] == (name == "recovery")
                and len(rows) == box["n"] == 129,
                "Bad clearance trial count",
            )
            check(len(set(r["key"] for r in rows)) == 43, "Incomplete clearance set")
            for k in ("hits", "misses"):
                check(
                    sum(r["reuse_checks"][k] for r in rows) == box[k] > 0,
                    "Clearance counts",
                )
            for k in ("plain", "reuse"):
                values = [r[k] - r["baseline"] for r in rows]
                p95 = float(np.percentile(values, 95))
                check(
                    abs(p95 - box["timing_ms"][k + "_delta"]["p95"]) < 1e-4, "Bad delta"
                )
                out[tag][name + "_" + k + "_p95"] = round(p95, 4)
    return out


def style_training(root):
    from . import score_style

    v = root / "variety"
    files = audit_sums(
        v, ("SHA256SUMS", "fit.sha256", "agreement.sha256", "focus.sha256")
    )
    adapters = read(v / "adapters.json")
    same_report(v / "cloud-adapters.json", adapters)
    check(
        adapters["body"]["B"]["zeros"] == adapters["body"]["pairs"] == 66
        and adapters["speech"]["B"]["zeros"] == 0,
        "Unexpected adapter weights",
    )
    fingerprints = {
        filename: digest
        for digest, filename in (
            line.split() for line in (v / "features.sha256").read_text().splitlines()
        )
    }
    check(
        fingerprints["base/frozen.npz"]
        == fingerprints["body/frozen.npz"]
        != fingerprints["speech/frozen.npz"],
        "Unexpected frozen feature comparison",
    )
    summary = {}
    for name in ("base", "body", "speech", "focus"):
        report = read(v / name / "agreement.json")
        rows = report["rows"]
        check(len(rows) == report["n"], "Incomplete comparison")
        if name == "focus":
            rows = [r for r in rows if r["used"]]
            check(len(rows) == report["used"], "Missing first phrase")
            keys = ("within", "alone")
        else:
            extraction = read(v / name / "extract.json")
            check(
                extraction["kind"] == name and extraction["usable"] == 22471,
                "Unexpected number of embeddings",
            )
            keys = ("single", "batch")
        correct = sum(r[keys[0]] == r[keys[1]] for r in rows)
        check(correct == report["same"], "Bad agreement count")
        summary[name] = dict(n=len(rows), same=correct)
    same_report(v / "comparison.json", score_style.benchmark(v))
    return dict(files=files, agreement=summary)


def style_timing(root):
    timings = {}
    for tag in ("paired", "isolated"):
        case = read(root / ("style-cost-" + tag + ".json"))
        rows = case["rows"]
        check(
            case["tag"] == tag and case["n"] == len(rows) == 108,
            "Incomplete style timings",
        )
        timings[tag] = {}
        for r in rows:
            check(
                r["box_hits"] > 0
                and r["accent_scale"] == r["reuse_scale"]
                and r["accent_source"] == r["reuse_source"],
                "Mismatched preflight paths",
            )
        for source in ("read", "shared"):
            for plan in ("accent", "reuse"):
                column = source + ("_reuse" if plan == "reuse" else "") + "_delta"
                delta = [r[plan] + r[source] - r["tempo"] for r in rows]
                p95 = float(np.percentile(delta, 95))
                check(
                    abs(p95 - case["timing_ms"][column]["p95"]) < 1e-4,
                    "Style latency mismatch",
                )
                timings[tag][column] = round(p95, 4)
    return timings


def verify(root, *, partial=False, initial_mac=False):
    torch.set_num_threads(1)
    folder = root / "pin" / root.name
    learning = training(root)
    info = dict(
        training=learning,
        clips=fixtures(folder),
        pin=audit_sums(root / "pin", ("source.sha256", "assets.sha256")),
    )
    if partial:
        filename = "chosen.json"
        arms = ["v62", "inflection"]
    elif initial_mac:
        filename = "initial.json"
        arms = ["v62", "inflection", "webrtc"]
    else:
        filename = "scores.json"
        arms = ["v62", "inflection", "webrtc", "resolved"]
    info["mac_report"] = filename
    score = read(folder / filename)
    info["decisions"] = {arm: replay(folder, arm, score, PANELS) for arm in arms}
    if not partial:
        info["timing"] = cpu_reports(root)
        info["style_training"] = style_training(root)
        info["style_cost"] = style_timing(root)
        info["synthetic"] = synthetic(root)
        info["gate"] = {
            a: gates(root, folder, a, score, learning)
            for a in ("inflection", "resolved")
            if a in arms
        }
        info["qualified"] = all(r["qualifies"] for r in info["gate"].values())
        from . import play_report

        b = root / "synthetic" / root.name
        play = play_report.audit(b)
        same_report(b / "playful-motion.json", play)
        info["play"] = {"counts": play["counts"], "matched": play["matched"]["all"]}
        info["evidence"] = audit_sums(root, ("evidence.sha256",))
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--partial",
        action="store_true",
        help="Validate the initial replay and training only",
    )
    p.add_argument(
        "--initial-mac",
        action="store_true",
        help="Verify all archived experiments with the primary three Mac runs. Omit the optional Mac retiming rerun.",
    )
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    out = verify(args.root, partial=args.partial, initial_mac=args.initial_mac)
    result = json.dumps(out, indent=2, allow_nan=False)
    print(result)
    if args.save and not args.partial:
        (args.root / "verification.json").write_text(result)
