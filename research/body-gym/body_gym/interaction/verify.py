"""Audit the reproduction bundle and report the predeclared simulator gates."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from .decoder import Decoder
from .timing import Timing


def read(path):
    return json.loads(path.read_bytes())


def verify(root):
    torch.set_num_threads(1)
    stage_a = root / "gpu/stage_a"
    stage_b = root / "gpu/stage_b"
    split = read(stage_a / "splits.json")
    seen = {}
    for r in split:
        for key in r["persons"]:
            if seen.setdefault(key, r["split"]) != r["split"]:
                raise ValueError("Speaker leakage")
    rows = read(stage_b / "motion.json")["examples"]
    seen = {}
    for r in rows:
        if seen.setdefault(r["source"], r["split"]) != r["split"]:
            raise ValueError("Motion leakage")
    z = np.load(stage_b / "motion.npz")
    assert np.array_equal(z["split"], [r["split"] for r in rows])
    test = z["split"] == "test"
    comparison = {}
    with torch.inference_mode():
        for f in sorted(stage_b.glob("*/decoder.pt")):
            net = Decoder.load(f)
            predicted = (
                net.sample(torch.tensor(z["x"][test])).numpy() + z["prior"][test]
            )
            loss = float(
                np.sqrt(np.square(predicted - z["y"][test]).mean((1, 2))).mean()
            )
            score = read(f.parent / "scores.json")["all"]["predicted"]["rmse"]
            # The GPU fits used TF32, so compare CPU scores with a numerical tolerance.
            assert abs(loss - score) < 0.0002, (loss, score)
            comparison[f.parent.name] = loss
        for f in sorted(stage_a.glob("*/timing.pt")):
            net = Timing.load(f)
            assert torch.isfinite(net(torch.zeros(1, 80, 30))).all()
    selection = read(root / "trial/selection.json")
    for name, stage in [("timing", stage_a), ("decoder", stage_b)]:
        info = selection[name]
        assert info["winner"] == min(info["scores"], key=info["scores"].get)
        assert (stage / info["winner"] / (name + ".pt")).read_bytes() == (
            root / "trial" / (name + ".pt")
        ).read_bytes()
    metrics = read(stage_a / selection["timing"]["winner"] / "scores.json")["test"]
    ref = read(root / "vad_control.json")
    assert ref["n"] == metrics["n"]
    web = 1 - metrics["primary"][1] / ref["primary"]
    rms = 1 - metrics["primary"][1] / metrics["primary"][0]
    outcomes = read(root / "paired.json")
    base, trial = outcomes["v62"], outcomes["AB"]
    lat = read(root / "latency.json")["summary"]["AB"]["paired_delta_p95_ms"]

    def coverage(r):
        return (r["started"] - r["false"]) / r["positives"]

    holds = 0
    proposals = read(root / "audit.json")
    history = {
        r["id"]: r["history"]
        for r in map(json.loads, (root / "worker.jsonl").read_text().splitlines())
    }
    from loopy.motion.body import Pose

    from .panel import NEUTRAL
    from .runtime import Trial, knots

    pose = Pose(*NEUTRAL)
    sim = Trial(root / "trial", "AB")
    for row in proposals:
        if not row["arms"]["AB"]["started"]:
            continue
        a = history[row["id"]][-1]["action"]
        x, b, _ = sim.proposal(a, pose, pose)
        trace = np.load(root / "traces" / (row["id"] + "-AB.npz"))
        assert np.allclose(trace["path"], x, atol=1e-7)
        assert np.isfinite(trace["controls"]).all()
        k = knots(b)
        for start, stop in zip(k[1::2], k[2::2], strict=True):
            if stop > start:
                holds += 1
                assert np.ptp(x[start : stop + 1], axis=0).max() < 1e-7
    # Replay the actual overlap proposals with exactly the audio the worker saw.
    from collections import Counter

    from .evaluate import step, stream
    from .panel import audio, cases

    catalog = list(cases())
    extra = read(root / "probes.json")
    recorded = {item["id"]: item for item in extra["overlap"]}
    room = [audio(c)[round(c["on"] * 16000) :] for c in catalog if c["role"] == "room"]
    baseline = Trial(root / "trial", "v62")
    overlap = Counter()
    for idx, (row, c) in enumerate(zip(proposals, catalog, strict=True)):
        assert row["id"] == c["id"]
        if row["id"] not in recorded:
            continue
        item = recorded[row["id"]]
        a = item["action"]
        pair = stream(c, audio(c))
        end = round(row["start"] * 16000)
        sample = room[idx % len(room)]
        n = min(end, 9600, len(sample))
        pair[end - n : end, 0] = sample[:n]
        now = round(item["now"] * 16000)
        assert now <= end
        assert step(sim, pair, now, a) == item["decision"]
        if a["count"]:
            baseline.proposal(a, pose, pose)
            overlap["proposed_and_rehearsed"] += 1
            overlap["deferred"] += int(item["decision"] == "defer")
            overlap["above_energy_threshold"] += int(
                np.sqrt(np.mean(pair[max(0, now - 3840) : now, 0] ** 2)) > 0.006
            )
        else:
            overlap["withheld"] += 1
    passed = dict(
        timing=web >= 0.15 and rms >= 0.15,
        false_starts=bool(base["false"] and trial["false"] <= 0.70 * base["false"]),
        coverage=coverage(trial) >= coverage(base) - 0.05,
        jerk=trial["ratios"]["measured_jerk"] <= 0.8 and trial["ratios"]["jerk"] <= 0.8,
        amplitude=0.90 <= trial["ratios"]["amp"] <= 1.10,
        cancellation=trial["started"] == trial["cancellation_checks"]
        and trial["cancel_failure"] == 0,
        holds=holds > 0,
        writer=trial["rejected"] <= base["rejected"],
        mac=lat < 50.0,
    )
    result = dict(
        reloaded_b=comparison,
        overlap_worker=overlap,
        activity_reduction_webRTC=web,
        activity_reduction_energy=rms,
        explicit_holds_checked=holds,
        mac_p95_extra_ms=lat,
        passed=passed,
        qualified=all(passed.values()),
    )
    (root / "verification.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
