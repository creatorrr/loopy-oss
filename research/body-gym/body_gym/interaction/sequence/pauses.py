"""Does lower activity loss help at natural interruptions and pauses?"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

if __package__:
    from .expanded import net, prepare, read
    from .fit_codec import factory
    from .fit_forecast import control, predict
    from .forecast import Projection
    from .frontend import DIM
    from .hints import Student
    from .lagged import KINDS, delay
else:
    from expanded import net, prepare, read
    from fit_codec import factory
    from fit_forecast import control, predict
    from forecast import Projection
    from frontend import DIM
    from hints import Student
    from lagged import KINDS, delay


def moments(x, rows):
    """rows hold (time * 2 + role). Role 0 of each pair is the speaker of interest."""
    indices = rows[:, None] // 2 + torch.arange(-2, 1, device=x.device)
    if torch.any(indices < 0):
        raise ValueError("Need three completed activity rows")
    active = x[indices, ..., :5].sum(-1) >= 3
    channel = (rows % 2)[:, None, None].expand(-1, 3, -1)
    speaker = active.gather(-1, channel).squeeze(-1)
    partner = active.gather(-1, 1 - channel).squeeze(-1)
    overlap = (~speaker[:, :2].any(-1)) & speaker[:, 2] & partner.all(-1)
    pause = speaker[:, 0] & (~speaker[:, 1:].any(-1)) & (~partner.any(-1))
    return {"overlap": (rows[overlap], 0), "pause": (rows[pause], 1)}


def metrics(labels, prob):
    prob = np.clip(np.asarray(prob, dtype=np.float64), 1e-7, 1 - 1e-7)
    y = np.asarray(labels, dtype=bool)
    if y.shape != prob.shape or y.ndim != 1 or not np.isfinite(prob).all():
        raise ValueError("Mismatched or nonfinite forecast")
    positive = int(y.sum())
    negative = len(y) - positive
    if not positive or not negative:
        raise ValueError("Need both outcomes")
    ranks = rankdata(prob)
    hit = prob > 0.62
    return dict(
        n=len(y),
        positive=positive,
        nll=float(-np.log(np.where(y, prob, 1 - prob)).mean()),
        brier=float(np.mean((prob - y) ** 2)),
        auroc=float(
            (ranks[y].sum() - positive * (positive + 1) / 2) / (positive * negative)
        ),
        forecast_rate=float(hit.mean()),
        recall=float(hit[y].mean()),
        fpr=float(hit[~y].mean()),
    )


def forecasts(root, data, ix, where, selected):
    """Return predictions for the requested (row indices, future horizon) pairs.

    The lagged model rewrites its context channels last. Never change the
    shared VAD or label arrays, and do not pass future outcomes to the models.
    """
    data_small = dict(data, x=data["x"][..., :DIM])
    out = {name: {} for name in selected}

    def add(name, model, inputs):
        model.cuda().eval()
        for task, (rows, k) in selected.items():
            z = torch.cat([predict(model, inputs, i) for i in rows.split(384)])
            out[task][name] = z[:, k, 0].sigmoid().cpu().numpy()

    for key in ("webrtc", "energy"):
        states, table = control(data, ix["train"], key)
        for task, (rows, k) in selected.items():
            z = table[states[rows], k, 0]
            out[task][key] = z.sigmoid().cpu().numpy()
    add("student", Projection.load(root / "distillation/selected.pt"), data_small)
    add("challenger", Student.load(root / "hints/challenger.pt"), data_small)
    w = torch.load(root / "mimi.pt", map_location="cpu", weights_only=True)
    m = net(w["kind"])
    m.load_state_dict(w["model"])
    add("mimi", m, data)
    state = torch.load(
        root / "lagged/selected.pt", map_location="cpu", weights_only=True
    )
    lag = KINDS[state["kind"]][0]
    delay(data["x"], where, lag)
    m = factory("context")
    m.load_state_dict(state["model"])
    add("lagged", m, data)
    return out


@torch.inference_mode()
def score(root, split):
    data, ix, where = prepare(root, split, "mimi")
    selected = moments(data["x"], ix[split])
    preds = forecasts(root, data, ix, where, selected)
    out = {}
    for task, (rows, k) in selected.items():
        truth = data["y"].flatten(0, 1)[rows, k, 0].cpu().numpy()
        out[task] = {key: metrics(truth, z) for key, z in preds[task].items()}
    print(
        split,
        {
            task: (v["student"]["n"], {k: round(r["auroc"], 3) for k, r in v.items()})
            for task, v in out.items()
        },
        flush=True,
    )
    return out


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    root = Path(sys.argv[1])
    report = {s: score(root, s) for s in ("test", "transfer", "external")}
    report["challenger"] = read(root / "hints/dev.json")["challenger"]
    (root / "hints/pauses.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
