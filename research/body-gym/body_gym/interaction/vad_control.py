"""Re-score a stronger WebRTC-only baseline against exactly the original evaluation rows."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if __package__:
    from .prepare_audio import detect
else:
    from prepare_audio import detect


def example(row):
    _, v = detect(row)
    counts = v.reshape(-1, 5, 2).sum(1)[:-30]
    saved = np.load(Path("features") / (row["key"] + ".npy"))
    codes = np.stack([counts[:, 0] * 6 + counts[:, 1], counts[:, 1] * 6 + counts[:, 0]])
    assert saved.shape[:2] == codes.shape
    return row["split"], codes[:, 79:].flatten(), saved[:, 79:, 30:].reshape(-1, 24)


def run():
    rows = json.loads(Path("splits.json").read_text())
    count = np.zeros(36)
    freq = np.zeros((36, 24))
    tests = []
    with ProcessPoolExecutor(10) as pool:
        for split, code, target in pool.map(
            example, (r for r in rows if r["split"] != "dev")
        ):
            if split == "train":
                np.add.at(count, code, 1)
                np.add.at(freq, code, target)
            else:
                tests.append((code, target))
    table = (freq + 0.5) / (count[:, None] + 1)
    truth = np.concatenate([y for _, y in tests])[::5]
    pred = table[np.concatenate([c for c, _ in tests])[::5]]
    loss = -np.where(truth, np.log(pred), np.log1p(-pred)).mean(0).reshape(4, 6)
    return dict(
        n=len(truth),
        webrtc=loss.tolist(),
        primary=float(loss[:, :2].mean()),
        all_tasks=float(loss.mean()),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
