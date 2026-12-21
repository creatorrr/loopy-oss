"""Index admitted performances by the exact deliberate request present during training."""

import argparse
import json
import shutil
from pathlib import Path

from .style_bank import origin


def build(args):
    samples = []
    requests = {}
    for corpus in args.corpora:
        for path in sorted((corpus / "train").glob("*/teacher.json")):
            data = json.loads(path.read_bytes())
            moves = [
                d
                for d in data["decisions"]
                if d["kind"] in ("center", "scan", "double") and d.get("admitted")
            ]
            if not moves:
                continue
            steps = {
                s["tick"]: s
                for s in json.loads((path.parent / "episode.json").read_bytes())[
                    "steps"
                ]
            }
            for d in moves:
                row = steps[d["tick"]]
                obs = row["observation"]
                text = obs["instruction"]
                if not any(
                    r["text"] == text and r["kind"] == d["kind"]
                    for r in data["requests"]
                ):
                    continue
                requests[text] = d["kind"]
                samples.append(
                    dict(
                        kind="request/" + text,
                        system=obs["system"],
                        modes=obs["modes"],
                        direction=obs["sound_direction"][2],
                        origin=origin(obs["state"]).tolist(),
                        action=row["action"],
                    )
                )
    if set(requests.values()) != {"center", "scan", "double"}:
        raise ValueError("missing deliberate request demonstrations")
    shutil.copytree(args.checkpoint, args.output)
    (args.output / "directed-styles.json").write_text(
        json.dumps(dict(requests=requests, samples=samples), separators=(",", ":"))
    )
    print(len(samples), sorted(requests))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("corpora", type=Path, nargs="+")
    build(p.parse_args())
