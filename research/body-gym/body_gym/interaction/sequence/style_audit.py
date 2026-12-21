"""Inspect full phrases, and the prefixes held by the actual speech clock at admission."""

import json
import sys
from collections import Counter
from pathlib import Path

from .mechanism import Recorded
from .rollout import Simulator
from .scenes import catalog
from .variety import Reader, first, pick, prefixes


def decisions(reader, root, panel, arm):
    for scene in catalog(panel, root):
        if scene.role != "own" or len(scene.speaker) != 1:
            continue
        path = root / panel / arm / (scene.key + ".json")
        log = json.loads(path.read_bytes())
        driver = Simulator(Recorded(log), scene)
        raw = "".join(m["text"] for m in scene.speaker[0][2]).strip()
        texts = prefixes(raw)
        if not texts:
            raise ValueError("No playback marks")
        votes = [pick(reader.read(t)) for t in texts]
        item = dict(
            id=scene.key,
            target=scene.target,
            final=votes[-1],
            early=first(votes),
            double=first(votes, 2),
            admitted=[],
        )
        for event in log["events"]:
            act = event["action"].get("playback_gesture")
            if event["status"] != "admitted" or not act:
                continue
            driver.tick = event["t"]
            driver.capture()
            obs = driver.body.marked_playback.observation(driver.now())
            if obs.get("playback_phrase") != event["phrase"]:
                raise ValueError("Different speech clock")
            words = obs.get("playback_words", "").strip()
            context = (obs.get("playback_prior_words", "") + words).strip()
            gesture, p, _ = reader.read(words)
            item["admitted"].append(
                dict(
                    t=driver.tick,
                    gesture=act,
                    words=len(words.split()),
                    style=gesture,
                    style_p=p,
                    prefix=pick(reader.read(context)),
                )
            )
        yield item


def metrics(items):
    quiet = [r for r in items if r["target"] == "wait"]
    return dict(
        n=len(items),
        still=len(quiet),
        false={
            k: sum(r[k] != "none" for r in quiet) for k in ("early", "double", "final")
        },
        counts={
            k: dict(Counter(r[k] for r in items)) for k in ("early", "double", "final")
        },
        proposals=dict(
            Counter(
                e["gesture"] + "/" + (e["style"] if e["style_p"] >= 0.80 else "default")
                for r in items
                for e in r["admitted"]
            )
        ),
    )


def run(folder):
    reader = Reader(folder / "variety" / "model")
    f = folder / "pin" / folder.name
    b = folder / "synthetic" / folder.name
    answer = {}
    for panel, root, arm in (
        ("test", f, "inflection"),
        ("prospective", f, "inflection"),
        ("extras", b, "tempo"),
    ):
        rows = list(decisions(reader, root, panel, arm))
        answer[panel] = dict(rows=rows, metrics=metrics(rows))
        print(
            panel,
            answer[panel]["metrics"]["false"],
            answer[panel]["metrics"]["proposals"],
            flush=True,
        )
    return answer


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "variety" / "loopy.json").write_text(
        json.dumps(run(root), indent=2, allow_nan=False)
    )
