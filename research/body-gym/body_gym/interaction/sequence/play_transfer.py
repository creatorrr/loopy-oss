"""Feed recorded outputs of the trained controller through the Play arbiter.

Keep all scheduled proposals, including silence, release and the style-specific
waypoints. Do not substitute a different checkpoint's answer to a quiet turn.
This checks the composition, not online re-prediction after the body changes.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .play_replay import run, serialize
from .scenes import catalog

PANELS=("generated-test","generated-prospective")


def outcomes(record):
    return [(e["t"], e["action"].get("playback_gesture") or e.get("decision"))
            for e in record["events"] if e["status"]=="admitted" and
            (e["action"].get("playback_gesture") or e.get("decision") in ("quotation","double-take"))]


def replay(root):
    summaries={}
    for panel in ("extras", *PANELS):
        rows=[]
        for scene in catalog(panel,root,"vivid"):
            filename=scene.key+".json"
            if panel=="extras" and scene.key!="change-02-0":
                continue
            src=json.loads((root/panel/"vivid"/filename).read_bytes())
            if any(e["t"]%12 or e["start"]!=e["t"]+src["delay"] for e in src["events"]):
                raise ValueError(f"Requires a fixed speech clock {scene.key}")
            ref=json.loads((root/panel/"final-brisk"/filename).read_bytes())
            data,sim=run(scene,src,"auto")
            assert data["profile"]=="playful"
            assert not data["extra_calls"] and not data["skipped_calls"]
            for e,old in zip(data["events"],src["events"],strict=True):
                assert all(e[k]==old[k] for k in ("t","start","action"))
                if old.get("accent"):
                    e["accent"]=old["accent"]
                if old.get("speech_style"):
                    e["speech_style"]=old["speech_style"]
                if old.get("decision")=="return" and old["action"]["count"]:
                    e["decision"]="return"
            folder=root/panel/"transfer-play"
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/(scene.key+".npz"),controls=sim.controls,commands=sim.commands,measured=sim.poses)
            (folder/filename).write_text(json.dumps(data,default=serialize,allow_nan=False))
            row=dict(id=scene.key,expected=scene.target,decisions=len(data["events"]),trained=outcomes(src),
                     original=outcomes(ref),transfer=outcomes(data),changed_shapes=data["played"],
                     errors=[(e["t"],e.get("reason")) for e in data["events"] if e["status"]=="rejected"])
            rows.append(row)
            print(scene.key, row["transfer"], row["errors"],flush=True)
        summaries[panel]=dict(rows=rows,decisions=sum(x["decisions"] for x in rows),
                              rejections=Counter(err for x in rows for t,err in x["errors"]))
    (root/"play-transfer.json").write_text(json.dumps(summaries,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    replay(p.parse_args().root)
