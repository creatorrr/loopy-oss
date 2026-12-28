"""Offline demonstrations and checksum-pinned public controller installation."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import webbrowser
from pathlib import Path

from loopy.paths import CHECKOUT_ROOT as ROOT

REPOSITORY = "diwank/loopy-controller"
REVISION = "516144823925bb689937069639bc5fe43d82f945"
MODEL_HOME = Path.home() / ".local/share/loopy/models"


def verify_models(folder: Path) -> None:
    for row in (ROOT / "assets/controller.sha256").read_text().splitlines():
        digest, name = row.split("  ", 1)
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}. Download the controller again.")


def download(with_base=False):
    # A failed transfer must not replace a working installation.
    import shutil
    import tempfile

    from huggingface_hub import snapshot_download

    MODEL_HOME.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL_HOME.parent) as tmp:
        staging = Path(tmp) / "models"
        snapshot_download(REPOSITORY, revision=REVISION, local_dir=staging)
        verify_models(staging)
        if sys.platform == "darwin":
            # Play keeps Hub access offline during conversation.
            from reachy_mini.motion.recorded_move import preload_default_datasets

            for library, path in preload_default_datasets().items():
                if path is None:
                    print(f"Could not cache {library}. Retry models download for recorded moves.",
                          file=sys.stderr)
            from loopy.perception.puppy_tilt import SDKFaceDetector

            try:
                SDKFaceDetector.model_file(download=True)
            except Exception as exc:
                print(f"Could not cache the face detector ({type(exc).__name__}). Without it Loopy cannot follow faces. Retry models download.",
                      file=sys.stderr)
        if with_base:
            from body_gym.backbones import E4B, weights

            for name in [E4B, "openai/whisper-base.en"]:
                weights(name, download=True)
        if MODEL_HOME.exists():
            # Never remove local files or an active profile on upgrade.
            shutil.copytree(staging, MODEL_HOME, dirs_exist_ok=True)
        else:
            staging.rename(MODEL_HOME)
    return MODEL_HOME


def rollout(seed, desk=False):
    import numpy as np
    from body_gym.env import BodyGym
    from body_gym.teacher import demonstration
    from PIL import Image

    env = BodyGym(split="test", miniature=True, procedural=desk)
    frames = []
    try:
        obs, _ = env.reset(seed=seed, options={"family": "demo", "silent": True})
        while True:
            view = np.hstack([obs["rgb"][-1], obs["miniature"]])
            jpeg = io.BytesIO()
            Image.fromarray(view).save(jpeg, format="JPEG", quality=92)
            frames.append([round(env.tick / 50, 2), obs["instruction"],
                           base64.b64encode(jpeg.getvalue()).decode()])
            if env.tick >= round(env.seconds * 50):
                break
            obs, _, _, _, _ = env.step(demonstration(env, obs))
    finally:
        env.close()
    return frames


def render(frames, output):
    page = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>Loopy • Camera and body</title>
<style>body{background:#102524;color:#faf5eb;font:17px/1.5 system-ui;margin:8vh auto;max-width:860px;padding:1em}
small{color:#90e3bf;letter-spacing:.15em}h1{font-size:clamp(26px,5vw,42px)}
img{width:100%;border-radius:12px}div{display:flex;align-items:center;gap:1em}
input{flex:1;min-width:5em;accent-color:#90e3bf}button{background:#90e3bf;color:#102524;
border:none;border-radius:3em;padding:.75em 1.4em;font:inherit}</style>
<small>LOOPY / BODY GYM</small><h1></h1>
<img alt="Head camera on the left and simulated robot pose on the right">
<div><button>Pause</button><input type=range min=0 value=0 aria-label="Frame"><output></output></div>
<p>Left • camera view &nbsp; Right • measured pose in simulation</p>
<p>This seeded replay uses the scripted teacher. Watch for the change of target.
Each step covers about a quarter of a second of simulated time.</p>
<script>
const frames=FRAMES, range=document.querySelector('input'), button=document.querySelector('button');
range.max=frames.length-1;
function show(i){
 const [t,text,jpeg]=frames[i];range.value=i;
 document.querySelector('h1').textContent=text;
 document.querySelector('img').src='data:image/jpeg;base64,'+jpeg;
 document.querySelector('output').textContent=t.toFixed(2)+' s';
}
let play=true;
function pause(p){play=!p;button.textContent=p?'Play':'Pause'}
range.oninput=()=>{pause(true);show(+range.value)};
button.onclick=()=>pause(play);
show(0);setInterval(()=>{if(play) show((+range.value+1)%frames.length)},250);
</script></html>"""
    with output.open("x") as f:
        f.write(page.replace("FRAMES", json.dumps(frames).replace("<", r"\u003c")))


def run_lab(args):
    sys.path.insert(0, str(ROOT / "research/body-gym"))
    try:
        if args.command == "models":
            path = download(args.with_base)
        elif args.command == "demo":
            path = ROOT / "docs/films/watch.html"
        else:
            path = args.output.resolve()
            render(rollout(args.seed, args.desk), path)
        print(json.dumps({"path": str(path)}) if args.json else path)
        if not args.json and (args.command == "demo" or getattr(args, "open", False)):
            webbrowser.open(path.as_uri())
    except ImportError as e:
        raise SystemExit(f"{e}. Install the lab dependencies with uv sync --extra lab.") from e
    except (OSError, ValueError) as e:
        raise SystemExit(str(e)) from e
