"""Test the NVIDIA Q4_K_M GGUF, Loopy LoRA, AV projector and optional DFlash target."""

import argparse
import base64
import contextlib
import io
import json
import subprocess
import time
import urllib.request
import wave
from pathlib import Path

import gguf
import numpy as np
from PIL import Image
from safetensors import safe_open


def adapter(source, output):
    name_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.GEMMA4, 42)
    config = json.loads((source / "adapter_config.json").read_text())
    w = gguf.GGUFWriter(output, "gemma4")
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(config["lora_alpha"]))
    with safe_open(source / "adapter_model.safetensors", framework="pt") as f:
        for key in f.keys():
            mod, suffix = key.split(".lora_")
            name = name_map.get_name(
                mod.replace("base_model.model.language_model.", "model.") + ".weight",
                try_suffixes=(".weight",),
            )
            if not name or suffix not in ("A.weight", "B.weight"):
                raise ValueError(key)
            w.add_tensor(
                name + ".lora_" + suffix[0].lower(), f.get_tensor(key).float().numpy()
            )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def call(port, route, payload=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}",
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


@contextlib.contextmanager
def server(binary, target, args, log, port):
    cmd = [
        str(binary),
        "-m",
        str(target),
        "--port",
        str(port),
        "-ngl",
        "999",
        "-c",
        "4096",
        "-np",
        "1",
        *args,
    ]
    with log.open("w") as f:
        process = subprocess.Popen(cmd, stdout=f, stderr=f)
        try:
            for _ in range(180):
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited. See {log}")
                try:
                    if call(port, "health")["status"] == "ok":
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(log)
            yield
        finally:
            process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def embedding(port, value):
    response = call(port, "v1/embeddings", dict(input=value))
    return np.array(response["data"][0]["embedding"], dtype=np.float32)


def modalities(folder):
    with np.load(next((folder / "replay/inputs").glob("*-visual-wave.npz"))) as f:
        frame = f["rgb"][-1]
    with np.load(sorted((folder / "replay/inputs").glob("*-line-27.npz"))[9]) as f:
        pcm = f["own_audio"]

    def image(frame):
        b = io.BytesIO()
        Image.fromarray(frame).save(b, format="JPEG")
        return dict(
            type="image_url",
            image_url=dict(
                url="data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
            ),
        )

    def audio(signal):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())
        return dict(
            type="input_audio",
            input_audio=dict(
                data=base64.b64encode(buf.getvalue()).decode(), format="wav"
            ),
        )

    text = dict(type="text", text="Observe this frame and listen to Loopy's voice.")
    return {
        k: [dict(content=[image(im), audio(a), text])]
        for k, im, a in [
            ("paired", frame, pcm),
            ("blank", np.zeros_like(frame), pcm),
            ("silence", frame, np.zeros_like(pcm)),
        ]
    }


def run(folder, binary, stage):
    cache = Path.home() / ".cache/huggingface/hub"
    target = next(
        cache.glob("*NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/snapshots/0e5d71*/*Q4_K_M.gguf")
    )
    project = next(target.parent.glob("*mmproj*"))
    draft = next(
        cache.glob("*NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash/snapshots/0949a*/*.gguf")
    )
    port = 18463 if stage == "embed" else 18464
    if stage == "embed":
        lora = folder / "loopy-v52-lora.gguf"
        adapter(folder / "adapter", lora)
        with server(
            binary,
            target,
            [
                "--lora",
                str(lora),
                "--mmproj",
                str(project),
                "--embedding",
                "--pooling",
                "last",
            ],
            folder / "gguf-embeddings.log",
            port,
        ):
            panel = json.loads((folder / "bolt-spoken-panel.json").read_text())
            rows = []
            with np.load(folder / "spoken-control.npz") as f:
                coef, bias, margin = f["coef"], f["bias"], f["margin"]
            vectors = []
            for item in panel:
                start = time.perf_counter()
                vector = embedding(port, item["tokens"])
                scores = vector @ coef.T + bias
                seconds = time.perf_counter() - start
                best, second = np.argsort(scores)[-2:][::-1]
                label = (
                    ("none", "hold", "release")[best]
                    if scores[best] - scores[second] >= margin[best]
                    else "none"
                )
                rows.append(
                    dict(
                        text=item["text"],
                        expected=item["label"],
                        label=label,
                        seconds=seconds,
                    )
                )
                vectors.append(vector)
            (folder / "native-spoken.json").write_text(json.dumps(rows))
            np.save(folder / "gguf-spoken-vectors.npy", vectors)
            probes = {
                k: embedding(port, request) for k, request in modalities(folder).items()
            }
            (folder / "gguf-av.json").write_text(
                json.dumps({k: float(probes["paired"] @ v) for k, v in probes.items()})
            )
    else:
        results = {}
        for name, extra in [
            ("target", []),
            (
                "draft",
                [
                    "--spec-draft-model",
                    str(draft),
                    "--spec-type",
                    "draft-dflash",
                    "--spec-draft-n-max",
                    "7",
                    "--spec-draft-ngl",
                    "999",
                ],
            ),
        ]:
            with server(
                binary, target, extra, folder / (name + "-generation.log"), port
            ):
                trials = []
                for prompt in (
                    "A tabletop companion robot should greet a visitor. A short plan is",
                    "Write a numbered list of five ways a robot can show curiosity.",
                ):
                    q = dict(
                        prompt=prompt,
                        n_predict=64,
                        temperature=0.0,
                        seed=91,
                        cache_prompt=False,
                    )
                    reply = call(port, "completion", q)
                    trials.append(
                        dict(
                            prompt=prompt,
                            tokens=reply["tokens_predicted"],
                            timings=reply["timings"],
                            content=reply["content"],
                        )
                    )
                results[name] = trials
                (folder / "native-generation.json").write_text(
                    json.dumps(results, indent=2)
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("stage", choices=("embed", "generate"))
    a = p.parse_args()
    run(a.folder, a.binary, a.stage)
