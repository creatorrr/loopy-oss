"""Replay saved live_worker wire payloads in fresh Mac processes using packed Metal GEMMs."""

import argparse
import io
import json
import os
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def pack_linears(policy, fmt):
    import torch
    from torch import nn

    class Packed(nn.Module):
        def __init__(self, linear):
            super().__init__()
            weight = linear.weight.detach().float()
            self.bias = linear.bias
            self.out_features, self.in_features = weight.shape
            if fmt == "int8":
                scales = weight.abs().amax(1).clamp_min(1e-10) / 127
                packed = (
                    (weight / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
                )
            else:
                blocks = weight.reshape(self.out_features, -1, 32)
                signed_max = blocks.gather(-1, blocks.abs().argmax(-1, keepdim=True))
                delta = signed_max / -8
                safe = torch.where(delta == 0, 1.0, delta)
                codes = (
                    ((blocks / safe) + 8.5)
                    .floor()
                    .clamp(0, 15)
                    .to(torch.uint8)
                    .reshape_as(weight)
                )
                pairs = ((codes[:, ::2] << 4) | codes[:, 1::2]).contiguous()
                packed = torch._convert_weight_to_int4pack(pairs, 8)
                scales = torch.cat((delta, torch.zeros_like(delta)), -1).transpose(0, 1)
            self.register_buffer("packed", packed)
            self.register_buffer("scales", scales.to(linear.weight.dtype).contiguous())

        def forward(self, x):
            import torch

            flat = x.reshape(-1, self.in_features).contiguous()
            if fmt == "int8":
                out = torch._weight_int8pack_mm(flat, self.packed, self.scales)
            else:
                out = torch._weight_int4pack_mm(flat, self.packed, 32, self.scales)
            if self.bias is not None:
                out = out + self.bias
            return out.reshape(*x.shape[:-1], self.out_features)

    count = nparam = 0
    for name, layer in list(policy.backbone.named_modules()):
        if (
            ".language_model.layers." not in name
            or ".lora_" in name
            or type(layer) is not nn.Linear
        ):
            continue
        if layer.in_features % 128 or layer.out_features % 8:
            continue
        parent, child = name.rsplit(".", 1)
        setattr(policy.backbone.get_submodule(parent), child, Packed(layer))
        count += 1
        nparam += layer.weight.numel()
    if not count:
        raise ValueError("No eligible text layers")
    return count, nparam


def pack_layer_lookup(policy, fmt):
    """Store only the per-layer table packed. Decode the rows selected by this request."""
    import torch
    from torch import nn

    class PackedLookup(nn.Module):
        def __init__(self, embedding):
            super().__init__()
            rows, width = embedding.weight.shape
            self.dtype = embedding.weight.dtype
            device = embedding.weight.device
            self.register_buffer("scale", embedding.embed_scale.to(self.dtype))
            four = fmt == "lookup4"
            self.register_buffer(
                "codes",
                torch.empty(
                    (rows, width // 2 if four else width),
                    device=device,
                    dtype=torch.uint8 if four else torch.int8,
                ),
            )
            self.register_buffer(
                "steps",
                torch.empty((rows, width // 64), device=device, dtype=self.dtype),
            )
            limit = 7 if four else 127
            for start in range(0, rows, 256):
                block = (
                    embedding.weight[start : start + 256]
                    .float()
                    .reshape(-1, width // 64, 64)
                )
                step = block.abs().amax(-1).clamp_min(1e-12) / limit
                codes = (
                    (block / step.unsqueeze(-1))
                    .round()
                    .clamp(-limit, limit)
                    .reshape(-1, width)
                )
                if four:
                    codes = (codes + 8).to(torch.uint8)
                    codes = (codes[:, ::2] << 4) | codes[:, 1::2]
                self.codes[start : start + 256] = codes
                self.steps[start : start + 256] = step
                if start % 4096 == 0:
                    torch.mps.synchronize()

        def forward(self, ids):
            codes = self.codes[ids]
            if fmt == "lookup4":
                codes = (
                    torch.stack((codes >> 4, codes & 15), -1).flatten(-2).to(self.dtype)
                    - 8
                )
            else:
                codes = codes.to(self.dtype)
            blocks = codes.unflatten(-1, (-1, 64))
            return (blocks * self.steps[ids].unsqueeze(-1)).flatten(-2) * self.scale

    name, module = next(
        (n, m)
        for n, m in policy.backbone.named_modules()
        if n.endswith(".embed_tokens_per_layer")
    )
    parent, child = name.rsplit(".", 1)
    setattr(policy.backbone.get_submodule(parent), child, PackedLookup(module))
    return 1, module.weight.numel()


def process_footprint():
    """Sample Darwin rusage_info_v0. The footprint includes charged private Metal pages."""
    import ctypes

    class RUsageInfo(ctypes.Structure):
        _fields_ = [
            ("uuid", ctypes.c_ubyte * 16),
            ("before_footprint", ctypes.c_uint64 * 7),
            ("footprint", ctypes.c_uint64),
            ("process_times", ctypes.c_uint64 * 2),
        ]

    result = RUsageInfo()
    if (
        ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(
            os.getpid(), 0, ctypes.byref(result)
        )
        != 0
    ):
        raise OSError("Could not read Darwin process footprint")
    return result.footprint


def worker(args):
    site = (
        Path.home() / ".local/share/loopy/simulator-venv/lib/python3.12/site-packages"
    )
    os.environ.setdefault(
        "GI_TYPELIB_PATH", str(site / "gstreamer_python/lib/girepository-1.0")
    )
    sys.path.append(str(site))
    import gc

    import psutil
    import torch
    from body_gym import live_worker
    from body_gym import policy as api

    policy_type = api.Policy
    memory = {}
    models = []
    forwards = []
    calls = [0]

    def construct(device, path):
        assert device == "mps"
        base = None
        if args.fmt.startswith("qat") or args.fmt == "bolt":
            from huggingface_hub.constants import HF_HUB_CACHE

            if args.fmt == "bolt":
                repo = "nvidia--NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"
                revision = "49843eed8db1f1c616c47af75cfd36e07aec0667"
            else:
                repo = "google--gemma-4-E4B-it-qat-q4_0-unquantized"
                revision = "476025a01dbf99361c062bbeca3d6a76bb4c4566"
            base = Path(HF_HUB_CACHE) / ("models--" + repo) / "snapshots" / revision
        elif args.fmt == "boltgguf":
            base = Path.home() / "loopy-body-gym/bolt-q4km-effective-v53"
        p = policy_type(device, path, base=base)
        with torch.no_grad():
            if args.fmt in ("int8", "int4", "qat4"):
                memory["layers"], memory["parameters"] = pack_linears(p, args.fmt)
            elif args.fmt == "lookupfile":
                from body_gym.backbones import weights
                from body_gym.mapped_lookup import map_per_layer_embedding

                memory["layers"] = 1
                memory["parameters"] = map_per_layer_embedding(
                    p.backbone, weights(p.config["model"])
                )
            elif args.fmt.startswith("lookup"):
                memory["layers"], memory["parameters"] = pack_layer_lookup(p, args.fmt)
        gc.collect()
        torch.mps.synchronize()
        torch.mps.empty_cache()
        memory["weight_bytes_mps"] = torch.mps.current_allocated_memory()

        def count_forward(module, inputs, outputs):
            calls[0] += 1

        p.backbone.register_forward_hook(count_forward)
        models.append(p)
        return p

    old_reply = live_worker.reply

    def emit(request_id, result):
        torch.mps.synchronize()
        for key, value in (
            ("max_live_mps", torch.mps.current_allocated_memory()),
            ("peak_driver_bytes", torch.mps.driver_allocated_memory()),
            ("peak_sampled_rss", psutil.Process().memory_info().rss),
            ("peak_sampled_footprint", process_footprint()),
        ):
            memory[key] = max(memory.get(key, 0), value)
        forwards.append(calls[0])
        calls[0] = 0
        old_reply(request_id, result)

    api.Policy = construct
    live_worker.reply = emit
    sys.argv = [sys.argv[0], str(args.checkpoint)]
    live_worker.main()
    memory["process_maxrss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory["forwards_per_input"] = forwards
    if args.block == "b":
        # Outside the timing window. Force multimodal prefill even on a cached action.
        feats = {}
        inputs = sorted((args.directory / "inputs").glob("*.npz"))
        for path in inputs[8::23]:
            with np.load(path, allow_pickle=False) as payload:
                obs = json.loads(str(payload["metadata"]))
                obs.update({key: payload[key] for key in ("rgb", "audio", "own_audio")})
                if "hud_jpeg" in payload:
                    from PIL import Image

                    with Image.open(io.BytesIO(payload["hud_jpeg"].tobytes())) as hud:
                        obs["hud"] = np.asarray(hud.convert("RGB"))
            with torch.inference_mode():
                model = models[0]
                feature = model.features([obs])[0, : model.norm.normalized_shape[0]]
                feats[path.name] = feature.cpu().numpy()
        np.savez_compressed(args.directory / f"hidden-{args.fmt}.npz", **feats)
    return memory


def replay(args):
    inputs = sorted((args.directory / "inputs").glob("*.npz"))
    if args.block == "c":
        # Same within-episode exposure positions for all short confirmation runs.
        by_episode = {}
        for path in inputs:
            by_episode.setdefault(path.stem.split("-", 1)[1], []).append(path)
        inputs = sorted(
            path
            for group in by_episode.values()
            for path in [
                group[i]
                for i in np.unique(np.linspace(0, len(group) - 1, 6, dtype=int))
            ]
        )
    if not inputs:
        raise RuntimeError("empty input panel")
    cmd = [
        sys.executable,
        "-u",
        __file__,
        args.fmt,
        str(args.directory),
        str(args.checkpoint),
        "--worker",
        "--block",
        args.block,
    ]
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    rows = []
    try:
        ready = child.stdout.readline()
        if ready != b"READY\n":
            raise RuntimeError(f"worker startup failed: {ready!r}")
        for path in inputs:
            with np.load(path, allow_pickle=False) as payload:
                buf = io.BytesIO()
                np.savez(buf, **payload)
            data = buf.getvalue()
            start = time.perf_counter()
            child.stdin.write(struct.pack(">I", len(data)) + data)
            child.stdin.flush()
            response = child.stdout.readline()
            elapsed = time.perf_counter() - start
            rows.append(
                dict(input=path.name, time=elapsed, result=json.loads(response))
            )
            if len(rows) % 20 == 0:
                print(
                    f"{len(rows)}/{len(inputs)} requests", file=sys.stderr, flush=True
                )
        child.stdin.close()
        if child.wait() != 0:
            raise RuntimeError("worker exited unsuccessfully")
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "fmt",
        choices=(
            "bf16",
            "int8",
            "int4",
            "qat4",
            "qatbf16",
            "lookup4",
            "lookup8",
            "bolt",
            "boltgguf",
            "lookupfile",
        ),
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--block", default="a")
    args = parser.parse_args()
    part = "memory" if args.worker else "outputs"
    res = worker(args) if args.worker else replay(args)
    (args.directory / f"{args.block}-{args.fmt}-{part}.json").write_text(
        json.dumps(res)
    )
