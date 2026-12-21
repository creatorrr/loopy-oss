"""Synthetic-only Gemma inference over a foreground SSH pipe, using existing adapters.

Only the comparison driver imports the client. There is no network listener or
service. The normal Mac worker and the main simulator need neither this module
nor a remote connection.
"""

import hashlib
import struct
import subprocess
import sys
import zlib
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load, save

HEADER = struct.Struct(">cI")
LIMIT = 32 * 1024 * 1024
DEFAULT = b"d"
SPEECH = b"s"
SYNTHETIC = frozenset(
    (
        "fresh",
        "audition",
        "encore",
        "answer",
        "forks",
        "finals",
        "curtain",
        "heldout",
        "duet",
        "clauses",
        "prefix",
        "brief",
        "brief-200",
        "brief-360",
        "word-stops",
        "brief-stops",
        "pauses",
        "story-120",
        "story-200",
        "story-360",
        "story-quarter",
        "story-stops",
        "extras",
        "generated-test",
        "generated-prospective",
        "revision-stops",
        "palette",
        "registers",
        "style-stops",
    )
)


def synthetic_worker(
    host, root, panels, checkpoint=None, *, paired=False, gpu=0, director=None
):
    """The only remote evaluation entry point. Never mix results with Mac runs."""
    from ..panel import CHECKPOINT
    from .verify import fixtures

    if type(gpu) is not int or gpu not in range(4):
        raise ValueError("Unexpected GPU index")
    if not panels or set(panels) - SYNTHETIC or root.parent.name != "synthetic":
        raise ValueError("Only generated dialogue in a separate synthetic folder")
    if any((root / name).is_symlink() for name in panels):
        raise ValueError("Use a separate output for each panel")
    if {"audition", "encore", "answer", "forks", "finals", "curtain"}.intersection(
        panels
    ):
        from ..acting.stimuli import panels as audition_panels

        if len(panels) != 1 or not list(audition_panels(root, None, panels)):
            raise ValueError("Requires a separate verified audition")
    else:
        fixtures(
            root,
            extras=bool({"extras", "revision-stops"}.intersection(panels)),
            palette=bool({"palette", "style-stops"}.intersection(panels)),
            registers="registers" in panels,
        )
    return subprocess.Popen(
        [
            "mac",
            "sh",
            "-c",
            'sdk="$HOME/.local/share/loopy/simulator-venv/lib/python3.12/site-packages"; gst="$sdk/gstreamer_python/lib"; export PYTHONPATH="$PWD/src:$PWD/research/body-gym:$gst/python3.12/site-packages" GI_TYPELIB_PATH="$gst/girepository-1.0" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 LOOPY_SDK_PACKAGES="$sdk"; export LOOPY_SPEECH_DIRECTOR="$5"; exec nice -n 12 "$HOME/loopy-body-gym/env/bin/python" -u research/body-gym/body_gym/interaction/sequence/forward.py "$HOME/$1" "$2" "$3" "$4"',
            "synthetic",
            checkpoint or "loopy-body-gym/" + CHECKPOINT,
            host,
            "paired" if paired else "baseline",
            str(gpu),
            str(director or ""),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )


def encode(tensors):
    return zlib.compress(save({k: v.contiguous() for k, v in tensors.items()}), 1)


def write(pipe, kind, data):
    if len(data) > LIMIT:
        raise ValueError("Large tensor packet")
    pipe.write(HEADER.pack(kind, len(data)))
    pipe.write(data)
    pipe.flush()


def read(pipe):
    data = pipe.read(HEADER.size)
    if not data:
        return None, None
    kind, n = HEADER.unpack(data)
    if n > LIMIT:
        raise ValueError("Large tensor packet")
    blob = pipe.read(n)
    if len(blob) != n:
        raise EOFError("Incomplete tensor packet")
    return kind, load(zlib.decompress(blob))


@torch.inference_mode()
def server():
    from peft import PeftModel
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(
        "gemma",
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation={
            "audio_config": "eager",
            "vision_config": "sdpa",
            "text_config": "sdpa",
        },
    ).cuda()
    model = PeftModel.from_pretrained(backbone, "adapter", is_trainable=False)
    model.load_adapter(
        "speech-motor/adapter", adapter_name="speech_motor", is_trainable=False
    )
    model.eval()
    print("READY", flush=True)
    while True:
        kind, data = read(sys.stdin.buffer)
        if kind is None:
            return
        batch = {k: v.cuda() for k, v in data.items()}
        if kind in (DEFAULT, SPEECH):
            model.set_adapter("speech_motor" if kind == SPEECH else "default")
            model.config.text_config._attn_implementation = (
                "eager" if kind == SPEECH else "sdpa"
            )
            x = model(**batch, use_cache=False).last_hidden_state
            if kind == DEFAULT:
                # All three body-side calls consume only the final token.
                x = x[:, -1:]
        elif kind == b"w":
            x = model.get_input_embeddings().weight[batch["ids"]]
        elif kind == b"e":
            x = model.get_input_embeddings()(batch["ids"])
        else:
            raise ValueError("Unknown inference request")
        write(sys.stdout.buffer, kind, encode({"out": x.cpu()}))


class Connection:
    def __init__(self, child):
        self.child = child
        self.cache = OrderedDict()
        self.total = 0
        self.hits = 0
        if child.stdout.readline() != b"READY\n":
            raise RuntimeError("Remote model unavailable")

    def call(self, kind, inputs):
        blob = encode(inputs)
        key = (kind, hashlib.sha256(blob).digest())
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        write(self.child.stdin, kind, blob)
        tag, result = read(self.child.stdout)
        if kind != tag:
            raise RuntimeError("Missing or mismatched response")
        x = result["out"]
        self.total += 1
        self.cache[key] = x
        if len(self.cache) > 96:
            self.cache.popitem(last=False)
        return x


class Backbone(torch.nn.Module):
    def __init__(self, base, connection):
        super().__init__()
        from transformers import AutoConfig

        self.config = AutoConfig.from_pretrained(base, local_files_only=True)
        self.active_adapter = "default"
        self.connection = connection

    def load_adapter(self, path, *, adapter_name, is_trainable):
        if adapter_name != "speech_motor" or is_trainable:
            raise ValueError("Unsupported adapter")

    def set_adapter(self, name):
        if name not in ("default", "speech_motor"):
            raise ValueError(name)
        self.active_adapter = name

    def get_input_embeddings(self):
        class Lookup:
            def __init__(self, connection):
                self.connection = connection

            @property
            def weight(self):
                return self

            def __getitem__(self, ids):
                return self.connection.call(b"w", dict(ids=torch.as_tensor(ids)))

            def __call__(self, ids):
                return self.connection.call(b"e", dict(ids=ids))

        return Lookup(self.connection)

    def forward(self, *, use_cache, **inputs):
        if use_cache:
            raise ValueError("No generation")
        kind = SPEECH if self.active_adapter == "speech_motor" else DEFAULT
        return SimpleNamespace(last_hidden_state=self.connection.call(kind, inputs))


def client(host, paired, gpu):
    from body_gym import live_worker, policy
    from body_gym.interaction.sequence import paired_worker

    if not host or host.startswith("-"):
        raise ValueError("Supply the experiment host")
    torch.set_num_threads(1)
    if type(gpu) is not int or gpu not in range(4):
        raise ValueError("Unexpected GPU index")
    command = f"cd ~/loopy-expressive && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES={gpu} exec .venv/bin/python -u ../loopy-sequence/forward.py"
    with subprocess.Popen(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=12",
            "-o",
            "ServerAliveInterval=30",
            host,
            command,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:
        try:
            link = Connection(child)

            def base(path, **kwargs):
                return Backbone(path, link)

            def adapt(net, path, *, is_trainable):
                if is_trainable:
                    raise ValueError("Unexpected training request")
                return net

            with (
                patch.object(torch.backends.mps, "is_available", return_value=False),
                patch.object(
                    policy, "AutoModel", SimpleNamespace(from_pretrained=base)
                ),
                patch.object(
                    policy, "PeftModel", SimpleNamespace(from_pretrained=adapt)
                ),
            ):
                (paired_worker.main if paired else live_worker.main)()
            print(
                "Remote forwards", link.total, "cache hits", link.hits, file=sys.stderr
            )
        finally:
            child.stdin.close()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        server()
    else:
        client(sys.argv[2], sys.argv[3] == "paired", int(sys.argv[4]))
