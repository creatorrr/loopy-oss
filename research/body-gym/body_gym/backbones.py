"""Pinned backbones supported by the standalone simulator worker."""

import json
import os
from pathlib import Path

MODEL = "google/gemma-4-E2B-it"
E4B = "google/gemma-4-E4B-it"
UNIFIED = "google/gemma-4-12B-it"
MOE = "google/gemma-4-26B-A4B-it"
REVISIONS = {
    UNIFIED: "43c9d014b231474fa7212dbb48a762566c2b255d",
    MOE: "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    MODEL: "4adf15748de9e1a0097b6274cee9c15836c41c37",
    E4B: "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
}
REVISION = REVISIONS[MODEL]


def checkpoint_config(checkpoint=None, model=None):
    path = Path(checkpoint) / "backbone.json" if checkpoint else None
    if path is not None and path.exists():
        config = json.loads(path.read_text())
        if model and model != config["model"]:
            raise ValueError("checkpoint and requested Gemma backbone differ")
    else:
        # All checkpoints produced before backbone selection use E2B.
        name = MODEL if checkpoint else (model or MODEL)
        if model and model != name:
            raise ValueError("legacy checkpoint requires E2B")
        config = dict(model=name, revision=REVISIONS[name], spatial=False)
    if REVISIONS.get(config["model"]) != config["revision"]:
        raise ValueError("unsupported checkpoint revision")
    return config


def weights(model=MODEL, *, download=False):
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN")
    if download and not token:
        project_env = Path(__file__).resolve().parents[3] / ".env"
        if project_env.is_file():
            from dotenv import dotenv_values

            token = dotenv_values(project_env).get("HF_TOKEN")

    return snapshot_download(
        model,
        token=token,
        revision="911407f4214e0e1d82085af863093ec0b66f9cd6"
        if model == "openai/whisper-base.en"
        else REVISIONS[model],
        local_files_only=not download,
        allow_patterns=["*.json", "*.jinja", "*.model", "*.safetensors"],
    )
