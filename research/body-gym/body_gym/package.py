"""Complete a saved adapter with the replay contract and audited split manifest."""

import argparse
import json
import shutil
from pathlib import Path

from .backbones import checkpoint_config
from .controller import FIELDS, LIMIT, NAMES


def package(checkpoint, split_manifest):
    backbone = checkpoint_config(checkpoint)
    model, revision = backbone["model"], backbone["revision"]
    config = checkpoint / "adapter" / "adapter_config.json"
    adapter = json.loads(config.read_text())
    adapter.update(base_model_name_or_path=model, revision=revision)
    config.write_text(json.dumps(adapter, indent=2) + "\n")
    spec = dict(
        base_model=model,
        revision=revision,
        max_images=6,
        image_size=[320, 180],
        max_soft_tokens_per_image=70,
        audio_rate=16000,
        audio_seconds=2,
        pose_fields=FIELDS,
        axes=NAMES,
        axis_scale=LIMIT.tolist(),
        max_slots=4,
        max_horizon_seconds=2,
        writer_hz=50,
        policy_hz=4,
        seed=720,
        learning_rates={"lora": 0.0001, "head": 0.0008},
        loss_weights={"target": 8, "duration": 4},
    )
    diverse = (checkpoint / "context_head.pt").is_file()
    if diverse:
        training = json.loads((checkpoint / "training.json").read_text())
        spec.update(
            max_images=7,
            raw_image_count=6,
            optional_dashboard_size=[768, 768],
            action_readout="multimodal head with directive, affect and numeric-state residual",
            seed=training["seed"],
            learning_rates={
                "lora": 6e-5 * training.get("lr_scale", 1),
                "heads": 4e-4 * training.get("lr_scale", 1),
            },
        )
        if "hud_examples" in training:
            spec["hud_examples"] = training["hud_examples"]
        if backbone["spatial"]:
            spec.update(
                sound_direction=[
                    "valid",
                    "speech",
                    "lateral_positive_left",
                    "receipt_age_fraction",
                ],
                max_direction_age_s=0.4,
                learning_rates={"heads": 0.0005},
                training_method=training["method"],
            )
    (checkpoint / "policy.json").write_text(json.dumps(spec, indent=2) + "\n")
    shutil.copyfile(split_manifest, checkpoint / "splits.json")
    replay = (
        'python -m body_gym.evaluate_curriculum "$EPISODES" "$BAKES" review.json --checkpoint "$CHECKPOINT"\n'
        'python -m body_gym.review_curriculum "$EPISODES" "$BAKES" review.mp4 --predictions review.json\n'
        if diverse
        else 'python -m body_gym.evaluate "$BAKES" "$CHECKPOINT" review --modes model --family demo --episodes 1 --record 0\n'
    )
    (checkpoint / "REPLAY.md").write_text(
        "# Replay the body policy\n\n"
        "Install the Reachy checkout and its research/body-gym training extra. "
        "Set CHECKPOINT to this directory and BAKES to the directory containing the six baked rooms. "
        + (
            "Set EPISODES to the extracted corpus with its design.json. "
            if diverse
            else ""
        )
        + "Run the commands from a writable working directory.\n\n"
        "```bash\n"
        f"hf download {model} --revision {revision}\n" + replay + "```\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("splits", type=Path)
    args = parser.parse_args()
    package(args.checkpoint, args.splits)
