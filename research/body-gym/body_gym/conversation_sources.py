"""Prepare split-specific speech and pinned, unanchored gesture candidates offline."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SPLITS = ("train", "validation", "test")
# Shared communicative acts, different utterances, speakers and situations in each split.
LINES = {
    "yes": (
        "Absolutely.|I think so, yes.|Oh, definitely.|That sounds right.",
        "Yes, I agree.|Certainly.",
        "Exactly right.|I'd say yes.",
    ),
    "no": (
        "Hmm, actually no.|I don't think so.|No, I changed my mind.|Probably not.",
        "On second thought, no.|I disagree.",
        "No, let's leave it.|Actually, I doubt it.",
    ),
    "quote": (
        "She said yes yesterday.|The password was no.|He wrote absolutely.|It says no on the label.",
        "They called it a yes vote.|She quoted the word no.",
        "He spelled out yes.|I heard her say no.",
    ),
    "unsure": (
        "Hmm, I'm not quite sure.|Maybe, let me think.|Oh, I wonder.|Wait, was that it?",
        "Uh, possibly.|I'm a little uncertain.",
        "Huh, could be.|Hmm, give me a moment.",
    ),
    "ask": (
        "Nod twice for me.|Could you nod twice?|Please give two nods.|Two little nods, please.",
        "Nod two times.|Give me a double nod.",
        "Can you nod twice now?|Show me two nods.",
    ),
    "again": (
        "Again, please.|Once more.",
        "Do it again.|Repeat that.",
        "One more time.|Again, Loopy.",
    ),
    "talk": (
        "How about the window?|There is someone over here.|Look at this picture.|It is quiet today.",
        "Can we talk about the garden?|Here's another thought.",
        "Have you seen this before?|Come listen to this.",
    ),
}
MOTIONS = {
    "nod": "Nod once and return to your starting pose.",
    "shake": "Shake your head from side to side once and return to center.",
    "tilt": "Tilt your head slightly to the right and hold it.",
    "ear": "Raise the left antenna slightly and hold it.",
}


def phrases(split, act):
    return LINES[act][SPLITS.index(split)].split("|")


def voices(output):
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        snapshot_download(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            revision="0c0e3051f131929182e2c023b9537f8b1c68adfe",
        ),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    for si, split in enumerate(SPLITS):
        dest = output / split
        dest.mkdir(exist_ok=True, parents=True)
        for act in LINES:
            for i, line in enumerate(phrases(split, act)):
                file = dest / f"{act}-{i}.wav"
                if file.exists():
                    continue
                torch.manual_seed(982 + si * 100 + i)
                speaker = (("Ryan", "Vivian"), ("Aiden", "Serena"), ("Dylan", "Sohee"))[
                    si
                ][i % 2]
                style = (
                    "Quietly hesitate and pause."
                    if act == "unsure"
                    else (
                        "Warm conversational delivery."
                        if i % 2
                        else "Speak gently, with clear natural emphasis."
                    )
                )
                waves, rate = model.generate_custom_voice(
                    text=line,
                    speaker=speaker,
                    language="English",
                    instruct=style,
                    max_new_tokens=220,
                )
                samples = resample_poly(waves[0], 16000, rate)
                wavfile.write(
                    file.with_suffix(".partial"),
                    16000,
                    np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2"),
                )
                file.with_suffix(".partial").replace(file)
                print(file, flush=True)


def candidates(output):
    from inference.pipeline import MotionPipeline

    pipe = MotionPipeline("cuda")
    output.mkdir(parents=True, exist_ok=True)
    for name, prompt in MOTIONS.items():
        for seed in (13, 37):
            prefix = output / f"{name}-{seed}.npz"
            if prefix.exists():
                continue
            origin = dict.fromkeys(
                ("x", "y", "z", "roll", "pitch", "yaw", "body", "right", "left"), 0.0
            )
            try:
                pipe.generate(prompt, current_pose=origin, seed=seed).save(prefix)
            except ValueError as exc:
                print(name, str(exc), flush=True)
    (output / "pipeline.json").write_text(json.dumps(pipe.config, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("voices", "candidates"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    (voices if args.kind == "voices" else candidates)(args.output)
