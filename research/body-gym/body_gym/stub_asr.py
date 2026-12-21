"""Read bounded 16 kHz mono utterances from the stub's private pipe."""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from body_gym.backbones import weights
    path = weights("openai/whisper-base.en")
    torch.set_num_threads(2)
    processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(path, local_files_only=True).eval()
    print("READY", flush=True)
    stream = sys.stdin.buffer
    while header := stream.read(4):
        size, = struct.unpack(">I", header)
        if size % 2 or not 0 < size <= 192000:
            raise ValueError("Invalid microphone utterance length")
        pcm = stream.read(size)
        if len(pcm) != size:
            break
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        inputs = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            tokens = model.generate(inputs.input_features, max_new_tokens=40, do_sample=False)
        print(json.dumps(processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()), flush=True)


if __name__ == "__main__":
    main()
