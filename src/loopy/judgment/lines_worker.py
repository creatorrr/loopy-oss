"""Private stdin/stdout worker that tells what kind of line is being said. No conversation, network, robot or files but its model.

    python -I -u lines_worker.py MODEL_FOLDER

A request is one line of JSON, {"id": any, "texts": ["room: Hey Loopy, ..."]}, and so is the answer, {"id": the same, "p": [[..], ..]}:
the chance of each kind in the order of ``names`` in the first line it prints. It needs torch and transformers.
"""

import json
import os
import sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


class Lines:
    def __init__(self, folder):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        about = json.loads((Path(folder) / "reader.json").read_text())
        self.torch, self.heat, self.names = torch, about["heat"], about["names"]
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        kind = torch.float32 if self.device == "cpu" else torch.float16
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.net = AutoModelForSequenceClassification.from_pretrained(folder, dtype=kind, local_files_only=True).to(self.device).eval()
        self.allowed = {who: torch.tensor([w == who for w, _ in self.names], device=self.device) for who in ("loopy", "room")}

    def __call__(self, texts):
        torch = self.torch
        with torch.inference_mode():
            x = self.tok(texts, padding=True, truncation=True, max_length=96, return_tensors="pt").to(self.device)
            out = self.net(**x).logits.float() / self.heat
            may = torch.stack([self.allowed[t.split(":")[0]] for t in texts])
            return out.masked_fill(~may, -1e4).softmax(-1).cpu().tolist()


def main():
    read = Lines(sys.argv[1])
    for text in ("room: Hello", "room: Hello there, Loopy, how was your day? " * 3):  # the first passes are slow
        read([text])
    print(json.dumps({"names": read.names, "device": read.device}), flush=True)
    for line in sys.stdin:
        ask = json.loads(line)
        print(json.dumps({"id": ask["id"], "p": [[round(v, 4) for v in row] for row in read(ask["texts"])]}), flush=True)


if __name__ == "__main__":
    main()
