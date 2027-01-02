"""Private stdin/stdout worker that answers the questions of ``decide`` on this computer. No network, robot or files but its model.

    python -I -u decide_worker.py MODEL_FOLDER

A request is one line of JSON, {"id": any, "state": what ``decide.moment`` gives}, and so is the answer,
{"id": the same, "p": [..]}: the chance of each option in the order of ``names`` in the first line it prints. It needs torch and transformers.
"""

import json
import math
import os
import sys
from pathlib import Path

VERBS = ("none", "look", "move", "think", "memory", "myself", "stop")
WAYS = ("voice", "other", "left", "right", "around", "back", "ahead")
# What it was taught, each with its options. Those of a line of her own begin with "her_". One option alone is a yes
NAMES = {"for_whom": ("loopy", "about_her", "others"), "verb": VERBS, "way": WAYS, "far": ("0", "1", "2", "3", "4"), "mended": ("no", "wrong_side", "too_far"),
         "movement": ("nod", "shake", "wave", "dance", "look_up", "look_down", "tilt", "other"), "plain": ("yes",),
         "tone": ("neutral", "teasing", "correcting", "scolding", "praise", "sad"), "takes_back": ("yes",), "wrong_name": ("yes",), "her_verb": VERBS, "her_way": WAYS}
SIZES = [len(options) for options in NAMES.values()]
LENGTHS = (96, 160, 224, 288, 384)  # words are filled up to one of these, since a graphics chip is slow with every length that is new to it


def written(state):
    """What her senses tell and what was said, as one short text."""
    now, last = state["now"], state["last_line"]
    known = [f"{name.replace('_', ' ')}: {', '.join(what) if isinstance(what, list) else what}" for name, what in now.items()]
    open_, dots = ("", "") if last["finished"] else (", not finished", " ...")
    return "\n".join([*state["talk"], "now: " + "; ".join(known), f"last line{open_}: {last['who']}: {last['words']}{dots}"])


def network(encoder):
    """The encoder, and for each question a look of its own at what the encoder made of the words."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            wide = encoder.config.hidden_size
            self.encoder, self.look, self.norm = encoder, nn.Parameter(torch.randn(len(NAMES), wide) * .02), nn.LayerNorm(wide)
            self.drop, self.out = nn.Dropout(.1), nn.Linear(wide, sum(SIZES))
            self.register_buffer("mine", torch.block_diag(*[torch.ones(1, n) for n in SIZES]), persistent=False)  # an answer comes from the look of its own question

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            seen = (h @ self.look.T.to(h.dtype)) / math.sqrt(h.shape[-1])
            seen = seen.masked_fill(attention_mask[..., None] == 0, torch.finfo(h.dtype).min).softmax(1)
            each = self.drop(self.norm(seen.transpose(1, 2) @ h))
            return (each @ self.out.weight.T.to(h.dtype) * self.mine.to(h.dtype)).sum(1) + self.out.bias.to(h.dtype)

    return Net()


class Decision:
    def __init__(self, folder):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from transformers.initialization import no_init_weights

        about = json.loads((Path(folder) / "about.json").read_text())
        self.torch, self.heat, self.lean = torch, about.get("heat", {}), about.get("lean", 0.)
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        kind = torch.float32 if self.device == "cpu" else torch.float16
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.tok.truncation_side = "left"  # the last line is the last thing to go
        with no_init_weights():  # chance numbers for all of them, only to be written over at once, took 13 of 17 seconds and 5 GB
            self.net = network(AutoModel.from_config(AutoConfig.from_pretrained(folder, local_files_only=True)))
        self.net.load_state_dict(load_file(Path(folder) / "model.safetensors"))  # and none of them may be missing
        self.net.to(self.device, kind).eval()

    def __call__(self, state, length=None):
        torch = self.torch
        ids = self.tok(written(state), truncation=True, max_length=LENGTHS[-1])["input_ids"]
        full = length or next(n for n in LENGTHS if n >= len(ids))
        with torch.inference_mode():
            x = torch.full((1, full), self.tok.pad_token_id)
            x[0, :len(ids)] = torch.tensor(ids)
            out = self.net(x.to(self.device), (torch.arange(full)[None] < len(ids)).long().to(self.device)).float().cpu()
        row = []
        for name, y in zip(NAMES, out[0].split(SIZES), strict=True):
            y = y / self.heat.get(name, 1.)
            if name == "for_whom":
                y[0] += self.lean
            row += (y.sigmoid() if len(y) == 1 else y.softmax(-1)).tolist()
        return row


def main(decision=Decision):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    decide = decision(sys.argv[1])
    for length in LENGTHS * 2:  # the first pass of each length is slow
        decide(dict(talk=["person 1: Hello"], last_line=dict(who="person 1", words="how are you", finished=True), now={}), length=length)
    print(json.dumps({"names": [(name, option) for name, options in NAMES.items() for option in options], "device": decide.device}), flush=True)
    for line in sys.stdin:
        ask = json.loads(line)
        print(json.dumps({"id": ask["id"], "p": [round(p, 5) for p in decide(ask["state"])]}), flush=True)


if __name__ == "__main__":
    main()
