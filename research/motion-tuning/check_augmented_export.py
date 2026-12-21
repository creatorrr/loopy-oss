"""Reload the v2 standalone model and check greedy JSON output and EOS termination."""
import argparse
import json
from pathlib import Path

import torch
from motion_tuning.core import attach_upstream, parse_completion, read_rows, write_json
from motion_tuning.model import generation_stop_ids
from motion_tuning.train import render
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
for name in ("run", "upstream"):
    parser.add_argument("--" + name, type=Path, required=True)
args = parser.parse_args()
attach_upstream(args.upstream)
export = args.run / "exported-text-planner"
task = next(t for t in read_rows(args.run / "export-numeric/tasks.jsonl") if t["split"] == "dev")
tokenizer = AutoTokenizer.from_pretrained(export)
model = AutoModelForCausalLM.from_pretrained(export, dtype=torch.bfloat16).to("cuda:0").eval()
assert model.__class__.__name__ == "Qwen3_5ForCausalLM"
stop_ids = generation_stop_ids(model, tokenizer)
assert tokenizer.eos_token_id in stop_ids
encoded = tokenizer(render(task, tokenizer, 1536), add_special_tokens=False, return_tensors="pt").to("cuda:0")
with torch.inference_mode():
    output = model.generate(**encoded, max_new_tokens=512, do_sample=False,
                            eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
tokens = output[0, encoded.input_ids.shape[1]:]
completion = tokenizer.decode(tokens, skip_special_tokens=True)
recipe = parse_completion(completion)
assert recipe is not None and int(tokens[-1]) in stop_ids
selection = json.loads((args.run / "selection.json").read_text())
name = selection["selected"]["name"]
directory = "sft-numeric-dev" if name == "sft" else name + "-dev"
original = next(row for path in (args.run / directory).glob("eval-rank*.jsonl")
                for row in read_rows(path) if row["task_id"] == task["id"])
receipt = dict(task_id=task["id"], architecture=model.__class__.__name__, dtype=str(model.dtype),
               valid_recipe=True, terminated_with_eos=True, generated_tokens=len(tokens),
               eos_token_id=stop_ids, same_recipe_as_adapter=recipe == original["result"]["recipe"],
               completion=completion)
write_json(args.run / "export-smoke.json", receipt)
print(json.dumps(receipt, indent=2))
