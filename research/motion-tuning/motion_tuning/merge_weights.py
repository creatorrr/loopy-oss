"""Stream exact LoRA effective weights into a standalone text-model interpolation.

This is a small independent implementation, not a call to MergeKit. Its full-tensor
SLERP formula and abs(cosine) > .9995 linear fallback follow the inspected contract
at https://github.com/arcee-ai/mergekit/blob/main/mergekit/merge_methods/slerp.py.
The unchanged base, each effective adapter update and interpolation are evaluated
in FP32; each output tensor is cast once. Adapter A/B factors are never averaged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .core import CONTRACT, MODEL, REVISION, STATE_NOTE, write_json

VERSION = "effective-lora-interpolation-v1"
SLERP_REFERENCE = "https://github.com/arcee-ai/mergekit/blob/main/mergekit/merge_methods/slerp.py"
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def effective_weight(base, a, b, scale):
    """Return W0 + scale*(B@A), without rounding the update through the base dtype."""
    if base.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        raise ValueError("Only two-dimensional linear LoRA weights are supported")
    if b.shape[1] != a.shape[0] or (b.shape[0], a.shape[1]) != tuple(base.shape):
        raise ValueError("LoRA factors do not match the base weight")
    if not math.isfinite(scale):
        raise ValueError("Nonfinite LoRA scale")
    if any(not t.is_floating_point() or not torch.isfinite(t).all() for t in (base, a, b)):
        raise ValueError("LoRA inputs must be finite floating-point tensors")
    result = base.to(torch.float32) + (b.to(torch.float32) @ a.to(torch.float32)) * scale
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite effective weight")
    return result


def tensor_diagnostics(left, right, dot_threshold=.9995):
    if left.shape != right.shape or not left.is_floating_point() or not right.is_floating_point():
        raise ValueError("Interpolation needs matching floating-point tensors")
    if not 0 < dot_threshold < 1:
        raise ValueError("dot_threshold must be between zero and one")
    a, b = left.float().reshape(-1), right.float().reshape(-1)
    if not a.numel() or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Interpolation needs nonempty finite tensors")
    na, nb = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if not torch.isfinite(na) or not torch.isfinite(nb):
        raise ValueError("Tensor norm overflow in FP32")
    # Match MergeKit's zero-norm convention. Inference needs no autograd graph.
    cosine = torch.dot(a / (na if na > 1e-8 else 1), b / (nb if nb > 1e-8 else 1)).clamp(-1, 1)
    difference = a - b
    return dict(cosine=float(cosine), norm_sft=float(na), norm_rl=float(nb),
        linear_fallback=bool(abs(cosine) > dot_threshold),
        max_abs_difference=float(difference.abs().max()),
        rms_difference=float(torch.sqrt(torch.mean(difference.square()))))


def interpolate(left, right, weight, method="linear", *, dot_threshold=.9995, diagnostics=None):
    """Interpolate complete effective weights in FP32 with exact endpoint handling."""
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("weight must be finite and within [0, 1]")
    if method not in ("linear", "slerp"):
        raise ValueError("Unknown interpolation method")
    info = diagnostics if diagnostics is not None else tensor_diagnostics(left, right, dot_threshold)
    a, b = left.float(), right.float()
    if weight == 0:
        return a.clone()
    if weight == 1:
        return b.clone()
    if method == "linear" or info["linear_fallback"]:
        return (1 - weight) * a + weight * b
    # Coefficients use the same FP32 working precision as the effective weights.
    angle = torch.acos(torch.tensor(info["cosine"], dtype=torch.float32, device=a.device))
    denominator = torch.sin(angle)
    ca = torch.sin((1 - weight) * angle) / denominator
    cb = torch.sin(weight * angle) / denominator
    return ca * a + cb * b


class TensorFiles:
    """Memory-map safetensor shards without loading a model or all tensors."""

    def __init__(self, directory, stack, *, allowed_missing_prefixes=()):
        self.directory = Path(directory)
        index = self.directory / "model.safetensors.index.json"
        declared = json.loads(index.read_text())["weight_map"] if index.exists() else None
        available = sorted(self.directory.glob("*.safetensors"))
        single = self.directory / "model.safetensors"
        if declared is not None:
            if (not isinstance(declared, dict) or not declared
                    or any(not isinstance(key, str) or not isinstance(name, str) or Path(name).name != name
                           for key, name in declared.items())):
                raise ValueError("Invalid safetensor shard index")
        # Transformers gives the canonical single file precedence over an index.
        # Prepared upstream bundles can retain the old shard index after their
        # shards are consolidated. Keep that evidence and verify its key set,
        # except explicitly allowed discarded auxiliaries, while reading exactly
        # the same weights as the model loader.
        if single.is_file():
            files, selection = [single], "canonical_single"
        elif declared is not None:
            if set(declared.values()) != {p.name for p in available}:
                raise ValueError("Safetensor index does not cover exactly the available shards")
            files = [self.directory / name for name in sorted(set(declared.values()))]
            selection = "indexed_shards"
        else:
            files, selection = available, "unindexed_safetensors"
        if not files:
            raise ValueError(f"No safetensors in {directory}")
        self.files, self.handles, self.key_files = files, {}, {}
        for path in files:
            handle = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            for key in handle.keys():
                if key in self.handles:
                    raise ValueError("Duplicate weight across safetensor files: " + key)
                self.handles[key] = handle
                self.key_files[key] = path.name
        ignored_index_keys = []
        if declared is not None:
            if single.is_file():
                missing = declared.keys() - self.key_files.keys()
                extra = self.key_files.keys() - declared.keys()
                if extra or any(not key.startswith(allowed_missing_prefixes) for key in missing):
                    raise ValueError("Safetensor index keys do not match the canonical single file")
                ignored_index_keys = sorted(missing)
            elif declared != self.key_files:
                raise ValueError("Safetensor index does not match actual shard contents")
        self.layout = dict(selection=selection, loaded_files=[p.name for p in files],
            ignored_safetensors=[p.name for p in available if p not in files],
            index_present=declared is not None, index_keys_verified=declared is not None,
            declared_files=sorted(set(declared.values())) if declared is not None else [],
            ignored_index_keys=ignored_index_keys,
            stale_index_layout=declared is not None and declared != self.key_files)

    def shape(self, key):
        return tuple(self.handles[key].get_slice(key).get_shape())

    def tensor(self, key):
        return self.handles[key].get_tensor(key)


def adapter_spec(directory, stack):
    directory = Path(directory)
    config = json.loads((directory / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM":
        raise ValueError("Expected a causal-LM LoRA adapter")
    unsupported = ("use_dora", "use_rslora", "use_qalora", "use_bdlora", "fan_in_fan_out",
        "lora_bias", "rank_pattern", "alpha_pattern", "modules_to_save", "layer_replication",
        "target_parameters", "trainable_token_indices", "alora_invocation_tokens")
    if config.get("bias", "none") != "none" or any(config.get(k) for k in unsupported):
        raise ValueError("Unsupported adapter feature; only ordinary linear LoRA is accepted")
    rank, alpha = config.get("r"), config.get("lora_alpha")
    if not isinstance(rank, int) or rank <= 0 or not isinstance(alpha, (float, int)) or not math.isfinite(alpha):
        raise ValueError("Invalid LoRA rank/alpha")
    if not isinstance(config.get("target_modules"), list):
        raise ValueError("Explicit target_modules are required")
    weights = TensorFiles(directory, stack)
    pairs = {}
    for key in weights.handles:
        match = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight", key)
        if not match:
            raise ValueError("Unexpected adapter tensor: " + key)
        target, letter = match.group(1) + ".weight", match.group(2)
        if letter in pairs.setdefault(target, {}):
            raise ValueError("Duplicate adapter factor for " + target)
        pairs[target][letter] = key
    if not pairs or any(set(v) != {"A", "B"} for v in pairs.values()):
        raise ValueError("Incomplete adapter factors")
    for target, pair in pairs.items():
        ashape, bshape = weights.shape(pair["A"]), weights.shape(pair["B"])
        if len(ashape) != 2 or len(bshape) != 2 or ashape[0] != rank or bshape[1] != rank:
            raise ValueError("Adapter rank/shape mismatch for " + target)
        if target.removesuffix(".weight").rsplit(".", 1)[-1] not in config["target_modules"]:
            raise ValueError("Adapter tensor not declared by target_modules: " + target)
    return config, weights, pairs


def text_key(key):
    if key.startswith(("model.visual.", "mtp.", "model.mtp.")):
        return None
    return re.sub(r"^model\.language_model\.", "model.", key)


class ShardWriter:
    def __init__(self, directory, limit_bytes):
        self.directory = Path(directory)
        self.limit = limit_bytes
        self.buffer, self.size, self.total = {}, 0, 0
        self.shards, self.weight_map = [], {}

    def add(self, key, tensor):
        size = tensor.numel() * tensor.element_size()
        if self.buffer and self.size + size > self.limit:
            self.flush()
        self.buffer[key] = tensor.contiguous()
        self.size += size
        self.total += size
        if self.size >= self.limit:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        name = f"part-{len(self.shards) + 1:05d}.safetensors"
        save_file(self.buffer, str(self.directory / name), metadata={"format": "pt"})
        self.shards.append(name)
        self.weight_map.update(dict.fromkeys(self.buffer, name))
        self.buffer, self.size = {}, 0

    def finish(self):
        self.flush()
        renamed = {}
        for index, name in enumerate(self.shards, 1):
            destination = f"model-{index:05d}-of-{len(self.shards):05d}.safetensors"
            (self.directory / name).rename(self.directory / destination)
            renamed[name] = destination
        write_json(self.directory / "model.safetensors.index.json", dict(
            metadata={"total_size": self.total},
            weight_map={key: renamed[name] for key, name in self.weight_map.items()}))


def merge(bundle, sft_adapter, rl_adapter, out, method="linear", weight=.25,
          dtype="bfloat16", analyze_only=False, max_shard_mb=512):
    from transformers import GenerationConfig, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from .model import load_tokenizer

    if dtype not in DTYPES or max_shard_mb <= 0:
        raise ValueError("Invalid output dtype or shard size")
    if method not in ("linear", "slerp") or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Invalid interpolation method/weight")
    bundle, out = Path(bundle), Path(out)
    planner = bundle / "planner"
    partial = out.with_name("." + out.name + ".partial")
    if out.exists() or partial.exists():
        raise FileExistsError("Use a fresh output directory; retain completed/partial evidence")
    raw = json.loads((planner / "config.json").read_text())
    if raw.get("model_type") not in ("qwen3_5", "qwen3_5_text"):
        raise ValueError("Expected the pinned Qwen3.5 text model or multimodal wrapper")
    config = Qwen3_5TextConfig.from_dict(raw.get("text_config", raw))
    with torch.device("meta"):
        expected = {key: tuple(t.shape) for key, t in Qwen3_5ForCausalLM(config).state_dict().items()}
    tokenizer = load_tokenizer(planner)
    generation = GenerationConfig.from_pretrained(planner)
    original_eos = generation.eos_token_id
    original_eos = [] if original_eos is None else [original_eos] if isinstance(original_eos, int) else original_eos
    generation.eos_token_id = list(dict.fromkeys([tokenizer.eos_token_id, *original_eos]))
    generation.pad_token_id = config.pad_token_id = tokenizer.pad_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.architectures = ["Qwen3_5ForCausalLM"]
    config.dtype = DTYPES[dtype]
    config._name_or_path = ""
    with ExitStack() as stack, torch.inference_mode():
        # The prepared base intentionally drops MTP from its consolidated file;
        # old shard indexes can still list those auxiliary prediction weights.
        # Text weights retain exact index coverage and complete schema checks.
        base = TensorFiles(planner, stack, allowed_missing_prefixes=("mtp.", "model.mtp."))
        cfg_a, adapter_a, pairs_a = adapter_spec(sft_adapter, stack)
        cfg_b, adapter_b, pairs_b = adapter_spec(rl_adapter, stack)
        for field in ("r", "lora_alpha", "base_model_name_or_path", "revision"):
            if cfg_a.get(field) != cfg_b.get(field):
                raise ValueError("Adapters disagree on " + field)
        if set(cfg_a["target_modules"]) != set(cfg_b["target_modules"]) or pairs_a.keys() != pairs_b.keys():
            raise ValueError("Adapter target sets differ")
        mapping = {}
        for key in base.handles:
            canonical = text_key(key)
            if canonical is None:
                continue
            if canonical in mapping:
                raise ValueError("Duplicate extracted text tensor: " + canonical)
            mapping[canonical] = key
        if config.tie_word_embeddings and {"lm_head.weight", "model.embed_tokens.weight"} <= mapping.keys():
            if not torch.equal(base.tensor(mapping["lm_head.weight"]), base.tensor(mapping["model.embed_tokens.weight"])):
                raise ValueError("Tied embedding/head tensors contain different weights")
            del mapping["lm_head.weight"]
        missing = set(expected) - mapping.keys()
        allowed_missing = {"lm_head.weight"} if config.tie_word_embeddings and "model.embed_tokens.weight" in mapping else set()
        if missing - allowed_missing or mapping.keys() - set(expected):
            raise ValueError(f"Text weight schema differs: missing={missing - allowed_missing}, extra={mapping.keys() - set(expected)}")
        if pairs_a.keys() - mapping.keys():
            raise ValueError("LoRA targets absent from the extracted text model")
        for key, original in mapping.items():
            if base.shape(original) != expected[key]:
                raise ValueError("Base text shape mismatch for " + key)
        source_files = set(base.files + adapter_a.files + adapter_b.files)
        source_files.update([planner / "config.json", planner / "generation_config.json",
                            Path(sft_adapter) / "adapter_config.json", Path(rl_adapter) / "adapter_config.json"])
        source_files.update(planner.glob("*token*"))
        source_files.update(planner.glob("*.jinja"))
        for directory in (planner, Path(sft_adapter), Path(rl_adapter)):
            source_files.update(directory.glob("*.index.json"))
        source_files = {p for p in source_files if p.is_file()}
        before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in source_files}
        source_hashes = dict(base={p.name: sha(p) for p in sorted(source_files) if p.parent == planner},
            sft={p.name: sha(p) for p in sorted(source_files) if p.parent == Path(sft_adapter)},
            rl={p.name: sha(p) for p in sorted(source_files) if p.parent == Path(rl_adapter)})
        partial.mkdir(parents=True)
        writer = ShardWriter(partial, int(max_shard_mb * 1024 ** 2)) if not analyze_only else None
        diagnostics = {}
        scale = float(cfg_a["lora_alpha"]) / cfg_a["r"]
        for key in sorted(mapping):
            if analyze_only and key not in pairs_a:
                continue
            original = base.tensor(mapping[key])
            if key in pairs_a:
                a, b = pairs_a[key], pairs_b[key]
                left = effective_weight(original, adapter_a.tensor(a["A"]), adapter_a.tensor(a["B"]), scale)
                right = effective_weight(original, adapter_b.tensor(b["A"]), adapter_b.tensor(b["B"]), scale)
                info = tensor_diagnostics(left, right)
                info["shape"] = list(original.shape)
                diagnostics[key] = info
                if not analyze_only:
                    merged = interpolate(left, right, weight, method, diagnostics=info).to(DTYPES[dtype])
                del left, right
            elif not analyze_only:
                # Both endpoints share these exact tensors, so no FP32 expansion is needed.
                merged = original.to(DTYPES[dtype])
            if not analyze_only:
                if not torch.isfinite(merged).all():
                    raise ValueError("Nonfinite tensor after output cast: " + key)
                writer.add(key, merged)
                del merged
            del original
        if before != {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in source_files}:
            raise RuntimeError("Source files changed during merge")
        summary = dict(adapted_tensors=len(diagnostics), text_tensors=len(mapping),
            linear_fallback_tensors=sum(d["linear_fallback"] for d in diagnostics.values()),
            nonlinear_slerp_tensors=sum(not d["linear_fallback"] for d in diagnostics.values()),
            min_cosine=min(d["cosine"] for d in diagnostics.values()),
            max_abs_endpoint_difference=max(d["max_abs_difference"] for d in diagnostics.values()))
        manifest = dict(version=VERSION, implementation="independent effective-weight merge; not the MergeKit package",
            slerp_reference=SLERP_REFERENCE, dot_threshold=.9995, method=method, weight=weight,
            computation_dtype="float32", output_dtype=dtype, analyze_only=analyze_only,
            device="cpu", torch_num_threads=torch.get_num_threads(),
            packages={name: version(name) for name in ("torch", "transformers", "safetensors", "peft")},
            model=MODEL, model_revision=REVISION, lora_rank=cfg_a["r"], lora_scale=scale,
            source_sha256=source_hashes, merge_source_sha256=sha(Path(__file__)),
            tensor_layouts=dict(base=base.layout, sft=adapter_a.layout, rl=adapter_b.layout),
            omitted_tied_weights=sorted(missing), eos_token_id=generation.eos_token_id,
            summary=summary, tensors=diagnostics)
        if writer:
            writer.finish()
            config.save_pretrained(partial)
            generation.save_pretrained(partial)
            tokenizer.save_pretrained(partial)
            write_json(partial / "motion_contract.json", dict(contract=CONTRACT, prompt_suffix=STATE_NOTE,
                original_model=MODEL, revision=REVISION, architecture="Qwen3_5ForCausalLM", mtp=False, vision=False,
                interpolation=dict(method=method, weight=weight, computation_dtype="float32", output_dtype=dtype)))
            manifest["output_sha256"] = {p.name: sha(p) for p in sorted(partial.iterdir()) if p.is_file()}
        write_json(partial / ("merge-analysis.json" if analyze_only else "merge-manifest.json"), manifest)
    partial.rename(out)
    print(json.dumps(dict(out=str(out), method=method, weight=weight, analyze_only=analyze_only, **summary), indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "sft-adapter", "rl-adapter", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--method", choices=("linear", "slerp"), default="linear")
    parser.add_argument("--weight", type=float, default=.25, help="RL fraction; zero=SFT, one=RL")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bfloat16")
    parser.add_argument("--max-shard-mb", type=float, default=512)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    merge(args.bundle, args.sft_adapter, args.rl_adapter, args.out, args.method, args.weight,
          args.dtype, args.analyze_only, args.max_shard_mb)


if __name__ == "__main__":
    main()
