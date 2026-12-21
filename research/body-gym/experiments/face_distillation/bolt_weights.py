"""Restore the published Bolt GGUF text tensors into the native worker's BF16 layout."""

import argparse
import json
import os
import shutil
import struct
from pathlib import Path

import gguf
import numpy as np


def restore(base, gguf_path, destination):
    build = destination.with_suffix(".partial")
    build.mkdir(exist_ok=True, parents=True)
    for path in base.iterdir():
        dst = build / path.name
        if path.suffix == ".safetensors":
            if dst.is_symlink():
                dst.unlink()
            shutil.copyfile(path, dst)
        elif not dst.exists():
            dst.symlink_to(path.resolve())
    reader = gguf.GGUFReader(str(gguf_path))
    tensors = {t.name: t for t in reader.tensors}
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.GEMMA4, 42)
    summary = {}
    for file in sorted(build.glob("*.safetensors")):
        with file.open("rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(length))
        for key, meta in header.items():
            if not key.startswith("model.language_model."):
                continue
            hf_name = key.replace("model.language_model.", "model.")
            if hf_name.endswith("layer_scalar"):
                hf_name += ".weight"
            name = names.get_name(hf_name, try_suffixes=(".weight",))
            if name not in tensors:
                raise ValueError(f"Missing GGUF tensor for {key}, mapped to {name}")
            src = tensors[name]
            shape = tuple(meta["shape"])
            if list(src.shape[::-1]) != list(shape) and not (
                shape == () and src.n_elements == 1
            ):
                raise ValueError((key, shape, src.shape))
            dtype = {"BF16": "<u2", "F32": "<f4"}[meta["dtype"]]
            dest = np.memmap(
                file,
                mode="r+",
                dtype=dtype,
                offset=8 + length + meta["data_offsets"][0],
                shape=shape or (1,),
            )
            # A bounded batch avoids materializing either vocabulary table as float32.
            samples_orig, samples_packed = [], []
            data = src.data
            for i in range(0, data.shape[0], 256):
                vals = gguf.quants.dequantize(
                    data[i : i + 256], src.tensor_type
                ).astype(np.float32, copy=False)
                out = dest[i : i + 256]
                vals = vals.reshape(out.shape)
                original = out.ravel()[:: max(1, out.size // 16)].copy()
                if meta["dtype"] == "BF16":
                    original = (original.astype("uint32") << 16).view("float32")
                samples_orig.extend(original.tolist())
                samples_packed.extend(vals.ravel()[:: max(1, out.size // 16)].tolist())
                if meta["dtype"] == "BF16":
                    bits = vals.view("uint32")
                    out[:] = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(
                        "uint16"
                    )
                else:
                    out[:] = vals
            aa, bb = np.array(samples_orig), np.array(samples_packed)
            den = np.linalg.norm(aa) * np.linalg.norm(bb)
            summary[name] = dict(
                type=src.tensor_type.name,
                cosine=float(aa @ bb / den) if den else None,
                sampled_rms=float(np.sqrt(np.mean((aa - bb) ** 2))),
            )
            del dest
    skipped = sorted(tensors.keys() - summary.keys())
    if skipped != ["rope_freqs.weight"]:
        raise RuntimeError(f"Unexpected unmapped tensors: {skipped}")
    (build / "conversion-receipt.json").write_text(
        json.dumps(dict(tensors=summary, generated=skipped), indent=2)
    )
    os.rename(build, destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("gguf", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    restore(a.base, a.gguf, a.output)
