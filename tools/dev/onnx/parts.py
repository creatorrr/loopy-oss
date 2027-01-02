"""What both exporters need: weights that take half the room in the file, and the checks after writing."""

from collections import Counter
from pathlib import Path

import onnx
import torch
from torch import nn


class Half(nn.Module):
    """A matrix kept in 16 bits and used in 32. onnxruntime widens it once, when it loads. ``WIDE`` keeps it in 32 in the file too, which ``small.py`` wants."""

    WIDE = False

    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", w.contiguous().float() if self.WIDE else w.contiguous().half())

    def forward(self):
        return self.w if self.WIDE else self.w.float()


class Norm(nn.Module):
    def __init__(self, weight, bias=None, eps=1e-5):
        super().__init__()
        self.register_buffer("w", weight.float())
        self.register_buffer("b", torch.zeros_like(weight).float() if bias is None else bias.float())
        self.eps = eps

    def forward(self, x):
        return nn.functional.layer_norm(x, self.w.shape, self.w, self.b, self.eps)


def write(net, args, file, inputs, outputs, free):
    """``free`` names the lengths that may change: {"mel": {1: "frames"}}."""
    with torch.inference_mode():
        torch.onnx.export(net.eval(), args, str(file), input_names=inputs, output_names=outputs, dynamic_axes=free, opset_version=20, dynamo=False, do_constant_folding=False)


def told(file):
    onnx.checker.check_model(str(file))
    graph = onnx.load(str(file), load_external_data=False).graph
    others = {n.domain for n in graph.node} - {"", "ai.onnx"}
    if others:
        raise SystemExit(f"{file} needs operators that are not standard: {others}")
    print(f"{file}: {Path(file).stat().st_size / 1e6:.1f} MB, {len(graph.node)} steps, {len(Counter(n.op_type for n in graph.node))} kinds, all standard", flush=True)
