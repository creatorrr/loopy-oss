"""A text model in 8 bits, with one scale for each word that goes through a matrix instead of one for all of them.

    python small.py FOLDER WIDE.onnx OUT.onnx TEXTS [--keep dense,out.w] [--bits 7]

FOLDER is the model's, for its words. TEXTS has a line for each of some hundred typical texts (JSON strings), from which every column of a
matrix gets a number that evens out what goes through it. Take them from what the model has learned and not from its exam.

For every matrix: x * calm, then / the largest of its row, QuantizeLinear, MatMulInteger and back again. ``--bits 7`` keeps the weights within 64
steps to each side, so that processors with AVX2 but without VNNI do not overflow in their 16-bit sums. ``--keep`` leaves matrices as they are, in 16 bits.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from parts import told


def matrices(graph):
    """Every multiplication by a stored matrix."""
    stored = {i.name for i in graph.initializer if len(i.dims) == 2}
    return [n for n in graph.node if n.op_type == "MatMul" and n.input[1] in stored]


def largest(file, folder, texts, longest=384):
    """{input of a matrix: the largest number in each of its columns}"""
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model = onnx.load(str(file))
    names = sorted({n.input[0] for n in matrices(model.graph)})
    asks = {i.name for i in model.graph.input}
    del model.graph.output[:]
    model.graph.output.extend(helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in names)
    words, most = Tokenizer.from_file(str(folder / "tokenizer.json")), {}
    words = words.compile() if hasattr(words, "compile") else words  # since tokenizers 1.0
    how = ort.SessionOptions()
    how.intra_op_num_threads = 8
    net = ort.InferenceSession(model.SerializeToString(), how, providers=["CPUExecutionProvider"])
    for text in texts:
        ids = words.encode(text).ids[:longest]
        ask = dict(input_ids=np.array([ids]), attention_mask=np.ones((1, len(ids)), np.int64), who=np.array([int(text.startswith("room:"))]))
        for name, x in zip(names, net.run(names, {k: v for k, v in ask.items() if k in asks}), strict=True):
            x = np.abs(x.reshape(-1, x.shape[-1])).max(0)
            most[name] = np.maximum(most.get(name, 0), x)
    return most


def calmed(w, most):
    """What each column of the input is multiplied with, half as much as would make all of them alike, and the matrix that goes with it."""
    calm = np.sqrt(np.maximum(np.abs(w).max(1), 1e-6) / np.maximum(most, 1e-6))
    calm = (calm / np.exp(np.log(calm).mean())).astype(np.float32)
    return calm, w / calm[:, None]


def shrink(file, out, most, bits=7, keep=()):
    model = onnx.load(str(file))
    graph, top = model.graph, 2 ** (bits - 1) - (bits == 8)
    small = {n.output[0] for n in matrices(graph) if not any(k in n.input[1] for k in keep)}
    stored, gone, steps = {i.name: i for i in graph.initializer}, set(), []

    def put(name, value):
        graph.initializer.append(numpy_helper.from_array(value, name))
        return name

    one, mid, part, tiny, last = (
        put(f"small.{k}", v) for k, v in dict(one=np.float32(1), mid=np.uint8(128), part=np.float32(1 / 127), tiny=np.float32(1e-9), last=np.array([-1])).items()
    )
    for step in graph.node:
        if not step.output or step.output[0] not in small:
            steps.append(step)
            continue
        (x, name), y = step.input, step.output[0]
        calm, w = calmed(numpy_helper.to_array(stored[name]).astype(np.float32), most[x])
        scale = (np.maximum(np.abs(w).max(0), 1e-9) / top).astype(np.float32)
        gone.add(name)
        calm, w, scale = put(f"{y}.calm", calm), put(f"{y}.w", np.clip(np.rint(w / scale), -top, top).astype(np.int8)), put(f"{y}.scale", scale)
        for op, inputs, output, how in (
            ("Mul", [x, calm], "calmed", {}),
            ("Abs", [f"{y}.calmed"], "size", {}),
            ("ReduceMax", [f"{y}.size", last], "most", dict(keepdims=1)),
            ("Mul", [f"{y}.most", part], "step0", {}),
            ("Max", [f"{y}.step0", tiny], "step", {}),
            ("Div", [f"{y}.calmed", f"{y}.step"], "steps", {}),
            ("QuantizeLinear", [f"{y}.steps", one, mid], "whole", {}),
            ("MatMulInteger", [f"{y}.whole", w, mid], "sum", {}),
            ("Cast", [f"{y}.sum"], "real", dict(to=TensorProto.FLOAT)),
            ("Mul", [f"{y}.step", scale], "back", {}),
            ("Mul", [f"{y}.real", f"{y}.back"], "", {}),
        ):
            steps.append(helper.make_node(op, inputs, [f"{y}.{output}" if output else y], **how))
    rest = [i for i in graph.initializer if i.name not in gone]
    for i in rest:  # what stays may as well lie there in 16 bits
        if i.data_type == TensorProto.FLOAT and len(i.dims) == 2 and any(k in i.name for k in keep):
            i.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(i).astype(np.float16), i.name + ".half"))
            steps.insert(0, helper.make_node("Cast", [i.name], [i.name.removesuffix(".half")], to=TensorProto.FLOAT))
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(rest)
    graph.node.extend(steps)
    onnx.save(model, str(out))


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("folder", "wide", "out", "texts"):
        ask.add_argument(name, type=Path)
    ask.add_argument("--keep", default="", help="parts of the names of matrices, with commas between them")
    ask.add_argument("--bits", type=int, default=7, choices=(7, 8))
    a = ask.parse_args()
    texts = [json.loads(line) for line in a.texts.read_text().splitlines()]
    shrink(a.wide, a.out, largest(a.wide, a.folder, texts), a.bits, [k for k in a.keep.split(",") if k])
    told(a.out)


if __name__ == "__main__":
    main()
