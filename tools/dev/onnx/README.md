# Her small models for any computer

These scripts turn what runs on the Mac's graphics chip into ONNX files that plain onnxruntime reads on a processor,
on Linux, Windows and macOS, Intel or ARM. Only standard operators are used (opset 20, tried with onnxruntime 1.27 and 1.32).
[The guide](../../../docs/operation.md#models-without-pytorch) says how Loopy is told to use them.

**No model is supplied, before or after.** You need the folder of a model that you have, and an environment of its own for the scripts:

```sh
uv venv --python 3.12 ~/loopy-onnx
uv pip install --python ~/loopy-onnx/bin/python torch safetensors onnx onnxruntime tokenizers numpy
~/loopy-onnx/bin/python tools/dev/onnx/texts.py lines FOLDER OUT
```

| Script | From | To |
| --- | --- | --- |
| `texts.py lines FOLDER OUT` | a line reader: `model.safetensors`, `config.json` and `reader.json` | `model.onnx`: `input_ids`, `attention_mask`, `who` (0 Loopy, 1 the room) to `chances` |
| `texts.py decide FOLDER OUT` | her own quick decision: `model.safetensors`, `config.json` and `about.json` | `model.onnx`: `input_ids`, `attention_mask` to `chances` |
| `words.py WEIGHTS OUT` | NVIDIA's `model.safetensors` of Nemotron Speech Streaming en 0.6b | `encoder.onnx` and `pieces.onnx`, for `loopy/sound/words_onnx.py` |
| `small.py FOLDER WIDE.onnx OUT.onnx TEXTS` | the `wide.onnx` of `texts.py --wide`, and some hundred typical texts | the same in 8 bits. `words.py --small` does without it |

Put `model.onnx` beside the `tokenizer.json`, `config.json` and `reader.json` or `about.json` of its model. The quick words also need `tokens.txt`, which
no script here writes: the model's 1,024 pieces in the order of their numbers, `PIECE NUMBER` in each line, and a last line for the blank. The tokenizer that NVIDIA publishes with the model has them.

In 8 bits the weights stay within 64 steps to each side, because processors with
AVX2 and without VNNI overflow with more, and then answer differently without saying so. In the text models every word that goes through a
matrix has a scale of its own, and the last matrices stay in 16 bits (`--keep dense,out.w` for a line reader, `--keep look,out` for the
decision). With one scale for all words 13 % of the test lines came out as another kind, with the last matrices in 8 bits too 4 %, and like
this 2 %, all of them close calls: the reader's own exam gives the same marks. Measure yours before you rely on it.

Whoever passes a converted file on has to pass on the notice of its model with it ([credits](../../../NOTICE.md)).
