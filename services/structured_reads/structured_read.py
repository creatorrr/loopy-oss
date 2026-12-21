"""Structured reads on DiffusionGemma with plain transformers.

A *read* answers a set of typed questions about a state with one decoder
forward and no text generation. The canvas the decoder denoises is seeded with
the full answer template; only the label slots hold noise. The logits at each
slot, restricted to that question's label ids, are the answer distribution.

Two paths produce the same logits:

* ``hooked``  drives ``model.generate()`` with the seeded canvas and aborts
  after the first decoder forward, so every bit of preprocessing is the
  library's own.
* ``direct``  calls the encoder prefill and one decoder forward itself, and can
  reuse the prefill across re-reads and the schema prefix across states.

See NOTES.md for what the installed transformers source does and where this
file departs from the brief.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import dataclass, field

import torch

MODEL_ID = "google/diffusiongemma-26B-A4B-it"
SCAFFOLD_TEXT = "<|channel>thought\n<channel|>"  # the empty thought block a non-thinking reply opens with
CANVAS_STEP = 64
RESEED_STRIDE = 7919  # same stride as the reference server, so seeds line up
TOPK = 20


class SchemaError(ValueError):
    pass


class _FirstForwardDone(Exception):
    """Raised inside generate() to stop it after the first decoder forward."""


# ----------------------------------------------------------------------------
# Schema -> prompt and answer template
# ----------------------------------------------------------------------------


@dataclass
class Question:
    id: str
    type: str  # noul | choice | score
    instructions: str
    names: list[str]  # what the caller calls each alternative
    descs: list[str | None]
    labels: list[str]  # the single-token label the model sees


def parse_questions(questions: dict) -> list[Question]:
    if not isinstance(questions, dict) or not questions:
        raise SchemaError("questions must be a non-empty mapping of id -> spec")
    out = []
    for qid, spec in questions.items():
        qid = str(qid).strip()
        if not qid or ":" in qid or "\n" in qid:
            raise SchemaError(f"question id {qid!r} must be non-empty, with no ':' or newline")
        kind = spec.get("type")
        crit = spec.get("criteria")
        if kind in ("noul", "bool", "boolean"):
            kind = "noul"
            crit = crit or {}
            names, descs, labels = ["yes", "no"], [crit.get("true"), crit.get("false")], ["yes", "no"]
        elif kind == "choice":
            if isinstance(crit, dict):
                names, descs = list(crit.keys()), list(crit.values())
            else:
                names, descs = [str(c) for c in (crit or [])], [None] * len(crit or [])
            labels = [chr(ord("A") + i) for i in range(len(names))]
        elif kind == "score":
            names = [str(c) for c in (crit or [])]
            descs = [None] * len(names)
            labels = (
                [str(i + 1) for i in range(len(names))]
                if len(names) <= 9
                else [chr(ord("A") + i) for i in range(len(names))]
            )
        else:
            raise SchemaError(f"question {qid!r}: unknown type {kind!r}")
        if not 2 <= len(names) <= 26:
            raise SchemaError(f"question {qid!r}: needs 2 to 26 alternatives, has {len(names)}")
        out.append(Question(qid, kind, str(spec.get("instructions", "")).strip(), names, descs, labels))
    return out


REPLY_LINES = 'Reply with one line per question, in this order, formatted as "id: label".'


def system_text(qs: list[Question], context: str | None = None, reply_rule: str = REPLY_LINES) -> str:
    s = (
        "Answer a fixed set of questions about the state the user provides. "
        "Each question lists its allowed answers; reply with exactly one label "
        "per question.\n"
    )
    if context:
        s += "\n" + context.strip() + "\n"
    for q in qs:
        s += f"\nQuestion {q.id}: {q.instructions}\n"
        for name, desc, label in zip(q.names, q.descs, q.labels):
            if q.type == "noul":
                s += f"  {label}: {str(desc).strip()}\n" if desc else f"  {label}\n"
            elif desc:
                s += f"  {label}: {name} ({str(desc).strip()})\n"
            else:
                s += f"  {label}: {name}\n"
    s += "\n" + reply_rule
    return s


def answer_text(qs: list[Question], picks: list[int]) -> str:
    return "\n".join(f"{q.id}: {q.labels[i]}" for q, i in zip(qs, picks))


@dataclass
class Template:
    ids: list[int]
    slot_pos: list[int]
    label_ids: list[list[int]]


def resolve_template(tok, qs: list[Question], scaffold: str = SCAFFOLD_TEXT, answer=None) -> Template:
    """Tokenize the answer template and find each question's slot. ``scaffold`` is
    whatever the reply opens with before the first answer line (empty for a
    model whose chat template already wrote it). Every label
    must change exactly one token, at one position shared by all of that
    question's labels. The candidate ids come from that diff, so a leading-space
    variant such as ' yes' is the id that is actually used."""

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    head = enc(scaffold) if scaffold else []
    answer_text = answer or globals()["answer_text"]  # how picks become the reply text
    base_picks = [0] * len(qs)
    base = head + enc(answer_text(qs, base_picks))
    slot_pos, label_ids = [], []
    for qi, q in enumerate(qs):
        pos, ids = None, [0] * len(q.labels)
        for li in range(1, len(q.labels)):
            picks = list(base_picks)
            picks[qi] = li
            e = head + enc(answer_text(qs, picks))
            if len(e) != len(base):
                raise SchemaError(f"question {q.id!r}: label {q.labels[li]!r} is not a single token")
            diffs = [i for i in range(len(e)) if e[i] != base[i]]
            if len(diffs) != 1 or (pos is not None and diffs[0] != pos):
                raise SchemaError(f"question {q.id!r}: labels do not share one template slot")
            pos = diffs[0]
            ids[li] = e[pos]
        ids[0] = base[pos]
        if len(set(ids)) != len(ids):
            raise SchemaError(f"question {q.id!r}: two labels tokenize to the same id")
        slot_pos.append(pos)
        label_ids.append(ids)
    return Template(base, slot_pos, label_ids)


# ----------------------------------------------------------------------------
# The reader
# ----------------------------------------------------------------------------


@dataclass
class ReadLog:
    prompt_tokens: int = 0
    canvas_length: int = 0
    prefill_ms: float = 0.0
    forward_ms: list[float] = field(default_factory=list)  # one entry per decoder forward, which may hold several reads
    reads: int = 0
    peak_gib: float = 0.0
    wall_ms: float = 0.0
    prefix_reused_tokens: int = 0


class Reader:
    def __init__(self, model_id: str = MODEL_ID, device_map="auto", canvas_step: int = CANVAS_STEP):
        from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

        t = time.time()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tok = self.processor.tokenizer
        self.model = DiffusionGemmaForBlockDiffusion.from_pretrained(model_id, dtype="auto", device_map=device_map)
        self.model.eval()
        self.load_s = time.time() - t
        self.device = self.model.device
        self.vocab = self.model.config.text_config.vocab_size
        self.native_canvas = self.model.config.canvas_length
        self.canvas_step = canvas_step
        self.turn_close = self.tok.convert_tokens_to_ids("<turn|>")
        self.pad = self.tok.pad_token_id
        self._prefix_cache = {}  # system prompt text -> (prefix ids, encoder KV cache)
        self._template_cache = {}

    # -- prompt and canvas ---------------------------------------------------

    def prompt_ids(self, sys_text: str, state_text: str) -> torch.Tensor:
        msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": state_text}]
        out = self.tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True
        )
        return torch.tensor([out["input_ids"]], device=self.device)

    def template_for(self, qs: list[Question]) -> Template:
        key = json.dumps([(q.id, q.labels) for q in qs])
        if key not in self._template_cache:
            self._template_cache[key] = resolve_template(self.tok, qs)
        return self._template_cache[key]

    def canvas_width(self, template: Template, canvas_length: int | None = None) -> int:
        need = len(template.ids) + 1
        if canvas_length is not None:
            if canvas_length < need:
                raise SchemaError(f"answer template needs {need} canvas rows; canvas_length is {canvas_length}")
            return canvas_length
        return -(-need // self.canvas_step) * self.canvas_step

    def build_canvas(self, template: Template, width: int, seed: int) -> torch.Tensor:
        """Template tokens, then the turn close, then pad. Only the slots are noise:
        uniform over the whole vocabulary, which is how the library noises a canvas."""
        g = torch.Generator().manual_seed(seed)
        canvas = list(template.ids) + [self.turn_close]
        canvas += [self.pad] * (width - len(canvas))
        noise = torch.randint(0, self.vocab, (len(template.slot_pos),), generator=g).tolist()
        for pos, n in zip(template.slot_pos, noise):
            canvas[pos] = n
        return torch.tensor([canvas], device=self.device)

    # -- the two read paths ---------------------------------------------------

    @torch.no_grad()
    def logits_hooked(self, input_ids: torch.Tensor, canvas: torch.Tensor) -> torch.Tensor:
        """generate() with our canvas as the starting canvas, stopped after the
        first decoder forward. generate() calls ``self.forward`` directly, so
        module hooks never fire; the instance's forward is wrapped instead."""
        model = self.model
        captured = {}
        original_forward = model.forward
        original_canvas_length = model.config.canvas_length

        def capturing_forward(*args, **kwargs):
            out = original_forward(*args, **kwargs)
            captured["logits"] = out.logits
            raise _FirstForwardDone

        model.forward = capturing_forward
        model.config.canvas_length = canvas.shape[1]
        try:
            model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                decoder_input_ids=canvas,
                max_new_tokens=canvas.shape[1],
            )
        except _FirstForwardDone:
            pass
        finally:
            del model.forward  # drops the instance attribute; the class method is back
            model.config.canvas_length = original_canvas_length
        return captured["logits"]

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, sys_key: str | None = None):
        """Encode the prompt into a KV cache exactly the way generate() does.
        With ``sys_key`` the cache for the schema prefix is kept and only the
        rest of the prompt is encoded on later calls."""
        from transformers import DynamicCache

        model = self.model
        n = input_ids.shape[1]
        attention_mask = torch.ones((1, n), dtype=torch.bool, device=self.device)
        start, cache = 0, None
        if sys_key is not None and sys_key in self._prefix_cache:
            prefix_ids, prefix_cache = self._prefix_cache[sys_key]
            k = prefix_ids.shape[1]
            if k < n and torch.equal(input_ids[:, :k], prefix_ids):
                start, cache = k, copy.deepcopy(prefix_cache)
        if cache is None:
            cache = DynamicCache(config=model.config.get_text_config(decoder=True))

        def encode(ids_chunk, lo, hi, cache):
            pos = torch.arange(lo, hi, dtype=torch.int32, device=self.device).unsqueeze(0)
            chunk, mask_mapping = model._prepare_encoder_inputs(
                input_ids=ids_chunk,
                attention_mask=attention_mask[:, :hi],
                encoder_position_ids=pos,
                past_key_values=cache,
                is_prefill=True,
                canvas_length=0,
                batch_size=1,
            )
            out = model.model.encoder(
                input_ids=chunk, attention_mask=mask_mapping, past_key_values=cache, position_ids=pos
            )
            return out.past_key_values

        if sys_key is not None and start == 0:
            k = self._prefix_len(input_ids, sys_key)
            if k:
                cache = encode(input_ids[:, :k], 0, k, cache)
                self._prefix_cache[sys_key] = (input_ids[:, :k].clone(), copy.deepcopy(cache))
                start = k
        cache = encode(input_ids[:, start:], start, n, cache)
        return cache, start

    def _prefix_len(self, input_ids: torch.Tensor, sys_text: str) -> int:
        """Tokens of the prompt that depend only on the system text: everything
        up to and including the user turn header."""
        marker = self.tok.encode("<|turn>user\n", add_special_tokens=False)
        ids = input_ids[0].tolist()
        for i in range(len(ids) - len(marker), -1, -1):
            if ids[i : i + len(marker)] == marker:
                return i + len(marker)
        return 0

    @torch.no_grad()
    def logits_direct(self, cache, prompt_len: int, canvas: torch.Tensor) -> torch.Tensor:
        """One decoder forward over the seeded canvas. The decoder reads the
        cache and never writes it, so one prefill serves every re-read."""
        model = self.model
        width = canvas.shape[1]
        decoder_attention_mask = torch.ones((1, prompt_len + width), dtype=torch.bool, device=self.device)
        mask_mapping = model.model.decoder.create_diffusion_decoder_attention_mask(
            config=model.config,
            inputs_embeds=canvas.unsqueeze(-1),
            past_key_values=cache,
            decoder_attention_mask=decoder_attention_mask,
        )
        pos = torch.arange(prompt_len, prompt_len + width, dtype=torch.int32, device=self.device).unsqueeze(0)
        out = model(
            decoder_input_ids=canvas,
            self_conditioning_logits=None,
            decoder_attention_mask=mask_mapping,
            past_key_values=cache,
            decoder_position_ids=pos,
        )
        return out.logits

    @torch.no_grad()
    def logits_direct_batch(self, cache, prompt_len: int, canvases: torch.Tensor) -> torch.Tensor:
        """Several seeded canvases in one decoder forward. A forward on this
        machine is mostly fixed overhead, so three re-reads cost about what one
        does. The logits are bit-identical to reading the canvases one by one."""
        b = canvases.shape[0]
        if b == 1:
            return self.logits_direct(cache, prompt_len, canvases)
        wide = copy.deepcopy(cache)
        wide.batch_repeat_interleave(b)
        model = self.model
        width = canvases.shape[1]
        decoder_attention_mask = torch.ones((b, prompt_len + width), dtype=torch.bool, device=self.device)
        mask_mapping = model.model.decoder.create_diffusion_decoder_attention_mask(
            config=model.config,
            inputs_embeds=canvases.unsqueeze(-1),
            past_key_values=wide,
            decoder_attention_mask=decoder_attention_mask,
        )
        pos = torch.arange(prompt_len, prompt_len + width, dtype=torch.int32, device=self.device)
        out = model(
            decoder_input_ids=canvases,
            self_conditioning_logits=None,
            decoder_attention_mask=mask_mapping,
            past_key_values=wide,
            decoder_position_ids=pos.unsqueeze(0).expand(b, -1),
        )
        return out.logits

    # -- per-slot maths -------------------------------------------------------

    @staticmethod
    def slot_stats(logits_row: torch.Tensor, label_ids: list[int]) -> dict:
        """Raw logits at temperature 1. ``probs`` is the softmax over the label
        ids only. ``h1`` is the entropy over the top-20 of the full-vocabulary
        distribution, the quantity the reference gates on."""
        logp = torch.log_softmax(logits_row.float(), dim=-1)
        top = torch.topk(logp, TOPK)
        p_top = top.values.exp()
        h1 = float(-(p_top * top.values).sum())
        lab = logp[label_ids]
        return {
            "probs": torch.softmax(lab, dim=-1).tolist(),
            "label_mass": float(lab.exp().sum()),
            "h1": h1,
            "argmax_id": int(top.indices[0]),
            "argmax_is_label": int(top.indices[0]) in label_ids,
        }

    # -- the public read ------------------------------------------------------

    def read(
        self,
        state,
        questions: dict,
        *,
        seed: int | None = None,
        max_reads: int = 4,
        gate: float = 0.1,
        context: str | None = None,
        mode: str = "direct",
        canvas_length: int | None = None,
        reuse_prefix: bool = True,
        batch_rereads: bool = True,
        return_debug: bool = False,
    ) -> dict:
        t_wall = time.time()
        qs = parse_questions(questions)
        sys_text = system_text(qs, context)
        state_text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        template = self.template_for(qs)
        width = self.canvas_width(template, canvas_length)
        input_ids = self.prompt_ids(sys_text, state_text)
        n = input_ids.shape[1]
        if seed is None:
            seed = int(time.time_ns() % (2**31))
        log = ReadLog(prompt_tokens=n, canvas_length=width)
        torch.cuda.reset_peak_memory_stats()

        cache = None
        if mode == "direct":
            torch.cuda.synchronize()
            t = time.time()
            cache, reused = self.prefill(input_ids, sys_text if reuse_prefix else None)
            torch.cuda.synchronize()
            log.prefill_ms = (time.time() - t) * 1000
            log.prefix_reused_tokens = reused

        def stats_of(logits_one):
            return [self.slot_stats(logits_one[p], ids) for p, ids in zip(template.slot_pos, template.label_ids)]

        def timed(fn):
            torch.cuda.synchronize()
            t = time.time()
            out = fn()
            torch.cuda.synchronize()
            log.forward_ms.append((time.time() - t) * 1000)
            return out

        canvases = [self.build_canvas(template, width, seed + k * RESEED_STRIDE) for k in range(max_reads)]
        first = (lambda: self.logits_direct(cache, n, canvases[0])) if mode == "direct" else (
            lambda: self.logits_hooked(input_ids, canvases[0]))
        per_read = [timed(lambda: stats_of(first()[0]))]
        if max_reads > 1 and max(s["h1"] for s in per_read[0]) > gate:
            if mode == "direct" and batch_rereads:
                rest = torch.cat(canvases[1:])
                per_read += timed(lambda: [stats_of(row) for row in self.logits_direct_batch(cache, n, rest)])
            else:
                for canvas in canvases[1:]:
                    one = (lambda c=canvas: self.logits_direct(cache, n, c)) if mode == "direct" else (
                        lambda c=canvas: self.logits_hooked(input_ids, c))
                    per_read.append(timed(lambda: stats_of(one()[0])))

        log.reads = len(per_read)
        log.peak_gib = torch.cuda.max_memory_allocated() / 2**30
        answers = {}
        for qi, q in enumerate(qs):
            answers[q.id] = self._typed(q, [r[qi] for r in per_read])
        log.wall_ms = (time.time() - t_wall) * 1000
        result = {"answers": answers, "log": log.__dict__, "seed": seed}
        if return_debug:
            result["debug"] = {
                "system": sys_text,
                "template": self.tok.decode(template.ids),
                "slot_pos": template.slot_pos,
                "label_ids": template.label_ids,
            }
        return result

    @staticmethod
    def _typed(q: Question, reads: list[dict]) -> dict:
        k = len(q.names)
        n = len(reads)
        p = [sum(r["probs"][i] for r in reads) / n for i in range(k)]
        best = max(range(k), key=p.__getitem__)
        h = -sum(x * math.log(x) for x in p if x > 0)
        tops = [r["probs"][best] for r in reads]
        mean_top = sum(tops) / n
        stderr = math.sqrt(sum((x - mean_top) ** 2 for x in tops) / (n - 1) / n) if n > 1 else 0.0
        agreement = sum(1 for r in reads if max(range(k), key=r["probs"].__getitem__) == best) / n
        common = {
            "probabilities": {name: round(x, 4) for name, x in zip(q.names, p)},
            "confidence": round(1 - h / math.log(k), 4),
            "stderr": round(stderr, 4),
            "agreement": agreement,
            "reads": n,
            "h1": round(reads[0]["h1"], 4),
            "label_mass": round(sum(r["label_mass"] for r in reads) / n, 4),
        }
        if q.type == "noul":
            return {"noul": round(p[0], 4), **common}
        if q.type == "choice":
            return {"choice": q.names[best], **common}
        return {"score": round(sum(i * x for i, x in enumerate(p)), 4), "legend": q.names, **common}


def main():
    ap = argparse.ArgumentParser(description="Structured read: typed answers from one decoder forward.")
    ap.add_argument("--state", required=True, help="path to a JSON or text file holding the state")
    ap.add_argument("--questions", required=True, help="path to a JSON file mapping id -> question spec")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-reads", type=int, default=4)
    ap.add_argument("--gate", type=float, default=0.1)
    ap.add_argument("--mode", choices=["direct", "hooked"], default="direct")
    ap.add_argument("--canvas-length", type=int, default=None)
    args = ap.parse_args()

    raw = open(args.state).read()
    try:
        state = json.loads(raw)
    except json.JSONDecodeError:
        state = raw
    questions = json.load(open(args.questions))
    reader = Reader()
    print(f"loaded in {reader.load_s:.1f}s", file=sys.stderr)
    out = reader.read(
        state, questions, seed=args.seed, max_reads=args.max_reads, gate=args.gate,
        mode=args.mode, canvas_length=args.canvas_length,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
