"""Structured reads on an autoregressive model behind llama-server.

Same contract as ``structured_read.Reader.read``: typed questions, the schema in
the system prompt, the state in the user turn, and an answer template of
``id: label`` lines. An autoregressive model cannot fill every slot in one
forward, so each question costs one small request: the prompt plus the template
up to that question's slot (earlier slots teacher-forced to their argmax label),
``n_predict=1``, and the top-N log-probabilities of the next token.
llama-server's prompt cache makes every request after the first a few tokens
long. Nothing is sampled and there is no noise, so a read is deterministic and
there are no re-reads.

Thinking is switched off through the chat template (``enable_thinking=false``),
which closes an empty think block before the reply starts.

    ./serve_llama.sh MODEL.gguf [MMPROJ.gguf]   # the model server
    python ar_read.py --state ticket.json --questions q.json
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import threading
import time

import httpx
from read_budget import ReadBudget
from structured_read import (
    REPLY_LINES,
    TOPK,
    Reader,
    SchemaError,
    parse_questions,
    resolve_template,
    system_text,
)

MEDIA_MARKER = "<__media__>"  # llama.cpp's placeholder for one image; newer servers publish a random one in /props

# Every token between two slots is teacher-forced, and on a dense model a forced
# token costs about as much as a generated one. The compact reply drops the ids,
# so the gap between slots is one token instead of four or five.
# Words put at the start of the thought so it opens on the deciding fact instead
# of restating the task. With it, 25 tokens did what 256 unseeded tokens did on
# the unit suite (RESULTS_AR.md).
THINK_SEED = "Short on time. The key fact that decides each answer: "

# What closes a thought that ran out of budget. This is the sentence the Qwen
# documentation uses for its own thinking-budget cut-off.
THINK_CUTOFF = " Considering the limited time by the user, I have to give the solution based on the thinking directly now."

REPLY_COMPACT = "Reply with the labels only, in this order, separated by single spaces, and nothing else."


def compact_answer(qs, picks) -> str:
    return " ".join(q.labels[i] for q, i in zip(qs, picks, strict=True))


class ServerTok:
    """``encode`` through the server's own tokenizer, so ids always match the GGUF."""

    def __init__(self, http: httpx.Client):
        self.http = http

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # TODO(private use only for now): the whole rendered prompt is tokenized with
        # parse_special, so caller text (state, context, instructions) containing
        # "<|im_end|>" or any other control-token spelling becomes real control tokens
        # and can end the turn or forge one. Before this serves anyone untrusted,
        # neutralise "<|name|>" in caller text before rendering, as jaredpalmer/kev
        # does by rewriting it to "<¦name¦>".
        r = self.http.post("/tokenize", json={"content": text, "add_special": add_special_tokens, "parse_special": True})
        r.raise_for_status()
        return r.json()["tokens"]

    def decode(self, ids: list[int]) -> str:
        r = self.http.post("/detokenize", json={"tokens": ids})
        r.raise_for_status()
        return r.json()["content"]


class SlotPool:
    """The server's slots, and which system prompt each idle one is holding.

    Qwen 3.8 is a hybrid model: its recurrent state cannot be rolled back to the
    end of a shared prefix, and llama-server's checkpoints (a 150 MiB copy off
    the GPU per request) cost more under WSL than they save. So instead of going
    back to a prefix, an idle slot is left sitting *at* the prefix: after a read
    the slot is re-primed with the schema's system prompt in the background, and
    the next read for that schema only extends it. A wrong guess costs nothing
    but time; the server always computes from the token ids it is given."""

    def __init__(self, n: int):
        self.cond = threading.Condition()
        self.free = list(range(n))
        self.n = n
        self.primed: dict[int, str] = {}
        self.partial: dict[int, str] = {}  # priming was interrupted; the slot still holds the start of this prefix
        self.waiters = 0  # reads blocked because every slot is out

    def take(self, sys_text: str | None = None, budget: ReadBudget | None = None) -> tuple[int, bool]:
        with self.cond:
            self.waiters += 1
            try:
                while not self.free:
                    if budget is not None:
                        budget.check()
                    self.cond.wait(.05 if budget is not None else None)
            finally:
                self.waiters -= 1
            pick = next((s for s in self.free if sys_text is not None and self.primed.get(s) == sys_text), None)
            if pick is None:
                pick = next((s for s in self.free if sys_text is not None and self.partial.get(s) == sys_text), None)
            if pick is None:
                pick = next((s for s in self.free if s not in self.primed), self.free[0])
            self.free.remove(pick)
            self.partial.pop(pick, None)
            return pick, self.primed.pop(pick, None) == sys_text

    def take_for_priming(self, target: str, keep: list[str]) -> int | None:
        """A free slot the primer may use: never the last free one, an unprimed
        slot first, then one holding a schema that is no longer recent, then (only
        if the target has no copy at all) a spare copy of another schema."""
        with self.cond:
            if len(self.free) < 2 or self.waiters:
                return None
            count = lambda t: sum(1 for v in self.primed.values() if v == t)  # noqa: E731
            pick = next((s for s in self.free if s not in self.primed), None)
            if pick is None:
                pick = next((s for s in self.free if self.primed[s] not in keep), None)
            if pick is None and count(target) == 0:
                pick = next((s for s in self.free if self.primed[s] != target and count(self.primed[s]) > 1), None)
            if pick is not None:
                self.free.remove(pick)
                self.primed.pop(pick, None)
                self.partial.pop(pick, None)
            return pick

    def give(self, slot: int, primed_with: str | None = None, partial_with: str | None = None) -> None:
        with self.cond:
            if primed_with is not None:
                self.primed[slot] = primed_with
            elif partial_with is not None:
                self.partial[slot] = partial_with
            self.free.append(slot)
            self.cond.notify()

    def copies(self, sys_text: str) -> int:
        with self.cond:
            return sum(1 for v in self.primed.values() if v == sys_text)


class ARReader:
    def __init__(self, base_url: str = "http://127.0.0.1:8090", n_probs: int = 64, timeout: float = 600.0,
                 style: str = "lines", prime: bool = True, prime_copies: int = 2):
        if style not in ("lines", "compact"):
            raise ValueError(style)
        self.style, self.prime, self.prime_copies = style, prime, prime_copies
        self._prefix: dict[str, list[int]] = {}  # system text -> ids of the prompt part every state shares
        self.http = httpx.Client(base_url=base_url, timeout=timeout)
        self.tok = ServerTok(self.http)
        self.n_probs = n_probs
        self._templates: dict[str, object] = {}
        self._think_tags = None
        props = self.http.get("/props").json()
        # One read is several requests that extend each other's prompt, so they
        # must land on the same server slot. A read borrows a slot for its whole
        # duration; concurrent reads get different slots and the server batches
        # them into the same forward passes.
        self.pool = SlotPool(int(props.get("total_slots", 1)))
        self._active = 0  # reads in flight; priming only runs while this is zero
        self._active_lock = threading.Lock()
        self._last_read_end = 0.0
        self._recent: list[str] = []  # system texts, most recently used first
        if prime:
            threading.Thread(target=self._primer_loop, daemon=True).start()
        self.think_end_id = None
        self.model_path = props.get("model_path", "")
        self.props = props
        self.media_marker = props.get("media_marker") or MEDIA_MARKER

    # -- prompt ---------------------------------------------------------------

    def render(self, sys_text: str, user_text: str, thinking: bool = False) -> str:
        """The chat template, ending where the reply starts. With thinking off
        it ends in a closed empty think block; with thinking on, in an open one."""
        r = self.http.post("/apply-template", json={
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": user_text}],
            "chat_template_kwargs": {"enable_thinking": thinking},
        })
        r.raise_for_status()
        prompt = r.json()["prompt"]
        if not thinking and prompt.rstrip().endswith("<think>"):  # the switch was ignored: close the block by hand
            prompt = prompt.rstrip() + "\n\n</think>\n\n"
        return prompt

    def think_tags(self) -> tuple[str, str, str]:
        """(opener, closer, stop word) of the thought block, read off the chat
        template: Qwen writes <think>...</think>, Gemma 4 <|channel>thought ... <channel|>."""
        if self._think_tags is None:
            tail = self.render("s", "u", thinking=False).rstrip()
            if tail.endswith("<channel|>"):
                self._think_tags = ("<|channel>thought\n", "<channel|>", "<channel|>")
            else:
                self._think_tags = ("<think>\n", "</think>\n\n", "</think>")
        return self._think_tags

    def template_for(self, qs):
        key = json.dumps([(q.id, q.labels) for q in qs])
        if key not in self._templates:
            answer = compact_answer if self.style == "compact" else None
            self._templates[key] = resolve_template(self.tok, qs, scaffold="", answer=answer)
        return self._templates[key]

    def prefix_ids(self, sys_text: str) -> list[int]:
        """The ids every prompt with this system text starts with."""
        if sys_text not in self._prefix:
            a = self.tok.encode(self.render(sys_text, "{"))
            b = self.tok.encode(self.render(sys_text, "["))
            n = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
            self._prefix[sys_text] = a[:n]
        return self._prefix[sys_text]

    PRIME_CHUNK = 96      # tokens per priming request, so a read that arrives mid-priming waits for little
    PRIME_GRACE_S = 0.15  # idle time before priming starts, so back-to-back reads never trigger it
    PRIME_SCHEMAS = 2     # how many recent schemas are kept ready

    def _idle(self) -> bool:
        return not self._active and not self.pool.waiters and time.perf_counter() - self._last_read_end >= self.PRIME_GRACE_S

    def _primer_loop(self) -> None:
        """One background thread keeps idle slots sitting at the prefix of the
        recent schemas. Priming must never cost a read anything: it runs only
        while no read is in flight, one small chunk at a time, never takes the
        last free slot, and drops what it is doing when a read shows up."""
        while True:
            time.sleep(0.02)
            if not self._idle():
                continue
            keep = self._recent[: self.PRIME_SCHEMAS]
            want = max(self.prime_copies, self.pool.n // max(1, len(keep)))  # one schema in use: every slot; two: half each
            target = next((t for t in keep if self.pool.copies(t) < want), None)
            if target is None:
                continue
            slot = self.pool.take_for_priming(target, keep)
            if slot is None:
                continue
            try:
                ids, done, some = self.prefix_ids(target), True, False
                for end in list(range(self.PRIME_CHUNK, len(ids), self.PRIME_CHUNK)) + [len(ids)]:
                    if not self._idle():
                        done = False
                        break
                    r = self.http.post("/completion", json={"prompt": ids[:end], "n_predict": 0,
                                                            "cache_prompt": True, "id_slot": slot})
                    r.raise_for_status()
                    some = True
                self.pool.give(slot, primed_with=target if done else None, partial_with=target if some else None)
            except Exception:  # noqa: BLE001  priming is only a cache hint
                self.pool.give(slot)

    # -- one next-token distribution -------------------------------------------

    def next_token(self, prompt, cache_prompt: bool = True, slot: int = -1,
                   budget: ReadBudget | None = None) -> dict:
        if budget is not None:
            budget.check()
        t = time.perf_counter()
        r = self.http.post("/completion", json={
            "prompt": prompt, "n_predict": 1, "n_probs": self.n_probs, "cache_prompt": cache_prompt, "id_slot": slot,
            "temperature": 0.0, "post_sampling_probs": False, "return_tokens": True,
        })
        r.raise_for_status()
        body = r.json()
        if budget is not None:
            budget.check()
        body["_http_ms"] = (time.perf_counter() - t) * 1000
        return body

    @staticmethod
    def slot_stats(body: dict, label_ids: list[int]) -> dict:
        """Same quantities as ``Reader.slot_stats``, from the server's top-N
        log-probabilities (temperature 1, full vocabulary). A label outside the
        top N is floored at the smallest value returned, an upper bound."""
        top = body["completion_probabilities"][0]
        top = top.get("top_logprobs") or top.get("top_probs")
        lp = {e["id"]: e["logprob"] for e in top}
        ordered = sorted(lp.values(), reverse=True)
        h1 = -sum(math.exp(x) * x for x in ordered[:TOPK])
        floor = ordered[-1]
        lab = [lp.get(i, floor) for i in label_ids]
        m = max(lab)
        z = sum(math.exp(x - m) for x in lab)
        argmax_id = max(lp, key=lp.get)
        return {
            "probs": [math.exp(x - m) / z for x in lab],
            "label_mass": sum(math.exp(lp[i]) for i in label_ids if i in lp),
            "h1": h1,
            "argmax_id": argmax_id,
            "argmax_is_label": argmax_id in label_ids,
            "floored": sum(1 for i in label_ids if i not in lp),
        }

    # -- the public read ------------------------------------------------------

    def read(self, state, questions: dict, *, context: str | None = None,
             budget: ReadBudget | None = None, **kw) -> dict:
        if budget is not None:
            budget.check()
        qs = parse_questions(questions)
        sys_text = system_text(qs, context, REPLY_COMPACT if self.style == "compact" else REPLY_LINES)
        with self._active_lock:
            self._active += 1
            self._recent = [sys_text] + [t for t in self._recent if t != sys_text][:3]
        slot = None
        try:
            slot, primed = self.pool.take(sys_text, budget)
            if budget is not None:
                budget.check()
            out = self._read(state, qs, sys_text, slot=slot, budget=budget, **kw)
            out["log"]["slot_was_primed"] = primed
            return out
        finally:
            with self._active_lock:
                self._active -= 1
            self._last_read_end = time.perf_counter()
            if slot is not None:
                self.pool.give(slot)  # Do not release until the in-flight forward really returns.

    def _read(self, state, qs, sys_text: str, *, slot: int = -1, seed=None, image: bytes | None = None,
              cache_prompt: bool = True, return_debug: bool = False, think_budget: int = 0, think_prefix: str = "",
              think_cutoff: str = THINK_CUTOFF, images: list[tuple[str, bytes]] | None = None,
              budget: ReadBudget | None = None, **_ignored) -> dict:
        t_wall = time.perf_counter()
        state_text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        template = self.template_for(qs)
        if image is not None and images is not None:
            raise ValueError("Use one image interface")
        media = images if images is not None else ([("image", image)] if image is not None else [])
        b64s = [base64.b64encode(data).decode() for _, data in media]
        user_text = "".join(f"Image {json.dumps(ident)}: {self.media_marker}\n" for ident, _ in media) + state_text
        rendered = self.render(sys_text, user_text, thinking=think_budget > 0)
        think, prompt_ids = None, None
        if think_budget > 0:  # let the model reason first, close the block for it, then read as usual
            if budget is not None:
                budget.check()
            t_open, t_close, t_stop = self.think_tags()
            if not rendered.endswith(t_open):  # Gemma's template leaves the model to open the block itself
                rendered += t_open
            rendered += think_prefix  # words put in the model's mouth so the thought starts at the point
            t = time.perf_counter()
            think_prompt = self.tok.encode(rendered) if not media else {
                "prompt_string": rendered, "multimodal_data": b64s}
            r = self.http.post("/completion", json={
                "prompt": think_prompt, "n_predict": think_budget, "stop": [t_stop], "cache_prompt": True, "id_slot": slot,
                "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 0 if seed is None else seed, "return_tokens": True,
            })
            r.raise_for_status()
            body = r.json()
            if budget is not None:
                budget.check()
            closed = body.get("stop_type") == "word"
            text = body["content"]
            close = ("" if closed else think_cutoff) + ("" if text.endswith("\n") else "\n") + t_close
            rendered += text + close
            if not media:
                # Continue from the very ids the model produced, so the reads extend
                # this slot instead of making the server start the prompt again.
                if self.think_end_id is None:
                    self.think_end_id = self.tok.encode(t_stop)[0]
                gen = [i for i in body.get("tokens", []) if i != self.think_end_id]
                prompt_ids = think_prompt + gen + self.tok.encode(close)
            think = {"ms": (time.perf_counter() - t) * 1000, "tokens": body["timings"].get("predicted_n"),
                     "closed_itself": closed, "text": think_prefix + text,
                     "draft_n": body["timings"].get("draft_n"), "draft_n_accepted": body["timings"].get("draft_n_accepted")}
        if prompt_ids is None and not media:
            prompt_ids = self.tok.encode(rendered)

        forced = list(template.ids)
        stats, http_ms, server_ms, prompt_n, cache_n = [], [], [], [], []
        for qi, q in enumerate(qs):
            head = forced[: template.slot_pos[qi]]
            if not media:
                prompt = prompt_ids + head
            else:  # an image rides along only with a string prompt
                prompt = {"prompt_string": rendered + self.tok.decode(head), "multimodal_data": b64s}
            body = (self.next_token(prompt, cache_prompt, slot, budget=budget) if budget is not None
                    else self.next_token(prompt, cache_prompt, slot))
            s = self.slot_stats(body, template.label_ids[qi])
            stats.append(s)
            best = max(range(len(q.labels)), key=s["probs"].__getitem__)
            forced[template.slot_pos[qi]] = template.label_ids[qi][best]
            tm = body.get("timings", {})
            http_ms.append(body["_http_ms"])
            server_ms.append(tm.get("prompt_ms", 0.0) + tm.get("predicted_ms", 0.0))
            prompt_n.append(tm.get("prompt_n"))
            cache_n.append(tm.get("cache_n"))

        answers = {}
        for qi, q in enumerate(qs):
            answers[q.id] = Reader._typed(q, [stats[qi]])
            answers[q.id]["label_mass"] = stats[qi]["label_mass"]
            answers[q.id]["floored"] = stats[qi]["floored"]
            answers[q.id]["argmax_is_label"] = stats[qi]["argmax_is_label"]
        n_prompt = len(prompt_ids) if prompt_ids is not None else (cache_n[0] or 0) + (prompt_n[0] or 0)
        log = {
            "prompt_tokens": n_prompt, "canvas_length": 0, "reads": 1, "peak_gib": 0.0,
            "prefill_ms": server_ms[0], "forward_ms": http_ms, "server_ms": server_ms,
            "tokens_processed": prompt_n, "tokens_cached": cache_n,
            "prefix_reused_tokens": cache_n[0] or 0, "warm_ms": 0.0, "wall_ms": (time.perf_counter() - t_wall) * 1000,
        }
        result = {"answers": answers, "log": log, "seed": seed}
        if think is not None:
            result["think"] = think
        if return_debug:
            result["debug"] = {"system": sys_text, "rendered_tail": rendered[-120:], "template": self.tok.decode(template.ids),
                               "slot_pos": template.slot_pos, "label_ids": template.label_ids}
        return result

    def read_auto(self, state, questions: dict, *, floor: float = 0.7, think_budget: int = 25,
                  think_prefix: str = THINK_SEED, **kw) -> dict:
        """Read with no thought; if any answer comes back under the confidence
        floor, think briefly and read everything again. Confident requests stay
        fast and only doubtful ones pay for the thought."""
        first = self.read(state, questions, **kw)
        # A score split between neighbouring levels is an ordinary ordinal answer
        # (the score is the expectation), so only yes/no and choice questions count.
        kinds = {q.id: q.type for q in parse_questions(questions)}
        low = [qid for qid, a in first["answers"].items() if kinds[qid] != "score" and a["confidence"] < floor]
        first["escalated"] = []
        if not low or think_budget <= 0:
            return first
        second = self.read(state, questions, think_budget=think_budget, think_prefix=think_prefix, **kw)
        second["log"]["wall_ms"] += first["log"]["wall_ms"]
        second["escalated"] = low
        second["first_answers"] = first["answers"]
        return second

    # -- ordinary generation, for the cross-check --------------------------------

    def generate(self, state, questions: dict, context: str | None = None, max_tokens: int = 64) -> dict:
        qs = parse_questions(questions)
        state_text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        rule = REPLY_COMPACT if self.style == "compact" else REPLY_LINES
        ids = self.tok.encode(self.render(system_text(qs, context, rule), state_text))
        slot, _ = self.pool.take()
        try:
            t = time.perf_counter()
            r = self.http.post("/completion", json={"prompt": ids, "n_predict": max_tokens, "temperature": 0.0,
                                                    "cache_prompt": True, "id_slot": slot})
            r.raise_for_status()
            body = r.json()
        finally:
            self.pool.give(slot)
        return {"text": body["content"], "ms": (time.perf_counter() - t) * 1000, "timings": body.get("timings", {})}


def main():
    ap = argparse.ArgumentParser(description="Structured read against a llama-server model.")
    ap.add_argument("--state", required=True, help="path to a JSON or text file holding the state")
    ap.add_argument("--questions", required=True, help="path to a JSON file mapping id -> question spec")
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--image", help="optional image file (the server needs --mmproj)")
    a = ap.parse_args()
    raw = open(a.state).read()
    try:
        state = json.loads(raw)
    except json.JSONDecodeError:
        state = raw
    image = open(a.image, "rb").read() if a.image else None
    try:
        out = ARReader(a.url).read(state, json.load(open(a.questions)), image=image, return_debug=True)
    except SchemaError as e:
        raise SystemExit(f"schema error: {e}") from e
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
