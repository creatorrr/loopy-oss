# Wire format

Source of truth: `research/structured-reads/server_ar.py` (request model, errors) and `server.py: jev_answer` (answer shape). Base URL `http://127.0.0.1:8080`.

## Endpoints

| | |
|---|---|
| `GET /healthz` | 200 `{"status":"ok","backend":"<gguf path>","floor":0.7,"think_tokens":25}` when llama-server is ready, else 503 |
| `GET /v1/models` | OpenAI-style list. Any listed id is accepted in `model`; they all map to the one loaded model |
| `POST /v1/systemone` | The read |

## Request

| Field | Type | Default | Meaning |
|---|---|---|---|
| `state` | any JSON | required | What the questions are about. Rendered into the user turn. The part that varies |
| `questions` | `{id: spec}` | required | Non-empty, asked in insertion order. `spec` = `{type, instructions, criteria?}` |
| `context` | string | none | Extra instructions placed in the system prompt. Keep constant per schema |
| `image` | base64 string | none | One image the questions are about |
| `think` | `"auto"` \| `"never"` \| `"always"` | `"auto"` | Second-pass policy |
| `think_tokens` | 1..512 | 25 | Thought budget for this request |
| `model` | string | `"openjev-latest"` | Must be one of `/v1/models`, else 404 |
| `seed` | int | none | Only affects the sampled thought |

Question `type` accepts `noul` (also `bool`, `boolean`), `choice`, `score`. 2 to 26 alternatives. A `score` with up to 9 levels is read as digits, more as letters.

## Response (real, `think: "never"`, state `{"heard": "what is the capital of France"}`)

```json
{
  "model": "openjev-0.1",
  "answers": {
    "addressed": {"type": "noul", "noul": 0.1179,
                  "_read": {"reads": 1, "stderr": 0.0, "agreement": 1.0, "h1": 0.373, "label_mass": 0.9984, "confidence": 0.4768}},
    "urgency":   {"type": "score", "score": 0.0013, "confidence": 0.9915,
                  "legend": {"0": "low", "1": "medium", "2": "high"},
                  "probabilities": {"0": 0.9989, "1": 0.001, "2": 0.0002},
                  "_read": {"reads": 1, "stderr": 0.0, "agreement": 1.0, "h1": 0.0401, "label_mass": 0.9952, "confidence": 0.9915}}
  },
  "usage": {"input_tokens": 118, "output_tokens": 0},
  "timing": {"wall_ms": 1101.0, "question_ms": [897.8, 191.3], "think_ms": 0.0},
  "thought": null
}
```

A `choice` answer: `{"type":"choice","choice":"curious","confidence":0.51,"probabilities":{"happy":0.41,"curious":0.52,...},"_read":{...}}`.

Note the `noul` above: 0.12 means "probably not addressed", but its confidence is 0.48, so under the 0.7 floor. With `think: "auto"` this request would have taken a second pass.

| Field | Meaning |
|---|---|
| `noul` | P(yes). There is no top-level `confidence` on a noul; use `_read.confidence` |
| `score` | Expected level index, 0-based, a float. 0.94 on a three-level scale is "level 1, leaning slightly down" |
| `confidence` / `_read.confidence` | `1 - H/ln K`. Same number in both places where both exist |
| `_read.label_mass` | Share of the model's probability that fell on the allowed labels. Near 1.0 normally. Well under 0.9 means the model wanted to say something else: the question or labels are confusing it |
| `_read.h1` | Entropy of the top-20 next tokens; diagnostic only |
| `_read.reads`, `stderr`, `agreement` | Always 1, 0, 1 on this backend (kept for shape compatibility with the DiffusionGemma server) |
| `timing.question_ms` | One entry per question. The first carries the prompt prefill |
| `usage.output_tokens` | Tokens of thought generated; 0 when no second pass ran |
| `thought` | `null`, or `{"escalated_by": [ids under the floor], "text": "..."}`. With `think:"always"` `escalated_by` lists every question |

## Errors

| Status | When |
|---|---|
| 404 | Unknown `model` |
| 422 | Bad schema (`detail[0].loc == ["body","questions"]`: unknown type, fewer than 2 alternatives, `:` in an id) or bad base64 in `image` |
| 502 | llama-server errored or is gone |
| 503 | `/healthz` only: llama-server not ready |

An image sent to a server started without an mmproj surfaces as a 502.
