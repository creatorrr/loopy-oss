---
name: structured-reads
description: >
  Build against the local structured-reads decision service
  (research/structured-reads): typed yes/no, choice and score answers with
  calibrated confidence from a local Qwen model in about 0.5 s, over
  POST /v1/systemone (Jev / typesafe-sdk compatible). Covers starting the
  service, writing question schemas, the think policy, image reads, timeouts,
  and how to use answers safely in the Loopy runtime. Trigger on structured
  reads, decision service, systemone, System One, Jev, typesafe-sdk, noul,
  "is the robot being addressed", classify what was heard or seen locally,
  fast local classifier, or /structured-reads. Not for free-text generation
  and not a motion skill.
---

# Structured reads: the local decision service

A local HTTP service that answers a small set of typed questions about a piece of state (`{"heard": "..."}`, a ticket, an image) and returns a probability for every alternative. It does not generate text. Each answer is read from the model's next-token distribution over single-token labels, so an answer costs one short forward pass and comes with a usable confidence.

Everything below was measured on this machine; numbers, method and caveats are in [research/structured-reads/README.md](../../../research/structured-reads/README.md). Wire format in full: [references/api.md](references/api.md). Running, variants, troubleshooting: [references/operations.md](references/operations.md).

## When to use it

| Use it for | Do not use it for |
|---|---|
| Reflex-like typed decisions: addressed or not, which expression, how urgent, which tool, is a person in frame | Anything that needs words back: replies, summaries, extraction of free text |
| Giving a live voice model that cannot see typed facts about a camera frame | Arithmetic or unit conversion without a thought (7/12 with thinking off, 12/12 with one) |
| Gating an expensive call (live session, cloud worker) on a cheap local check | Anything inside the 50 Hz motion writer or any other hard real-time path |
| 1 to 4 requests in flight | Throughput. Back-to-back requests with no idle time cost about 1 s each |

## Start it

```bash
cd services/structured_reads
./run_service.sh          # Qwen 3.8 35B-A3B Distill Q6_K. API on 127.0.0.1:8080, llama-server on :8090; `q6` is the dense fallback
./run_service.sh stop     # always stop it when done: it holds 30 GiB of GPU memory
```

Load takes about 30 s. `GET /healthz` returns 200 when both processes are ready. Models, venv and the llama.cpp build live outside the repo in `~/dgemma-reads` (`$DGEMMA_HOME`); do not delete that directory. No auth, bound to 127.0.0.1: keep it that way unless the user asks otherwise.

## Ask a question

```bash
curl -s http://127.0.0.1:8080/v1/systemone -H 'content-type: application/json' -d '{
  "state": {"heard": "Loopy, look at this!"},
  "context": "You are the attention system of a small desk robot named Loopy.",
  "think": "never",
  "questions": {
    "addressed": {"type": "noul", "instructions": "Is the speaker talking to the robot?"},
    "reaction":  {"type": "choice", "instructions": "Which expression fits?",
                  "criteria": ["happy", "curious", "sad", "startled", "none"]}}}'
```

| Type | `criteria` | Answer |
|---|---|---|
| `noul` | optional `{"true": "...", "false": "..."}` describing each side | `noul`: probability of yes, 0 to 1 |
| `choice` | list of 2 to 26 option names, or `{name: description}` | `choice` (the winner), `probabilities` by name, `confidence` |
| `score` | ordered list of level names, lowest first | `score`: expected level index (0-based float), `legend`, `probabilities` by index, `confidence` |

Every answer also carries `_read.confidence` (the only place a `noul` has one): `1 - H/ln K` over the K alternatives, so 1.0 is certain and 0 is uniform. Question ids must not contain `:` or a newline.

From Python use [scripts/reads_client.py](scripts/reads_client.py) (async, httpx only, returns `None` instead of raising when the service is slow or down). `typesafe-sdk` 0.7.0 (`from typesafe_sdk import TypeSafeClient`) also works pointed at this base URL, but it drops `_read`, so a `noul` loses its confidence.

```python
from reads_client import ReadsClient, noul, choice

reads = ReadsClient(timeout=1.5)
r = await reads.ask({"heard": text}, {"addressed": noul("Is the speaker talking to the robot?")},
                    context="You are the attention system of a small desk robot named Loopy.")
if r and r["addressed"].sure and r["addressed"].value:
    ...
```

## Rules that keep it fast and honest

1. **Keep `context` and `questions` byte-identical across calls.** The service keeps idle model slots pre-loaded with each recent schema's system prompt; that is where 1.0 s becomes 0.5 s. Put everything that varies in `state`. Build the questions dict once at import time, not per call. It keeps the two most recent schemas warm, so an app that rotates through three or more pays the cold price (about 1.1 to 1.3 s) often.
2. **The first call with a new schema is cold.** Send one throwaway request at startup if the first real one matters.
3. **Order questions so later ones can lean on earlier ones.** Each answer is fed back before the next question is read (`addressed` before `reaction`). Each extra question costs about 0.15 to 0.2 s.
4. **Pick `think` deliberately.**
   - `"never"`: reflex reads. About 0.4 to 0.6 s. Treat any `noul`/`choice` under 0.7 confidence as "not sure" and make no decision.
   - `"auto"` (the service default): if any `noul`/`choice` is under 0.7 the model thinks for 25 tokens and everything is read again. 2.5 to 3.5 s when it triggers. Use for decisions where a wrong answer costs more than three seconds does. Give it a timeout of 5 s or more. Measured on Kev's 1,264-record benchmark it tripled confident errors (2.5% to 8.1%) for no accuracy gain, so never let an answer from a second pass gate an action on its confidence alone; prefer `"never"` plus abstaining under the floor.
   - `"always"`: only for questions known to need a fact worked out (units, dates, counting).
5. **Questions of taste never clear 0.7** ("happy" or "curious"). With `"auto"` they buy a thought that cannot settle them. Send them with `"never"` and take the argmax, or merge the options.
6. **After a thought, confidence is not a safety signal.** The thought makes answers confident whether or not they are right (the IQ3_S model asserted a false fact and answered at 0.96). Low confidence before a thought is informative; high confidence after one is not.
7. **`score` spread is not doubt.** A score split between neighbouring levels is an honest "in between", which is why scores never trigger a thought. Read `score` as the number; use `probabilities` only if you need the shape.
8. **One image per request**, base64 in `image`, questions about the scene in `questions`. 1.8 to 3.1 s for a new image, most of it encoding the image, so ask everything about a frame in one request. The server must have been started with an mmproj file (`run_service.sh` does this).
9. **The numbers were tuned on 64 generic decisions.** Before trusting a new schema in the app, write 20 to 30 labelled examples for it and run them through the service (pattern: `research/structured-reads/eval_auto.py`). Tune the wording of `instructions` and `criteria` descriptions before touching the floor.

## Using it from the Loopy runtime

- Call it from an async task off the audio and motion paths. Results become frozen intents or observations on the existing bounded queues; the service never gets a robot, speaker or runtime handle. `loopy_jobs.py` is the pattern for an isolated worker.
- A missing, slow or unsure answer means **no decision**, never a default action. `ReadsClient.ask` returns `None` for the first two and `Answer.sure` covers the third.
- Timeouts: 1.5 s with `think="never"` for reflexes; 5 s for `"auto"`; 5 s for an image.
- At most 4 requests in flight. Drop or coalesce stale ones (a newer heard sentence supersedes an older one) rather than queueing them.
- Tag a result with the observation sequence it was computed from, and discard it if the world has moved on.
- The service is a developer-machine process, not something the robot hosts. The app must run unchanged when it is absent.
- No product surface may name the source characters; that applies to `context` strings and question text too, since they end up in logs.

## Checks before you say it works

```bash
~/dgemma-reads/.venv/bin/python .agents/skills/structured-reads/scripts/reads_client.py
```

Prints two round-trip times (cold, then warm) and three typed answers. Then stop the service and confirm the app path that uses it degrades to "no decision" rather than raising.
