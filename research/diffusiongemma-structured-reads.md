# DiffusionGemma structured reads: trial on this machine (2026-09-20)

A one-session trial of whether `google/diffusiongemma-26B-A4B-it` can answer
typed questions (yes/no, one-of-N, ordinal) from **one decoder forward, with no
text generated**, on the Strix Halo laptop this repo runs on. The brief is
handoffs/diffusiongemma-structured-reads-handoff.md (retired; in git history at 139f75a).
The code, notes and raw results are in [structured-reads/](structured-reads/):
`NOTES.md`, `RESULTS.md`, `structured_read.py`, `eval.py`, `eval_items.py`,
`server.py`. The 49 GiB of weights, the venv and the ROCm pieces stay outside the
repo in `~/dgemma-reads/`.

**Intended use: a decision service that the Loopy app calls over HTTP**, the way
it already calls the cloud voice model. It is not meant to run on the robot's own
hardware. `server.py` already speaks the Jev wire shape (`POST /v1/systemone`), so
the app can be written against that contract and pointed at this laptop, another
machine or a hosted OpenJev endpoint by changing a base URL.

**Verdict: it works, and it is fast enough for decisions that are not reflexes**
(0.5 to 0.85 s per request). The model takes the whole GPU pool while loaded.

## What was measured

| Question | Result |
|---|---|
| Does the GPU work from WSL2 without sudo? | Yes. AMD's gfx1151 torch wheels (2.11.0+rocm7.13.0) plus `librocdxg` 1.2.2 unpacked into the project directory and `HSA_ENABLE_DXG_DETECTION=1`. Nothing installed system-wide. |
| Does the bf16 model fit? | Yes: 48.4 GiB allocated, 49.6 GiB peak, all on the GPU. Load takes 4 to 5½ minutes. |
| Accuracy on the brief's four suites | 48 of 49 scored decisions (programming language 10/10, human language 10/10, unit comparison 11/12, six support tickets 17/17). The PR that introduced the trick got 10/10, 9/10, 10/12. |
| Agreement with ordinary generation | 5 of 5 items. |
| Latency, three questions per request | 496 ms at one read; 832 ms at four reads with the re-reads batched into one forward. Nearly every item needs all four reads. |
| Same answers from the library's own `generate()` path? | Bit-identical logits (max difference 0.0). |
| Jev-compatible server | `POST /v1/systemone` works with `curl` and with `typesafe-sdk` 0.7.0, 816–884 ms round trip. |

Items and intended labels were committed before the model saw any of them.

## Two extras beyond the brief, both relevant to Loopy as a client

1. **Decisions from a heard sentence: 14 of 15.** Two questions per utterance:
   is the speaker talking to the robot, and which expression fits (happy,
   curious, sad, startled, none). The one miss is a muttered line containing the
   word "loopy"; it came back `curious` instead of `none` with the four reads
   split 2–2 and confidence 0.52, so it was flagged as uncertain rather than
   asserted.
2. **Reads about an image: 4 of 4**, winning probabilities 0.9995 or higher
   (portrait, robot head, binoculars, chart). GPT-Live-1 cannot see, so a read
   on a camera frame is a way to give the app typed facts about the scene. It ran
   only through the slow path (about 1.9 s per read); the fast path and the
   server's `images` field are not built.

## Follow-up: the method does not need diffusion

The same reads were then run on ordinary quantised models through llama.cpp, and
one of them is now the prime candidate for the service: **Qwen 3.8 27B Q6, 64/64
on the same items with a read-then-think policy, about 0.4 to 0.6 s per request,
30 GiB of GPU memory and a 30 s load.** See
[structured-reads/README.md](structured-reads/README.md). What diffusion buys is
every answer from one forward pass; the autoregressive reader pays about 135 ms
per extra question instead.

## Where the service can run

While loaded the model fills the GPU's dedicated pool: **63.4 of 64 GiB dedicated
plus 11.7 GiB shared**; Windows had 25 GiB of RAM free and WSL showed 3 GiB used.
The Loopy app uses no GPU (its dependencies are `openai`, `opencv-python`,
`numpy`, `scipy` and the Reachy SDK), so nothing obvious stops the service from
sharing this laptop with it. **That was not tested**: the two were never run
together. Load takes 4 to 5½ minutes, so it has to be a long-lived process. It
was stopped at the end of the session and the GPU is back to 1.4 GiB.

In the app it belongs where other slow producers sit: an async client that turns
answers into frozen intents on a bounded queue, never inside the 50 Hz motion
writer, and with a timeout so a slow or absent service degrades to no decision.

## Open items

- A decoder forward is about 220 ms of fixed overhead regardless of canvas size
  (219 ms at 32 rows, 351 ms at 256). HIP graphs or `torch.compile` under WSL is
  the obvious lever and was not tried.
- The default expert kernel (`grouped_mm`) and the `eager` one disagree by up to
  0.63 in label logits, with the same top label everywhere checked. Not
  resolved; a float32 reference does not fit in memory.
- Whether a quantized checkpoint keeps this accuracy was out of scope (the brief
  forbids it). It would cut the memory and the load time, which matters only if the GPU has to be shared.

## To run it again

```bash
cd research/structured-reads && source env.sh
python server.py --port 8080     # about four minutes to load
```
