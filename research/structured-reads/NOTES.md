# NOTES — structured reads on DiffusionGemma (running log)

> 2026-10-11: only Distill and dense Q6 remain launchable. Runners, reports and result files for the other models named here were retired; they are in git history at 139f75a.

Started 2026-09-20. Written as the work happens; newest findings are appended
under the phase they belong to. The brief is
`~/github.com/creatorrr/reachy/research/handoffs/diffusiongemma-structured-reads-handoff.md`.

## Deviations from the handoff (kept current)

1. **The machine is the Strix Halo the brief describes, but the shell is WSL2,
   not native Linux.** `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`, Windows 11 Pro
   host, kernel `6.18.40.1-microsoft-standard-WSL2`. There is no `/dev/kfd` and
   no `/dev/dri`; the GPU is reachable only through `/dev/dxg`. `rocminfo` and
   `rocm-smi` are not installed and installing them needs `sudo apt`, which the
   ground rules forbid without asking. So Phase 0's shell commands do not apply
   as written.
2. **ROCm is brought up entirely inside the project directory, with no sudo.**
   - torch comes from AMD's gfx1151 wheel index
     `https://repo.amd.com/rocm/whl/gfx1151/` (the index the brief says to look
     up; confirmed in the Strix Halo WSL gist by PeronGH and AMD's docs). Those
     wheels bundle the ROCm runtime as pip packages (`rocm-sdk-core`,
     `rocm-sdk-libraries-gfx1151`).
   - WSL needs AMD's user-mode bridge `librocdxg` (github.com/ROCm/librocdxg,
     v1.2.2, 2026-08-05). The release ships a `.deb`; it is unpacked with
     `dpkg-deb -x` into `vendor-rocdxg/roct/` rather than installed.
   - `HSA_ENABLE_DXG_DETECTION=1` turns on the WSL path in the runtime.
3. **The model is not gated.** `google/diffusiongemma-26B-A4B-it` reports
   `gated=False`, licence apache-2.0. The machine's existing `hf` login pulled
   it; the temporary token the owner supplied was not needed and was never
   written to disk.
4. The owner of this machine is Diwank, not "Jane"; the brief was written for
   another reader. Treated as the same role.

## Phase 0 — environment

| Item | Value |
|---|---|
| CPU | AMD Ryzen AI Max+ 395, 32 threads |
| GPU | Radeon 8060S (gfx1151), Windows driver 32.0.31041.1004 |
| Host RAM seen by Windows | 63.6 GiB (the other 64 GB of the 128 GB is dedicated to the GPU) |
| RAM seen by WSL | 62 GiB |
| Python | 3.12.5 (uv venv at `.venv/`) |
| Disk free | 662 GB on `/` |
| torch | 2.11.0+rocm7.13.0 (HIP 7.13.99004), from `repo.amd.com/rocm/whl/gfx1151/` |
| torchvision | 0.26.0+rocm7.13.0 (the Gemma processor imports it) |
| triton | 3.6.0+rocm7.13.0 |
| transformers | 5.17.0 |
| diffusers | 0.40.0 |
| accelerate / huggingface_hub | 1.15.0 / 1.32.0 |
| librocdxg | 1.2.2, unpacked locally |

`source env.sh` sets the three things that make the GPU visible:
`HSA_ENABLE_DXG_DETECTION=1`, `LD_LIBRARY_PATH` with `vendor-rocdxg/roct/opt/rocm/lib`
and `/usr/lib/wsl/lib`, and the venv on `PATH`. The bundled ROCr
(`_rocm_sdk_core/lib/libhsa-runtime64.so.1`) opens `librocdxg.so` by name, so the
library path is enough; nothing under `/opt` exists.

Pass criteria, measured:

- `torch.cuda.is_available()` → True; device name `AMD Radeon(TM) 8060S Graphics`.
- `mem_get_info()` → 110.2 GiB free of 111.5 GiB. That is dedicated plus shared
  memory as WSL reports it, not the 64 GB dedicated pool alone.
- 4096×4096 bf16 matmul: finite, 0.17 s on first call, then 4.3 ms each.
  `HSA_OVERRIDE_GFX_VERSION` was not needed.

Two things went wrong on the way and are worth knowing:

- `uv pip install -U transformers …` from PyPI **replaced the ROCm torch with
  the CUDA build** (2.14.0+cu130). Fix: reinstall
  `torch==2.11.0+rocm7.13.0 triton==3.6.0+rocm7.13.0` from the AMD index and
  uninstall the `nvidia-*` packages. Never use `-U` in this venv without pinning
  torch.
- The system `hf` (huggingface_hub 1.4.1) died mid-download with a xet
  `TokenRefreshFailure … client has been closed`. The venv's 1.32.0 resumed it;
  `dl.sh` wraps it in a retry loop because the CDN also dropped one request.

## Phase 1 — weights

`hf download google/diffusiongemma-26B-A4B-it`: 22 files, 51.7 GB on the hub,
49 GiB on disk, 11 safetensors shards. `config.json` has `canvas_length: 256`,
30 text layers (5 sliding : 1 full), 128 experts with top-8, hidden 2816,
vocabulary 262144, `final_logit_softcapping: 30.0`, sliding window 1024.
`generation_config.json`: 48 denoising steps, temperature schedule 0.8 → 0.4,
entropy bound 0.1, `eos_token_id: [1, 106, 50]`.

## Phase 2 — baseline generate (`smoke.py`, log in `logs/smoke.log`)

| Measure | Value |
|---|---|
| Load time, cold | 326 s (696 s user + 298 s system CPU; stalls line up with the 1 GB expert tensors) |
| Placement | everything on `cuda:0`; `hf_device_map` is `None` because nothing was split |
| Memory after load | 48.1 GiB allocated |
| Peak during generate | 50.0 GiB |
| `generate(max_new_tokens=64)` | 8.6 s first call (kernel warm-up), 1.5 s second call |
| Output | `<|channel>thought\n<channel|>Blue<eos><pad>…` |
| Expert / attention implementation picked | `grouped_mm` / `sdpa` |

- `apply_chat_template(..., enable_thinking=False)` is accepted and is also the
  default: the prompt is
  `<bos><|turn>system\n…<turn|>\n<|turn>user\n…<turn|>\n<|turn>model\n`.
  `enable_thinking=True` only adds `<|think|>\n` after the system header.
- Even with thinking off the reply opens with the empty thought block
  `<|channel>thought\n<channel|>`, exactly the scaffold the brief puts at the
  head of the answer template.
- The model closed its reply with `<eos>` (id 1), not `<turn|>` (id 106). The PR
  seeds 106 after the template. Both are legal stops; which one the read
  should seed is tested in Phase 4.

Because loading costs five minutes, everything after this runs against one
resident process (`hold.py`) that executes job scripts dropped into `jobs/`.

## Phase 3 — what the installed transformers source does

Paths are under `.venv/lib/python3.12/site-packages/transformers/models/diffusion_gemma/`.
`M` = `modeling_diffusion_gemma.py`, `G` = `generation_diffusion_gemma.py`.

1. **Forward signature** (`M:1618`): `forward(input_ids, attention_mask,
   past_key_values, position_ids, decoder_input_ids, self_conditioning_logits,
   self_conditioning_mask, decoder_attention_mask, decoder_position_ids)`.
   Returns logits `[batch, canvas, vocab]` in float32 after tanh soft-capping at
   30 (`M:1666-1670`). With `input_ids` it runs the encoder first (`M:1549`);
   with only `past_key_values` it runs the decoder alone. On the first denoise
   step `generate()` passes (`G:1029-1036`): `decoder_input_ids` = the canvas,
   `self_conditioning_logits=None`, `decoder_attention_mask` = a dict of 4D
   masks per layer type built by `create_diffusion_decoder_attention_mask`
   (`M:1326`, called at `G:991`), `past_key_values` = the encoder's cache, and
   `decoder_position_ids = arange(prompt_len, prompt_len + canvas)` as int32
   (`G:685`). There is no cache_position and no canvas offset argument.
2. **Initial canvas** (`G:394-404`): `torch.randint(0, vocab_size, (batch,
   canvas_length))` on the model device, int64, no excluded ids.
   `self_conditioning_logits` is `None` on step 1, which the decoder turns into
   zero soft-embeddings (`M:1271-1279`). **`generate()` accepts a caller's
   starting canvas**: `model_kwargs.pop("decoder_input_ids", …)` at `G:985`. No
   pre-hook is needed to seed it.
3. **Canvas length is not hard-coded in the network.** The decoder takes its
   length from the input (`M:1285`). `generate()` reads
   `self.config.canvas_length` for positions, the mask pad and the sampler
   (`G:668`, `G:1230`), so setting `model.config.canvas_length = 64` for the call
   is enough. No generate kwarg exists for it.
4. **Special ids**: `<pad>` 0, `<eos>` 1, `<bos>` 2, `<|think|>` 98,
   `<|channel>` 100, `<channel|>` 101, `<|turn>` 105, `<turn|>` 106, `\n` 107,
   `:` 236787, `▁` 236743. So the PR's `106` is the end-of-turn token and its
   `0`s are pad. `" yes"`/`" no"`/`" A"` are single tokens with the leading
   space (`▁yes` 11262, `▁no` 951, `▁A` 562); a digit label is `▁` then the digit
   as its own token, so the slot is the digit.
5. **Between prefill and the first decoder forward** (`G:722-753`): build the
   encoder's 4D masks (`_prepare_encoder_inputs`, `G:935`), run
   `model.model.encoder(input_ids, attention_mask=masks, past_key_values=DynamicCache,
   position_ids=arange int32)`, take its cache, then `_prepare_denoiser_inputs`
   (`G:966`) draws or accepts the canvas and builds the decoder masks. The
   decoder **never writes the cache**: `append_to_cache` concatenates and
   returns (`M:471-497`). One prefill therefore serves any number of re-reads.

Two details that matter for hooks: `generate()` calls `self.forward` directly
(`G:714`), not `self(...)`, so `register_forward_hook` on the top module never
fires. And the expert layer's default is `grouped_mm`; its eager fallback loops
over experts with a host sync per expert (`M:566-590`).

## Phase 4 — `structured_read.py`

Both paths work and give **bit-identical logits** (`max|diff| = 0.0` on a fixed
canvas, job `jobs/01_phase5`). Reading one cache twice is also bit-identical, so
the decoder really is read-only on the cache.

- **Hooked path** (`Reader.logits_hooked`). Deviation from the brief: no
  pre-hook is needed because `generate()` takes `decoder_input_ids` as the
  starting canvas. `model.config.canvas_length` is set to the seeded width for
  the call and restored after. The logits are captured by wrapping the
  instance's `forward` (module hooks do not fire, see Phase 3) and raising a
  private exception after the first decoder forward. Cost: about 670 ms per
  read, because every read repeats the prefill.
- **Direct path** (`Reader.prefill` + `Reader.logits_direct`). It calls the same
  private helpers `generate()` uses (`_prepare_encoder_inputs`,
  `create_diffusion_decoder_attention_mask`) so the masks and positions are the
  library's own. One prefill, then one decoder forward per read.
- **Batched re-reads** (`Reader.logits_direct_batch`, not in the brief). The
  first read runs alone so the gate can be checked; if it trips, reads 2 to 4 go
  through the decoder as one batch of three against a repeated copy of the
  cache. Identical answers, 832 ms per four-read request against 1222 ms.
- **Prefix reuse** works. The cache for everything up to and including
  `<|turn>user\n` is kept per system prompt and deep-copied per request; only
  the state is encoded. 145 of 177 prompt tokens are reused and the prefill
  drops from 430 ms to 255 ms. No probability moved by more than 0.0001.
- **Template.** The question ids are used as the template keys (`urgent: @`),
  as in the PR, not `q1`, `q2` as the brief says OpenJev does. Labels are
  validated by the diff method; `yes`/`no`, `A`–`Z` and `1`–`9` are all single
  tokens here, the letters and words with a leading space.
- **Canvas.** Smallest multiple of 64 that holds the template plus one row.
  The template, then `<turn|>` (106), then `<pad>` (0); slots are uniform
  random ids from a seeded CPU `torch.Generator`; read `k` uses
  `seed + 7919·k`, the reference server's stride.
- **Per slot.** Raw soft-capped logits at temperature 1. `probabilities` is the
  softmax over the label ids only. `h1` is `−Σ p ln p` over the top 20 of the
  full-vocabulary distribution (not renormalised), as the reference computes it.
  `label_mass` is the full-vocabulary probability on the label ids.
- **Score** is 0-indexed as the brief says (`furious` = 2), not 1-indexed as
  the PR prints it.

Phase 5 example, seed 1234, four reads: `urgent` 0.976, `team` outage with
confidence 0.999, `tone` 1.83 of 2. Label mass 0.96 to 0.99 at all three slots.

## Phase 6 — eval (`eval.py`, `eval_items.py`, `RESULTS.md`)

Items and intended labels were committed (`81262ee`) before the model saw any
of them. Results are in `RESULTS.md`; the short version:

- 48 of 49 scored decisions on the brief's four suites; the miss is
  `1 pound vs 500 grams` (answered `first` at 0.97, all four reads agreeing: a
  knowledge error, not a noise flip). The PR also lost two unit items.
- An extra suite of 15 desk-robot decisions, not in the brief: 14 of 15. The miss
  is a muttered line containing the word "loopy", where `reaction` came out
  `curious` instead of `none` with reads split 2–2 and confidence 0.52, which is
  the low-confidence flag working as intended.
- Cross-check against ordinary `generate()`: 5 of 5. Free generation does not
  repeat the ids faithfully (`Question urgent: yes`, `id: F`), so labels are
  compared in order. First version of the harness compared by key and reported
  four false disagreements; fixed before the numbers were recorded.
- **The 0.1-nat gate almost never lets a request through on one read.** 63 of
  64 decisions used all four reads. With ten options the label mass also falls
  to 0.67–0.80 because the model spreads mass onto tokens that spell the option
  name. Both match what the PR reports.
- A forward is dominated by fixed overhead, not by tokens: 219 ms at 32 rows,
  246 ms at 64, 351 ms at 256; encoding 32 tokens onto a cached prefix still
  costs 255 ms. That is why batching the re-reads pays and why a smaller
  canvas barely helps. Reducing that overhead (HIP graphs or `torch.compile`
  under WSL) is the obvious next lever and was not tried.
- Canvas width does move borderline answers a little: tone is 1.82–1.85 at 32
  to 128 rows and 1.59 at 256; `urgent` is 0.97–0.98 against 0.999. Top labels
  do not change.

Open caveat: the `eager` expert kernel and the default `grouped_mm` disagree by
up to 0.63 in label logits (same top label everywhere checked). Not resolved.

## Phase 7 — Jev-compatible server (`server.py`)

`POST /v1/systemone` and `GET /v1/models` on FastAPI. Tested two ways against
the resident model:

- `curl` with OpenJev's README example: `urgent` 0.994, `team` outage
  (confidence 1.0), `tone` 1.9987. OpenJev publishes 1.00 / outage / 2.00.
- `typesafe-sdk` 0.7.0 with `TYPESAFE_BASE_URL=http://127.0.0.1:8081`:
  `client.system_one(...)` parses, 816–884 ms round trip.

The SDK is stricter than OpenJev's README says. Every answer must carry
`"type"`, and a score's `legend` and `probabilities` must be keyed by level
index (`"0"`, `"1"`, …), not by level name. `server.jev_answer` converts; the
Python API (`Reader.read`) keeps the brief's shape. The read's diagnostics
(`reads`, `stderr`, `agreement`, `h1`, `label_mass`) ride along under `_read`,
which the SDK ignores. One extension is implemented: `samples` (1–32).
Not implemented: `images`, `steps`, `think`, `sequential`, chat completions,
auth, and the 429/529 shapes.

## Extra — a read about an image (`jobs/09_vision`, `vision_trial.json`)

Not in the brief; tried because the PR says the vision tower works. The intended use is a service the owner's robot app calls over HTTP; it is not meant to run on the robot's own hardware. Four local images (a portrait, the
Kismet robot head, a pair of binoculars, a results chart), two questions each
(`person` yes/no, `subject` one of four): **4 of 4 correct, winning
probabilities 0.9995–1.0, label mass 0.976–0.9996.** An image costs about 260
prompt tokens at 768 px. This went through the hooked path only, which repeats
the vision encoder and the prefill on every read: 7.4–8.0 s for four reads.
`Reader.prefill` does not take pixel inputs yet; passing `pixel_values`,
`image_position_ids` and `mm_token_type_ids` through it should bring an image
read to one prefill plus about 250 ms per read. Not measured.

## What the resident model costs the machine

Measured from Windows while `hold.py` held the model: **dedicated GPU memory
63.4 GiB of the 64 GB pool, plus 11.7 GiB of shared memory**; Windows free RAM
25 of 63.6 GiB; WSL itself shows only 3 GiB used (the allocations are made on
the Windows side through `/dev/dxg`). torch reports 48.4 GiB allocated, so the
rest is the caching allocator and the runtime. The process was stopped at the
end of the session for that reason. To bring it back:

```bash
cd ~/dgemma-reads && source env.sh
python server.py --port 8080          # about four minutes to load, then ~0.5–0.9 s per request
# or, for development against a resident model:
python hold.py &                      # then drop scripts into jobs/ and read jobs/NAME.out
```

## Acceptance checklist

- [x] `NOTES.md`: environment versions, Phase 3 findings with file:line
      references, every deviation.
- [x] `structured_read.py`: hook-based read works; direct read matches it bit
      for bit.
- [x] Phase 5 example returns sensible typed answers in one forward plus gated
      re-reads.
- [x] `eval.py` + `RESULTS.md` with the four suites, the cross-check and the
      latency/memory table. Items committed before the first run.
- [x] No sudo, no system changes, no quantized or alternative checkpoints.
      Everything lives in `~/dgemma-reads/` and the HF cache.
- [x] Stretch: `server.py` speaks the Jev wire shape and `typesafe-sdk` works
      against it.

Not done: the CLI (`python structured_read.py --state … --questions …`) was
written but never run, because each run would reload the model for five
minutes; the same code path is exercised by every job. `diffgemma`'s `PLAN.md`
could not be fetched (404 on `main`), so its findings were taken from the brief.

## Phase 8 — the same reads on an autoregressive model (2026-09-20, after the brief)

Asked for afterwards: is the diffusion part needed, and would a quantised
ordinary model do? Results are in `RESULTS_AR.md`. The brief's ban on llama.cpp
and GGUF applied to the DiffusionGemma experiment, not to this one.

- **Runtime.** `lemonade-sdk/llamacpp-rocm` b1328, Ubuntu gfx1151 zip, unpacked
  into `llamacpp/rocm/`. As shipped it dies with `librocdxg.so.1: undefined
  symbol: hsaKmtGetDefaultHostGpu`. Shimming only `libhsa-runtime64` from the
  torch wheel fails too (`libamdhip64.so.7: undefined symbol
  hsa_amd_vmem_export_fabric_handle`); shimming both works. `env_llama.sh`
  builds the shim. `llama-server --list-devices` then shows 114151 MiB.
- **Models.** `unsloth/Qwen3.8-27B-GGUF` UD-Q6_K (20.5 GiB) and
  `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` IQ3_S (11.0 GiB), each with its own
  BF16 `mmproj`. Fetched with `dl_gguf.sh` into `models/` (git-ignored).
- **Reader.** `ar_read.py`. The server's own `/apply-template`, `/tokenize` and
  `/completion` are used, so ids always match the GGUF and no Hugging Face
  tokenizer is needed. `enable_thinking=false` renders `<think>\n\n</think>\n\n`
  (checked). One request per question: prompt ids plus the template up to the
  slot, `n_predict=1`, `n_probs=512`. Raising `n_probs` to 4096 costs about
  20 ms; no label ever fell outside the top 512. `structured_read.py` gained two
  optional parameters (`system_text(reply_rule=)`, `resolve_template(scaffold=,
  answer=)`); the default system text is byte-identical to before (md5 checked).
- **Hybrid model and the prompt cache.** First requests reused nothing
  (`tokens_cached` 0) even with a shared system prompt. A prefix-only request
  with `n_predict=0` leaves a checkpoint at the end of the system turn and later
  requests resume from it (146 of about 185 tokens). The server needs `-cms 0`.
  Going back to a shorter prompt costs more than extending one (about 365 ms
  against 255 ms for four tokens).
- **WSL clock.** `time.time()` went backwards once during a run (a negative
  duration); `ar_read.py` uses `time.perf_counter()`.
- **Think-then-read, and the seeded short thought** (the user's idea): tables in
  `RESULTS_AR.md`, scripts `think_suite.py` and `think_unit.py`.
- **Server stopped at the end**; GPU dedicated use back to 1.43 GiB.

## Phase 9 — candidate chosen, service, latency work (2026-09-20)

Final numbers are in `README.md`; tables in `RESULTS_AR.md`. Things worth
remembering that are not in either:

- **`pkill -f` and `pgrep -f` match your own shell.** The shell that runs a
  command has the whole command text, heredocs included, on its command line.
  Twice a `pkill -f "[s]erver_ar.py"`-style pattern killed the calling shell
  because the same command also mentioned the file by name. The launchers use
  pidfiles (`logs/llama.pid`, `logs/api.pid`) for this reason.
- **The image placeholder** llama-server expects is random per start; read it
  from `/props` (`media_marker`).
- **Two readers against one llama-server fight.** Each `ARReader` believes its
  own map of which slot holds which prefix. Nothing breaks (the server always
  computes from the ids it is given) but the pre-loading stops paying. Run one
  reader per server: the API process.
- **Pre-loading rules that mattered:** only while no read is in flight; wait
  150 ms after a read ends so back-to-back reads never trigger it; one chunk of
  96 tokens at a time; never occupy the last free slot; hand an interrupted slot
  back marked as partly primed so the next read for that schema still takes it.
  A first version primed from one thread per finished read: it held every slot
  at once and made a request wait 740 ms.
- **Thought, then reads, on one slot:** ask for `return_tokens`, drop the
  `</think>` id if the model wrote it, append the closing text as ids. If the
  thought is re-tokenised from text the server sees a different prompt and
  starts over.
- **Score questions do not trigger the second pass.** The first ticket kept
  getting a thought because annoyed and furious split the `tone` score.
- **Swift licence:** Swift Open License 1.0, free for research and for
  commercial use under US$1M revenue; base model Apache 2.0.
- **The move:** code and results now live in the reachy repo under
  `research/structured-reads/`; models, venv, llama.cpp build and logs stay in
  `~/dgemma-reads` (`$DGEMMA_HOME`).
