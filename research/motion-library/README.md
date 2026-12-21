# Motion library retrieval: embedding search over a public Reachy Mini motion library

Status: offline prototype, 2026-09-27. No robot was used; nothing here has been seen on hardware.

The question: can Loopy take a short text description ("startled", "curious tilt toward the left",
"happy wiggle"), find the nearest episodes in
[binhpham/reachy-mini-massive-motion-library](https://huggingface.co/datasets/binhpham/reachy-mini-massive-motion-library)
by text-embedding similarity, and play the trajectory through the recorded-move path that already
exists (`MoveTake` in `reachy_moves.py`, one `set_target` writer in `reachy_motion.py`)? There is
no generator model in the loop.

**Short answer.** The plumbing works and costs nothing noticeable: conversion is exact, retrieval
takes about 5 ms on CPU, and the real writer plays the clips. What limits it is the content. About
two thirds of the top-5 results do the motion a query asks for. The library's house style is
faster and uses the ears more heavily than Loopy's canon. Played unmodified, 72% of clips are
bent by Loopy's slew limits. **Recommendation:** use the library now as an offline source for a
small curated palette. Run free-text retrieval in shadow mode first. Do not let Gemini Live call
it directly yet. The full argument is under [Recommendation](#recommendation).

## Files

| File | What it does |
|---|---|
| `motion_library.py` | Loads the parquet and teacher rows, `episode_to_move` (episode to SDK recorded-move dict), relative offsets, numpy copy of the writer (fade, clamp, slew, head-body coupling), fit (scale/speed), ear retarget, mirror, side-of-query orientation, motion descriptor, screening |
| `embedder.py` | Pure-Python BERT WordPiece plus ONNX Runtime encoder (no torch, tokenizers or transformers) |
| `index.py` | Per-episode profile cache, embedding index build, search, latency bench |
| `search.py` | CLI: `python research/motion-library/search.py "startled by a loud noise" -k 5` |
| `quality.py` | 32 Gemini-style queries plus a 44-query paraphrase set with kinematic checks, library screening, duplicates. Writes the summary to `quality-results.md`, and the per-query top-5 listings (which quote dataset prompts) to `~/loopy-data/external/motion-library-index/quality-listing.md` |
| `playback_sim.py` | Plays episodes through the real `Motion`/`MoveTake` code (stepped clock), and through `Motion.run` into a FakeMini that records `set_target` |
| `conventions.py` | Evidence for the Euler order and sign conventions (SDK IK, direction words) |
| `quality-results.md` | Generated summary from `quality.py` (screening, duplicates, model comparison, per-query pass counts) |
| `../../test_motion_library.py` | 22 unit tests (synthetic data; one test is skipped without the download) |

Data stays outside git: the dataset is in `~/loopy-data/external/reachy-mini-massive-motion-library/`
(non-video files, 187 MB), the models are in `~/loopy-data/external/models/`, and the index and
profile cache are in `~/loopy-data/external/motion-library-index/`.

```bash
D=~/loopy-data/external/reachy-mini-massive-motion-library
for f in README.md meta/info.json meta/stats.json meta/tasks.parquet meta/teacher_rows.jsonl \
         meta/episodes/chunk-000/file-000.parquet data/chunk-000/file-000.parquet data/chunk-000/file-001.parquet; do
  mkdir -p "$D/$(dirname $f)"; curl -sL -o "$D/$f" "https://huggingface.co/datasets/binhpham/reachy-mini-massive-motion-library/resolve/main/$f"
done
P=.venv/bin/python   # the app venv; nothing new is installed into it
$P research/motion-library/index.py build          # profiles (~75 s) + bge-small index (~40-60 s); models fetched once
$P research/motion-library/search.py "happy wiggle" -k 5 --usable
$P research/motion-library/quality.py              # rewrites quality-results.md (+ listing outside git)
$P research/motion-library/playback_sim.py --realtime
$P research/motion-library/conventions.py
$P -m pytest -q -p no:cacheprovider test_motion_library.py
```

## 1. Schema (measured on the download, revision `778ca873`, 2026-09-25)

LeRobot `codebase_version` v3.0. 25 fps, one `train` split, 10,872 episodes, 1,344,777 frames,
5,872 tasks. Apache-2.0.

| Where | What |
|---|---|
| `data/chunk-000/file-00{0,1}.parquet` | 840,662 + 504,115 rows. `observation.state` and `action`: `list<float32>[9]`, **bit-identical** (checked). `timestamp` = `frame_index / 25` (float32). `episode_index`, `index`, `task_index`. Rows are sorted and contiguous by episode, and every episode starts at frame 0 (checked on load) |
| State columns | `[x, y, z, roll, pitch, yaw, antenna_right, antenna_left, body_yaw]`: metres and radians, SDK conventions (see §2) |
| `meta/tasks.parquet` | `task_index` and `task` (the prompt), 5,872 rows |
| `meta/episodes/chunk-000/file-000.parquet` | Per episode: `tasks` (the prompt), `length`, data and video pointers, per-episode min/max/mean/std/quantiles of every feature. Lengths agree with the data (checked) |
| `meta/teacher_rows.jsonl` | One row per episode, in order: `id`, `prompt`, `source`, `family` (601 distinct, empty for seed/claude), `idea` (one-line choreography, empty for seed), `recipe` |
| Recipe grammar | `go <s> p= y= r= z= e= eR= eL= b= E=`, then `hold <s>`, then `osc <s> <axis> <amp> <period>`. Angles in degrees, z in mm; `e` is the ear angle (0 upright, ~150 drooped); `E` is energy |
| Videos | AV1 256x320 front render (about 3.4 GB). Skipped. The README notes that 29 episodes are one video frame short, while state and action are complete |

Sources: `astra` 5,000 (individually authored scenarios), `astra_lively` 5,000 (the same prompts
re-authored "lively" by Codex/gpt-6-astra), `claude` 520 (hand-written by Claude), `claude_events`
65 (build-up/release stories), `seed` 287 (the original hand-written recipes). 5,000 prompts
therefore appear twice.

Lengths run from 46 to 271 frames (1.8 to 10.8 s). The median is 4.4 s and the mean 4.9 s; the
5/25/75/95% points are 2.9/3.6/6.1/8.4 s. `astra` has a median of 6.2 s and `astra_lively` 3.7 s.

Baseline: the median first frame is x -7.0 mm, y 0.3, z 4.3 mm; roll -0.6°, pitch 2.6°, yaw 3.0°;
ears right -8.3°, left +4.5°; body 0.6°. Pollen's emotion clips decompose the same way (x -8.5 mm,
z 6.3 mm, ears -5.8 and +13.3), so the columns are the translation and xyz-Euler of the SDK head
matrix, not a world pose.

**Provenance.** Everything is synthetic. The pipeline is: an LLM planner writes a recipe, the
recipe becomes a plan, and a 21.8M-parameter flow-matching generator turns the plan into 25 Hz
motion. The generator card says it was "trained only on real Reachy Mini motion". The output is
then projected onto the reachable set and rendered in MuJoCo with the official model. The
serving bundle is `binhpham/reachy-mini-motion-planner-4b` (Apache-2.0). The generator and the
provenance claim are the author's; I did not verify them. The projection seems to cover only the
head: 157 episodes command an antenna beyond ±180°, and 194 go past the SDK's own ±175° sleep
fold. The "petrified" episode swings the ears 280° and 323°.

## 2. Conversion to Loopy's recorded-move format

`motion_library.episode_to_move(states, fps=25, description)` returns exactly what
`RecordedMove`/`MoveTake` consume:

```text
time[i]                        = i / 25                       (s)
set_target_data[i].head        = create_head_pose(x, y, z, roll, pitch, yaw, degrees=False)   (4x4; m; scipy "xyz")
set_target_data[i].antennas    = [antenna_right, antenna_left]   (rad, SDK order, no sign change)
set_target_data[i].body_yaw    = body_yaw                        (rad)
```

- **No baseline removal and no sign flips.** `MoveTake` anchors on the first frame and plays
  relative Offsets (degrees, metres). `Motion` adds them to its settled pose, so the dataset's
  -7 mm/+4 mm head baseline never reaches the motors.
- **Signs**, in Loopy's frame: pitch + is down, yaw + is left, and roll + tilts to the robot's
  right. Ears moving right-negative and left-positive head toward the SDK sleep fold
  `[-3.05, +3.05]`; this is the direction of the library's droops.
- **Ear words disagree, joint numbers do not.** The library's recipe `e` runs 0 = "ears up",
  about 50-80 = folded back, 130-155 = drooped. Positive `e` is the joint direction right-negative
  and left-positive. Loopy's measured `ant(up)` (`right=-up, left=+up`) uses that same direction
  and calls it "perk": startle and alarm are `ant(55)`, and the low, sulky ears are `ant(-35)`.
  So the library's "ears fold back" at 35-70° is Loopy's perk range, and the library's
  "perked forward" (`e < 0`) is Loopy's low-ear direction. The numbers pass through unchanged.
  The motion descriptor uses the library's words, so an "ears up" query means what the library
  means, and on this robot that may look like Loopy's low ears. This is not verified on hardware.
- **Antenna order** is `[right, left]` in the dataset, in `set_target`, and in `Motion.run`
  (`np.deg2rad([p.right, p.left])`). A swapped order would put every droop against the sleep
  fold, which is implausible.
- **Optional retargets**, applied only on the playback path and not in `episode_to_move`:
  - `soft_limit_ears` (knee 60°, limit 95°). The library droops ears 150-200°, but Loopy clamps
    at 110°, and one `MoveSpec.scale` for every channel would shrink the head to make the ears
    fit. This applies to 24% of clips.
  - `MoveSpec(scale, speed)` from the fit (§4).
  - `mirror_states` when the request names the other side.
  - `Library.get("1234m")` returns the mirrored, retargeted clip.

How this was verified:

| Check | Result |
|---|---|
| Head matrix vs SDK `create_head_pose` | equal to 1e-12 (unit test) |
| `RecordedMove.evaluate` at frame times | reproduces the dataset frames (test) |
| Offsets through `MoveTake` | degrees relative to frame 0, correct signs, no jump to baseline (test) |
| Vectorized `relative_offsets` vs `reachy_moves._relative` | 1e-6 (test) |
| Euler order, via SDK analytical IK on 20,000 random frames | "xyz" as in `create_head_pose`: **0.11%** unreachable. Intrinsic "XYZ": 5.3%. The data was projected onto the reachable set, so it is "xyz" (`conventions.py`) |
| Direction words vs recipe signs (3,205 astra ideas list machine-written "Direction phases") | "head lowers" goes with p+ (1294 vs 237), "turns left" with y+ (411 vs 106), "tilts right" with r+ (307 vs 92). The first recipe `r=` sign matches the trajectory's peak roll sign 87% of the time, and `y=` matches yaw 68% |
| Whole chain into the SDK call (`playback_sim.py --realtime`: parquet row to dict to `MoveTake` to `Motion.run` to a FakeMini recording `set_target`) | set_target head/body/antennas vs dataset path: correlation 1.00 (ears 0.98 on a clip that hits the 110° clamp). Within 0.2° (head) and 0.5° (ears) of the emulated writer. Calls every 20.8 ms at p50 |

One caveat about Loopy rather than this conversion: `Motion` adds a clip's Euler offsets to the
Euler angles of its origin. From a non-neutral origin, for example with the head already turned
toward a face, the played rotation is therefore not exactly the authored relative rotation. The
difference is a few degrees at 20° of roll from a -6° pitch origin.

## 3. Retrieval

**Model:** `BAAI/bge-small-en-v1.5` (MIT; 33M params; 384-d; CLS pooling; the card's query
instruction). It runs on `onnxruntime`, which is already in the app venv, with a pure-Python
WordPiece of about 100 lines. Parity checks:
- The tokenizer gives identical ids to HF `tokenizers` on all 10,874 texts.
- Vectors match `sentence-transformers` to 1.2e-7. Both references ran in a throwaway `uv`
  environment, so the app venv was not touched.

`all-MiniLM-L6-v2` (Apache-2.0, 22M) and its int8 build were also compared. I did not compare
any API embedding: no paid call is needed at these latencies, and the evaluation (below) gives
no sign that a larger embedder would fix what is wrong.

**Indexed text:** `prompt + idea + motion descriptor`. The descriptor is a plain-words summary
built from each clip's own kinematics, for example "Motion: nods, looks down, ears fold back,
slow gentle moves". Its thresholds keep each phrase to at most about a quarter of the library.
It lets motion words such as "nod", "tilt", "look up" and "bounce" reach clips that actually do
those things, instead of prompts that merely mention agreement.

| On this laptop (Ryzen AI Max+ 395, WSL) | bge-small | MiniLM-L6 | MiniLM-L6 int8 |
|---|---|---|---|
| Build 10,872 texts | 39-58 s | 22-36 s | 18-35 s |
| Query, embed + rank over 10,872 (4 intra-op threads), p50 / p95 | **4.2 / 4.9 ms** | 2.1 / 2.6 ms | 1.5 / 1.9 ms |
| Model load | 0.15-0.28 s | 0.10-0.16 s | 0.07-0.11 s |
| Model RSS (after first query) | 181 MB | 139 MB | 63 MB |

The full path takes **5.2 ms at p50 and 5.9 ms at p95**: search, then orient, then retarget, then
build the `RecordedMove`, then the `MoveTake`.

Two traps on this machine:
- ORT's default of 32 threads is about 3x slower (14 ms p50).
- Multi-threaded OpenBLAS `gemv` adds about 4 ms per query, because the pool wakes up each time.
  Ranking therefore uses `einsum`, which costs about 0.3 ms.

Runtime memory would be about 180 MB for the model (63 MB with MiniLM int8), about 38 MB for
the vectors and profile cache, and about 34 MB for the usable trajectories as float32. Loading from parquet
(about 580 MB RSS) is an offline-only step.

## 4. Quality

### Retrieval accuracy

To check retrieval accuracy I wrote 44 paraphrases covering 14 motions that can be checked from
the trajectory: nod, shake, tilt left/right, look up/down/left/right, droop, sleepy, ear flurry,
bounce, micro-nod and wiggle. Each query keeps the top 5, with one episode per prompt. A clip
counts as correct if a kinematic predicate on its relative trajectory says it does the motion.
The descriptor rows are partly circular, since the checks and the descriptor read the same
kinematics.

| Model | Indexed text | Precision@5 | Oriented | Usable only | Usable, oriented |
|---|---|---|---|---|---|
| **bge-small** | **prompt+idea+motion** | **0.67** | **0.76** | **0.66** | **0.75** |
| bge-small | prompt+idea | 0.55 | 0.66 | 0.53 | 0.65 |
| bge-small | prompt | 0.52 | 0.63 | 0.48 | 0.59 |
| MiniLM-L6 | prompt+idea+motion | 0.63 | 0.75 | 0.60 | 0.71 |
| MiniLM-L6 | prompt+idea | 0.52 | 0.66 | 0.51 | 0.63 |

"Oriented" means a clip whose dominant side contradicts the side the query names gets mirrored.
Neither embedder separates left from right, and mirroring fixes it for free: "look to the left"
goes from 2/5 to 5/5.

The hand-written subset (claude + seed + claude_events: 715 usable clips) scores the same as the
whole usable library (0.65 raw, 0.74 oriented). The astra/astra_lively part alone scores
0.57/0.68.

**Results that work** (usable only; the full listings are written outside git by `quality.py`):
- "look down at the table" → *looking at an object on the table* (pitch +26°, gentle).
- "relieved exhale" → *relieved exhale. The scary moment has passed.*
- "wake up and stretch" → *yawn and stretch. You wake up from a nap.*
- "curious head tilt to the right" → *curious. You want to know what that is.* (5/5 tilt right).
- "look up, thinking" → *thinking hard for a while*, *calculating* (5/5 look up).
- "listening attentively" → *listening politely* (several slow nods).
- "proud and pleased with itself" → *a touch proud*, *satisfied*, *being praised*.

**Results that fail:**
- "politely disagree" → abstract astra prompts that do not shake or signal disagreement:
  *Permission to disagree*, *Dissent invitation* (0/5 shake).
- "laugh at a joke" → *Misread joke*, *Humor repair*, *Joke target clarified*. These are
  about jokes, not laughing.
- "confused" → *Question difficulty misread*, *Explanation restarted*.
- "nod in agreement" → 1/5 nods.
- "sleepy" and "sad" → the right prompts, but every one droops the ears 150-190° (squeezed to
  95°).
- "scared and trembling" → *petrified*, whose ears swing 280° and 323° (a data glitch).

The astra prompts ("Litotes understood", "Belonging signal noticed") are conversational
meta-cognition. Their wording sits close to what Gemini says, but their choreography is
arbitrary.

### Screening and usable fraction

Loopy's limits (`reachy_expression.CLAMP`/`SLEW`, E09's action space):
- Clamps: roll ±20°, pitch ±30°, yaw ±50°, body ±45°, ears ±110°, xyz ±12 mm.
- Slew: 55/70/80/40°/s, ears 250°/s, xyz 0.05 m/s.
- Body stays within ±65° of head yaw.
- A 0.4 s cosine fade-in, then the final pose is held.

| Source | Episodes | Median s | Near-empty | Persona flag | > 8 s | Writer bends raw clip | Fits after fit | **Usable** |
|---|---|---|---|---|---|---|---|---|
| astra | 5000 | 6.2 | 0.0% | 2.9% | 15.4% | 74.7% | 79.8% | 65.8% |
| astra_lively | 5000 | 3.7 | 0.0% | 2.8% | 0.0% | 71.6% | 82.4% | 80.5% |
| claude | 520 | 4.1 | 0.2% | 2.9% | 1.0% | 55.0% | 89.4% | 86.0% |
| claude_events | 65 | 4.5 | 0.0% | 10.8% | 16.9% | 76.9% | 70.8% | 53.8% |
| seed | 287 | 4.0 | 0.0% | 3.1% | 1.4% | 65.9% | 84.7% | 81.2% |
| **all** | 10872 | 4.3 | 0.0% | 2.9% | 7.3% | 72.1% | 81.5% | **73.9%** |

Column definitions:
- **Near-empty:** every head axis under 4°, ears under 15° and body under 4°. One clip.
- **Persona flag:** a regex over the prompt and idea for hostility and despair (rage, glare,
  karate, hopeless, dying, and so on). It mirrors `TOOL_ONLY_EMOTIONS`/`EXCLUDED`.
- **Writer bends:** the numpy copy of `Motion.step` moves the head path more than 6°, the ears
  more than 30° or the body more than 6° from the ideal (origin + faded offsets). That copy
  matches the real `Motion` to within 0.04° (test and `playback_sim.py`).
- **Fits after fit:** ears retargeted. Then `scale` is set so head and body peaks sit within 0.9
  of the clamp. Then `speed` is lowered in steps of 0.05, down to no less than 0.5, until the
  writer stops bending the clip. A fitting clip keeps a scale of at least 0.5.
- **Usable:** not near-empty, fits, at most 8 s, and not persona-flagged.

**8,032 clips (73.9%) are usable, covering 5,015 unique prompts.** This is a kinematic
estimate. Whether a clip suits Loopy is a separate question, covered under Risks below.

What the limits do to the clips:
- **Raw clips get bent, mostly by slew.** Played raw (scale 1, speed 1), the head-path error
  has a median of 10.9°, with p75 20.5° and p90 30.1°.
  - On a 1,500-clip sample, clamp alone would give a median of 0.7°; slew alone gives 10.4°.
  - The library's per-episode peak pitch speed has a median of 98°/s, against Loopy's 70°/s.
  - For comparison, the Pollen emotion clips already in `MOVE_PALETTE` bend by a median of 2.1°
    (p75 8.7°), and their peak pitch speed has a median of 60°/s.
- **Fitting mostly fixes it.** After the fit, the median head error is 4.5° and p90 is 6.5°.
  Scale has a median of 0.88, and **30% of fitting clips must run slower than 0.8x**, which
  means a startle is no longer a startle.
- The fade-in hides at least 5° of the opening head motion in 32% of clips, because many start
  moving at once.
- `analyze_move`'s `fit >= 0.25` gate (the gate for Pollen clips) passes 53.6% of the library.
- End poses are often far from the start: |last - first| at p90 is 24° pitch, 19° yaw and 40-48°
  ears. Loopy holds that final pose after the take.

**Duplicates.**
- 5,000 prompts are performed twice (astra and lively). The two performances differ by a median
  of 10.3° RMS, so they are distinct takes, not copies. Search keeps the best one per prompt.
- On a 48-point resample of the head, body and ear paths (ears weighted 1/3), 261 pairs of
  episodes are near-identical (< 2° RMS). 202 episodes have an earlier twin, and only 4 of those
  twins share the prompt.

## 5. Offline playback through the real writer (`playback_sim.py`)

| Episode | Prompt | Raw: writer bend (head / ears / xyz) | Fitted: scale, speed and bend |
|---|---|---|---|
| 10154 | a robot saying yes (nod) | 0.0° / 0.0° / 0 mm | 1.00, 1.00; unchanged |
| 650 | looking at an object on the table | 0.3° / 0 / 0.4 mm | 1.00, 1.00 |
| 2689 | thinking hard for a while | 3.6° / 0 / 3.7 mm | 1.00, 1.00 |
| 4046 | curious (tilt right) | 6.7° / 0 / 0 | 0.85, 1.00 → 2.8° head |
| 8801 | sad | 0.0° / **41.5°** (ears to 162°, clamped at 110) / 9.5 mm | ear retarget → 2.8° ears |
| 9488 | a thunderclap | 0.0° / **98.4°** / 47.9 mm | 1.00, **0.55** → ears 28.9°, just under the 30° threshold, at half speed |
| 2674 | firm no (fast shake) | **25.5°** / 0 / 22.1 mm | 1.00, **0.50** → still 12.1°; unfittable |

In every case the real `Motion` matches the numpy writer within 0.04° during the clip. After the
clip, Loopy's `hold_offsets` handoff lets the expression layer settle the ears by a few degrees.

Clamp and slew **do** change this library materially, and the effect is concentrated where it
hurts: fast gestures (shakes, startles, jolts) and deep ear droops. Slow, posed clips come
through unchanged.

## 6. Integration proposal

Recorded takes are **disabled in the primary app today**: `loopy_app.py` builds
`Motion(..., libraries={})`, and `loopy_host.capabilities` reports `recorded_moves=False`.
Enabling them is its own acceptance step on the robot (see `research/expressive-motion.md`),
and the two options below both depend on it.

**A. Curated palette (recommended first).**
1. Use `search.py`/`quality.py` offline to propose candidates for existing and new expression
   labels. Draw from the 715 usable hand-written clips.
2. Audition the candidates.
3. Pin each chosen clip as `{label: [(episode, mirror, scale, speed)]}`.
4. Serve them from a small library object (`motion_library.Library.get("1234m")` already returns
   the retargeted, mirrored `RecordedMove`), passed as `libraries["massive"]`.

Gemini keeps choosing by name through the existing `robot_express` enum. `express()` goes through
`_start_take`, then `_play_spec`, then `MoveTake`. This needs `MoveSpec("massive", "1234m",
scale, speed)` entries in `MOVE_PALETTE`, which is an app-module change. The enum is frozen in
`loopy_prompt/names.py`, so it has to change in lockstep. No model and no retrieval run at
conversation time.

**B. Runtime retrieval (after A, shadow first).**
1. Add a new tool, `robot_perform(description: string, intensity: 0..1)`, next to
   `robot_express`. It needs a free-text argument, which the strict enum cannot carry.
2. Handle it in `loopy_gemini_runtime._tool_result` the way `robot_express` is handled: a
   PRIMARY `Effect` on `Channel.MOTION` with a 5 s lease.
3. Retrieval (about 5 ms; model and index loaded once at startup, off the event loop):
   - Search the curated or usable subset.
   - Refuse below a similarity threshold, returning "No close motion; nothing queued." so
     Gemini falls back to named expressions.
   - Mirror toward a named side.
   - Re-fit scale for the current origin using the stored per-axis `lo`/`hi`. The offline fit
     assumes a neutral origin.
4. Hand the result to a thin public `Motion.play_recorded(spec, intensity, effect)` that wraps
   `_play_spec`. That is an app-module change and has not been made here.

This keeps Loopy's existing contracts:
- **Single writer.** `MoveTake` is only sampled inside `Motion.step`, and the 50 Hz
  `Motion.run` stays the only `set_target` caller. No `goto_target`/`play_move`.
- **Admission and cancellation.** The asset is validated before preemption, so a missing or
  invalid clip leaves the current path intact. Heads brake at 60°/s² before the clip starts, and
  the latest pending request wins. Revoking the lease releases the `base` channel and drops the
  take, which triggers a brake. Interrupts call `clear()`, which fades the take over 0.3 s.
- **Fades.** A 0.4 s cosine fade-in, then the final pose is held and handed to `hold_offsets`.
  Prefer clips whose motion starts after the fade (32% lose at least 5° otherwise).
- **Shadow mode.** Log `(description → episode, score)` without moving, as the ER work did. This
  measures how often Gemini wants something outside the enum, and what it would get.

## 7. Risks

- **Synthetic, unseen on hardware.** Every clip is a generator output rendered in MuJoCo. None
  has run on a Reachy Mini here. The head was projected onto the reachable set (0.11% of sampled
  frames still fail the SDK IK), but antennas were not: 157 episodes go beyond ±180°.
- **Style mismatch with Loopy.**
  - The library's house style ("lively" in half the data) is fast, big and ear-heavy.
  - Loopy's canon is pose-to-pose, with snap, hold, turn and stillness, antennas leading by
    about 100 ms, 12° nods, a shy at-ease gate, and ending on stillness.
  - Peak pitch speed is 1.6x that of the Pollen clips Loopy already carries.
  - The ears droop to 150-200°.
  - Final poses are often displaced.
  - Slowing clips down to fit the slew limits changes their character.
- **Ear semantics.** The library's ear vocabulary is opposite to Loopy's at small angles (§2).
  A clip chosen for "ears up" may read as Loopy's low ears. Auditioning is the only check.
- **Persona.** 2.9% of clips are flagged as hostile or despairing by a keyword list. The keyword
  list will miss some. Choreography is authored per scenario, not per character.
- **Retrieval semantics.** For checkable queries, 25-35% of top-5 answers do not do the
  requested motion (with and without mirroring), and conversational wording pulls in abstract
  astra scenarios.
- **Licensing.**
  - The dataset is Apache-2.0 (card front matter), and so is Pollen's emotion library (the
    generator's claimed training data).
  - The prompts and recipes were written by LLMs (Codex/gpt-6-astra, Claude).
  - Keep attribution, do not vendor the data into git, and pin the revision (`778ca873`; it
    was two days old when downloaded).
  - The embedders are MIT (bge) and Apache-2.0 (MiniLM).
- **Freshness.** The dataset and its generator are days old and may change under the same name.

## Recommendation

**Do not put free-text retrieval over this library in front of Gemini Live yet.**

What works: the conversion is verified, retrieval costs about 5 ms and about 250 MB (about
130 MB with MiniLM int8), and the real writer plays the clips.

What does not: about a third of the top-5 answers do the wrong thing. The library's energy
fights Loopy's slew limits and canon. Nothing has been seen on the robot.

Do this instead:
1. Enable recorded takes in the primary app as separate attended acceptance work.
2. Curate 30-60 clips from the hand-written subset with this tool: mirror them, fit them, and
   audition them on the robot with the user. Ship them as a palette under the existing
   `robot_express`.
3. If attended sessions show Gemini asking for motion outside the enum, add `robot_perform` in
   shadow mode. Restrict it to the curated or usable hand-written subset, with a score threshold
   and the named palette as fallback. Promote it only on the user's verdict.

Use `bge-small-en-v1.5` over `prompt+idea+motion` with query-side mirroring. If memory matters
more than a few points of precision, `all-MiniLM-L6-v2` int8 is the fallback: 0.63 against 0.67
raw, and 0.59 against 0.66 usable-only.

## What was not verified

- How any clip looks or feels on the physical robot, and whether Loopy's software slew limits
  could safely be raised for takes. No robot was used.
- The physical semantics of roll and ear signs. They are derived from the SDK frame, the SDK
  sleep fold, Loopy's measured `ANT_MIRROR` and the dataset's own direction words. I did not
  measure them. In particular, which vocabulary is right for small ear angles (the library's
  "ears up" = `e` 0 and "folded back" = 35-70°, or Loopy's "perk" in that same 35-70° direction)
  can only be settled by looking at the robot.
- The author's claims about the generator: its training data, and the projection method.
- Semantic appropriateness beyond reading the prompts. I did not watch the rendered videos, and
  the kinematic predicates are a proxy that partly overlaps with the descriptor.

## Attended audition: first 15 families (`audition.py`)

The library's `family` field is a scenario topic, so the audition groups clips by what they *do*: a clip
joins a family only when its prompt's gist (first sentence) names the expression **and** its trajectory
has the matching shape (the `quality.py` predicates). Families are ranked by usable members; each gets a
primary and an alternate, preferring hand-written sources, full speed (no slowing), a tight writer fit
and no ear retarget.

First cut (2026-09-27, members = usable clips whose gist and shape agree): confused tilt 82, look down at
the table 56, startled 53, glance aside 52, greeting 42, thinking (look up) 21, polite no 20, sad droop
17, sleepy 16, yes nod 14, a touch proud 14, shy 12, relieved/relaxed 12, acknowledging micro-nod 11,
dance/groove 11. Next in line: happy bounce 9, curious tilt 7 (Loopy already has a procedural
`curiosity`), excited ears 3. All 15 primaries fit at full speed; through the real writer their head
paths stay within 3.4 deg of the ideal (glance-aside's ears are bent by 15 deg).

```sh
python research/motion-library/audition.py plan                 # selection + offline writer check
python research/motion-library/audition.py run                  # preview: prints the order, touches nothing
python research/motion-library/audition.py run --apply [--interactive] [--alternates] [--gap 4]
python research/motion-library/audition.py rate SESSION 1=keep 2=drop:too stiff 7b=maybe
```

Attended run, about 3 minutes for the 15 primaries:

1. The Loopy app must be stopped: the audition takes the shared owner lock and is the only writer.
   Motors must already be enabled (with the user's confirmation); the script refuses otherwise.
2. It connects with `media_backend="no_media"`, lifts through the app's own `Motion.wake_body`, plays each
   clip through `_play_spec` -> `MoveTake` -> the one `Motion.run` writer (clamp, slew and fades as in
   the app; no `goto_target`, `play_move` or second writer), with a 4 s gap or Enter between clips, then
   tucks with `Motion.wind_down`. Ctrl-C or SIGTERM tucks before exiting.
3. Everything is logged under `~/loopy-data/sessions/<stamp>-motion-audition/`: `plan.json` (with prompts),
   `events.jsonl` (clip start and end), `targets.jsonl` (every set_target) and `robot_state.jsonl`
   (10 Hz daemon telemetry). Film it if you want a video record; the clip index is printed before each.
4. Rate by index afterwards (`keep` / `maybe` / `drop`, optional note; `Nb` for an alternate). Kept clips
   become named expressions under the existing `robot_express` once recorded moves are enabled in the app.
