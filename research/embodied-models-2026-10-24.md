# Embodied models for Loopy

Date: 2026-10-24. Status: exploratory comparison and isolated LingBot-Map Mac
inference trial; no Loopy runtime integration, deployment, or physical test.

This session considered eight models: REKI-2B, MiMo-Embodied-7B,
RoboBrain2.5-8B-NV, Perceptron Mk1.5, Xiaomi-Robotics-U0-Sequence, and
Cosmos3-Super, plus Reachy Mini Motion Planner 4B and LingBot-Map. Their useful
roles differ: understanding the current scene, reconstructing room geometry,
choosing an attention target, learning actions, or generating possible futures.
These capabilities overlap; the categories are not mutually exclusive.

The strongest immediate baseline is the existing Perceptron pointer. RoboBrain
is a possible alternative for grounding; REKI would require a Reachy-specific
learning project. Motion Planner 4B is directly relevant to generating expressive
Reachy movement. U0-Sequence and Cosmos are interesting for anticipation and
training data. LingBot-Map could supply geometry for persistent room memory.
None has demonstrated a new benefit for Loopy in this session.

## Comparison

Sizes and licenses below are as described by the linked publishers; the model
names are not exact parameter counts. Capabilities are documented features,
not measurements on Loopy.

| Model | Main interface | Possible Loopy role | Access and deployment |
|---|---|---|---|
| [REKI-2B](https://huggingface.co/kyutai/reki-2b) | Images, instruction, robot state → action chunks with recent-history memory | Learn coordinated movement from demonstrations | 2.4B; weights CC BY-NC-SA 4.0, code MIT; documented NVIDIA runtime |
| [Reachy Mini Motion Planner 4B](https://huggingface.co/binhpham/reachy-mini-motion-planner-4b) | Text → recipe → generated Reachy recorded move | New expressive gestures and offline palette authoring | Qwen3.5-4B planner plus 21.8M motion generator; Apache 2.0; fast serving targets NVIDIA |
| [MiMo-Embodied-7B](https://huggingface.co/XiaomiMiMo/MiMo-Embodied-7B) | Visual inputs and instructions → text/spatial reasoning | Scene interpretation, references, task planning | 7B-named VLM; MIT; downloadable weights |
| [RoboBrain2.5-8B-NV](https://huggingface.co/BAAI/RoboBrain2.5-8B-NV) | Images/instructions → answers, points, boxes, spatial trajectories; related progress-estimation workflow | Grounding alternative; later, visual task monitoring | 8B-named VLM; Apache 2.0; gated weight access |
| [Perceptron Mk1.5](https://www.perceptron.inc/blog/introducing-perceptron-mk1-5) | Text/images/video/audio → text, spatial annotations, tracks, tool calls | Existing named-target grounding; broader reasoning remains possible | Hosted API; private deployment by commercial arrangement |
| [Xiaomi-Robotics-U0-Sequence](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-U0-Sequence) | Initial observations/task → interleaved subtask text and images, or predicted video | Anticipation research, visual plans, synthetic scenarios | 34B; Apache 2.0; Sequence uses eager inference |
| [Cosmos3-Super](https://huggingface.co/nvidia/Cosmos3-Super) | Reasoner: vision/text → text; generator: multimodal inputs → images/video/audio/actions | Visual reasoning, world prediction, offline teacher | 64B; OpenMDW 1.1; documented NVIDIA deployment |
| [LingBot-Map](https://huggingface.co/robbyant/lingbot-map) | Image sequence → camera poses, depth/confidence and reconstructed point cloud | Geometry for persistent room/object memory and camera-relative spatial queries | Main checkpoint 4.63 GB; project Apache 2.0; CUDA-oriented upstream, community Apple MPS implementations |

## Perceptron Mk1.5 and RoboBrain overlap substantially

Perceptron is a broader embodied perception/reasoning model than the narrow
pointer interface used here. Its documented inputs include audio and video;
outputs include points, boxes, polygons and timestamped tracks, alongside text
and tool calls. A pointer-only integration does not establish a model limitation.
[Publisher overview](https://www.perceptron.inc/blog/introducing-perceptron-mk1-5).

Loopy's [pointer](../loopy_pointer.py) asks where a named target is in one frame.
Gemini supplies the target description; Perceptron supplies coordinates. The
host validates the result, and the local tracker/controller owns continuous
movement. This is the first interface to consider for an alternative model.

There is existing offline evidence, not collected in this session. The
[2026-09-28 probe](measurements/perceptron-mk15-probe-2026-09-28.md) used 67
recorded grounding requests and 37 speech-driven decisions. Direct-API point
grounding had median latency 0.74 s and p90 1.20 s. ER's median was 1.61 s, with a
different streaming timing boundary. Grounding comparisons used ER's points as
a reference, not independent ground truth. The speech-driven comparison favored
ER in several reviewed disagreements, using an ER-oriented prompt; a tuned
Perceptron prompt was not tested. These findings motivated the split between
target selection and grounding. They do not rank Perceptron against RoboBrain.

RoboBrain adds documented emphasis on depth-aware spatial reasoning, manipulation
trajectories and task-progress estimation. Its reference inference wrapper
supports general answers, pointing, grounding and trajectories; points and boxes
use a 0–1000 grid. An adapter must still handle coordinate order, image transforms,
parsing and absence of a target. Predicted manipulation waypoints are not Reachy
motor commands. [Model card](https://huggingface.co/BAAI/RoboBrain2.5-8B-NV),
[reference implementation](https://github.com/FlagOpen/RoboBrain2.5/blob/main/inference.py).

Working conclusion: retain Perceptron as the comparison baseline. RoboBrain's
possible advantages are local deployment and task-specific capability, not an
established general superiority. Perceptron's broader reasoning deserves a fair
test before adding another model solely to obtain that role.

## MiMo-Embodied-7B

MiMo is a vision-language model trained for spatial understanding, affordance
prediction and task planning, including embodied and driving tasks. It could
interpret references such as “the object beside the keyboard” or describe a
person's activity. Its documented interface is visual input and generated
answers, rather than a Reachy action policy.
[Model card](https://huggingface.co/XiaomiMiMo/MiMo-Embodied-7B).

Important prior evidence surfaced while writing these notes:
[the local structured-reads record](structured-reads/README.md#evaluated-and-not-chosen)
already lists MiMo-Embodied Q6 with a Q8 projector among the candidates evaluated
on 2026-10-10/11. It reports 53.7% knowable accuracy, 92/115 Loopy act labels,
0.22 s median on the Loopy workload, and 8/16 left/right cases with a left bias.
The saved Qwen comparison reports 70.9%, 107/115 and 1.0 s respectively.

These are prior results under the typed, no-generated-reasoning evaluation,
not a fresh visual-grounding comparison. They neither justify replacing Qwen
nor establish MiMo's quality for every spatial task. Do not confuse this model
with the separately recorded MiMo-V2.6-Distill-Qwen-9B. The existing Qwen selection
and decision to stop that candidate evaluation remain in force.

## REKI-2B

REKI is a vision-language-action model: a visual-language backbone feeds an
action expert conditioned on robot state. Cached register tokens retain recent
history. Released fine-tuned checkpoints target other embodiments; the base
checkpoint is a starting point for adaptation. A new state layout requires a
new trained input layer. [Model card](https://huggingface.co/kyutai/reki-2b).

A possible Loopy project would record synchronized observations, state,
instructions and demonstrated actions, then train a policy for a narrowly
defined skill: orienting toward an offered object, or coordinating head, torso
and antenna movement. The documented workflow uses LeRobot data and
embodiment-specific training. Proposed Reachy skills have not been demonstrated.
[Training guide](https://github.com/kyutai-labs/reki/blob/main/docs/training.md).

REKI reports 21.8 ms action-chunk inference on an H100 under its benchmark
configuration. That is not a laptop or end-to-end robot latency result. Its
installation instructions target NVIDIA Ampere or newer; support and performance
on this repo's Strix Halo/ROCm setup are unverified.
[Runtime documentation](https://github.com/kyutai-labs/reki).

Even after training, predicted chunks would enter the existing motion admission
and trajectory checks. REKI would propose actions, while Python remains the sole
motor writer. Learned temporal memory also does not replace lifecycle,
cancellation or persistent user memory.

### Could the public Reachy datasets fine-tune REKI?

Assessment added 2026-10-24: yes, as expressive-motion supervision with an
explicit adapter. They are not sufficient evidence for an interactive policy
that reacts appropriately to Loopy's own observations. LeRobot compatibility
provides a storage format, not matching observation semantics.

| Dataset | Inspected contents | Useful supervision | Important gap |
|---|---|---|---|
| [Animacy Reachy](https://huggingface.co/datasets/squaredcuber/animacy-reachy-mini-lerobot) | 53 episodes, 26,812 frames at 30 Hz; retargeted human motion, speech features and speaking flag; five task strings; no camera feature or video files | Speech-associated conversational motion and motion continuity | Retargeted motion, not measured robot execution; task strings identify source material rather than a varied instruction vocabulary |
| [Massive Motion Library](https://huggingface.co/datasets/binhpham/reachy-mini-massive-motion-library) | 10,872 episodes, 1,344,777 frames at 25 Hz; text prompts, synthetic target trajectories and external-view robot renders | Text-conditioned expressive repertoire | Renders show the robot from outside, not what Loopy's camera sees; no observed human stimulus paired with an appropriate reaction |

Animacy's published feature schema and export metadata were read directly from
the dataset. The robot definition documents mm/degrees and positive pitch up.
The other library uses metres/radians with the previously checked SDK convention.
Both have nine channels, but channel order differs: Animacy ends with body yaw,
left antenna, right antenna; the other ends with right antenna, left antenna,
body yaw. These are robot pose coordinates, not nine interchangeable servo
angles. Units, signs, frame conventions and order must be harmonized before
sharing a state encoder. [Animacy robot definition](https://github.com/Hcoder10/animacy/blob/d7193cfa20e9e0e33e0a2eeba7ee69791091dca5/robots/reachy_mini/ROBOT.md),
[existing conversion audit](motion-library/README.md#2-conversion-to-loopys-recorded-move-format).

REKI supports registering a new state layout and training its input MLP, with
dataset-specific action normalization. However, its inspected loader discards
extra audio/human fields and skips samples without camera frames. Animacy
therefore needs a changed observation path, not just a registry entry. To learn
speech timing, explicitly encode its speech features; to train on motion alone,
implement and evaluate a path without images. Do not insert a dummy image and
describe the result as visual grounding. [REKI loader](https://github.com/kyutai-labs/reki/blob/b2a3393667f3240e9fad4af1bf302a2c08476193/reki/data/robotics/combined_dataset.py),
[dataset registration](https://github.com/kyutai-labs/reki/blob/b2a3393667f3240e9fad4af1bf302a2c08476193/docs/data.md#onboarding-a-dataset).

Timing also needs an explicit training contract. Animacy defines the action at
frame t as the next frame's pose, whereas the inspected massive library stores
identical state/action vectors at each row. Define observation time and future
action chunks consistently, retain real timestamps or resample deliberately,
and mask episode ends. Copying the current target is a baseline, not evidence
that a model learned future motion.

Proposed stages, not an approved training run:

1. Screen and normalize motion; preserve the previous library's antenna and
   slew findings. Split the synthetic library by prompt/family, keeping paired
   styles together. Split Animacy by source video/person, not neighboring
   segments from the same recording.
2. Compare a small purpose-built conditional motion model and the existing
   motion planner with a REKI adaptation. An initial REKI experiment could
   freeze the vision/language backbone and train the new state adapter and
   action expert. That is a hypothesis to test, not a demonstrated best recipe.
3. Add recordings pairing actual Loopy observations, body state and task context
   with desired actions. Speech-associated motion from the person speaking is
   not evidence of the right listener response to somebody else's speech.
4. Evaluate held-out semantics, temporal continuity, speech alignment where
   applicable, controller distortion and attended physical behavior separately.

Inspected dataset revisions: Animacy
`c1a3a3b14994c8cbc07eecea6f7e22e1e86ee50a`; massive library
`778ca87321fd812b186dd4a0c82d0ee8afd9f13b`. REKI source revision:
`b2a3393667f3240e9fad4af1bf302a2c08476193`. This review fetched metadata and
source only; no new trajectory download, training or robot test was performed.

## Reachy Mini Motion Planner 4B

This is an expressive-motion pipeline for the actual Reachy body. A fine-tuned
Qwen3.5-4B writes a compact recipe; a 21.8M flow-matching model generates a 25 Hz
trajectory across head pose, antennas and body yaw. The publisher distinguishes
synthetic text/recipe supervision from the generator's training on recorded
Pollen motion. [Model card](https://huggingface.co/binhpham/reachy-mini-motion-planner-4b).

The service accepts text, not camera or current robot-state inputs. A possible
prompt is “relieved. A brief exhale-like dip, then settle calmly.” This is a
proposed prompt, not a generated result. Loopy would still decide when such a
gesture is appropriate. Unlike REKI, a new body mapping is not the initial
problem; unlike U0, the result is a movement trajectory rather than an imagined
video.

The full endpoint, `POST /generate-dense`, returns `idea`, `recipe`, `moves`,
durations and timings. Moves use SDK recorded-move dictionaries with `time` and
`set_target_data` containing head matrices, antennas and body yaw. A second
endpoint, `/generate-sparse`, returns plans without running the motion generator.
This makes the existing `MoveTake` path a plausible adapter boundary, not a
reason to introduce another SDK writer. [Service contract](https://github.com/pham-tuan-binh/reachy-motion-generator/blob/96497d69a31cc89da209f224bd9c1fee1834b864/inference/server.py).

### Existing local evidence and remaining gaps

We already examined this pipeline's saved synthetic outputs in the
[motion-library study](motion-library/README.md), at dataset revision `778ca873`.
That study retrieved existing clips; it did not run the planner or generator.
It verified conversion and playback through a fake robot, measured about 5 ms
for retrieval, and found that the writer significantly altered 72.1% of raw
clips under its stated criteria. After fitting and screening, 73.9% met the
study's usability definition. These are historical dataset and offline-writer
results, not an estimate of today's generator or physical acceptance.

That study also found heavy antenna use, a mismatch between the library's
antenna vocabulary and Loopy's, and some trajectories beyond antenna bounds.
Those findings favor authoring and reviewing a small gesture palette before
connecting arbitrary generated moves to conversation.

Source inspection confirms that reachability projection checks head/body
kinematics and leaves antennas and timing untouched. It does not establish
compatibility with Loopy's slew, shell clearance, current pose or gesture
ownership rules. [Projection implementation](https://github.com/pham-tuan-binh/reachy-motion-generator/blob/96497d69a31cc89da209f224bd9c1fee1834b864/common/reach.py).

The advertised fast configuration uses FP8, speculative decoding and CUDA
optimizations. The publisher reports roughly 0.3 s per request and 12 GB GPU
memory on an RTX PRO 6000; the model card and repository give slightly different
timings (0.31 and 0.29 s). Neither is a measured result on this laptop. The
repository documents a slower offline path for Mac/CPU, but the accelerated
server's compatibility with our ROCm setup is unverified.
[Runtime guide](https://github.com/pham-tuan-binh/reachy-motion-generator#run-it).

### Proposed evaluation

Generate a small frozen set of Loopy-appropriate prompts, inspect the recipes
and rendered motion, then pass complete trajectories through the existing
offline writer from several starting poses. Check semantic fit, antenna
conventions, duration, trajectory distortion and interruption. The upstream
animation wrapper should not be installed as a second motion owner; reuse
Loopy's admission and playback instead. New generation could later run in a
background task, with completed, validated clips cached for reuse.

Reviewed model revision: `1b60d8f16b85473ceb20e3b62e464780c532b519`.
Reviewed upstream code revision: `96497d69a31cc89da209f224bd9c1fee1834b864`.
Only public metadata, configuration and source were read; no weights or new
motion outputs were downloaded or executed.

## Xiaomi-Robotics-U0-Sequence

U0-Sequence is a world-generation model. Initial observations and a task can
produce interleaved subtask descriptions and predicted images, or a visual
rollout. The exact checkpoint matters: Sequence supports `interleave_subtask`
and `interleave_video`; other U0 variants cover image and scene-generation tasks.
[Model card](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-U0-Sequence).

The documented Sequence path uses autoregressive eager inference. Subtask output
is ordered text/image JSON and images; video prediction is saved at 1 FPS. That
output frame rate is not measured inference speed. The advertised FlashAR image
speed should not be applied to Sequence. A 4B Sequence variant is also listed,
but was only mentioned as a possible smaller candidate, not evaluated.
[Inference guide](https://github.com/XiaomiRobotics/Xiaomi-Robotics-U0/blob/main/inference/README.md).

### Hypothetical gift-wrapping scenario

The user says, “Keep me company while I wrap this.” A camera frame shows a box,
paper, scissors and tape. We ask U0 to predict the next subtasks and their visual
outcomes. It might produce:

| Predicted step | Imagined observation | Possible downstream Loopy behavior |
|---|---|---|
| Position the box | Box centered on unfolded paper | Watch the working area |
| Fold the paper | Hands bring the edges together | Attend to the hands |
| Secure the overlap | One hand holds the fold; another reaches for tape | Locate the actual tape; consider a glance or brief hint |

When the user pauses with the fold held closed, Loopy might look toward the tape
and say, “Tape's just there.” If the user instead picks up ribbon, observed
evidence overrides the predicted sequence and the old expectation is discarded.

Every part of this interaction is hypothetical. U0 supplies generated
expectations; separate perception must identify the real objects and task state,
and Loopy's policy must decide whether any response is useful. No gaze-selection,
prediction-comparison or replanning adapter was implemented in this session.

```text
U0             → possible next steps and imagined observations
Perception     → current evidence and actual object locations
Loopy policy   → choose whether and how to react
Controller     → execute an admitted movement
```

A first research test could display predictions beside held-out recorded task
videos and measure whether they anticipate useful attention targets. A plausible
image is neither an observation nor a validated physical simulation.

## Cosmos3-Super

Cosmos combines two roles: an autoregressive reasoner for visual understanding,
grounding and planning, and a generator for images, video, audio and actions.
It therefore overlaps with both embodied VLMs and world-generation models.
Action inputs/outputs use specified embodiment layouts; Reachy Mini is not in
the listed supported embodiments. [Model card](https://huggingface.co/nvidia/Cosmos3-Super).

Possible Loopy uses are visual-event reasoning, predictions about a task,
synthetic training scenarios, and an offline teacher for a smaller specialized
model. These are proposed uses. Generated futures can contain incorrect geometry,
object disappearance, implausible physics and action-state drift; they cannot
validate a Reachy movement. [Documented limitations](https://huggingface.co/nvidia/Cosmos3-Super#limitations).

Super is the 64B tier. NVIDIA positions it for high-quality generation and
distillation on H200/B200/GB200-class systems. The family also lists Nano at 16B
and Edge at 4B; those were mentioned as more relevant runtime candidates, without
checking their Loopy quality or local compatibility. Hardware, precision,
context and modality costs must be measured for the selected checkpoint and
backend. Parameter count alone is not a deployment plan.
[Family and deployment guide](https://github.com/NVIDIA/cosmos#models).

## LingBot-Map: room geometry and persistent spatial memory

The proposed use is a good match for its geometry output. LingBot-Map processes
an image sequence and estimates camera poses, intrinsics, depth and confidence;
these support a point-cloud reconstruction in a common coordinate frame. It
does not itself provide named objects, their semantic state, or a durable
database of current and historical facts. The paper reports roughly 20 FPS at
518×378, but that is not a measurement on this host. Explicit loop closure is
absent, and moving-object handling is listed as future work.
[Paper](https://arxiv.org/html/2604.14141v1),
[project](https://technology.robbyant.com/lingbot-map).

Proposed composition, not an implemented interface:

1. **Build geometry:** use an overlapping handheld walkthrough that translates
   past objects. Loopy's stationary head turns provide limited translation and
   cannot expose surfaces behind furniture. A learned depth prior can fill
   estimates, but cannot turn unseen surfaces into observed evidence.
2. **Anchor the room:** establish metric scale and an origin/orientation using
   measured references or a calibrated capture. The paper evaluates pose after
   Sim(3) alignment; its benchmark results do not establish uncalibrated meter
   accuracy. Hold out additional measured distances to test scale and shape.
3. **Locate Loopy:** register its native camera views against the saved map
   using visual correspondences or surveyed fiducials. This cross-camera,
   cross-session localization is additional work; do not assume a fresh stream
   automatically resumes an old map. Combine room-to-camera localization with
   the calibrated camera-to-head/base transform and frame-matched measured pose.
4. **Attach meaning:** use perception to identify objects and states in source
   frames, then associate their visible regions with reconstructed geometry.
   Store stable IDs, positions/bounds, relationships, source frames, timestamps,
   uncertainty and observations such as door-open or lamp-on. Object identity
   across views must be checked, not inferred solely from nearest position.
5. **Maintain beliefs:** distinguish visible, occluded, out-of-view, last-seen,
   verified-absent and unknown. If someone moves a mug off-camera, its record
   becomes potentially stale; its new position remains unknown. Re-observation
   can confirm a change without assuming every missed detection is absence.

This would let Loopy answer an illustrative query with: “The mug was on the
desk, behind me, when I last saw it two minutes ago.” Distances and left/right
would be computed from the room coordinates and current pose. Relative-to-room,
relative-to-base and relative-to-camera are different frames. A held map and
object records enable questions outside the current camera view; they do not
provide current observation of unseen changes.

The existing [perception geometry](perception-hud.md) already distinguishes
native frames, measured pose and approximate calibration. A mapping worker
would consume that shared camera stream and publish versioned map/fact
snapshots. It would not acquire a second camera or control motors. Expensive
reconstruction can happen during initial capture or occasional refreshes;
ordinary queries use saved geometry and object records.

### Can the current machine run it?

Read-only inspection on 2026-10-24 found a **MacBook Pro, Apple M5 Max, 36 GB
unified memory** via the host's `system_profiler`. The shell is in an aarch64
NixOS/OrbStack VM with approximately 15.7 GiB RAM exposed and no GPU device
exposed to this Linux environment. Older AMD/WSL hardware measurements elsewhere
in this repository describe a different environment and are not current-host
evidence.

At source-review time, an offline experiment on native macOS looked plausible;
the subsequent local measurements appear below. Upstream `demo.py` currently
selects CUDA or CPU and contains CUDA-specific autocast contexts; `--use_sdpa`
alone does not make it use Apple's GPU. The additional cinematic batch renderer
also depends on CUDA components. Use a reviewed MPS adaptation and the simpler
point-cloud output for an Apple experiment.
[Pinned upstream demo](https://github.com/Robbyant/lingbot-map/blob/b9dd1b1de535e6d36e777fb42b8433c781bfd783/demo.py).

There is concrete community evidence rather than only a theoretical port:

- [PR #88](https://github.com/Robbyant/lingbot-map/pull/88), still open/unmerged
  at review, adds MPS, device-aware precision guards and compatible RoPE types.
  Its author reports a 12-frame end-to-end smoke test on an M4/48 GB. The longer
  run was still in progress in the report; do not call it completed validation.
- [Lingbot-Desktop for Mac](https://github.com/donalleniii/lingbot-desktop-mac)
  provides a separate MPS wrapper. Its author reports about 0.3–1.0 FPS on an
  M5 Max **with 128 GB**, including 100 handheld frames in about 236 seconds.
  It uses small windows for longer sequences. Those results establish a
  plausible native-Mac path, not a speed or memory guarantee for this 36 GB host.

Initial experiment proposed: a small public scene on native macOS, followed
by a bounded room walkthrough and held-out distance checks. Measure peak memory,
wall time, geometry quality and saved-map relocalization independently. Start
with offline reconstruction; do not promise continuous 20 FPS mapping here.

Reviewed versions: upstream `b9dd1b1de535e6d36e777fb42b8433c781bfd783`;
Hugging Face `204754b72bb24f561f8d7e7e1e4e4cd9e809adf9`;
Mac wrapper `df5e5f02969b558cad7d7adfbc7dce55e7484713`.
The main and long checkpoints are each 4,632,303,465 bytes according to public
file metadata. The source-review phase did not download or execute weights.

### Follow-up: local inference completed

The user subsequently requested a trial on this Mac. Native macOS MPS inference
with `lingbot-map-long.pt` and the community adaptation succeeded on 16 and 64
public office frames. The larger run took 59.07 s for inference (1.08 FPS), with
13.39 GiB sampled peak GPU driver allocation, and exported a 609,168-point
colored cloud. Eight-frame windows resolved an initial streaming failure at the
trial's 18.25 GiB allocation cap. Model execution is now verified on this host;
room accuracy, metric scale and Loopy integration remain untested. See the
[measurement and reproduction record](measurements/lingbot-map-mac-2026-10-24.md).

## Existing Loopy roles and integration constraints

Gemini Live, Gemini Robotics ER and the local Qwen structured-read service were
background references, not newly compared candidates. Live handles conversation
and deliberate tools; ER is an optional embodied attention layer; Qwen answers
typed decision questions when that path is enabled. See
[multimodal fusion](multimodal-fusion-plan.md),
[grounded body tools](grounded-body-tools.md), and
[structured reads](structured-reads/README.md).

Any proposed integration preserves the repository's architecture:

- Run heavy model inference off the robot and outside the motor loop. Use the
  canonical camera stream; do not add another camera reader.
- Bind results to the exact frame, crop/resize transform, capture metadata,
  request and lifecycle scope. Handle invalid, absent, expired and superseded
  evidence explicitly.
- Use local tracking for continuous pursuit. Do not make motor responsiveness
  depend on a fresh large-model response for every frame.
- Send proposals through existing admission, geometry and trajectory checks;
  retain primary-action priority and one Python `set_target()` writer.
- Preserve the existing ER/behavior startup restriction until arbitration is
  deliberately implemented and validated. A new model does not resolve it.
- Treat generated images as predictions, not measured scene state or motion
  acceptance. Keep synthetic data distinct from observed data in evaluations.

The [current ER integration](../loopy_er.py), [pointer](../loopy_pointer.py),
[fusion geometry](../loopy_fusion.py), and [startup checks](../loopy_app.py)
provide the concrete boundaries. No API-key, provider, model or hardware state
was changed while writing this note.

## Possible next experiments

These are options, not a selected work plan or a reopening of prior verdicts.

1. **Grounding:** compare RoboBrain with Perceptron on identical frozen frames
   and target descriptions, including absent and ambiguous objects. Use human
   target annotations, then report localization, false targets, parsing failures,
   latency tails and tracker acquisition separately. Include MiMo only if its
   previously closed evaluation is explicitly reopened for this different task.
2. **Broader attention reasoning:** evaluate what Perceptron can do beyond the
   pointer before assuming another model is required. Compare target selection
   separately from coordinate quality, using appropriate prompts for each model.
3. **Anticipation:** evaluate U0-Sequence or Cosmos on recorded human activities.
   Score useful next-step predictions, false anticipation and recovery when the
   person changes course. Do not score realism as task correctness.
4. **Learned motion:** pursue REKI only after defining a concrete skill,
   demonstration format and held-out test. Offline trajectory validity, simulated
   behavior and attended physical acceptance remain separate evidence classes.
5. **Generated expression:** evaluate Motion Planner 4B as an offline gesture
   author before considering generation during conversation. Compare its useful
   output with the existing palette and library retrieval, including the amount
   of motion changed by Loopy's controller.
6. **Room memory:** evaluate LingBot-Map on native macOS with a small scene, then
   test metric calibration, saved-map camera localization and timestamped object
   records. Mapping quality, off-camera belief handling and inference throughput
   are separate acceptance questions.

This session performed documentation/repository review, hardware identification
and an explicitly requested isolated LingBot-Map inference trial on public
examples. Other model comparisons remain source review or prior evidence;
no robot test was performed.
