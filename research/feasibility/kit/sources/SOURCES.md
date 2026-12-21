# Primary sources and their limits

Checked 27 September 2026. Links are primary papers, project pages, official API documentation or the user's repository. Source notes are concise paraphrases; no third-party papers, demo media, weights or code are copied into this kit. The experiment design, fixtures and numeric acceptance targets are original proposals.

Research demonstrates mechanisms under its own conditions. It does not establish a universal state of the art for an expressive tabletop robot or prove that a complete system can be reproduced from public artifacts. Availability and API behavior should be rechecked before a later run.

<a id="s01"></a>
## S01 · HomeBody — Stanford TML / Caltech, September 2026

[Project](https://tml.stanford.edu/homebody/) · [Official repository](https://github.com/Stanford-TML/homebody)

The project describes a VLM orchestrating reusable skills with persistent spatial context and execution feedback. Its orientation uses robot observations and measured geometry; stored keyframes support out-of-view references. Skills can use classical or learned controllers. The demonstrated task is humanoid loco-manipulation, not conversational timing. Public code/paper availability was not established as ready-to-run from the project; the repository advertised code forthcoming when inspected. **Use:** E02/E05. **Do not infer:** Reachy needs a humanoid digital twin or can achieve conversational fluidity from a slow task planner alone.

<a id="s02"></a>
## S02 · DyaPlex — NVIDIA / HKUST, 2026

[Project](https://research.nvidia.com/labs/amri/projects/DyaPlex/) · [Paper](https://arxiv.org/abs/2606.03874)

Describes streaming full-duplex speech and motion with coupled towers and time-aligned representations. This motivates testing speech/body coupling and streaming commitment. The reported model and data regime are research-specific, and action-space/weight availability must be checked. **Use:** E06/E09. **Do not infer:** a drop-in Reachy controller, public training corpus, or measured latency on our host.

<a id="s03"></a>
## S03 · ProAct — 2026

[Project](https://proactrobot.github.io/) · [Paper](https://arxiv.org/abs/2602.14048)

Combines fast streaming behavior with slower agentic reasoning and asynchronous steering. This motivates separation of semantic intentions from immediate motion. The project's code link was marked forthcoming/TBD when inspected. **Use:** E07/E09. **Do not infer:** that two model processes or an unavailable research implementation are required for our three responsibilities.

<a id="s04"></a>
## S04 · MIRA — 2026

[Paper](https://arxiv.org/abs/2609.24547) · [HTML v2](https://arxiv.org/html/2609.24547v2)

Describes CORTEX conversation orchestration and ROSCO speech-conditioned motion on Astribot S1, including bounded commitment and discrete skills. It motivates testing interruptibility with expressive motion. Particular voice-activity settings and embodiment results are not universal latency targets. **Use:** E04/E06/E07/E09. **Do not infer:** general long-term user acceptance or direct compatibility with Reachy's degrees of freedom.

<a id="s05"></a>
## S05 · ELEGNT — Apple, 2025

[Research page](https://machinelearning.apple.com/research/elegnt-expressive-functional-movement) · [Paper](https://arxiv.org/abs/2501.12493)

Studies functional and expressive movement for a non-humanoid lamp-like robot, including a 21-participant video evaluation. It supports testing purposeful expressiveness and engagement rather than maximizing activity. **Use:** E05/E08 rubric. **Do not infer:** autonomous closed-loop competence, continuous conversational performance, or that more motion is always preferred.

<a id="s06"></a>
## S06 · Design and Control of a Bipedal Robotic Character — Disney Research, 2024

[Publication](https://la.disneyresearch.com/publication/design-and-control-of-a-bipedal-robotic-character/)

Combines artist-authored motion with robot control to preserve character expression on a biped. This supports considering authored assets and tracking quality as serious parts of fidelity. **Use:** E05. **Do not infer:** autonomous social intention selection from an operator-driven expressive character demonstration.

<a id="s07"></a>
## S07 · MaAI — Kyoto project

[Project](https://maai-kyoto.github.io/MaAI/) · [Repository](https://github.com/MaAI-Kyoto/MaAI)

Provides work on timing of turn-taking, backchannels and nods using voice-activity prediction. **Use:** E04 comparison design. **Do not infer:** local installation readiness, multilingual parity, household echo robustness or a complete speech/motion controller from timing predictions alone.

<a id="s08"></a>
## S08 · RESPOND — Microsoft Research, 2026

[Publication](https://www.microsoft.com/en-us/research/publication/respond-responsive-engagement-strategy-for-predictive-orchestration-and-dialogue/)

Explores incremental conversational engagement with streaming recognition, semantics and configurable floor/backchannel strategies. **Use:** E03/E04. **Do not infer:** that transcript-only signals preserve all prosodic meaning or that its evaluation transfers directly to Reachy's acoustic playback path.

<a id="s09"></a>
## S09 · Gemini Robotics ER streaming — Google documentation

[Official documentation](https://ai.google.dev/gemini-api/docs/robotics-streaming)

Documents a streaming robotics reasoning interface with audio, image and text inputs and blocking tool calls. It is distinct from the live conversational speech path. **Use:** E03/E07 and ER adapter constraints. **Do not infer:** real-time motor control, natural speech ownership, or a 350 ms decision guarantee. Pin the exact preview model and SDK used during execution.

<a id="s10"></a>
## S10 · Jev — TypeSafe official documentation

[API](https://docs.typesafe.ai/api) · [State](https://docs.typesafe.ai/concepts/state) · [Models](https://docs.typesafe.ai/models)

Documents typed reads over text/JSON state, including choice probabilities and confidence; the inspected model list includes `jev-1.13.0`. **Use:** E01 adapter and calibration. **Do not infer:** image/audio support from the local Qwen extension, calibrated cross-provider confidence, or the absence of semantic errors from structured output.

<a id="s11"></a>
## S11 · Cerebras Inference — official documentation

[Model listing](https://inference-docs.cerebras.ai/api-reference/models/public-models) · [Structured outputs](https://inference-docs.cerebras.ai/capabilities/structured-outputs) · [Tool use](https://inference-docs.cerebras.ai/capabilities/tool-use)

Documents model discovery and structured responses/tool use. Capabilities are model-specific and account availability must be checked. **Use:** E01. **Do not infer:** an unnamed platform has a single model quality, or token throughput predicts complete grounded decision latency.

<a id="s12"></a>
## S12 · OpenAI Luna — official model documentation

[GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) · [GPT-5.6 Luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna)

These pages establish the exact model identifiers, text/image input, structured outputs and supported reasoning settings. **Use:** E01/E03. **Do not infer:** account-specific access, direct audio input, or a measured latency ranking. Product labels and the repo's older worker model should not be silently conflated.

<a id="r01"></a>
## R01 · Reachy baseline and dependencies — private repository

[README](https://github.com/creatorrr/reachy/blob/9182908516300002c72c7a46a074bbb444e2fe1d/README.md) · [Local instructions](https://github.com/creatorrr/reachy/blob/9182908516300002c72c7a46a074bbb444e2fe1d/agents.local.md) · [Dependencies](https://github.com/creatorrr/reachy/blob/9182908516300002c72c7a46a074bbb444e2fe1d/pyproject.toml)

Primary evidence for the existing runtime, accepted settings and operating constraints. Local instructions contain later updates than portions of the README. Historical process/hardware state is not a current observation. **Use:** all experiments; exact preservation/reuse points in [REPO_BASELINE.md](../REPO_BASELINE.md).

<a id="r02"></a>
## R02 · Multimodal fusion plan — private repository

[Plan](https://github.com/creatorrr/reachy/blob/9182908516300002c72c7a46a074bbb444e2fe1d/research/multimodal-fusion-plan.md)

Evidence for implemented fusion/ER rings, frozen grounded bundles, geometry checks and intended staging. **Use:** E02/E07. Plan intent and offline tests do not establish attended physical acceptance.

<a id="r03"></a>
## R03 · Local structured reads — private repository

[README](https://github.com/creatorrr/reachy/blob/9182908516300002c72c7a46a074bbb444e2fe1d/research/structured-reads/README.md)

Evidence for the local Qwen service, typed read interface and earlier synthetic evaluations. **Use:** E01 adapter reuse. Earlier prompt/cache/test conditions are not a current comparative result; local extensions are not hosted Jev API documentation.

<a id="r04"></a>
## R04 · First attended ER shadow handoff — private repository

[Handoff](https://github.com/creatorrr/reachy/blob/9182908516300002c72c7a46a074bbb444e2fe1d/research/handoffs/er-shadow-2026-09-24.md)

Defines shadow scope and physical prerequisites before active ER motion: pose/exposure lag, near-field geometry, direction sign and partial-utterance behavior. **Use:** E00/E02/E07. “Ready” does not mean the attended session ran.

<a id="r05"></a>
## R05 · ER ring-1 synthetic cloud measurements — private repository

[Measurement record](https://github.com/creatorrr/reachy/blob/9182908516300002c72c7a46a074bbb444e2fe1d/research/measurements/er-ring1-2026-09-24.md)

Reports synthetic scene/voice trials, arm comparisons and reconnect soaks; later fixes change the interpretation of earlier results. **Use:** inherited baseline only. The record explicitly excludes real room, microphone/camera, physical geometry and real speaker-echo validation.
