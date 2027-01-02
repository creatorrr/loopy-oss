# Research

For current source ownership and development instructions, start with
[the architecture guide](../docs/architecture.md). This directory preserves
experimental evidence and proposals; implementation and physical acceptance
are separate statuses. The maintained decision service lives in
[services/structured_reads](../services/structured_reads/).

Architecture notes for this hackpad. Read these before choosing concurrency, streaming, immutability, or multi-model control approaches. They constrain later implementation; they are not an invitation to re-open the same library survey each session.

Vendored Pollen skills (wrapped under `.agents/skills/`) still govern Reachy Mini motion, torque, and app flavour. This directory is the overlay for *this repo’s* design.

<p align="center">
  <a href="../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../docs/illustrations/small/this-way-up-still.webp">
    <img src="../docs/illustrations/small/this-way-up.webp" width="400" alt="Loopy reads an upside-down map. One gust of wind turns the hills and trees the right way up.">
  </picture></a>
</p>

| Note | What it decides |
|---|---|
| [GPT-Live-1.2 RFC](gpt-live-1.2-rfc.md) | Selected for Play with local delegation, real-time video and gestures. [Plan](gpt-live-1.2-implementation-plan.md), [simulator timing](measurements/gpt-live-1.2-simulator.md) and [Mac and Reachy results](measurements/gpt-live-1.2-play-2026-12-20.md) |
| [Gemini Live 1 as a second voice](measurements/gemini-live-1.md) | 123 pairs of made-up conversations in the simulator. Sooner movement and a lower price, and more facts and corrections lost. GPT-Live stays the default of Play. |
| [Gemini Live Duplex RFC](gemini-live-duplex-rfc.md) | Simulator integration, context handoff, voice and body qualification, and [initial evidence](measurements/gemini-live-duplex.md) |
| [body-gym/](body-gym/README.md) | Multimodal System 1 gym, timed body waypoints, Gemma SFT and closed-loop camera/audio evaluation |
| [Expressive System 1 experiment](measurements/body-gym-expressivity-2026-11-23.md) | Matched personality, own-speech gestures, motor controllability and measured Mac worker latency |
| [Speech-linked body control](measurements/body-gym-phrase-control-2026-11-23.md) | Timed changes of expression during Gemini speech, silent readability and native simulator comparisons |
| [Turning toward a second speaker](measurements/body-gym-room-speaker-2026-11-24.md) | A room-fixed voice, the head-mounted camera and measured motion during Gemini speech and explicit holds |
| [Spoken holds and releases](measurements/body-gym-spoken-control-2026-11-24.md) | E4B recognizes user instructions, pauses autonomous motion, and resumes graded expressions during Loopy’s speech |
| [Spoken celebration and motion training data](measurements/body-gym-joy-movement-2026-11-24.md) | Matched motion readings, replayed Mac speech and 336 fully rehearsed training performances |
| [Curiosity and interruptions](measurements/body-gym-curious-listener-2026-11-24.md) | Exploration strength controls head roll and antenna spread, and the body controller can yield a speech gesture to a new speaker |
| [Looking at a moving object](measurements/body-gym-visual-interest-2026-11-24.md) | Camera-grounded curiosity, competing targets, and interruption by speech or a hold in a generated room |
| [Expressive attention to objects](measurements/body-gym-object-expression-2026-11-24.md) | Supervised transfer from a reviewed movement, control through exploration strength, and resuming a room scan |
| [Antenna movement and curiosity](measurements/body-gym-antenna-comparisons-2026-11-24.md) | Human feedback and blind comparisons of antenna movements with gaze and body motion held fixed |
| [Posture during visual attention](measurements/body-gym-attention-posture-2026-11-24.md) | Supervised forward peeks, gaze and interruption tests, and how curiosity compares with spoken doubt |
| [Spoken doubt](measurements/body-gym-spoken-doubt-2026-11-24.md) | Writer-rehearsed uncertainty gestures, two-view emotion readings and measured responses to holds and speakers |
| [Evidence in Loopy's own speech](measurements/body-gym-own-speech-evidence-2026-11-24.md) | Causal speech supervision, doubt and investigation, and the first gesture across a sentence boundary |
| [Startle while listening](measurements/body-gym-conversation-startle-2026-11-24.md) | Sound through speech, ten personality prompts, and returning attention to a moving speaker |
| [Listening to vocal delivery](measurements/body-gym-listener-affect-2026-11-24.md) | A concerned listening posture, same-speaker comparisons, and three attempts at shared delight |
| [Streamed body instructions](measurements/body-gym-streamed-control-2026-11-24.md) | Measured tilts, looks and double nods after delayed camera frames or an occupied Mac worker |
| [Listener backbone comparison](measurements/body-gym-listener-backbones-2026-11-24.md) | E4B and Qwen3-Omni read the same 137 human and synthetic utterances by ear |
| [Shared delight while listening](measurements/body-gym-shared-delight-2026-11-24.md) | A fitted acknowledgement, two visual judges checked against human labels, and where a larger acoustic teacher helps |
| [Reacting before a speaker finishes](measurements/body-gym-causal-listener-2026-11-24.md) | Listening during a phrase, adjustable sensitivity, and matched tests on English and German speech |
| [A listener gesture on the physical Reachy](measurements/body-gym-physical-listener-2026-11-24.md) | Measured head and antenna motion and the observer's impressions of a short, silent listening gesture |
| [Gemini Live with and without extended thinking](measurements/body-gym-live-responsiveness-2026-11-24.md) | Time to first speech, timing of body instructions and fidelity to spoken requests in matched simulator conversations |
| [Tilting during a moving scan](measurements/body-gym-moving-tilt-2026-11-24.md) | Heading-conditioned torso support, interruption of left and right scans, and a continuous listening and speaking example |
| [Listening in context and controlling a tilt](measurements/body-gym-slow-tilt-2026-11-24.md) | Matched speaker recordings, blind motion readings, learned instruction timing and graded tilt amplitudes |
| [Rhythm in a listening gesture](measurements/body-gym-listener-rhythm-2026-11-24.md) | Two beats in a four-waypoint packet, matched Mac playbacks and human-preference checks for visual judges |
| [Selecting a System 1 checkpoint](measurements/body-gym-convergence-2026-11-24.md) | Final E4B fits, held instructions, measured Mac tilts and 19 matched expression and listening replays |
| [camera-replay/](camera-replay/README.md) | Offline action-conditioned RGB-D episodes, captured-room view synthesis, paired replay and visual-planner baselines |
| [motion-tuning/](motion-tuning/README.md) | State-conditioned planner LoRA SFT/GRPO experiment on eight A100s, with frozen-generator safety rewards, dev checkpoint selection and held-out pose permutation evaluation |
| [motion-candidate-selection/](motion-candidate-selection/README.md) | Offline best-of-eight planner candidate selection with state-aware trajectory scoring, paired generator seeds and held-out results |
| [live-compaction-2026-11-01/plan.md](live-compaction-2026-11-01/plan.md) | Implemented source-based Live reconstruction with durable records, selected historical frames, protected recent exchanges and sequential cutover; reconstruction default, offline evidence and remaining attended acceptance in [operating notes](measurements/live-compaction-2026-11-02.md) |
| [cognition-workspace-design-2026-10-25.md](cognition-workspace-design-2026-10-25.md) | Canonical cognition design proposal: shared situation, activity ownership and lifecycle, context delivery, opening prompt and compaction/reconnect continuity, optional B\|A\|C room-map HUD, and staged implementation/acceptance |
| [associative-cognition-design-2026-10-25.md](associative-cognition-design-2026-10-25.md) | Detailed extension: live notebook and persistent interests, ownership and revision contracts, associative scheduling, two-way composer integration, implementation slices and acceptance; independent model consultations preserved |
| [cognition-memory-capabilities-2026-10-25.md](cognition-memory-capabilities-2026-10-25.md) | Gemini Live memory and capability contract: selective persistence, actual access and readiness, opening prompt, recall/write outcomes, context recovery and truthful capability claims |
| [loopy-control-panel.md](loopy-control-panel.md) | Bundled Loopy CLI, saved configuration, Pi control panel, feature states, manager recovery and hardware controls |
| [feasibility/](feasibility/README.md) | 2026-09-27: the E00–E09 architecture feasibility kit (vendored verbatim in `feasibility/kit/`) implemented as runnable harnesses against the real runtime; offline parts run here; E00 first attended runs 2026-09-27 (verdict pending), the rest NOT RUN; the session recorder saves every stream to `~/loopy-data/sessions/` |
| [multimodal-fusion-plan.md](multimodal-fusion-plan.md) | Revision 6, 2026-09-24: rings 0 to 2 implemented offline (`loopy_fusion.py`, `loopy_er.py`, `test_er.py`), ring 1 run against the ER API with synthetic inputs; wake model out of scope; Gemini Robotics ER streaming as a slow embodied reasoner beside Gemini Live and local reflexes, typed fact rings, frozen request bundles, one arbiter, rollout rings |
| [embodied-models-2026-10-24.md](embodied-models-2026-10-24.md) | Exploratory comparison of REKI, MiMo-Embodied, RoboBrain, Perceptron, U0-Sequence, Cosmos, Reachy Motion Planner 4B and LingBot-Map; prior evaluation boundaries, proposed Loopy roles, room-memory design and current Mac hardware feasibility; no new model selection |
| [measurements/lingbot-map-mac-2026-10-24.md](measurements/lingbot-map-mac-2026-10-24.md) | Native M5 Max/36 GB trial: 64 public office frames in 59 s, 13.39 GiB sampled MPS driver allocation, saved 3D viewer; small windows resolve the bounded streaming OOM; room accuracy and Loopy integration untested |
| [lingbot-map/](lingbot-map/README.md) | Reproducible Mac room-mapping tools: capture, longer-context reconstruction, calibration, corrections/fills, independent Terra/xhigh annotations and rough object boxes; accepted fixed-base run with exact settings, hashes and reopen commands; user visual acceptance recorded separately from metric accuracy and Loopy registration |
| [measurements/lingbot-map-room-diagnostics-2026-11-01.md](measurements/lingbot-map-room-diagnostics-2026-11-01.md) | Capture cadence, poor-scan diagnosis, rendering correction and longer-context comparison, including unsuccessful variants |
| [measurements/lingbot-map-room-guidance-2026-11-01.md](measurements/lingbot-map-room-guidance-2026-11-01.md) | Floor/wall fitting, the corrected interpretation of the table's wooden border, and accepted point-cloud correction/fills; original geometry preserved and independent scale discrepancy retained |
| [measurements/er-ring1-2026-09-24.md](measurements/er-ring1-2026-09-24.md) | Ring 1: both ER input arms on one synthetic timeline, 13-minute soaks through a forced drop and a real GoAway, per-turn usage accounting, cost per hour |
| [measurements/er-over-tracking-2026-09-27.md](measurements/er-over-tracking-2026-09-27.md) | An admitted ER look is pinned for `look_ttl` and leases gaze for a 0.5 s settle, so face tracking and listening cannot pull it back; recorded evidence, frame-quiet decision, attended retest and risks |
| [measurements/er-local-tracker-design-2026-09-27.md](measurements/er-local-tracker-design-2026-09-27.md) | `--er-track`: ER picks the thing, a local KLT+NCC tracker follows it at camera rate through the one writer; tracker bake-off and replay on 92 recorded ER looks, the 0.3–0.53 s camera lag, Live prompt change, attended test plan |
| [measurements/body-assist-2026-09-28.md](measurements/body-assist-2026-09-28.md) | Prototype, off by default (`--body-assist on`): the body turns up to 45° so a sustained gaze (face or object tracking, a pinned ER look) beyond the head–shell envelope is faced; pose-to-pose with hysteresis and a dwelled return, inside the one writer; offline off-vs-on simulation, flag-off identical to main, attended check pending |
| [grounded-body-tools.md](grounded-body-tools.md) | Camera-relative intentional view, persistent emotion/valence, limits, and transcript receipts |
| [behavior-controller.md](behavior-controller.md) | Local structured-read behavior, scoped performances/sounds, observe-only identity, replay gates and rollout commands |
| [behavior/calibration/celeris-conversation-v3/](behavior/calibration/celeris-conversation-v3/) | Bounded conversation context and appreciation cues; matched Celeris comparison with unchanged thresholds, pending physical acceptance |
| [behavior/calibration/celeris-conversation-v4/](behavior/calibration/celeris-conversation-v4/) | Looser incoming/outgoing reaction gates, surprise and acknowledgment, and face-follow clearance room after the v3 physical trial |
| [behavior/calibration/celeris-conversation-v5/](behavior/calibration/celeris-conversation-v5/) | Every-delta Celeris reads and pre-final reactions, bounded concurrency and correction/interrupt handling |
| [behavior/calibration/celeris-stream-v1/](behavior/calibration/celeris-stream-v1/) | Ordered transcript calibration with separate tuning/validation recordings and per-utterance reaction metrics |
| [behavior/calibration/celeris-conversation-v6/](behavior/calibration/celeris-conversation-v6/) | Separate outgoing expression instructions, prefix handling and unchanged incoming prompt; recorded and fresh synthetic comparison |
| [measurements/hey-loopy-wake-2026-09-20.md](measurements/hey-loopy-wake-2026-09-20.md) | Native wake ingress, frozen training/evaluation provenance, actual local pilot and remaining household acceptance |
| [measurements/wake-openrouter-2026-09-21.md](measurements/wake-openrouter-2026-09-21.md) | MiniMax/Qwen/Kokoro stock-voice probe, rate-limit recovery and frozen streaming diagnostic |
| [measurements/network-blip-recovery-2026-09-27.md](measurements/network-blip-recovery-2026-09-27.md) | Five recorded SDK heartbeat losses on lossy Wi-Fi; verified automatic motion recovery from measured pose (default on) and an opt-in robot-unavailable state instead of exiting on long outages; attended test plan |
| [robust-runtime.md](robust-runtime.md) | Integrated primary Gemini host: explicit sleep, Hey Loopy detector seam, private sidechannel, task lifetimes, fault handling and offline rehearsal |
| [loopy-runtime-roadmap.md](loopy-runtime-roadmap.md) | Consolidated user goals and proposed layers: one live front end, wake/sleep, sidechannel, background work, eventual on-robot runtime |
| [runtime-supervisor.md](runtime-supervisor.md) | Offline lifecycle/ownership core, provider contract, cancellation races, simulation and future integration boundary |
| [body-lifecycle.md](body-lifecycle.md) | Named body states, SDK-derived tucked sleep, reversible wake/wind-down and scoped audio/motion consumers; offline acceptance |
| [visual-attention-live-actions.md](visual-attention-live-actions.md) | Accepted MediaPipe pin; proposed face continuity, varied attention and composition with live semantic actions |
| [comparisons/live-voice-motion/plan.md](comparisons/live-voice-motion/plan.md) | Prepared Gemini Laomedeia / GPT-Live Marin comparison; voice and motion, both with search; live testing deferred |
| [library-verdicts.md](library-verdicts.md) | pystreamapi / subinterpreters / py_trees: reject or defer, with evidence |
| [wsl-microphone.md](wsl-microphone.md) | WSL has no ALSA card; use WSLg Pulse `RDPSource` or a Windows TCP relay |
| [expressive-motion.md](expressive-motion.md) | Talking motion: hold-poses, at_ease, startle→orient, sulk; clips-under-speech opt-in |
| [motion-library/](motion-library/README.md) | Offline prototype, 2026-09-27: text-embedding retrieval over binhpham's 10,872-episode synthetic motion library into the existing `MoveTake` path. Conversion verified, ~5 ms per query, 74% of clips usable after fitting; recommends a curated palette first and shadow-mode retrieval before any live tool |
| [personality/](personality/README.md) | Loopy character research: synthesis, settled decisions, conflicts with canon, build order; twelve fact-checked notes behind it |
| [personality/hexaco/loopy-profile.md](personality/hexaco/loopy-profile.md) | Loopy trait bank and behavioural canon |
| [structured-reads/](structured-reads/README.md) | Local decision service: typed yes/no, choice and score answers from Qwen (Distill Q6_K default, dense Q6 fallback) through llama.cpp; other candidates evaluated and not chosen (2026-10-11) |
| [diffusiongemma-structured-reads.md](diffusiongemma-structured-reads.md) | One-session trial of typed, no-generation reads on DiffusionGemma 26B on this laptop's GPU: works, 48/49, ~0.5–0.8 s per request, but fills the 64 GB GPU pool; code in `~/dgemma-reads/` |
| [chord-coordination.md](chord-coordination.md) | Approved Chord scope, Python authority, persistent cognition and rollout (`--coordination` is `off` or `chord`) |
| [pi-operator-ui.md](pi-operator-ui.md) | Pi coding-agent UI with Loopy tools, dashboard and durable command receipts; headless backend ownership |
| [measurements/pi-sensor-modules-2026-10-11.md](measurements/pi-sensor-modules-2026-10-11.md) | Live native Pi sensor diagrams, motion bars, tracks and voice lanes; frame-matched read-only transport and UI validation |
| [perception-hud.md](perception-hud.md) | Frame-bound overlays, companion text, local FIBO, native-resolution export and calibration/replay checks |
| [measurements/camera-rulers-2026-10-18.md](measurements/camera-rulers-2026-10-18.md) | Five-label right/up-positive camera rulers, optional sound direction and protocol validation |
| [measurements/face-enrollment-2026-10-11.md](measurements/face-enrollment-2026-10-11.md) | Reviewed C920 reference gallery for Diwank, local cross-view checks and runtime enrollment |
| [measurements/celeris-face-calibration-2026-10-18.md](measurements/celeris-face-calibration-2026-10-18.md) | Named Celeris image requests, attended face calibration, a second enrollment and final-gallery limitations |
| [measurements/visual-dashboard-2026-10-11.md](measurements/visual-dashboard-2026-10-11.md) | 768x768 Live sensor dashboard, preserved native geometry, readable aliases, reconstructed replay and interpretation probes |
| [speech-diarization.md](speech-diarization.md) | Local streaming Nemotron, anonymous speaker intervals, overlap, HUD/text delivery and replay checks |
| [voice-recognition.md](voice-recognition.md) | Optional local persistent voice profiles, enrollment, abstention and validation limits |
| [testing-todo.md](testing-todo.md) | The single list of attended robot checks still to run |
| [handoffs/er-shadow-2026-09-24.md](handoffs/er-shadow-2026-09-24.md), [handoffs/wake-trial-2026-09-27.md](handoffs/wake-trial-2026-09-27.md) | The two runbooks still in use: the gate before `--er on`, and the Hey Loopy trial |
| [measurements/live-feed-2026-10-11.md](measurements/live-feed-2026-10-11.md) | Pi chat streaming for user/reply/thinking/system activity, medium video detail and native PNG; offline and managed rollout evidence |
| [measurements/speaker-timeout-controls-2026-10-11.md](measurements/speaker-timeout-controls-2026-10-11.md) | Speaker-clear timeout after wake, recovery to tucked sleep, and retaining controls on media faults |
| [measurements/cloud-failure-logging-2026-10-11.md](measurements/cloud-failure-logging-2026-10-11.md) | Redacted WebSocket close diagnostics, preserved originating faults, and actionable Pi system events |
| [measurements/compact-live-png-2026-10-11.md](measurements/compact-live-png-2026-10-11.md) | 768x432 compression-6 PNG policy, unchanged 1/0.5 FPS pacing, tests and measured sample size |
| [measurements/jpeg-live-trial-2026-10-11.md](measurements/jpeg-live-trial-2026-10-11.md) | JPEG quality-90 trial at 768x432, with original 1/0.5 FPS pacing and unchanged local capture |
| [measurements/gpt-6-luna-2026-10-11.md](measurements/gpt-6-luna-2026-10-11.md) | Matching GPT-6 Luna pricing card, verified ceilings and managed rollout; Background research Ready |
| [measurements/research-worker-settings-2026-10-18.md](measurements/research-worker-settings-2026-10-18.md) | GPT-6.1 Sol worker, independent effort/speed controls and verified tier-aware cost reservations |
| [measurements/wake-timing-2026-10-11.md](measurements/wake-timing-2026-10-11.md) | Preserve microphone source timing across receipt jitter; regression checks and user-confirmed live wake |
| [measurements/wake-acceptance-2026-10-11.md](measurements/wake-acceptance-2026-10-11.md) | Operator-accepted Hey Loopy default, truthful readiness states and loaded manifest |
| [measurements/behavior-shadow-cached-model-2026-10-11.md](measurements/behavior-shadow-cached-model-2026-10-11.md) | Existing cached Qwen loaded for text-only behavior Shadow; startup deadline and local probe evidence |
| [measurements/decisions-trial-2026-10-11.md](measurements/decisions-trial-2026-10-11.md) | Local read cancellation repair and matched Qwen/OpenAI Decisions behavior and face trials |

Update the note, then this table, if a verdict changes. Do not silently contradict these files in code. Retired notes, consults and handoffs are in git history (139f75a).

<p align="center">
  <a href="../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../docs/illustrations/small/second-thoughts-still.webp">
    <img src="../docs/illustrations/small/second-thoughts.webp" width="400" alt="A brass key turns into a teaspoon in a thought bubble. Loopy looks away, then does a double take.">
  </picture></a>
</p>
