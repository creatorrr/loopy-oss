# Architecture and source map

Loopy runs from an editable checkout. Python owns devices, immediate admission,
lifecycle, and the sole 50 Hz motor writer. The Node coordinator owns durable
cognition, memory and bounded research workers. Its Pi extension is the operator UI.

| Python package | Responsibility |
| --- | --- |
| runtime | Composition, settings, host, manager and recovery |
| contracts | Immutable observations, activities, embodiment and situation |
| motion | Geometry, trajectories, expression and the sole motor writer |
| devices | SDK media, audio ingress/playback and health |
| perception | Tracking, identity, diarization and dashboard |
| behavior | Local interpretation and wake policy |
| providers | GPT-Live, Gemini Live, Duplex, Robotics ER and inference adapters |
| coordination | Python/Node process and protocol boundary |
| operator | Commands and private control socket |
| recording | Session capture and timestamp instrumentation |
| prompts, sound | Character text and audio expression |

Start with `runtime/app.py` for composition, `runtime/host.py` for ownership,
`motion/motion.py` for motor writes, and `providers/gpt_live.py` for Play.
The latter shares session and playback machinery with `providers/gemini_runtime.py`.
The coordinator groups protocol, memory, cognition and operator code under its source tree.

`providers/gpt_tools.py` advertises the host's available functions to GPT-6.2
Astra through GPT-Live Responses delegation. Only a completed function call
bound to the current speaker turn can authorize an action. The host checks
arguments, scope and duplicate calls before dispatch. Captions supply context
and timing. The legacy grammar in `providers/gpt_intent.py` is offline only.
`motion/dialogue.py` gives Gemma short conversational cues. The
writer records starts and outcomes in `motion/movement_events.py`. The host
passes these to the current provider outside the motor loop. GPT receives
silent context updates for meaningful motion, the current target, notebook
changes and memory receipts. Only the active session may act on a result.

With the installed Gemma v62 checkpoint, Play uses the playful speech
setting. `motion/body_policy.py` keeps a spoken gesture interruptible
across punctuation in the same reply. `motion/speech_motion.py` gives
compatible nods, shakes, questions, pleased reactions and bows a clearer
shape. The controller checks the original first, then the variation. Each
gets independent servo history. Cached geometric lookups last one proposal.
If a selected expression lacks clearance, the controller trades some upward
pitch for roll and fits the constrained parts of the path. The antenna
targets stay intact. A starting pose close to the rim first releases a
lingering dip or lean during idle gaze.
When Gemma returns silence, two local cues can perform a change of speaker
or a self-correction from audible words. A quotation leaves Gemma's semantic
speech mark free. Every path still goes through the single motion writer.
The [interaction study](../research/body-gym/body_gym/interaction/sequence/README.md)
separates this small Play change from the experimental learned controllers.

In Playful, a direct request for an emotional reading binds to one audible
reply. The local controller can choose joy, sadness, surprise or a neutral
reading even when the words of the line stay identical. This works without
the optional learned director. A new speaker or a cut can still interrupt
the gesture. Incidental body plans wait while the beat is active.
Compare `body_controller.speech_decisions` with `movement_events.recent`
and the robot measurements to distinguish selection, output and motion.

[Stage C](../research/body-gym/body_gym/interaction/acting/README.md)
adds two independently selectable local models. The speech director uses
features from the existing Gemma speech pass to choose how to deliver a
line. After a quotation it can wait for Loopy's own stance in the next
audible clause. A result requested during the final word can arrive up to
120 ms after natural playback ends. A cut, newer turn, changed words, hold
or competing owner cancels it. The camera model scores recent face angles
and size changes on fresh exposures. The tracker still sets direction,
tilt, lean and return. Both feed the existing motion writer. Clearing both
file paths restores Playful and the usual tracking reflexes.

Play’s spoken character and capability descriptions live in `prompts/play.py`.
The Chord worker uses Astra for web research and memory consolidation.
The local notebook persists across sessions. `providers/memstore.py` is a
separate, explicit MCP connection in the Python app. Each conversation owns
its personal thread. A workspace check-in uses a separate service credential.
`providers/rollups.py` resolves spoken topics and builds single-use proposals.
The provider checks scope, the next utterance, expiry and delivery of the
proposal before a change. It re-reads the subscription before submitting it.
New speech withdraws an outstanding read. A write with an uncertain result
is never retried automatically.

On the Mac, `perception/reading.py` runs Vision on request, off the motor
and audio loops, using the existing pre-WebRTC image. It opens no camera.
Only the current turn can receive the result. Retrieved notes, rollups and
camera text reach GPT-Live as evidence and cannot directly invoke actions.

In Play a `find_object` call assigns the head to Robotics ER. ER sees the
same camera image and aspect ratio as the local tracker. A proposed point
needs the original tagged frame. A missing frame, a conflicting label or
an incompatible color cannot start a track. Once the tracker has a live
point it follows through the same motion writer. Face pursuit and mirrored
tilts resume when the head is free. Explicit movement requests can preempt
a search or track.

Programmer feedback is a separate SQLite object kind. An explicit request
uses the coordinator's request ledger. Optional feedback during a quiet
reflection commits with that notebook revision. The coordinator stores
the parsed fields separately so raw reflection output cannot carry a
private note into the task list. Forgetting the source also removes its
dependent notes. `loopy feedback` opens the local database read-only.

Provider and behavior outputs pass through local admission; they never gain
independent motor authority. Keep worker environments separate from the SDK.

Research proposals are not implementation evidence. Consult `research/README.md`
and the dated measurements for decisions, limitations and outstanding acceptance.
