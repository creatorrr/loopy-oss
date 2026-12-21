# Local behavior controller: approved implementation plan

Current Live body interface: [grounded-body-tools.md](grounded-body-tools.md).
Intentional held views outrank local head reactions; selected emotion and valence
style automatic reactions without replacing their transcript evidence.

Implement in an isolated checkout from 45827ee. The live provider owns speech
and deliberate requests. Local structured reads interpret observations; policy
selects authored performances; the existing Motion.run remains the sole writer.
No robot or live-model session is part of this implementation's offline checks.

```mermaid
flowchart LR
    Inputs[Transcript and optional matched image] --> Reads[One active local read plus latest pending]
    Reads --> Policy[Evidence and opportunity policy]
    Policy --> Performances[Scoped authored performances]
    Live[Live speech model] --> Deliberate[Deliberate tool requests]
    Deliberate --> Composer[Existing body composer and priority checks]
    Performances --> Composer
    Composer --> Writer[Motion.run - sole motor writer]
    Policy --> Context[Latest context at conversation idle]
    Context --> Live
    Live --> Audio[Existing speech playback]
    Policy --> Sounds[Optional scoped idle sounds]
    Sounds --> Audio
```

## Delivery rings

1. Typed catalog, immutable evidence and opportunity clocks; provisional text
   never changes semantic state. Monotonic deadlines, estimated audibility only.
2. Six authored performances, four-second manner stability, deterministic
   listening/gaze fallback; consolidate legacy automatic authors behind a gate.
3. Awake-only disposition and quiet autonomy; scoped sound ownership, common
   PCM admission, interruption and cancellation without dropping speech.
4. Observe-only face identity trial using ordered enrollment images and an
   exactly matched detector frame. Query images remain in RAM.

Local behavior cannot speak. Deliberate effects outrank accompaniment and quiet
activity. Recheck opportunity deadlines after braking, before actual start;
started performances retain their own completion lease. Inference has one active
request and one coalesced pending request. A pending completed user utterance
outranks assistant accompaniment and same-utterance provisional text, so provider
output cannot starve user reactions. New user utterances can supersede older ones.
Corrected/expired evidence is rejected,
while an appended transcript suffix alone does not invalidate a prefix result.
Behavior context is latest-only, scoped, expiring and delivered only when idle.

### Celeris conversation reads (2026-10-18)

The current attended trial is [conversation v6](behavior/calibration/celeris-conversation-v6/):
act floor .45, incoming addressed probability .65, and confirmed outgoing
origin is known. It adds surprise and acknowledgment motions and reserves
clearance during face following. Every incoming/outgoing delta is submitted,
with four requests in flight and 64 outstanding maximum; meaningful partials
may trigger a reaction. The local/OpenAI path retains coalescing. Ordered
transcript calibration is recorded in [stream v1](behavior/calibration/celeris-stream-v1/).
V6 gives outgoing speech a separate expression prompt, with examples for
unfinished prefixes, factual narration, warmth, assent and surprise. Incoming
instructions and the .45/.65 floors remain unchanged. Recorded outgoing cue
matches improved from 13/26 to 18/26; fresh synthetic matches improved 7/10 to
8/10. These are policy replays, with physical acceptance still separate.
The earlier v3 design/results below are historical; they did not establish
visible physical reactions.

Celeris behavior schema `celeris-conversation-v3` reads up to six confirmed
prior turns, each capped at 768 characters and at most 45 seconds old. The
snapshot is immutable for the in-flight read, excludes the current utterance,
and clears on sleep, interruption or scope change. Corrections replace old
versions; provisional and holding text never enters the history. History stays
in RAM and is not copied into behavior traces. The model must still determine
the addressee; an active session alone does not establish one.

The added `appreciation` act covers sincere compliments, thanks and friendly
acknowledgment. It uses the existing small `check_in` performance, with the
same repeat limits, motion ownership, admission and cancellation. Only user
evidence updates the temporary warmth value. Local/OpenAI question schemas
remain unchanged. Celeris retains the v2 floors (addressed probability 0.80,
act concentration 0.65), but the new schema has its own trial profile and cannot
reuse v1/v2 calibration as validation. See
[`calibration/celeris-conversation-v3/`](behavior/calibration/celeris-conversation-v3/).

Preserve 1600 ms audio reserve, 2500 ms cap, three-second GStreamer queues,
accepted attention tuning, single camera capture, and AtEase familiarity.
Extra onset delay defaults to zero; any experiment is once per utterance, capped
at 300 ms, never triggered by silence refills. Automatic laughs/sighs stay off.

Primary candidate, selected by the user on 2026-09-21: Qwen 3.8 35B-A3B
Distill Q6_K. Dense Q6 remains the comparison/fallback option. Candidate selection
does not clear the behavior coverage or physical gates. Reactive and initial identity reads use think=never. Confidence
is entropy concentration, not probability of correctness. Image contention must
be accepted before sharing an active accompaniment service.

## Acceptance

User decision, 2026-09-21: use development calibration, try it live together,
and tune or switch back from the user's observations. A fresh 100-case benchmark
is not a prerequisite for this prototype. `--behavior on --behavior-gate distill`
selects addressed probability >=.85 and act concentration >=.7; select
`--behavior-gate legacy` to restore the old combined concentration gate.
Existing stale-evidence, interruption, ownership and single-writer rules remain.

Shadow is available but not a mandatory extra trial before accompaniment.
Face identity is a separate trial and cannot change familiarity or greetings.
Optional offline evaluation target: at least 100 held-out text situations, with >=95% appropriate fired cues AND
>=70% timely coverage of annotated eligible opportunities; no expired execution.
Report abstention, confident errors, correct-on-time, cold/warm p50/p95, model
memory and image contention. Face pilot: three consenting enrolled people,
held-out views and strangers, crossings/reentry/background/ref-order probes;
false-known and coverage separately. Five-second settling is a target.

## Review decisions incorporated

Muse and Claude source reviews identified legacy auto-author bypasses, PRIMARY
impersonation, sound frames borrowing a speech lease, stale context delivery,
frame/detection mismatch, and deadlines expiring during braking. Fix these at
existing boundaries rather than introduce another motor or audio scheduler.
Shadow is the shipped startup default; the user can opt into calibrated live trials now.
Multi-day mood, automatic enrollment, arbitrary motor paths, acoustic laughter
recognition, and deployment remain deferred.

## Implementation and commands

`loopy_behavior.py` contains the immutable evidence/interpretation/opportunity
contracts, catalog, bounded read broker and behavior policy. `reachy_runtime`
now distinguishes local behavior and SOUND from PRIMARY SPEECH. The existing
motion composer still owns all motor output. `loopy_identity.py` is observe-only.

A direct `loopy_app.py` run defaults to `--behavior shadow`; the managed `loopy`
command runs with behavior off. Explicit deployment choices (run only during an attended
hardware session):

```sh
# Start the local service separately; do not start a second API over one model.
./research/structured-reads/run_service.sh distill
# Existing app startup/wake/stand-down procedures still apply.
uv run loopy_app.py --run --behavior shadow --behavior-trace /tmp/loopy-shadow.jsonl
uv run loopy_app.py --run --behavior on --behavior-disposition
# Quiet autonomy and sounds require separate opt-ins:
uv run loopy_app.py --run --behavior on --behavior-disposition --behavior-autonomy --sounds
```

Missing Qwen means abstention, with existing deterministic listening/gaze.
Shadow does not change motion or disposition in the body. It is inference load,
not an offline mode. `--behavior off` closes that path entirely.

`--behavior-vision` includes a current frozen JPEG with transcript evidence;
images stay in RAM. Active behavior plus local image reads requires
`--allow-image-contention`. Local identity plus behavior reads also constitutes
an explicit contention experiment. `--no-camera` prevents provider video but
can still allow opted-in local behavior images through the same camera owner.

`--onset-delay-ms 0` is the default. Values 1–300 are experimental and apply only
once per explicit provider utterance. Existing reserve/cap/queues are unchanged.
Sound permissions are independent of speech; scoped sounds start in conversation
idle and cancel permanently when speech returns. Already admitted speaker audio
cannot be selectively unsent. Scope interruption retains the existing full flush.
Sound tool receipts mean queued, not audible. No automatic laugh/sigh clips.

The seven catalogued local performances are the six initial reactions plus the
existing mutually invited play sequence, now admitted by this controller.
Normal manner changes have a four-second hold; urgent distress/corrections may
change immediately. The authored primitive carries the actual curve. Phase
metadata bounds prepare/action/hold; release uses the existing composer.
Local head performances yield to user listening and deliberate work. Antenna
perks can accompany listening. Semantic agreement/disagreement alone does not
produce an automatic nod/shake in this first policy.

## Evaluation

```sh
uv run python tools/evaluation/loopy_behavior_eval.py --oracle --output /tmp/policy.json
# With exactly one selected local model running:
uv run python tools/evaluation/loopy_behavior_eval.py --model distill6 --cadence .4 --output /tmp/distill6.json
# Stop the owned service, then repeat with q6. The script verifies actual
# backend identity instead of trusting the requested model name.
uv run pytest -q
uv run python tools/evaluation/simulate_robust_runtime.py
uv run python tools/evaluation/simulate_robust_runtime.py --behavior --output /tmp/rehearsal.json
uv run python tools/diagnostics/loopy_image_protocol_probe.py --model distill6 --output /tmp/images.json
```

24 development cases and 115 held-out cases are separate. Do not tune prompts on
held-out results. Reports keep confident classification errors separate from
inappropriate fired policy proposals. Oracle replay proves deterministic policy
rules only. The model report measures proposals, not visible gesture acceptance.
A real integration trace differentiates proposed, accepted, authored-path start,
SDK call returned, expired-before-start and release-started. No software event
claims measured physical movement. Receipt and audibility are estimates; no
word alignment is claimed. Trace retention reports dropped metadata explicitly.

Cold/warm/burst results retain unavailability, not just successful latencies.
Burst probes run after the steady evaluation so abandoned requests cannot
contaminate its entire queue. The server bounds simultaneous reads at four;
timeout cannot cancel a GPU forward already executing, so overload rejects
instead of growing an unbounded queue. Distill is now the candidate default;
shadow remains the application default until actual-task and attended acceptance.

The reader now defaults to `n_probs=64`, incorporating the separate MoE generic
benchmark optimization. `/healthz` reports that setting. Pre-optimization
reports explicitly retain 512; compare identical schemas and deadlines before
inferring a gain for this application. `distill6` adds the user-supplied Qwen 3.8
35B-A3B Distill Q6_K and its own projector to both runners. The image probe uses
colored cards only, including reordered references and simultaneous text/image
calls. It tests the wire path and contention, not face recognition.

## Face recognition pilot

Keep enrollment outside every Git checkout. Manifest example:

```json
[{"person":"person-a","id":"a-front","path":"a-front.jpg"},
 {"person":"person-a","id":"a-profile","path":"a-profile.jpg"},
 {"person":"person-b","id":"b-front","path":"b-front.jpg"}]
```

Use three enrolled people with multiple views and held-out views/strangers.
Include clothing/background changes, profiles, blur, crossings, reentry and
shuffled reference order. This is identity comparison, not training. `unknown`
is a clearly different person; `unclear` is insufficient evidence. Never infer
who is speaking, and never authorize access from this trial.

```sh
uv run loopy_app.py --run --behavior off --identity-gallery /private/gallery.json \
  --identity-trace /tmp/identity-metadata.jsonl
```

The sole camera reader feeds FaceTracker. `get_snapshot(detected=True)` carries
sequence + receipt time + a read-only frame. `crop(snapshot, observation, index)`
rejects a mismatch. A separate spatial track version rejects late identity after
ambiguity, crossings, absence, sleep or lifecycle change. Brief misses preserve
the association provisionally. Identity never changes AtEase or greetings.

For matched sequential model comparisons, feed labeled crops from that capture
owner into `tools/diagnostics/loopy_identity_compare.py` over stdin. Its JSON-line protocol
is documented in the script; all query JPEGs remain in a bounded RAM batch while
the operator switches models. Reports contain only labels, conditions, gallery
version, timing and cache counts. Enrollment images are the only persistent
images. Queries are never written by these tools. `QUERY` is a reserved image ID.
The API accepts up to 16 ordered identified images and retains old `image` calls.
Real multi-person accuracy and the five-second settling target remain pilot gates.
