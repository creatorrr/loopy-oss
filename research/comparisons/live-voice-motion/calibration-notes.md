# Rapid acoustic conversation calibration — 2026-09-20

Experimental, not promoted to the skill as a validated full procedure yet.
User asked to preserve scripts/learnings once the complete loop works well.
Script: `scripts/calibrate_live_voice.py`; exact prompts: `rapid-script.md`.

The user confirmed TV quiet and computer mic/speakers in range. Current routing
was RDPSource/RDPSink at 100%; device settings were preserved. Windows local
System.Speech generated the computer prompts, at per-synthesizer volume 70.
Robot volume 100. Normal comparison media and single motion owner were reused;
the automatic script includes the same nod as the human script. Both selected
providers ran; no room/model audio or transcript text was stored or sent to an
additional service. In-memory original output PCM supplied the reference.

## Evidence

- GPT calibration 1: all prompts ran, but the harness advanced too quickly after
  fillers/search and incorrectly used generated-PCM arrival to classify acoustic
  overlap. Treat its results as inconclusive; no model-quality comparison.
- Gemini calibration 1: nod queued, nod/count request recognized in transcript,
  all count tokens present; search grounding observed. Acoustic correlations
  were insufficient (at most about 0.37). The initial 0–2 s alignment window
  began at model receive time, before the existing playback buffer. Thus these
  correlations do not demonstrate missing speaker output. Digit-vs-word
  normalization of parcel codes also needed fixing. Do not call those boolean
  checks proven semantic failures.
- GPT calibration 2: count transcript complete; both old/new parcel codes found.
  Acoustic count correlation 0.930, search-reply correlation 0.963. Count has
  candidate weak windows up to 100 ms; search reply 20 ms. Capture clipped in
  both, so these are envelope observations, not a clean intelligibility verdict
  or proof of speaker dropouts. Correction reply correlation 0.570 is inconclusive.
  Final phrase partly recognized; its acoustic window overlaps the computer
  prompt and cannot certify full delivery. No nod request was recognized by the
  simple transcript keyword check in this pass; no nod was queued.

All three scripts completed and their sessions closed. Occasional SDK signaling
errors occurred during teardown after model closure; no new robot recovery was
attempted. A fresh human GPT/Marin round follows, without computer prompts/capture.

## Lessons and remaining work

1. Generation, queue admission, and audible output are different timestamps.
   The repeat found acoustic onset about 2.28–2.4 s after the reference's received
   sample position. A 0–2 s window from receive time missed it. The experimental
   runner now searches two bounded windows spanning 0–4 s, justified by the
   existing 2.5 s queue cap and downstream transport. It never time-warps source
   audio or removes internal pauses. Prefer exact admission-time mapping later.
2. Preserve a quiet baseline before greeting; exclude computer prompts from it.
   Use measured acoustic alignment to detect overlap, not packet receipt time.
3. Wait for reply speech and quiet, cleared pending speech/delegation, provider
   IDLE, and a minimum post-prompt/backend-result interval. A search filler is
   not the final answer. Current waits are conservative heuristics, not proof
   of a complete semantic answer; bounded timeouts must remain visible.
4. Match digits and spoken number words; transcript check failure is not always
   semantic failure. Interruptions and source selection need explicit labels.
5. Retain clipping and inconclusive cases. Improve physical microphone gain or
   placement before declaring the complete acoustic procedure reliable. Coordinate
   changes and preserve settings within paired trials. Do not silently attenuate
   already-clipped PCM and claim the clipping is repaired.
6. The GPT transcript-triggered destructive flush was removed and 27 offline
   comparison tests passed, including delayed transcript/newer audio preservation.
   This is not yet a user listening verdict that the earlier cutoff is fixed.
7. Keep all data in memory; record numerical evidence and exact source hashes.
   The first repeat's alignment coordinates were shifted into a common-window
   timeline but `captured_seconds` remained local. Code now leaves helper-relative
   coordinates intact and records the chosen capture-window origin explicitly.
   Old raw logs are preserved; their acoustic correlations/weak durations are
   unaffected by that metadata correction.

Future skill promotion requires a repeatable capture with understood clipping,
complete script selection, both-provider checks, and clear failure/cleanup tests.
The wrapper remains experimental until then.

## First human rapid round

GPT/Marin completed its 240-second round normally. User: nod too subtle or did
not happen; barge-in not smooth, continued talking while hearing the user's
speech; otherwise fairly natural. The log contains no queued motion request,
one completed hosted search, zero playback interruptions, zero counted speech
rebuffers/drops/SDK overruns and maximum admitted playback lead 1896 ms. No nod
tool was executed, so this is not evidence that a commanded nod was too small.
Delegation/request handling needs tracing. Buffered speech plausibly contributes
to talk-over, but acoustic stop latency was not measured in this human round.
Recall, search correctness and absence of cutoffs were not separately accepted.
Raw metadata and feedback are in `research/measurements/rapid-acoustic-2026-09-20/`.

The shared checkout changed during the round: audio revocation was consolidated
into `AudioBridge`, and the comparison `StudyAudio` now inherits it directly.
Motion/body changes were already present at GPT startup. These are observed
source-hash differences, not a causal attribution for the reported behavior.
98 app/comparison tests passed before launching the subsequent Gemini human
round. Preserve per-run source hashes; these rounds are exploratory rather than
a strict unchanged-code pair. No edits were made to the other agent's body or
audio work to conduct this comparison.

## Second human rapid round and provisional comparison

User: Gemini barge-in slightly more natural; it said it was queueing a nod but
movement uncertain; slightly less natural and polished than GPT-Live. The Gemini
adapter recorded a nod request at 29.356 s, three explicit interruption events
and search grounding. This proves receipt of the motion-tool request, not
physical execution. In particular, the wrapper currently logs `motion_queued`
without preserving the return value from `Motion.submit`; fix that evidence gap
before treating it as a confirmed executor acknowledgment.

Provisional preference for these configurations: GPT/Marin for conversational
polish; Gemini/Laomedeia for somewhat smoother interruption. Nod visibility is
unaccepted in both rapid human rounds. The earlier September 20 nod acceptance
still belongs to its earlier run; it does not establish this run's completion.
No overall architecture winner or integrated-vision verdict follows.

After the user's report, the Gemini round was ended through normal cleanup.
At 2026-09-20 14:20:31 SGT: app lock free, no managed app, expected hardware
identity, daemon ready with no backend error, volume 100, motors enabled.
No new session started. Preserve both human metadata/feedback files under
`research/measurements/rapid-acoustic-2026-09-20/`.
# Marin human round 2 adjustments — 2026-09-20

User requested a more visible nod and slightly more sensitive interruption.
Explicit nods now keep their bounded 12-degree amplitude outside familiarity
scaling. The study prompt adds an early-yield interruption policy, sparse
backchannels, and concrete movement-delegation triggers, following the official
[GPT-Live prompt structure](https://developers.openai.com/api/docs/guides/live-prompting).
This is model behavior tuning, not a new acoustic VAD threshold. The 1600 ms
reserve and 2.5 s admission cap remain; already-buffered audio can still delay
audible yielding. Delayed transcript fragments must never flush newer speech.
The runner now preserves controller refusals instead of reporting them queued.
Round 2 requires a new user listening/movement verdict.
