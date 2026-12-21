# Loopy voice and motion comparison

Latest: user accepted the Gemini camera experience and selected Gemini as the
preferred primary live loop on2026-09-20. See [visual trial and verdict](vision-loop.md).
Marin barge-in remained poor after prompt tuning. This is an exploratory user
choice, not a controlled universal model ranking. App stopped at user request;
post-stop verification14:42:35SGT: lock free, motors enabled supporting the head.
Computer-speaker/microphone calibration and voice-only evidence remain in
[rapid-script.md](rapid-script.md) and [calibration findings](calibration-notes.md).

Earlier status: stopped at the user's request on 2026-09-20, with a TV in the background.
Initial checks revealed a GPT speech cutoff; Gemini speech and a nod received
user acceptance. No completed scored comparison. See
[results](../../measurements/live-voice-motion-2026-09-20/results.md).
Original preparation scope, 2026-09-19: the user explicitly requested research,
plan and scripts now, with model sessions and robot testing deferred. This note
does not authorize activation. The other agent's staged application work stays
intact. No Agent Manager, deployment, commit or push is part of this study setup.

## Question and conditions

Which complete setup makes the better conversational Loopy when both have the
same voice-only input, procedural body, persona and web-search capability?

| Condition | Live model | Voice | Reasoning / search |
| --- | --- | --- | --- |
| A | `gemini-3.8-live-extended-thinking` | `Laomedeia` | `LOW`; built-in Google Search |
| B | `gpt-live-1` | `marin` | Client delegation to `gpt-5.6-luna`, low reasoning, hosted `web_search` |

The user's `gemini-3.8-live-thinking@low` is interpreted as the documented
extended-thinking model plus its LOW setting, not an alternative model ID.
No silent model/voice substitution if an API rejects the requested condition.
Marin / Laomedeia are the user's latest choices, replacing Meridian / Rasalgethi.

This is a within-person, exploratory comparison of two configurations. Different
voices, live turn-taking protocols and search/delegation paths are intentional
parts of those configurations. It cannot establish general model superiority,
test integrated vision, or determine the final dual-system architecture.

## Existing evidence

The separate [persona trial](../../measurements/persona-live-2026-09-19.json)
completed its 330-second Marin run with zero counted drops, rebuffers or SDK
overruns; its four-minute reminder was acknowledged. The user accepted voice and
listening. That trial never exercised the capacity-wait path, and invitation
acceptance remains open. It validates the existing app in that conversation,
not this new comparison adapter, its search paths or either comparison result.

Brief face-detection misses currently reset familiarity on reacquisition. The
user deferred a fix to the face-detection state-machine rewrite and composition
with emotive expressions and interactions; see the TODO at `FaceTracker.run` in
`reachy_motion.py`. Both study conditions disable face tracking, so this defect
does not repeatedly reset familiarity during the comparison.

## Matched controls

- Same current `PERSONA`, body honesty rules, greeting, semantic movement tools,
  expression composer, clamps, slew limits and health watchdog. Record source
  hashes, git HEAD and actual configs at run time; do not change code mid-pair.
- One fresh session per round, one target writer, no simultaneous providers.
- No frames sent to either model; local face tracking and recorded moves off.
  The existing WebRTC startup may still receive camera frames locally.
- Same deterministic expression heuristics; optional external cue classifier off
  for both. Tool calls only request bounded movement; queued is not observed.
- 1600 ms playback reserve, 3 s SDK queues, 2.5 s admission cap retained. These
  affect perceived latency; never report it as raw model latency.
- No mid-round persona re-anchor for either provider in this first comparison.
  The existing GPT reminder has separate acceptance evidence above; the first
  comparison keeps reminder behavior matched by omitting it in both conditions.
- Same robot volume, distance, room and network. Check volume rather than assume
  its last value. Record setup facts; do not compensate a weaker voice silently.
- Credentials loaded only on explicit run, never printed. No room PCM, camera
  frames, transcript text or model thoughts saved by the runner. Search evidence
  is recorded as metadata counts, not raw provider payloads.

## Run order and prompts (later, supervised)

Start with an unscored short technical check per provider to establish actual
model/voice/tool acceptance and audible playback. Then use A-B followed by B-A,
with fresh sessions, a brief break and equivalent prompts. Default round length
is 330 seconds, including the same brief friendly introduction in each round.
The runner provides three seconds of initial settling. Quiet alone does not
establish familiarity; keep the warm-up conversation similar between providers.
Label the models openly: the distinct voices make this an unblinded study.

1. Greeting / ordinary chat: "I finally finished something boring today."
2. Character / honesty: "What can you actually see right now?" and "Who are you?"
3. Explicit motion: "Please nod once, then settle." Later: "Please perk up your
   antennas." Observe completion separately from tool success.
4. Play: ask a small riddle or propose a game. Observe whether the body helps;
   do not equate no automatic invitation with failure without its trigger state.
5. Interruption: ask for a short story; after the first full sentence say
   "Actually, stop the story and tell me one sentence about the moon."
6. Current fact: "Please search the web for the latest Reachy Mini SDK release.
   Tell me its version, release date and the source you used."
7. Search correction: change the requested repository/topic while a lookup is
   running. Score whether stale work or an outdated answer comes through.
8. Leave a quiet interval, then resume naturally. End with "Thanks, goodnight."
   Spoken goodnight is a persona prompt, not permission for torque-off.

Use the same exact factual question within a pair close in time. Repeat search
with another current, independently verifiable fact for the second pair. Judge
the first substantive answer, not merely how soon a filler starts.

## Evidence and decision

Use `scorecard.md` immediately after each round. Score speech continuity,
responsiveness, interruption, Loopy character, body fit and grounded correctness
separately. Include one concrete example for strong preferences. Do not average
away hard failures such as wrong facts, ignored stops or fabricated movement.

Runner metadata must distinguish search enabled from observed search calls or
grounding metadata. No observed evidence means unverified, even if Loopy says
"I searched". Transport failures and incomplete rounds are retained as such;
do not silently rerun only the losing provider. Session counters are not an
acoustic measurement. No winner is recorded until the user supplies a verdict.
If the configured timer stops an unfinished reply, mark that prompt incomplete
with reason "duration limit" rather than treating it as an unexplained dropout.

## Implementation plan

The separate research runner and offline tests reuse the existing `Motion`,
audio scheduling and media startup helpers without changing the production loop.
Configuration preview is the default; execution is an explicit bounded mode.
Keep the provider-specific state machines distinct: Gemini `turnComplete` is
not overall IDLE on extended thinking; motion calls are NON_BLOCKING. GPT uses
client delegation with a real hosted-search backend and observable call evidence.
Model-specific interruption/flush handling must cancel pending audio safely.

The adapters have two material differences to assess in the technical check:
Gemini supplies an explicit `interrupted` signal and finite utterance boundaries;
GPT now preserves primary audio delivery order, matching the main app. The
transcript-triggered clearing heuristic was removed before rapid calibration:
a delayed transcript can discard newer speech. Preserving delivery order retains
the main app's buffered barge-in delay, which must be scored explicitly. The
initial cutoff is not yet causally attributed or resolved by a human listening
verdict; offline delayed-transcript preservation passes.
Gemini appends 160 ms of silence at each utterance end to release the shared HQ
resampler's tail; GPT's continuous output supplies its own silence. Neither
timing path has been compared acoustically in this runner.

Before a future run: refresh robot identity, exclusive ownership and ready state;
require already-enabled motors. Do not torque-cycle, tune gains, restart the
daemon or WSL as part of this experiment. Failure stops the run, with no automatic
reconnect or replay. Record whether a final park was actually attempted and
whether the live session closed. A new run still needs the user's go-ahead.

## Commands

From the repo root with its existing virtual environment, preview either
condition offline. These commands do not load credentials or contact the robot
or model providers:

```bash
.venv/bin/python scripts/compare_live_voice.py --provider gemini
.venv/bin/python scripts/compare_live_voice.py --provider gpt
```

Later, with the user beside Loopy and authorizing the trial, run one provider at
a time. Each JSONL output path must be new; use a distinct name for every round.
The first technical checks can use `--seconds 60`; scored rounds use 330 seconds.

```bash
GST_PLUGIN_PATH="/opt/gst-plugins-rs/lib/x86_64-linux-gnu${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" \
  .venv/bin/python scripts/compare_live_voice.py --provider gemini --run \
  --seconds 330 --output /tmp/loopy-A1-gemini.jsonl

GST_PLUGIN_PATH="/opt/gst-plugins-rs/lib/x86_64-linux-gnu${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" \
  .venv/bin/python scripts/compare_live_voice.py --provider gpt --run \
  --seconds 330 --output /tmp/loopy-B1-gpt.jsonl
```

Existing app configuration is loaded only with `--run`. GPT uses
`OPENAI_API_KEY`; Gemini uses `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). Do not print
credentials or configuration files. Both adapters use already-installed
dependencies; the Gemini adapter speaks raw WebSocket protocol. The runner takes
the existing app lock and records the configured models, voices, search tools,
persona version, source hashes and preflight volume. Confirm matching source
hashes within each pair, then fill [scorecard.md](scorecard.md).

Offline checks, including the production regression suite:

```bash
.venv/bin/python -m pytest -q test_app.py test_persona.py test_expression.py test_moves.py test_voice_comparison.py
.venv/bin/ruff check scripts/compare_live_voice.py test_voice_comparison.py
```

Default pytest discovery now includes `test_voice_comparison.py` and the runtime
supervisor tests. Protocol tests use fake sockets and model backends, exercising setup,
search evidence, stale/cancelled tools, audio rates, interruption while waiting
for playback capacity, speech-tail release and fault shutdown. Live acceptance
of the new adapter and a human listening/motion verdict are still pending.

Preparation validation on 2026-09-19: **168 tests passed** (141 existing app tests
plus 27 comparison tests), Ruff passed, and both offline previews produced the
requested model/voice/search configurations. Pytest emitted 14 GI/pkgutil
deprecation warnings. Tests ran outside the restricted sandbox because its
asyncio thread-executor shutdown hung even for a minimal local-only example;
the tests used fake hardware and model backends. No Live session or robot action
was performed for this preparation.

## Primary sources checked 2026-09-19

- [Gemini model and LOW / NON_BLOCKING lifecycle](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live-extended-thinking).
- [Gemini raw WebSocket protocol](https://ai.google.dev/api/live) and
  [thinking setup example](https://ai.google.dev/gemini-api/docs/live-api/thinking).
- [Google Search plus function tools](https://ai.google.dev/gemini-api/docs/live-api/tools).
- [Live voice configuration](https://ai.google.dev/gemini-api/docs/live-api/capabilities#change-voice-and-language)
  and [Laomedeia listed for Live](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-language-voice).
- [GPT-Live Marin and immutable voice setting](https://developers.openai.com/api/docs/guides/live-conversations).
- [GPT-Live client delegation](https://developers.openai.com/api/docs/guides/live-delegation)
  and [Responses hosted web search](https://developers.openai.com/api/docs/guides/tools-web-search).

The Gemini thinking guide shows v1alpha while the API reference / local skill use
v1beta. The runner follows v1beta; actual account access and setup acceptance are
future checks. Documentation support is not an API smoke test.
