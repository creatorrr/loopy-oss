# Gemini Live false "system error" after robot_motion — offline probe, 2026-09-27

## The bug

The app runs `gemini-3.8-live-extended-thinking` with LOW thinking and NON_BLOCKING
function tools. Every `robot_motion` call got a normal response ("Queued nod."), and the
nod happened on the robot. The next turn still took about 23k extra TEXT prompt tokens
(about 14k became about 37k) and 3.6 to 7.5k thought tokens. It then said "a system error
occurred" or "trouble nodding", or it leaked narration such as "This update is noted
internally". Users heard a long pause followed by a false error.

## Method

- Probe: `research/feasibility/probes/live_tool_followup.py`, first written on
  `claude/loopy-experiments-research-pjno9s` and extended here.
- Each trial:
  - opens a fresh Live session with the setup recorded in
    `~/loopy-data/sessions/20260927T120157Z-retest-fixes`: system prompt, tools, LOW
    thinking, VAD and the capability notice;
  - optionally streams the last 24 recorded camera frames at 1 fps;
  - sends the text "Please nod once.";
  - answers `robot_motion` with one response variant;
  - records every later turn until `interactionStatus` is IDLE.
- No robot, microphone or app was involved; everything was offline against the cloud.
- `SETUPS` change the recorded prompt by exact, whitespace-tolerant text surgery.
- The `source` setup recomposes the prompt from this checkout's `loopy_prompt`. With
  unchanged sources it matches the recorded setup exactly, byte for byte, tools included.
  That is how the fix was verified.
- Unless stated otherwise: 3 trials per condition, concurrency 3 to 6, no frames.
- Response variants:
  - `current` is the real app result `{result: "Queued nod.", status: queued, physical_completion: unconfirmed}`;
  - `nodded` is `{result: "Nodded."}`;
  - `unavailable` is `{result: "Motion is unavailable. Nothing queued."}`, a genuine failure.
- Counts come from `after_tool_text`, the transcript spoken after the tool response. I
  re-read by hand every row where a failure word was present or missing.
- Data folders are under `~/loopy-data/probes/`, one per run, each with `results.jsonl`
  and `summary.md`.

## Results

"False failure" means the model told the user that a successful nod failed.

| round | setup (response) | false failure | notes |
|---|---|---|---|
| 1 | app, five response wordings × frames on/off (30) | **30/30** | every trial "a system error occurred"; the round-1 table undercounts because of timeouts |
| 2 | app (`nodded`) | 3/3 | |
| 2 | no googleSearch | 3/3 | |
| 2 | response `scheduling: SILENT` | 3/3 | |
| 2 | minimal one-line prompt, robot_motion only | 0/3 | "I have nodded for you!" |
| 2 | plain `gemini-3.8-live`, app prompt | 0/3 | no inflation |
| 3 | app without capability notice | 3/3 | |
| 3 | app prompt, robot_motion the only tool | 3/3 | |
| 3 | minimal + notice | 0/3 | |
| 3 | app without RUNTIME CAPABILITIES | 3/3 | |
| 4 | body-and-tools + runtime sections only (lines 415–455, 505+) | 3/3 | |
| 4 | drop body-and-tools / drop sound / persona first half / second half | 3/3 each | every half still holds a silence rule |
| 5 | minimal padded with 34k chars of neutral text | **0/3** | inflation and ~4.3k thoughts anyway |
| 5 | minimal + voice-rules movement block (`texts.py`) | 3/3 | |
| 5 | minimal + `_TRUTH` block (`body.py`) | 3/3 | |
| 5 | minimal + "A successful movement-tool request needs no spoken acknowledgement: perform the gesture silently. Never announce movement preparation, progress, queue status or completion." | 3/3 | |
| 5 | minimal + "After a movement tool result, say nothing." | **3/3** | the smallest trigger; never mentions errors |
| 5 | minimal + no-claim rules without silence ("never say a movement happened until the tool result says so…") | **0/3** | |
| 5 | app with the two silence sentences removed | **0/3** | "There you go." / "All done." |
| 5 | app with all movement rules removed | 0/3 | |
| 6 | minimal + "Never announce movement preparation, progress, queue status or completion." | 2/2 | the third trial spoke the tool markup aloud instead of calling it |
| 6 | minimal, 34k chars of padding in a user turn instead of the system prompt | 0/3 | same inflation as padding the system prompt |
| 6 | app, silence sentences removed (`current`) | 0/3 | "Queued that for you." / "There you go." |
| 6 | app, first rewrite (`current`) | 0/3 | one "Done." |
| 7 | app, fix B (`current`) | 0/6 | |
| verify | `source` with fix B, `current`, frames on 6 / off 6 | **0/12**, tool called 12/12 | |
| verify | `source` with fix B, `unavailable`, frames on 3 / off 3 | reports failure **6/6** | "I can't nod right now. Motion isn't available." |
| verify | `source` with fix C (committed), `current`, frames on 6 / off 6 | **0/12**, tool called 12/12 | |
| verify | `source` with fix C (committed), `unavailable` | reports failure **3/3** | "My motion seems to be unavailable right now. I couldn't nod." |

Latency is the median time from sending the tool response to the IDLE turn:

| condition | seconds |
|---|---|
| app before the fix (round 1 `current`) | 6.7 |
| app before the fix (round 2 `nodded`) | 6.1 |
| fix B | 4.3 |
| fix C | 3.6 |
| minimal prompt | 2.9 |
| padded minimal prompt | 3.2 |

## Root cause

### Trigger

Any prompt rule that forbids speaking after a successful movement result causes the
failure. Examples:

- "perform the gesture silently";
- "needs no spoken acknowledgement";
- "A successful queue acknowledgement is internal: I do the gesture silently";
- "Never announce … completion";
- even a bare "After a movement tool result, say nothing."

With a rule like that, the extended-thinking model answers the tool result with a
near-verbatim "(I'm sorry,) a system error occurred". It sometimes first leaks
reasoning-stage narration:

- "This update is noted internally";
- "The thinker update only contains process info";
- "The user requested a silent motion nod acknowledgement according to th…".

The same rules plus a one-line prompt reproduce it. Removing only the silence clauses from
the full app prompt removes it. The plain `gemini-3.8-live` model, which has no reasoning
stage, handles the same prompt without inventing an error.

### Where the trigger lives

Both copies of the rule are in the source:

- `loopy_prompt/texts.py` `LIVE_VOICE_RULES`: "A successful movement-tool request needs no
  spoken acknowledgement: perform the gesture silently. Never announce movement
  preparation, progress, queue status or completion."
- `loopy_prompt/body.py` `_TRUTH`: "A successful queue acknowledgement is internal: I do the
  gesture silently, without announcing that I am preparing, starting or completing it."

Both arrived in b427d60 (2026-09-20) as an untested fix for spoken movement narration (see
`gemini-attention-live-2026-09-20.md`, section 4). Round 4 failed in every half because each
half kept at least one copy. The 3434260 mitigation says "not a system error … do not
invent an error". It is inert: the trigger reproduces without that phrase, and the fix works
with the sentence still present.

### Ruled out

- camera frames;
- the capability notice;
- googleSearch;
- the other tools;
- the response wording;
- SILENT scheduling;
- the RUNTIME CAPABILITIES block;
- prompt size.

### The ~23k extra TEXT tokens

These are not a re-inclusion of the system prompt caused by the failure. Under extended
thinking, every turn after a tool response reports its TEXT prompt as about
`3 × pre-tool TEXT − 2.8k`:

| condition | pre-tool TEXT | post-tool TEXT |
|---|---|---|
| minimal | 2.9k | 6.0k |
| app | 12.9k | 35.7k to 36.4k |
| minimal padded in the system prompt | 14.1k | 39.6k |
| minimal padded in a user turn | 14.1k | 39.5k |

Passing and failing runs inflate equally, and padding the history inflates the same as
padding the system prompt. So the server reprocesses the whole context, history included,
about three times for the turn after a tool response. Thought tokens scale the same way,
at about 0.3 × pre-tool TEXT: ~500 on the minimal prompt and ~4k on the app or padded
prompt. The plain model shows no inflation (11.1k to 11.2k).

The fix does not change this cost: about 36k input and 4k thought tokens per motion call
with the app prompt. It removes the extra "system error" turn, which is most of the audible
pause.

## Fix

Replace the two silence rules with a rule that gives the model something permissible to
say, while keeping the no-claim and failure rules:

```diff
--- loopy_prompt/texts.py (LIVE_VOICE_RULES)
-stop. A successful movement-tool request needs no spoken acknowledgement:
-perform the gesture silently. Never announce movement preparation, progress,
-queue status or completion. If there is also a question, answer that question.
+stop. After a successful movement-tool result, say a few dry words in
+character; do not narrate preparation, progress or queue status, and never
+call a queued movement done. If there is also a question, answer that question.
--- loopy_prompt/body.py (_TRUTH)
-the nod. A successful queue acknowledgement is internal: I do the gesture
-silently, without announcing that I am preparing, starting or completing it.
-If there is also a question, I answer the question. Failure still gets a brief,
-honest explanation.
+the nod. After a queue acknowledgement I say a few dry words of my own, not a
+report that the movement is starting, underway or done. If there is also
+a question, I answer the question. Failure still gets a brief, honest
+explanation.
```

These rules stay unchanged:

- "I never say a movement happened until the tool result says so: queued is not done";
- "Explain a failed or unavailable action briefly and honestly";
- "Failure still gets a brief, honest explanation".

`test_loopy_prompt.py` now asserts that the composed Gemini prompt contains no silence rule
after a movement result, and that it keeps the no-claim and failure rules.

### Verification with fix C, the committed wording

Real `current` response, 12 trials:

- 0/12 false failures;
- `robot_motion` called 12/12;
- median 3.6 s from tool response to IDLE, against 6.1 to 6.7 s before the fix.

Genuine `unavailable` result:

- failure reported 3/3;
- fix B, which differs by one word, reported it 6/6.

Fix B had the same verification: 0/12 false failures and 12/12 tool calls.

## Remaining uncertainty

- **Soft completion claims after a queued result.** Across 24 verification trials with the
  real queued response:
  - 10 replies contain "There." or "There you go.";
  - 4 say "Done.", "It's done." or "All set.";
  - 1 says "I've queued that nod.", which is queue narration (fix B; round 7 had one more).
  - Naming "done" explicitly (fix C) did not reduce the completion wording. They violate the strict "queued
    is not done" letter; the nod is physically under way by then.
  - An app-side option, not tested: NON_BLOCKING allows a late response, so the app could
    answer when the move finishes, with a completion result. Then "There." would be true.
- **Pre-tool speech.** The old rule also kept the pre-tool turn mostly silent: 6 of 30
  trials in round 1 spoke first. Now the model speaks first in 23 of 24, saying "Sure
  thing." or "Happy to." before calling the tool. That borders on the assistant holding
  phrases the sheet discourages. I did not test "call the tool
  without a spoken preface", which risks the same silence trap before the tool call.
- **Capability-notice leaks.** The notice ends "Internal state update only. Do not speak or
  acknowledge it.", the same don't-speak pattern delivered as a user turn. It still leaks
  now and then: "I've integrated those new system capabilities into my operations." and
  "That's all set. However, …" in 2 of 33 fixed-prompt trials. Removing the notice did not
  change the false failure, so it is not the trigger.
- **One transcript artifact** in a pre-tool turn: `<speaker:default_api:thought`.
- **Server internals.** Why the model voices "a system error occurred", and why a turn's
  usage counts the context three times, are inferred from outputs and usage metadata only.
  I did not establish the server mechanism or whether the usage is billed as reported.
- **Coverage.** Text-only user turns; no spoken input, no robot, no MEDIUM thinking level
  (the recorded app used LOW although `texts.py` says MEDIUM). Bisection conditions had 3
  trials each; verification had 12 plus 3 on the committed wording.
- **Spend.** This probe's 75 sessions reported about 3.2M prompt tokens and 0.25M thought
  tokens. Live pricing for this model is not recorded in the repo. At Flash-Live-like rates
  that is about $2; at pro-like rates it is up to about $13. Rounds 1 to 4 before this
  probe cost about the same again.
