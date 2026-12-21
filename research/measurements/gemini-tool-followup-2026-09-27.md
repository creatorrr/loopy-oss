# Successful motion receipts, model error speech, and duplicate ER movement

Offline investigation and repair on 2026-09-27, atop approved main `13b63cd`.
No robot, microphone, cloud probe, app restart or deployment. Private session
recordings remain outside git. This note records derived protocol facts only.

## Evidence and limits

The reported ER-on look-up and earlier E00 nod both had one `robot_motion`
call and one matching, immediate response containing `result: "Queued …"`.
The response envelopes were 139 and 133 JSON characters respectively. There
was no protocol `error` event or local app fault in either window. The later
generic error sentence was model output, not an error returned by our tool.
Queued is command acceptance, not a measured movement or completion receipt.

| Window | Prior prompt tokens | Later prompt tokens | Later cached tokens | Later prompt minus cache |
| --- | ---: | ---: | ---: | ---: |
| ER-on look-up | 28,383 | 61,538 | 32,768 | 28,770 |
| E00 nod | 32,114 | 66,490 | 32,768 | 33,722 |

Google defines cached tokens as a subset of prompt tokens, including in the
[Live usage schema](https://ai.google.dev/api/live#UsageMetadata). The jumps
do not establish duplicate client context: no setup/context resend appeared
in the relevant outgoing window. Cache creation/accounting and server behavior
remain possible explanations; the cause of the spoken error is unconfirmed.

Both sessions used `gemini-3.8-live-extended-thinking`. Its
[model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live-extended-thinking)
and [capability comparison](https://ai.google.dev/gemini-api/docs/live-api/capabilities)
say function scheduling is unsupported. The generic Live tools guide's
`SILENT`/`WHEN_IDLE`/`INTERRUPT` response controls therefore are not a supported
fix for this selected model. No such field was added, nor was the model changed.

## Changes

1. **Make the tool evidence unambiguous.** Body tool responses retain the
   factual result and add `status: queued|rejected` plus
   `physical_completion: unconfirmed`. The persistent voice rules distinguish
   accepted motion from a system error and require evidence for an error
   claim, while respecting the person's report of a problem. Existing silent
   gesture behavior is retained. This is a model-behavior mitigation, not a
   demonstrated cure. Model error sentences are not filtered or hidden.
2. **Wait for the primary decision before ER acts.** ER may compute its look
   concurrently. The host retains at most one deferred candidate until Live
   reaches IDLE for the same user utterance and its local tool queue drains.
   An intermediate turnComplete with IN_PROGRESS does not release it; neither
   does an old utterance's IDLE. Buffered speech can continue playing after
   the decision boundary, so this adds no speaker-drain requirement.
3. **Remember who already handled the request.** A PRIMARY motion accepted
   since speech onset or the earliest attached transcript suppresses ER's
   look. Checking only ER dispatch time missed Live actions occurring before
   the final transcript. The history check remains effective after the
   PRIMARY lease finishes. This addresses both arrival orders.
4. **Never replay stale proposals.** Original request/evidence deadlines are
   retained; admission repeats scope, generation, corrected-transcript,
   newer-speech, calibration/quiet-head geometry and ownership checks.
   Cancellation, sleep, fault or stopped ER discards the candidate. A deferred
   tool receipt means no motion yet; the eventual result is local ledger/trace
   evidence, not an unsolicited second tool response. Shadow uses the same
   gate. Production requires the primary decision callback; the standalone
   ER experiment harness explicitly bypasses it because it has no Live peer.

Tradeoff: a long Live interaction can outlive the ER frame/request deadline,
so its supplemental look is discarded. It is not refreshed or replayed from
old imagery. Named Live motion does not wait for ER. No additional motor
writer, gain/torque changes, or new provider session was introduced.

The approved 800 ms playback reserve, 500 ms VAD silence, 3 s SDK queues and
2.5 s admitted-audio cap are preserved. Earlier pending interruption recovery
and capability-persistence fixes are preserved too; unrelated dependency
edits remain untouched.

## Validation

The first focused run passed 162 tests. Added regressions use real provider,
supervisor, output and ER classes with in-memory transports, including:

- ER first, Live first (before final transcription), and no PRIMARY motion;
- IN_PROGRESS holding turn versus final IDLE; per-user boundary and tool queue;
- cached retransmissions and deferred cancellation, expiry, interruption,
  sleep, corrected/new speech, lost geometry, ER stop and connection generation;
- truthful accepted/rejected body receipts, unchanged model error output and
  cached-token accounting without an app fault or duplicate motion call.

Final validation: `.venv/bin/python -m pytest -q` passed **1,348 tests**, with
3 skipped and 14 existing GI/pkgutil deprecation warnings (55.11 s). Changed
Python files passed Ruff; `git diff --check` passed. The user authorized
commit/push of the combined runtime repairs on September27. Deployment,
physical and listening acceptance remain pending.
A later authorized recorded trial should
ask for one nod and one look, check that each request has one movement author,
and listen for the unwanted error sentence after a queued result. A model-only
reproduction would still be a cloud run and was not performed in this task.
