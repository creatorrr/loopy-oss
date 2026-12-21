# E00 operator interruption and cloud-failure recovery

Offline repair of the E00 report from experiments, September27. The experiment
owns the robot. No robot reads/writes, app start/stop, cloud session or reply to
that agent was performed during the investigation. The user authorized
commit/push of this repair on September27; deployment remains pending.

## Evidence and cause

Private source: `~/loopy-data/sessions/20260927T080742Z-e00-baseline/`, recorded
on application source76c4e55. Only protocol metadata/status was extracted for
this note; recordings, transcripts and tool arguments remain outside git.

- `ws/01-live.jsonl`, host monotonic7380.977: utterance `turnComplete`, but
  `interactionStatus=IN_PROGRESS`. This is not the end of a thinking interaction.
- The reported sidechannel interrupt occurred at7382.60. The recorded outgoing
  stream contains no `clientContent` stop during the interrupted interaction.
- At7383.922 and7386.713 Gemini issues `runtime_sleep`; each receives an
  interrupted/revoked result. Executing either would defeat local revocation.
- At7394.411, `app_status.jsonl` confirms `interrupted_generation_did_not_end`,
  resources closed, body HELD, wake available but not listening. Wake weights
  and the detector worker had no reported error.

`GeminiProvider.interrupt()` previously revoked output and quarantined subsequent
remote events, but sent no remote interruption. The10s quarantine watchdog
therefore expired if Gemini kept progressing through tools. The host deliberately
kept generic faults HELD, leaving wake disarmed despite cloud closure.

## Repair and boundaries

1. A busy operator interrupt queues one priority `clientContent` stop with
   `turnComplete=false`. [Google's protocol reference](https://ai.google.dev/api/live#bidigeneratecontentclientcontent)
   documents client content as interrupting generation, with false waiting for
   further input rather than requesting another response. Local PCM/tools remain
   fenced until native interruption or IDLE. An IN_PROGRESS utterance boundary
   never clears that fence. Already-idle playback only flushes locally.
2. Repeated interrupts neither postpone the original deadline nor queue more
   stop messages. A native boundary cancels an unsent stop so it cannot interrupt
   a subsequent reply after sender congestion clears.
3. Active-session Gemini transport loss, server error events and interruption
   expiry are explicitly classified as cloud failures. After confirmed provider
   and job closure, the host enters local sleep and re-arms wake. Enabled motion
   uses the existing tuck trajectory/writer. No revoked sleep tool is replayed,
   no cloud session automatically reopens, and disabled motion remains disabled.
4. The last recovered reason remains in `status.last_cloud_fault`. Unknown
   application/output exceptions, setup failures, local identity/ownership/mic
   failures and failed/timed-out cleanup retain explicit recovery requirements.
   Matching the supervisor reason to the provider's classification prevents a
   later cleanup fault from being hidden by an earlier cloud-failure marker.

This adds a cloud-failure sleep fallback to the prior hold policy; it does not
add an inactivity timer. The corresponding policy is recorded in
`research/robust-runtime.md` and `research/body-lifecycle.md`.

## Reproduction and validation

```sh
.venv/bin/python -m pytest -q test_gemini_runtime.py test_loopy_host.py test_outputs.py test_motor_transport.py
.venv/bin/python -m pytest -q
.venv/bin/ruff check loopy_gemini_runtime.py loopy_host.py test_gemini_runtime.py test_loopy_host.py
git diff --check
```

Focused validation:120 tests passed. Full suite:1,326 passed,3 skipped;
Ruff and diff checks passed. The real-host/real-provider synthetic tests
replay IN_PROGRESS completion, operator interruption, two late sleep tools and
late PCM, then test both no-ack timeout and a server error. They confirm closure,
commanded tuck, an actual wake-worker hit and a fresh session epoch. Additional
tests cover a native acknowledgment, send/receive failure, sender congestion,
disabled motion, slow/failed cleanup and local/core faults.

This is not live Gemini stop-message acceptance or measured physical tuck
acceptance. An attended recorded test is still needed after review and explicit
authorization to apply these changes. It must include interruption during an
IN_PROGRESS tool sequence, a fresh spoken wake after fallback, and the user's
listening/movement verdict. Do not interrupt the current experiment to run it.
