# Attended combined perception trial — 2026-10-10

The user requested HUD plus diarization testing, then explicitly enabled face
tracking and requested screenshots. All three remain in local preview; no
speaker/face association or projected audio calibration was promoted.

- Before wake, all nine motors read torque on, error byte 1 (the tolerated
  voltage bit), without overload. Two initial wakes lost the app after the
  verified speaker-clear HTTP request exceeded its 2 s deadline. The daemon's
  clear endpoint answered normally with the app stopped and in a separate
  connected-media check. Increased `VerifiedPlayerClear` to the upstream
  client's 5 s deadline, retaining required HTTP success and local flush
  acknowledgement. All 21 device tests passed. Subsequent wakes succeeded.
  This establishes that the wider deadline worked; the initial stalls' exact
  cause is not proved. An SSH log attempt was blocked by a changed host key;
  no SSH trust or daemon settings were modified.
- Face tracking was initially off in saved settings. The user selected enable;
  configuration revision 5 and the same sockets are active. Current recording:
  `~/loopy-data/sessions/20261010T165259Z-managed/`.
- Three requested local screenshots are `/tmp/loopy-combined-test/view-1.jpg`
  through `view-3.jpg`, with corresponding timestamped `.txt` companions.
  Frame 23 has no retained face; frames 26 and 30 retain face ID P8. Frame 30
  also reports recent voice D9-S1. These are separate modalities and identities.
- At the latest check the app is engaged, with null host/local/motion faults.
  HUD delivery p95 is 36.9 ms; diarization processed 79 chunks and reports
  364 ms p95 lag from scored interval end. No human speaker-label accuracy,
  overlap or echo verdict has been recorded. Startup buffers and one audio
  discontinuity reset speaker generations; IDs are not cross-generation IDs.
- FIBO's Q4 download stalled with a single sparse gap `[1560887296, 1627975680)`.
  Its original fetch and unsuccessful HTTP resume were stopped. A local repair
  fetches only that interval, then verifies full SHA256
  `6ae1391f0d9ef9110c209d77c1fb3976ed176f4e1a64c352e8a3b847868106ae`
  before publishing the model and pinned harness manifest. Script/log are in
  `/tmp/loopy-combined-test/`. FIBO object annotations remain unavailable until
  verification, server startup and inference testing complete.

Loopy was left engaged for the user's observation. Motors remain enabled.

## Upstream trial enabled

The user reported that Loopy could not see overlays. Both features were still
in local `preview`, so its upstream frames were raw. The user manually approved
the exact change to `hud=on` and `diarization=on` on the existing Google Gemini
Live connection. Applied and verified configuration revision 6, face tracking
still enabled. Recording: `~/loopy-data/sessions/20261010T165510Z-managed/`.
The app was already asleep before this change and remains asleep, with null
host/local faults. Annotated-image and companion-text transport is configured
for the next wake; post-change live model interpretation is not yet verified.

## Wake configuration restored

The user asked why wake-word detection was off. Investigation found the known
model and SDK-qualified September27 manifest still present under `wake/local/`;
the saved configuration had null paths. The earlier explanation that the files
were missing was incorrect. Verified SHA256, frontend/package identity and
successful detector construction, then restored this same pair in candidate
trial mode at configuration revision7. Current recording:
`~/loopy-data/sessions/20261010T165705Z-managed/`. The app reports ASLEEP, no fault,
wake available/listening/ready true, unchanged threshold 0.9253780245780945,
one startup overrun and zero hits. No fresh acoustic success is claimed yet.

FIBO follow-up: filling its sparse gap did not recover the expected full model
SHA256. Quarantined that partial and resumed the valid HTTP transfer. The worker
`/tmp/loopy-combined-test/fetch_verified_fibo.py` requires full hash verification
before starting the local benchmark; progress is in `fibo-verified-download.log`.
No FIBO inference timing exists yet. HUD rendering timings do not include FIBO.
