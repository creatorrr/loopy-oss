> Historical experiment notes. Current development and acceptance follow [Loopy v1](../plan.md).

# Loopy testing to-do (living list, started 2026-09-28)

Every change below is merged to main but not yet verified on the robot. Unless marked offline, each
test is **attended**: the user stands beside Loopy, the Loopy app is stopped or run by this list, and
nothing else owns the robot.

For every session:
- Record everything with `research/feasibility/record_session.sh <label> -- <loopy_app args>`, which
  writes to `~/loopy-data/sessions/`.
- Tell anyone else present before recording or running ER.
- Enable motors only after the user confirms Loopy is resting in its shell, unobstructed, hands clear.

Tick items off here with the session folder and result. Order is roughly by value per minute and by
dependency.

## A0. Offline gate (before any motors)

Cross-review 2026-09-28 (in git history at 139f75a). Do not start attended
tests until these hold:
- Fixes S1–S6 are merged (sweep stop and watchdog, envelope margin, lifecycle and unsafe-start paths,
  assist dynamic lag, body-aware tracking fault, and look admission with the assist on).
- T1 and T2 are in: analyzers give PASS / FAIL / INCONCLUSIVE with coverage, and the npz SHA matches
  `assets/reach/README.md`.
- `reach_sweep.py sim` and `reach_sweep.py sim --interior` are clean.
- `head_reach.py validate` (4000 poses by default, 75% at their edges) is clean.
- `head_reach.py lifecycle` passes: wake and sleep from the extremes, scored against the mesh.
- P1–P4 and E1 are fixed before A6. Shadow (A5) is unaffected.

**A0 status: PASSED offline 2026-09-28.** Everything is on main (cdf3b58). Claude re-checked the merge: the full suite passes (1853), `reach_sweep.py sim` is clean, `head_reach.py lifecycle` passes, and the npz SHA is `33a51e5c…`.

Details from the fix branch (`claude/motion-safety-review`):
- S1–S5, T1 and T2 are done offline; S6 and P1–P4/E1 are on main.
- The table SHA matches the README, and the sims, validate and lifecycle are all clean.
- The envelope is now the worst case: pitch 2–6° of sag, z 0.7–3 mm, x 0–6 mm and 7° of yaw
  backlash. The head's own reach is 19° level, 13° at pitch 5, 7° at pitch 10 and 1.4° at
  pitch 15, and straight down is clear only to 16.3° commanded.
- See `er-local-tracker-design-2026-09-27.md`, "Worst-case envelope", for the costs.

Looking-up fix (branch `claude/worst-lookup-fix`, offline 2026-09-28): the worst case now lets the
head sit up to 14° higher than commanded looking up (8° level), as every recorded session showed it
does. New table SHA `6cebdcd5…`. `validate`, `lifecycle` (8/8), both sims and `head_reach.py replay`
(every recorded measured pose at least the predicted gap; no recorded contact allowed) are clean.
Looking up now stops at −14.3° commanded. See `er-local-tracker-design-2026-09-27.md`, "Worst case
looking up".

## A. Verify merged fixes (attended, in this order)

1. **Reach sweep** (b6104c6; looking up since `claude/worst-lookup-fix`, table `6cebdcd5…`).
   - First a short interior pass; the full 66-step `reach_sweep.py run --apply` only after reviewing
     its telemetry.
     Use `run --apply --interior` for the first pass.
   - The real stop is Ctrl-C in the pane, plus the watchdog; there is no voice stop.
     - The watchdog aborts on stale telemetry (> 0.5 s), a dead writer or a sustained deviation.
     - After an abort the robot holds. Press Enter for a slow recovery (straighten, body home,
       tuck), or Ctrl-C again to leave it holding.
     - One 0.54 s telemetry gap in 1762 samples was seen on 2026-09-27; `--stale-s` can raise
       the limit if that trips it.
   - Pass:
     - the user reports no touch;
     - `reach_sweep.py analyze <session>` exits 0 (PASS):
       - the *measured*-pose mesh clearance over every step's transition and hold is ≥ 1.0 mm;
       - full coverage, no telemetry gap over 0.5 s;
       - the wake and the tuck are reported apart.

       It exits 1 on FAIL and 2 on INCONCLUSIVE.
     - the straight-down cap now holds 16.3° commanded, the table's limit, below the 17° hard cap.
       It should measure about 18.6–22.1°, reported separately for approaches from above and
       from below;
     - the edge holds sit at the new reach: 19.2° level, 12.9° at pitch 5, 7.0° at pitch 10 and
       1.4° at pitch 15 (unchanged by the looking-up fix);
     - `reach_sweep.py analyze` confirms the stewart_2/5 bias and the backlash.
   - **Looking up** (new steps; the worst case now lets the head sit up to 14° higher than commanded
     looking up, 8° level, so the table stops looking up at −14.3° commanded):
     - the interior pass looks up 7° (`i-up`); the full pass asks for 25° up straight ahead
       (`up25-capped`, held at −14.3°), comes back to level (`up-to-level`), then 25° up at yaw ±30
       (`up25-yaw±`, held at −13.5°: the writer gives up a little pitch to keep the turn);
     - no touch, and the mesh gap of every measured pose there ≥ 3 mm (`head_reach.py check`);
     - the measured pitch at the limit: near −14° commanded the head has sat up to 9° higher (−23°).
       The rise table in `analyze` shows it per hold, and after `up-to-level` how high the head
       stays (up to 5° seen);
     - `reach_sweep.py analyze` also fails if any sample rose past the worst case's 14° / 8°
       (`rise_check`). That would make the table optimistic: stop and re-fit (`head_reach.py rise`).
   - Relaxing the 14° (looking up nearer −20°) needs a separately consented looking-up test, like the
     rim test: steps from −15° to −25° commanded, at yaw 0 and ±10°, past this limit.
   - Edge holds of ≥ 6 mm only *propose* relaxing the margin offline. Nothing changes without a
     separately consented rim test.
2. **Contact in a normal session** (b6104c6). Run the standard app with ER on: looks low on the table,
   people off to the side, and the hold poses.
   - Sulk now loses all its droop, and its turn stops at the level edge (19°). Watch stops at
     16.3°. Tell the user, and check them by eye.
   - Looking up stops at −14.3° commanded (−13.5° turned): faces above Loopy are looked at from
     there, ER looks higher are refused as out of reach, and dream loses its droop. Tell the user.
   - Pass: no contact seen, and measured-pose clearance ≥ 1.0 mm (analyzer PASS).
3. **Tracker stage B retest** (56b26b6 + b6104c6). Talk continuously through a face track, then a
   seal track. Run it twice:
   - `--er on --er-track on` (transcript arm);
   - `--er-arm audio` (the audio arm). While a track is live, onsets go by transcript: expect
     `audio_fallback` with reason `tracking`, or `regrounding_due` when a check is already due
     (E1). No audio turn should open during a track.
   - Pass:
     - `[TRACKING]` turns about every 4–6 s;
     - `track_confirmed` rows present;
     - every `request_dropped` has a legal reason (expired or superseded), and no spoken request
       waits more than 5 s p95, with never two `[TRACKING]` requests sent while one waits (E1);
     - drift back to the seal is scored from re-ground rows outside the box;
     - out-of-reach ends as `out_of_reach`;
     - no `head_tracking_fault`.
4. **Mishearing fixes** (1b8f2db).
   - First, a 3-minute control with the antennas still; ghosts after activityEnd should be about 0.
   - Then 5–10 min from a fixed utterance set: pauses mid-thought, names, and at least 9 "Hey Loopy"
     wakes.
   - Pass, primary: ghost activities after END ≤ 3 per 100 user activities (baseline 21).
   - Secondary:
     - non-English transcripts ≤ 2 per 100;
     - name hits reported out of n (baseline 0/9);
     - split turns < 34%;
     - no fast antenna move after an `inputTranscription`.
   - Measure the reply gap, but don't make it a pass criterion.
5. **Perceptron pointer, shadow** (afdaf31).
   - Tell anyone present that frames go to Perceptron *and* possibly OpenRouter.
   - Flags: `--er shadow --er-track on --pointer perceptron --er-trace <file>`. Note that `--er on`
     lets ER itself move.
   - Measure:
     - latency p50/p90 per provider on the robot's network;
     - fallback, refused and timeout rates;
     - gap to ER, and gap to the tracker (`inside_box`) per label;
     - the `nameable=false` rate;
     - spend at the 1.5 s cadence, against about $0.13/h plus ER.
   - Re-aim availability can only be measured in "on" mode.
   - Re-ground rows carry `agrees` (inside the box or under 5°), which "on" now requires (P3).
   - Pointer answers with status `invalid` carry a `reason` (truncated, incomplete, multiple).
     Count them; any at all is worth a look.
   - Gate for A6: at least 90% `agrees`, and no wrong-object re-grounds.
6. **Perceptron pointer, on** (after P1–P4 and E1, and after A5 passes). Compare pointer off and on,
   both under ordinary load and with a deliberate ER stall.
   - Pass: tracks survive the ER stall only with the pointer on, and every action in the trace passes
     `validate_*`, the one-mover rule and `live_decided`.
   - Also check:
     - re-ground rows whose action is `disagrees` or `unverified` moved nothing;
     - after ER re-picks a target, late answers log `track_changed` and seed nothing (P1);
     - ER's `ack` still ends a track that the pointer refreshed (`track_end` reason `er_ack`, P2);
     - no pointer request outlives its deadline: `latency_s` never above 3.5 s plus about 0.1 s,
       and no attempt above `--pointer-timeout` plus about 0.1 s (P4).
7. **Body-yaw assist** (31447a4, `--body-assist on`). The area must be clear all round.
   - **A7a** (face tracking, no ER):
     - walk to 45° and 60° each side, from both directions, at known positions (this doubles as the
       ER direction-sign check, B10);
     - sit at 45°;
     - sway at about 30°;
     - return to the front.

     Pass:
     - facing within 5° inside 4 s, out to the assisted reach (about 58° level toward the idle
       roll, 48° at pitch 10);
     - at most 1 body move per approach when level. Seated at pitch ~10 the body steps out
       in about 4 moves, because the head's own reach there is ~5°. Judge it by eye.
     - body home 1–3 s after the head settles;
     - measured-pose clearance ≥ 1.0 mm *during turns* (`head_reach.py check`);
     - peak tracking error at least 3° below the fault threshold (now 15° + 0.08 s of head
       speed + 0.3 s of body speed);
     - no `head_tracking_fault`;
     - S4: in `robot_state.jsonl` during turns, (measured head yaw − measured body yaw) should
       track (commanded yaw − commanded body) within backlash. The offline recordings say it
       does, so the lag guard on pinned looks could then be relaxed.
   - **A7b** (only after A7a is clean):
     - a nod mid-turn (the turn brakes first);
     - ER looks with `--er-look-hold` 1.5, then 3;
     - goodnight while turned: the head straightens over the turned body, the body comes home
       with the head straight over it, and only then the tuck (`head_reach.py lifecycle` checks it
       offline).

     Log the user's decisions on the open questions.
8. **Network blip recovery** (5501c8f).
   - Drop the link for 2–5 s from the host, reproducibly.
   - Pass: motion withdraws, stale intents are rejected, and motion re-enables only after verified
     recovery.
   - Then `--robot-outage wait` with about 30 s off the network, re-verifying the microphone.

## B. Experiments still open

9. **E00 re-calibration** (feasibility kit). Deferred until A1–A4 pass. Antenna flicks with 50 Hz daemon polling and 60 fps phone
   video, to measure the RDP mic capture delay. The E00 verdict is the user's call; INCONCLUSIVE is
   proposed.
10. **ER direction sign test.** Inconclusive on 2026-09-27. Place an object at a known left or right
    position and check the sign of the commanded yaw.
11. **Pitch calibration check.** Offline part **done 2026-09-28**
    (`research/measurements/pitch-calibration-2026-09-28.md`, branch `claude/pitch-calibration`).
    - **Cause.** The SDK's 1280x720 K (fx 667, fy 556) is wrong on both axes. The stream has square
      pixels with f ≈ 809 px, so looks ask for 1.21× too much yaw and 1.45× too much pitch. The
      "~20%" was the ratio of the two.
    - **Recorded looks (21).** Pitch overshoots about 1.4×. Yaw is right on average only because
      the backlash shortfall cancels the overshoot. Sag and backlash add 3–4° RMS and are not a
      constant offset.
    - **Fix, default off.** `--er-calibration measured-pitch` (fy 868) or `measured` (fx 862,
      fy 868). Held out, `measured-pitch` brings the pitch miss RMS from 4.9° to 2.8–3.9° and leaves
      yaw as it was. `measured` waits for the yaw backlash trim (item 14).
    - The pointer's `gap_deg` overstates vertical gaps 1.45× with the SDK K.
    - **Attended check, still to do.**
      - A small target at about 1 m, at the top edge and upper corners, the sides, and about
        two-thirds of the way down (lower is out of reach from a level head).
      - Three passes: `--er-calibration sdk`, `measured-pitch` and `measured`, with face tracking on
        (the recorder's `camera/` frames come from its stream). Score each with
        `pitch_calibration.py looks` and `summary`.
      - Pass, with `measured-pitch`:
        - pitch `image_move_per_need` between 0.8 and 1.2 (1.39 with `sdk`);
        - pitch miss RMS at most about 3°;
        - yaw no worse than `sdk`.
      - Also: one target at 0.5 m and at 3 m, to tell parallax from a kinematic scale (the image
        turns 5–7% more than the telemetry).
12. **Motion library.**
    - Build a curated palette from the keepers: 7 expression clips and 12 body clips, including the 4
      "superb" ones.
    - Re-audition the keepers that the envelope reshapes: tail chase 61% of samples, felting counter
      43%, tether pull 22%.
    - Run batch 3 for more counter-turn clips.
    - A wider lighthouse sweep needs the body assist or a body clamp decision.
    - Wire the palette into `robot_express` behind a flag.
13. **Feasibility experiments E01–E09.** All NOT RUN except E07 (ER shadow and ER on write-up). The
    harnesses are in `research/feasibility/`, and each `experiments/EXX.md` has its card and protocol.
    The attended ones need a slot each.

## C. Not built yet (decide or build offline first)

14. **Yaw centring trim** (±7° backlash). Sketch in the recalibration notes: a slow at-rest trim from
    the measured pose, never toward the shell, no hunting, frozen during link stalls; gravity
    feed-forward; a consistent approach side.
15. **Wake-phrase pre-roll trim.** Recommendation 5 of the mishearing note: start Live's stream after
    the wake phrase and tell the model it was called by name.
16. **Live VAD 700 ms** only if split turns still bother at 600 ms.
17. **Perceptron-tuned prompt** for spoken target selection, if the pointer ever decides targets as
    well as pointing at them.
18. **Refined reach model** (merged at 2ba4015; `--reach-model refined`, default
    worst). The writer's servo model of its own commands replaces the ±7° worst case in yaw. It gives
    ~3° more turn at the level, 5° and 10° edges, and costs straight down (14.8° vs 16.3°) and looking
    up (to about −15°). Offline evidence: `research/measurements/reach-refined-2026-09-28.md`. The
    user decides whether to try it. If so: `reach_sweep.py run --reach-model refined --interior
    --apply`, then the full pass. `analyze --reach-model refined` must PASS, including its servo
    check (every measured yaw inside the modelled box).
19. **Looking up, main included.** Looking up, the head sits up to ~9° higher than commanded. Mostly
    at commanded −19 to −22°, main's table reads up to 2.70 mm more gap than the mesh measured (416
    samples; no contact, closest 4.8 mm). Proposed: an attended look-up check in steps from −15 to
    −25° at yaw 0 and ±10°, measuring pitch and mesh gap. It needs its own consent, like the rim test.

## D. From the 2026-10-10 sessions (attended)

20. **Right antenna resting bias.** The bias is installed; the user still needs to watch it while awake.
21. **Managed wake/sleep and torque.** Physical wake/sleep with the managed app (HUD, speaker tracking,
    chord), then torque release and re-enable.
22. **HUD live export rate.** While awake: `.venv/bin/python tools/diagnostics/loopy_hud.py record --seconds 10
    --fps 15 --output /tmp/loopy-hud.mp4`; report the measured capture FPS and gaps.
23. **Speaker tracking on the robot microphone.** Label accuracy, overlap and echo verdicts
    (`research/speech-diarization.md`).
24. **HUD calibration.** Audio projection and camera delay are uncalibrated (`research/perception-hud.md`).
