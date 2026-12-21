# ER look calibration check, pitch and yaw (offline, 2026-09-28)

Testing to-do item 11. Offline only: no robot connection, no app start or stop. Inputs are the
recorded sessions of 2026-09-27 under `~/loopy-data/sessions/` and the ER receipt trace
`er-shadow-trace-20260927.jsonl`. The code is `research/measurements/pitch_calibration.py`. Its
artefacts (JSON only, no media) are in `~/loopy-data/analysis/pitch-calibration-2026-09-28/` and
are not committed.

## Result

- **The SDK's intrinsics for the Wireless camera's 1280x720 stream are wrong on both axes.**
  - The SDK gives fx 667 and fy 556 px. It scales the full-sensor K (3840x2592) per axis, with
    crop 1.0.
  - The images alone give square pixels with f = 809 px (799–824 across sessions). That is a
    horizontal field of view of about 77° and a vertical one of 48°.
  - So ER looks turn pixel offsets into 1.21× too much yaw and 1.45× too much pitch (small
    angles, in image degrees). In the head's commanded units, 1.29× and 1.56×.
- **The "~20%" was the ratio of those two errors**, 1.45 / 1.21 = 1.20. It was not a pitch-only
  error. The SDK's fx/fy of 1.20 is the pixel-aspect bug; the real ratio is 1.00.
- **On the 21 executed looks that could be measured**, the pipeline commanded 1.20× the needed yaw
  and 1.41× the needed pitch.
  - Pitch: the head followed, and the image moved 1.39× the needed angle. Large pitch looks
    overshoot by about 40%.
  - Yaw: the servo's shortfall cancels the overshoot. The head turns only 0.6–0.7× a commanded yaw
    change (backlash and deadband), so yaw lands right on average (1.02×), with 3.7° RMS scatter.
- **No constant offset stands out.** The mean pitch miss is −0.3°, and a held-out offset fit gives
  −0.6°. Sag and backlash are not constant offsets: they depend on the pose and on the approach, and
  add about 3–4° RMS per look.
- **Correction.** `--er-calibration measured-pitch` (fy 868) or `measured` (fx 862, fy 868). The
  default is unchanged (`sdk`).
  - Held out, `measured-pitch` brings the pitch miss RMS from 4.9° to 2.8–3.9° and leaves yaw
    as it was (3.7° to 3.8°).
  - `measured` makes yaw worse (5.2°) until the backlash is handled (item 14).

## 1. Which pose, at what time, the look pipeline uses

The pipeline uses the **commanded** head pose, sampled at the frame's **receipt**. It never uses
the measured pose.

1. **Frame pose.** `loopy_devices.py:156` stamps `received = time.monotonic()` after the camera read.
   `loopy_devices.py:181-187` attaches `PoseObservation(motion.pose, received, "commanded_target")`.
   `motion.pose` is the writer's last `set_target` (`reachy_motion.py`, `Motion.step` / `run`). The
   frame is published with `captured_at=received`, `capture_provenance="receipt_estimate"`.
2. **Frame fact.** `loopy_er.py:1076-1079` copies that pose into the `Frame` fact.
   `loopy_fusion.frame_ref` (`loopy_fusion.py:544`) carries it into the request bundle.
3. **Quiet gate.** `validate_look` (`loopy_fusion.py:345`) checks the peak **commanded** speed
   (`PoseHistory`, sampled from `motion.pose` at `loopy_er.py:1393-1394`) over
   `[receipt − 0.35 s, receipt + 0.10 s]` (`GeometryPolicy.before_s/after_s`,
   `loopy_fusion.py:306-307`) against 6 deg/s.
4. **Gaze.** `loopy_fusion.py:348` calls `calibration.gaze(ref.pose, y, x)` (`Calibration.gaze`,
   `loopy_fusion.py:280`).
   - The K is the SDK's `camera.K` (`loopy_app.camera_calibration`, `loopy_app.py:524-533`).
   - The SDK rescales the full-sensor K with `scale_intrinsics` (vendor
     `media/camera_base.py:146`, `media/camera_utils.py:214-217`; `R1280x720at30fps` has crop 1.0).
   - The result is an absolute yaw and pitch in commanded units, and the writer commands it as-is.

**Timing.** Frame receipt trails the commanded pose by 0.50–0.54 s and the measured pose by
0.34–0.42 s (`lag`: global image shift against pose change on er-on, retest-merged and er-tuned-B3,
R² 0.75–0.92).

- The stored pose is therefore the command about 0.5 s **after** exposure.
- For the 30 executed looks this did not matter: the stored pose equals the commanded pose at
  receipt − 0.52 s to within 0.4°. The quiet gate did its job there.
- The gate window still misses the true exposure, as noted in `er-local-tracker-design-2026-09-27.md`.
- The tracker path already reads `PoseHistory` at receipt minus its fitted lag (`loopy_er.py:1439`).

**Commanded, not measured.** The measured pose sits 2–5° from the command, and the gap depends on the
pose (see §3), so the stored pose inherits the sag and backlash. For a one-shot look, what matters is
the change between the frame's offset and the destination's.

- On 11 looks with telemetry at both ends, that change is as large as the destination's own offset:
  RMS of g1 − g0 is 4.2° yaw and 3.4° pitch; RMS of g1 is 4.2° and 3.4°.
- Switching the frame pose to the measured one would therefore neither help nor hurt open-loop
  looks.
- Only closed-loop correction removes it: the tracker, or a trim from the measured pose.

## 2. Method

**Still-head pairs (intrinsics).**

- 3415 dwells from 20 sessions. A dwell is a stretch where the measured head pose (daemon
  `head_pose`, fk of the motor positions) stays within ±0.2° and ±1 mm for at least 1 s. Each dwell
  gives one frame, taken at least 0.6 s into the dwell.
- Pairs are dwells in the same session, under 120 s apart, and 2–35° apart in orientation. SIFT with
  a ratio test and a MAGSAC homography matched 380 of them.
- Dwells within an executed look's window (−3 s to +5 s) were dropped, leaving 320 pairs and 25,552
  inlier points (at most 120 per pair). The looks stay held out.
- Two fits over these pairs:
  - **Self-calibration.** A rotation-only bundle adjustment: K plus a free rotation per pair, no
    pose used. f comes from the homographies' perspective terms, so this is K as the images alone
    define it.
  - **Pose-constrained.** The rotation is taken from the measured poses, so the focal length is
    expressed in the head's own units: what `gaze()` must output to command the right rotation.
- A leave-one-session-out check predicts each held-out session's pairs through its measured poses.

**Executed looks (end to end).**

- There were 30 one-shot looks the writer executed (commanded, directly or after deferral). Tracks
  were excluded, since they are closed-loop.
- For each look:
  - the camera frame ER saw, matched by `captured_at`;
  - the commanded hold, from `targets.jsonl`;
  - the last frame of the hold whose image had stopped moving (phase correlation). The daemon
    poll stalls for about 1 s at a time, so stillness comes from the images.
- The camera rotation from ER's frame to the settled frame comes from the images: SIFT, then a
  rotation fit through the self-calibrated K. When a large look leaves too little overlap, it is
  chained through the frames in between.
- ER's point is carried through that rotation. Where it lands relative to the image centre is the
  look's **miss**: the yaw and pitch the head still had to turn. "Need" is the target's offset in
  ER's frame, from the same K.
- 21 looks were measured. 5 had no usable match and 4 were released before settling.
- Using the scene point rather than a detector measures the pointing, not whether the person moved.
  Most targets were faces or held toys, and ER's point on them is itself uncertain by a few degrees.

## 3. Numbers

**Intrinsics (1280x720 stream).**

| | fx | fy | cx | cy |
|---|---|---|---|---|
| SDK (what the app uses) | 667.3 | 556.4 | 635.3 | 369.0 |
| Images alone (self-calibration) | 808.7 | 808.9 | 633.9 | 365.3 |
| Head's commanded units (pose-constrained, SDK centre) | 861.9 | 867.9 | (635.3) | (369.0) |

- **Self-calibration fit.** Median point residual 0.66 px (p90 2.1). The same answer comes from
  starting at 556, 667 or 1000. Per-session fits range 799–824, with fx/fy = 1.00 ± 0.01.
- **Distortion.** A single radial term k1 trades against f: the cost is flat for k1 from 0 to +0.02
  (f 809–831).
  - With the SDK's own 12-term model the fit is slightly better (median residual 0.59 px against
    0.66). It gives fx 818 and fy 813, still square, with the centre 20 px lower (cy 385).
  - The lens is near-rectilinear either way: the SDK model moves gaze by at most 0.6°, at the
    corners.
  - The modes below use no distortion, matching the D = 0 fit.
- **Image vs telemetry.** The images turn 1.072× (pitch) and 1.048× (yaw) as much as the telemetry
  says, with 0.2° residual SD over 240–280 pairs. That 5–7% is either parallax (the camera sits
  4.4 cm in front of the head's rotation centre, and scenes are 0.6–3 m away) or a kinematic scale.
  Either way, commands need the larger focal length.
- **Leave-one-session-out.** Held-out pairs through measured poses: median per-pair error 7.5–37.5 px
  with the SDK K and 1.8–8.0 px with the fitted K, in all 11 sessions.

**Servo (the same dwell pairs, commanded vs measured).**

- Image rotation per commanded rotation: yaw 0.61, pitch 0.95, with residual SD 2.9° and 3.9°.
- Measured minus commanded pitch, by commanded pitch:
  - −4.9° at −10 to −20 (looking up): the head looks higher than commanded;
  - −1.7° (IQR −2 to +2.3) near level.
- Yaw backlash is as in the reach sweep.

**Executed looks (21).** Gains are through-origin fits. Need is in image degrees.

| | yaw | pitch |
|---|---|---|
| commanded / needed | 1.20 | 1.41 |
| image moved / needed | 1.02 | 1.39 |
| miss RMS (MAE), all | 3.7° (2.9°) | 4.9° (3.6°) |
| miss RMS, need ≥ 5° | 4.3° (n 13) | 6.3° (n 10) |
| mean miss | −0.8° | −0.3° |
| exposure pose: stored − commanded at receipt − 0.52 s | ≤ 0.3° | ≤ 0.4° |

Signed examples in pitch (need → miss; a miss of opposite sign to the need is an overshoot):

- the face at −14.5 → +10.4;
- the held object at +14.6 → −11.7;
- "upwards" at −21.2 → +4.1;
- the face at +8.1 → −8.7.

**Intrinsics alone, on the look frames.** 11 looks have telemetry at both ends. Each one's target is
carried through the measured head rotation and compared with where the images put it:

- median error 8.2 px (0.58°) with the SDK K, 2.9 px (0.21°) with the fitted K;
- 75th percentile 42 px (3.0°) with the SDK K, 7.5 px (0.53°) with the fitted K.

One look (er-on r19) is 105 px off with either K. Its telemetry is bridged across a poll stall.

## 4. Correction and held-out residuals

**What the correction is.** Scale the pixel-to-angle conversion by the measured focal lengths. The
modes are fy 868 alone, or fx 862 with fy 868, with the SDK's principal point and no distortion.
The self-calibrated principal point is within 4 px (0.3°) of the SDK's.

**Held out.** The intrinsics come from dwell pairs that exclude every look window. On the 21 looks:

| calibration, and model of the servo | yaw RMS (MAE) | pitch RMS (MAE) |
|---|---|---|
| before: `sdk`, as recorded | 3.7° (2.9°) | 4.9° (3.6°) |
| `measured-pitch`, servo error unchanged (additive) | 3.8° (2.9°) | 3.9° (3.3°) |
| `measured`, servo error unchanged | 5.2° (4.2°) | 3.8° (3.2°) |
| image K (809, no telemetry factor), servo error unchanged | 4.6° (3.8°) | 3.8° (3.2°) |
| scale fitted on the other looks; servo scales with the command | 4.3° (3.3°), scale 0.92 | 2.8° (2.3°), scale 0.648 |

On the 10 looks needing at least 5° of pitch, the pitch miss RMS goes from 6.3° to 4.9°
(`measured-pitch`, additive).

- **Pitch.** The looks, fitted one held out at a time, ask for a pitch scale of 0.648. The dwell-pair
  intrinsics predict 556.4 / 868 = 0.641. Two independent routes agree. Adding a free offset does not
  help (−0.6°, RMS 2.79).
- **The two servo models bracket the truth.** Under the additive one, the corrected head ends
  1–1.5° too low on average in pitch, because the servo shortfall is no longer covered.
- **Yaw.** Correcting fx removes the accidental compensation of the backlash. The looks themselves
  ask for a yaw scale of 0.92, not 0.77. A yaw fix belongs with the backlash trim (item 14).

## 5. What changed

- `loopy_fusion.MEASURED_FOCAL_720P = (862.0, 868.0)`, `CALIBRATION_MODES`, and
  `Calibration.with_measured_focal(mode)`.
  - `sdk` returns the calibration unchanged.
  - `measured` sets fx and fy; `measured-pitch` sets fy only.
  - Both drop the distortion model. Any stream other than 1280x720 raises.
- `loopy_app`:
  - `--er-calibration sdk|measured|measured-pitch`, default `sdk`. It needs `--er shadow|on`.
  - `camera_calibration(mini, mode)` applies it only to the Wireless camera at 1280x720, and warns
    and keeps the SDK's otherwise.
  - The start-up log shows the calibration source. The ER trace's `er_start.calibration` already
    records it (for example `sdk+measured-pitch`).
- `test_er.py`:
  - the SDK's 720p K is anisotropic;
  - the measured modes give atan(px / 868) in pitch and atan(px / 862) in yaw;
  - `measured-pitch` keeps the SDK's yaw;
  - a low target from a level frame is refused out of reach with the SDK K and admitted with the
    measured one;
  - the flag defaults to `sdk` and needs `--er`;
  - a non-Wireless or non-720p camera keeps the SDK's K.
- **Also affected, not changed:**
  - The object tracker's per-frame gaze uses the same K. Its pitch loop gain is about 1.5 with the
    SDK K, and about 1 with the measured one.
  - Face following uses the SDK's `look_at_image` with the same K (`reachy_motion.py:1288`).
  - The Perceptron pointer's `gap_deg` (`loopy_er.py:1709`) overstates vertical gaps 1.45× and
    horizontal ones 1.21× with the SDK K. Its agreement threshold should be read in that light.

## 6. What the reach-limited head means for looks now

The worst-case envelope (`reachy_reach.py`) is in commanded units and already includes 2–6° of sag
and 7° of backlash:

- Pitch down is clear to 16.3° commanded.
- The head's own yaw reach is 19° level, 13° at 5° down, 7° at 10° down and 1.4° at 15° down.
- Looking up it widens: 36° at 10° up and 56–60° at 20–25° up.

With the SDK K, a target below a level frame's centre asks for 1.56× the pitch it needs:

- From a level frame, anything below y ≈ 738/1000 (the bottom quarter) is refused.
- With the measured fy, the cut-off is y ≈ 865/1000.
- A target partly down and to the side lands where the yaw reach is only a few degrees.

Over all 123 ER `look_at_point` calls of 2026-09-27:

- 94 are inside the envelope with the SDK K, 100 with `measured-pitch` and 105 with `measured`;
- the median |pitch offset| falls from 7.6° to 4.9°;
- pitches past 16.3° fall from 2 to 0.

Looks at people above the head have room in yaw. Looks down at the desk or at a held object are
the constrained ones, and the calibration makes them worse. With the envelope this tight, a pitch
overshoot also costs yaw reach.

## 7. Attended check (item 11)

Run `--er on --er-trace …` with a small high-contrast object (a sticker or a coin on a stick) at
about 1 m. From a level head, place it in turn at:

- the top edge and the upper corners;
- the left and right edges;
- about two-thirds of the way down. Lower than that is out of the head's reach from a level head.

Ask "look at the sticker" each time: ER is least uncertain on a small object.

1. Run three passes: `--er-calibration sdk`, `measured-pitch` and `measured`. Keep face tracking on:
   the recorder's 15 fps `camera/` frames come from its stream.
2. Offline, run `pitch_calibration.py looks` and `summary` on each session. Pass for
   `measured-pitch`:
   - pitch: no systematic overshoot. `axes.pitch.image_move_per_need` is between 0.8 and 1.2; it is
     1.39 with `sdk`;
   - pitch miss RMS at most about 3°;
   - yaw: no worse than `sdk`.
3. In the `measured` pass, expect yaw to fall short by about the backlash, 2–5° on large looks. That
   confirms the yaw fix must wait for item 14.
4. Repeat one edge target at about 0.5 m and about 3 m. If the image/telemetry factor (1.05–1.07)
   shrinks with distance, it is parallax. If it does not, it is a kinematic scale in the head's
   model.
5. Note whether face following looks better or worse framed. It uses the same SDK K.

## Sessions used

- **Dwell pairs.** 11 sessions contributed at least 5 pairs each: e00-baseline, e00-baseline-2,
  er-shadow, objects-800ms, er-gate-fixed, er-on, retest-fixes, er-audio-direction,
  antenna-recheck, retest-merged and tracker-A-shadow. er-tuned-B3, tracker-B-on and evening
  contributed 8, 1 and 1.
- **Executed looks.** er-on (8), retest-fixes (2), er-audio-direction (4), antenna-recheck (2),
  retest-merged (3) and er-tuned-B3 (2).
  - Skipped: antenna-check (1), er-tuned-B3 (1) and retest-merged (3) had no match; er-on (1),
    retest-fixes (2) and antenna-recheck (1) never settled.
  - tracker-B-on's looks were all tracks.
- **Lag.** er-on, retest-merged and er-tuned-B3.
- night and night-fixes have no ER. The motion auditions and the reach sweep have no camera.

## Caveats

- Only 21 looks. The targets were people and plush toys at 0.5–2 m, and ER's own point on them is
  uncertain by a few degrees. The yaw conclusions rest on the servo, which varies with history.
- The daemon poll stalls for about 1 s at a time. Telemetry at both ends of a look exists for 11 of
  the 21.
- The self-calibrated f carries about ±15 px of uncertainty from the choice of distortion model. The
  SDK's error (142 and 253 px) is ten times that.
