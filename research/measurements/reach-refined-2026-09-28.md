# A refined head–shell model from the writer's own commands (2026-09-28, branch `claude/reach-refined`)

Offline only: no robot, no app, nothing with `--apply`. Opt-in behind `--reach-model refined`; the
default stays the worst-case envelope on main (cdf3b58), whose table and checksum are unchanged.

## Summary

- **What it is.** The writer keeps a servo model of its own commands (`reachy_servo.py`). From the
  command history it bounds where the head physically sits in yaw relative to the body: the head
  stops short in the direction it travelled, can overshoot after a fast move, and is re-seated when
  other axes move. A new table (`assets/reach/head_clearance_refined.npz`, own checksum) reads the
  mesh gap over that interval. Pitch, z and x keep the worst case's sag sets, except looking up.
- **What it gives back:** about 3° of yaw at the edges, for a head that came out from the body.
  Level 22.2° (worst 19.2°), pitch 5° 15.7° (12.9°), pitch 10° 10.1° (7.0°).
- **What it costs:**
  - straight down caps at 14.8° commanded (worst 16.3°), and pitch 15° has no turn left (1.4°);
  - looking up is limited to about −15° commanded (worst −25° at 60° of yaw, −30° at 7.5°);
  - fast, combined gestures are refused slightly more often than under the worst case.
- **What the data said about main.** Looking up, the head sits up to ~9° *higher* than commanded,
  where the worst case assumes 2–6° lower. On 416 recorded samples (mostly commanded −19 to −22°),
  main's table reads up to 2.70 mm more gap than the mesh measured. Nothing touched (the closest
  looking-up sample measured 4.8 mm), but most of main's 3 mm margin is spent there. The refined
  model covers it, and that is what costs the looking-up range. Main's worst case now covers it
  too (branch `claude/worst-lookup-fix`: a 14° rise looking up, the limit at −14.3° commanded; see
  `er-local-tracker-design-2026-09-27.md`, "Worst case looking up").
- **Recommendation.** Not a clear win to make default. It trades roughly 3° of turn at the level,
  5° and 10° edges for looking-up range and 1.5° of straight-down. The looking-up finding applies
  to main as it stands and deserves its own attended check (see the last section).

## Data

- Every 2026-09-27 session with the writer's `targets.jsonl` and `robot_state.jsonl` and 20 or
  more awake samples: 20 sessions, 20,130 awake telemetry samples.
  - The three motion auditions (`154206Z`, `154524Z`, `163139Z`) and the reach sweep (`162447Z`).
  - Every app session with the head awake: e00 baselines, ER shadow and on, the retests, tracker
    A shadow and B on, evening, the antenna checks.
  - The first audition (`153042Z`) jammed on the shell from clip 5. It is used only in the replay.
- **Timing.** Telemetry rows carry the time a request *started*, but a read can take up to 1.6 s
  (TCP retries) and the pose is sampled near its end. Each sample is re-timed from the daemon's own
  stamp. Its clock drifts ~40 ppm against the laptop, so the offset is taken from the fast reads
  within 30 s. Before this, apparent yaw errors reached 34°; after it, 7.5°.
- **Flags.** Samples are flagged and left out of the fit:
  - contact: measured mesh gap ≤ 1.5 mm (1,721 samples across the 20 sessions);
  - the 3 s after a contact, when the shell may have displaced the head;
  - the seat and the old wake hold (commanded z below −12.5 mm).

  That leaves 18,919 usable samples in 19 sessions.
- Each measured pose is scored with the raw-mesh model of `head_reach.py`. A new physical-pose
  grid (`reach_refined.py grid`) matches the cached base grid exactly on the 4.6M poses they share.
- Recorded ER look targets carry the camera calibration's pitch overshoot (1.45×, see
  `pitch-calibration-2026-09-28.md`). That does not touch this model, which maps each command to
  the measured pose; it only means the look commands are not the intended gaze.

## What the servos do

### Yaw relative to the body: a one-sided deadband

- **The deadband holds.** The head stays within 7.7° of the command:
  - 7.4° after the sweep's returns to centre;
  - 7.65° after one overshoot in the auditions.

  Left alone, it moves only when pushed, so it stops short in the direction it travelled.
- **Consequence.** A head that came out from the body is at or behind its command, plus an
  overshoot, not 7° past it.
- **Fast moves overshoot and friction holds it.** An ER look at 80°/s to yaw −25.5° held −29.3°
  for seconds. Body swings in the auditions carried the head 3–4° past.
- **Other axes re-seat the yaw.** After a combined pitch and yaw move, the yaw sat 2.6° past its
  command for 10 s. Even a slow pitch move (~12°/s, `125029Z`) left it 5° past. Gating this to
  fast moves leaves that drift outside the model, so it is not gated.
- **Some misses are workspace limits, not play.** When the head could not reach a command at all
  (−44° yaw at −30° pitch held −29°), the miss is inward, toward the body. That is safe, and it is
  reported apart.

### Pitch, z, x, roll and y: wider than the worst-case set, and not transferable per axis

- **Every axis exceeds the worst-case set.** Against the recorded data (hull over the delay):
  - pitch −11 to +6.8° (worst case +2 to +6);
  - z to −3.6 mm in the operating range (−3), −5.8 at the old wake hold;
  - x −8.3 to +3.9 mm (−6 to 0);
  - roll ±4–6° and y ±4–6.5 mm (both left to the 3 mm margin by the worst case).
- **Per-axis ranges don't transfer.** Fitted per 5° pitch bin on one fold of sessions and tested
  on the other, they were exceeded by up to 9° in pitch, 5.7 mm in x, 4.2 mm in z, 4.9° in roll
  and 5.7 mm in y. Most of that excess is the reach sweep's samples, including at commanded pitch
  ≥ 10°, where the sweep is almost all the data: its contact aftermath and its old wake hold.
- **A full independent box is too pessimistic.** Assuming every axis at its recorded extreme at
  once gives *less* reach than the worst case (level ~10°). The recorded gaps show the extremes do
  not co-occur.
- **So the non-yaw axes keep main's treatment,** judged in gap space: pitch 2–6° deeper, z 0.7–3 mm
  lower, x 0–6 mm back, roll and y in the margin. Level or looking down, with the refined yaw, the
  measured gap is never below the prediction (next section).

### Looking up, the head sits higher than commanded

- **Gravity pulls the head further the way it is tilted.**
  - At commanded −20°: 5–8° *higher*.
  - At commanded −30°: 1.6–4° lower.
  - The highest measured pitch in any session is −29.2°.
- **The back rim is close up there.** Straight ahead (x −3, z −2 mm), the mesh gap is ~5 mm at
  −28° physical, ~2 mm at −32°, and 0 by −36°.
- **Main's table is optimistic looking up.** On 416 samples, mostly commanded −19 to −22°, it reads
  up to 2.70 mm more than the mesh at the measured pose. No contact was recorded: the minimum
  measured looking up was 4.8 mm.
- **The refined table's floor.** It uses, per commanded pitch u, the most-up pitch ever measured
  for a command at u or deeper (monotone, nothing past the data). Its margin is 3.5°: the largest
  excess when fitted on one fold and tested on the other, among samples within ~11° of back-rim
  contact (measured above −22°). Elsewhere the excess reached 7.2°, but those samples were far
  from the rim.

### Not supported by the data

- **Direction-aware pitch sag.** From above, the sag is 2.3–2.9° only for pure pitch moves in the
  sweep. After any yaw, roll or z motion it reaches +5.8 to +6.8°. The straight-down cap is
  PITCH_DOWN_MAX = 17 anyway. The model keeps the worst case's +6°.
- **A play model per motor.** Motor errors reach 11°, and the other motors' motion back-drives
  each one. Head space is cleaner.
- **Re-seating only from fast moves.** See above: 5° of drift at ~12°/s.

## The model (`reachy_servo.ServoModel`)

Per writer tick, from the commanded yaw relative to the commanded body (u):
- **Upper bound.** hi = min(u + 7.7, max(hi + re-seat, u + overshoot(v))), where:
  - overshoot(v) = min(4.5, 1.0 + 0.03 v) + 2.1 tail;
  - v = the peak speed (°/s) of the current monotone run;
  - re-seat = 0.2 × (|Δpitch| + |Δroll| + |Δz mm| + ½|Δx mm|).
- **Lower bound.** lo mirrors hi.
- **No history** (start, re-seed): the full ±7.7°.
- **The box.** The yaw interval, plus each other axis's commanded span over the last 0.05 s. The
  axes share the 0.10–0.35 s command-to-physical delay (0.18–0.22 s for yaw, pitch and body in
  the auditions). Every command's box is checked when it is sent, so the head, at some recent
  command's pose, is in a box that read clear. With no span at all the recorded gaps are still
  never under the prediction.
- **Structure.** Chosen in the exploratory analysis on all sessions (a mild leak). The band from
  the data at its limit; re-seating ungated; the overshoot slope over the grid.
- **Escaping an unclear start** (a re-seed, a wake, a replay that begins looking up) is judged by the
  static reading (the pose at rest, history aside), with 0.05 mm of allowed wobble. Judged by the
  tick's box, every move back toward neutral read a little narrower (the box still holds the old pose
  and the yaw re-seating the move may cause), and a writer started at −22.6° looking up held there
  forever. It now clears in 10 ticks, to −15.2°.

### Held-out residuals (two folds of sessions; tail fitted on one, tested on the other)

Measured yaw outside the modelled interval, degrees:

| | fold A → B (tail 2.04) | fold B → A (tail 0.51) |
|---|---|---|
| hold | 0 of 6,671 | 1 of 6,699, max 0.71 |
| transition | 0 of 1,577 | 0.8%, p99.9 1.17, max 1.53 |
| reversal | 0 of 1,114 | 1.0%, p99.9 0.70, max 0.76 |
| all | 0 of 9,362 | 0.28%, p99.9 0.57, max 1.53 |

- **Final tail: 2.1°.** That is the largest residual in any fold, in-sample or held out (2.04).
  With it, no usable sample of any session is outside, in any regime.
- **Inward misses** (toward the body) reach 7.3°. These are the workspace limits above; they are
  on the safe side.
- **Thin data.**
  - Fast moves near the edges are rare: the largest residuals come from a handful of ER looks
    and body swings.
  - Commanded pitch ≥ 10° is almost only the reach sweep.
  - Level or down at |yaw| ≥ 12° there are 425 near-edge samples.
  - Looking up past −25° commanded there are 70 samples in 6 sessions.

## The refined table (`head_clearance_refined.npz`, checksum in `assets/reach/README.md`)

- **Layout.** Same axes and storage as the worst-case table. The yaw axis is the interval's outer
  edge (after mirroring); each node covers 12° back toward the body. A wider interval is queried in
  pieces, and one across the body's line is cut there and mirrored.
- **Pitch set per command:** from the looking-up floor to 6° deeper.
- **Interpolation.** Nodes are lowered as in `head_reach.build`: 1.77 mm at most, and never
  optimistic on the 1° / 2 mm grid afterwards.
- **Runtime.** The writer reads the box every tick. Over 3,200 ticks of random goals, refined
  `Motion.step` takes 0.83 ms median, 2.3 ms at p99 and 7.5 ms at most (worst: 0.34, 0.58, 0.95 ms),
  against a 20 ms tick.

## Offline safety evidence

- **`head_reach.py validate --model refined`: PASS.** 4000 edge-heavy boxes, a quarter widened as
  if moving. The mesh is read over each whole box: 1° in yaw and pitch, 1 mm in z, 2 mm in x, 2.5°
  in roll, both ends of y.
  - The table says clear for 1,018; there the mesh reads at least 3.04 mm (0.5th percentile 3.35).
  - Off the grid the table reads at most 0.35 mm above the mesh, a median 1.15 mm below.
  - It refuses 764 boxes the mesh reads clear.
- **`head_reach.py lifecycle --model refined`:** 8/8 PASS, scored by the mesh over the writer's
  boxes. The tuck closes onto its seat; the lift from the seat, a re-seed on the rim and a
  jammed fault hold only open the gap.
- **`reach_sweep.py sim --reach-model refined`, full and `--interior`:** every command reads clear
  (closest 3.0 mm).
  - Nine full-pass steps hold short of the static expectation, never past it: the fast edge
    approaches, moves that turn and change pitch at once, and the edge approached in pitch.
  - Worst-mode sims are unchanged and clean.
- **Replay** (`reach_refined.py replay`): PASS.
  - **Recorded commands through the refined check:**
    - no recorded contact would have been allowed;
    - of 1,721 contact samples, 312 lie in some tick's modelled box, and those ticks read at most
      0.82 mm;
    - the other 1,409 lie in no box (the shell had pushed the head; most are the jammed first
      audition and the sweep's edge contacts), and the ticks at the nominal delay read under 3 mm
      for all of them.
  - **Gap space.** Measured gap minus the refined prediction is never negative on 16,291 free
    samples predicted under 10 mm:
    - at least +1.01 mm looking up;
    - +1.61 mm level or down;
    - +1.71 mm at |yaw − body| ≥ 12°.

    The worst-case table: −2.70 mm at worst, on 416 looking-up samples.
  - **The same commands as goals for the refined writer:**
    - every command it sent reads at least 3.00 mm by its table, except the few ticks each segment
      spends escaping an unclear start (a replay segment begins mid-wake with no history);
    - the mesh over the 300 tightest boxes reads at least 4.01 mm.
- **The risky backlash case** (`test_centring_from_the_edge_then_looking_down_waits_for_the_modelled_head`):
  - Setup: turn to the level edge, then centre and look down at once.
  - The model keeps the head up to 7.7° out on the side it came from.
  - The writer holds the pitch where that whole box reads clear, by the table and by the mesh.
  - Coming in from the other side, the same look goes deeper.

## Reach and what it gives back

Max |yaw − body| (°), neutral head, by commanded pitch. Refined: a head that came out from the
body at up to 30°/s (the sweep's and face pursuit's speeds; the writer's full 80°/s slew stops
~1.5° short).

| pitch | −30 | −25 | −20 | −15 | −10 | −5 | 0 | 5 | 10 | 15 | 17 | straight-down cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b6104c6 | 70 | 70 | 70 | 65.0 | 52.2 | 41.7 | 32.9 | 25.5 | 19.2 | 13.5 | 11.3 | 17.0 |
| worst (main) | 7.5 | 60.5 | 55.8 | 45.6 | 35.7 | 26.9 | 19.2 | 12.9 | 7.0 | 1.4 | 0 | 16.3 |
| refined | not clear | not clear | not clear | 11.0 | 37.0 | 29.7 | 22.2 | 15.7 | 10.1 | 0 | 0 | 14.8 |

Looking up, refined is clear straight ahead only to −15.2° commanded (`pitch_up_reach`); at −14.7°
it turns 19°.

What it gives back, through the real writer (`reach_refined.py reach`):
- **Sulk** (authored yaw 25, pitch 6, z −3 mm) holds its turn at 20.7° (worst 19.2°). Both lose
  all the droop, and a nod from it has no room in either.
- **A 12° nod from a level head held at yaw:**

  | yaw | 0 | 5 | 10 | 15 | 20 |
  |---|---|---|---|---|---|
  | worst | 12.0 | 11.7 | 7.3 | 3.2 | 0 (held at 19.2) |
  | refined | 12.0 | 11.1 | 7.4 | 3.8 | 0.4 |

  Pitch motion re-seats the yaw, so the nod gains little.
- **Audition keepers**, share of recorded commands the check would refuse, worst → refined:
  - tail_chase 91 → 90%;
  - felting_counter 78 → 80%;
  - tether_pull 38 → 54%;
  - over_shoulder 10 → 16%.

  Untouched clips: 6 → 4 of 34. These are fast, combined moves: overshoot and re-seating widen the
  refined interval past the worst case's ±7°.

## Running it

    .venv/bin/python loopy_app.py --run --reach-model refined ...              # the app (attended only)
    .venv/bin/python research/measurements/reach_sweep.py sim --reach-model refined [--interior]
    .venv/bin/python research/measurements/reach_sweep.py run --reach-model refined --interior   # preview
    .venv/bin/python research/measurements/reach_sweep.py analyze <session> --reach-model refined
    .venv/bin/python research/measurements/head_reach.py validate --model refined
    .venv/bin/python research/measurements/head_reach.py lifecycle --model refined
    .venv/bin/python research/measurements/reach_refined.py fit|table|replay|reach

- `reachy_reach.use_model("refined")` switches the process.
- `reachy_reach` loads the refined table only then, and refuses it if its checksum differs from the
  README's own line.
- `Motion(reach_model=...)` overrides the choice for one writer.

## For the attended refined sweep (before "refined" could become the default)

The plan stays: the interior pass first, then the full pass. There must be no touch, and
`reach_sweep.py analyze --reach-model refined` must PASS. That now includes the servo check:
every measured yaw inside the replayed box.

1. **The deadband and overshoot on the robot.** The `r-centre-from±` holds should sit up to 7.7°
   toward the side they came from, never beyond. The `r-edge±fast` holds should stay within the
   modelled overshoot.
2. **Holds at the refined edges** (22.2° level, 15.7° at 5°, 10.1° at 10°) must read ≥ 3 mm by
   `head_reach.py check`. If they read ≥ 6 mm, relaxing the margin could be proposed offline.
3. **Centring, then looking down, from each side.** The pitch should stop where the model says,
   with no touch.
4. **The level edge from above and from below.** The sag and the yaw re-seating should stay
   inside the box.
5. **Looking up (both models).** In steps from −15° to −25° commanded, at yaw 0 and ±10°, measure
   the physical pitch and the mesh gap. This checks the "head sits higher" floor. It is also the
   one place where main's table was measured optimistic. It needs its own consent, like the rim
   test.
