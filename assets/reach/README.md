# Head-to-shell clearance table

`head_clearance.npz` holds the predicted gap in mm between Loopy's head and its
body shell. Values are stored as `gap_decimm`, int16 in 0.1 mm steps (a few nodes
are negative, see below), and are indexed by the commanded pose:

| axis | range | step |
|---|---|---|
| \|yaw − body\| | 0 to 70° | 5° |
| pitch (positive looks down) | −30 to 20° | 2° |
| roll, signed toward the turn | −20 to 20° | 5° |
| z | −12 to 0 mm | 3 mm |
| x, in the body frame | −20 to 20 mm | 4 mm |

`reachy_reach.py` reads the table and interpolates it at runtime. The writer keeps
every command at least `CLEARANCE_MM` (3 mm) from the shell. A pose outside the table
counts as touching, and nothing is clamped into the table. That covers:
- roll beyond ±20°;
- z below −12 mm;
- x beyond ±20 mm, or y beyond ±12 mm;
- pitch outside −30 to 20°;
- |yaw − body| over 70°.

The one exception is lifting: z above 0 earns no credit.

**Worst case (since 2026-09-28, the user's call after the cross-review).** Each cell is
the smallest gap over every pose the head may physically hold for that command. The
ranges come from the 19 holds of the 2026-09-27 reach sweep and, for how far the head
rises above its command, from every recorded session:

- pitch from 14° higher than commanded when the command looks up (−1° or further), 8° higher
  when it is level or down, to 6° deeper (`rise_deg` and `sag_pitch_deg[1]`, below);
- z 0.7–3 mm lower (`sag_z_mm`; measured −0.7 to −3.1);
- x 0–6 mm back (`sag_x_mm`; measured −1.9 to −5.8);
- head yaw up to 7° either side of the command, relative to the body (`backlash_deg`;
  measured +7.4, −6.6, +6.5, −7.1).

**The rise (since 2026-09-28, `head_reach.py rise`).** Looking up, the head sits higher than
commanded: gravity pulls it further back, and coming down from a look up it stops short.
Across 18,919 usable samples of 19 sessions it sat up to 11.0° higher when the command
looked up (holds reached 9.9°: −19.8° measured at −10° commanded, in two sessions) and up
to 5.2° higher level. The largest held-out excess (two folds of sessions) is 2.45°, so the margin is 2.5°,
and the sum is rounded up to the grid's whole degree: 14° and 8°. It is flat over every
looking-up command: past −25° the data (115 samples) shows smaller rises, which is not
trusted. The floor is linear between −1 and 0 commanded. Until 2026-09-28 the table assumed
the head always sat 2–6° lower, and on 416 recorded samples it read up to 2.70 mm more gap
than the mesh measured.

The gap is not monotone in any of these; looking up a higher head is worse, looking
down a deeper one. So each cell is a minimum over the whole set, taken from a 1° / 2 mm
grid of mesh distances (78 × 71 × 9 × 10 × 24 physical poses, pitch −44 to 26°).

Each node is then lowered so that interpolating between nodes never reads above that
worst case on the 1° / 2 mm grid inside the cells it touches. The lowering is up to
2.33 mm (where the rise steps between −1 and 0 commanded) and applies to 36,327 of
193,050 nodes. Stored values are rounded down. So, on that grid, the table is never
optimistic against the worst-case model.

Roll error (±2°) is not in the set; it is part of what the 3 mm is left for. Nor are
x and z past their sets looking up (x to −10.5 mm, z to −3.5 mm): those samples sat at most
6.7° above their command, and every recorded pose reads at least as much gap as the table
predicts (below).

The gaps come from the raw visual meshes in reachy_mini 1.10.0's MJCF: every head
part against `body_top_3dprint`, measured with coal. To regenerate the table (the
mesh grid, about 34,000 CPU-seconds, is cached in `~/.cache/loopy-reach/`):

    .venv/bin/python research/measurements/head_reach.py table
    .venv/bin/python research/measurements/head_reach.py validate   # 4000 poses, 75% at their yaw edge
    .venv/bin/python research/measurements/head_reach.py rise       # the rise and its margin, from the sessions
    .venv/bin/python research/measurements/head_reach.py replay     # every recorded measured pose vs the table

`reachy_reach` refuses to load a table whose SHA-256 differs from the one below, so a
regenerated table needs this README updated in the same change.

**Validation** (`validate`, seed 7, 4000 commands, 75% within a few degrees of their
own yaw edge):
- the table calls 1261 of them clear (fewer than before: most looking-up commands are not);
- the worst-case mesh gap there is at least 3.16 mm (0.5th percentile 3.30 mm), and none
  is under 3 mm;
- against the worst-case model the table reads a median 1.42 mm low, and at most 0.25 mm
  high off the check grid (interpolating in roll and z);
- 949 poses the model would allow are refused.

**Replay** (`replay`, every 2026-09-27 session): the measured pose's mesh gap minus the
table's prediction (the lowest reading over the commands sent 0.10–0.35 s before) is never
negative. At least +0.49 mm looking up (12,785 samples; −2.70 mm with the old table), +1.88 mm
level, +1.61 mm looking down. None of the 1,721 recorded contact samples came from a command
the table calls clear.

Evidence for the model and the margin is in
`research/measurements/er-local-tracker-design-2026-09-27.md`, sections "Reach recalibration",
"Worst-case envelope" and "Worst case looking up".

- File: `head_clearance.npz` (43378 bytes)
- SHA-256: `6cebdcd5ecb4acfb6229b59bbad9990e06274f1a7fbb18ab512d1f9f08cf1356`
- Regenerating writes new zip timestamps, so the hash changes even when the values do not.

## Refined table (opt-in, `--reach-model refined`)

`head_clearance_refined.npz` is the table for the refined model (`reachy_reach.use_model("refined")`,
`loopy_app.py --reach-model refined`). The worst-case table above stays the default.

The refined model keeps the worst case's sag sets for pitch (2–6° deeper), z (0.7–3 mm lower)
and x (0–6 mm back), and roll and y in the margin as before. It changes two things:

- **Yaw.** The fixed ±7° backlash is replaced by the writer's own servo model (`reachy_servo`).
  From its command history it bounds the physical yaw relative to the body to an interval:
  - a one-sided deadband of ±7.7°;
  - an overshoot that grows with the speed of the move, plus a fitted 2.1° tail;
  - re-seating from motion on the other axes;
  - each other axis's commanded span over the last 0.05 s (the axes share the delay).

  The table's yaw axis is the outer edge of that interval. Each node is the smallest gap over the
  12° back toward the body; a wider interval is queried in pieces.
- **Looking up.** The head can sit higher than commanded. The pitch set reaches up to the most-up
  pitch ever measured for that command or any deeper one, less a 3.5° held-out margin (−30.4° at
  −20° commanded). Past −25° commanded that follows the thin data (a rise of 2.7° at −30°), where
  the worst-case table (since 2026-09-28) keeps its 14°.

The same mesh, lowering and storage are used as for the worst-case table, from a physical-pose
mesh grid (`research/measurements/reach_refined.py grid`, cached in `~/.cache/loopy-reach/`).
The servo parameters, the looking-up floor and the query steps are stored in the file
(`model_json`), so its checksum covers them too.

    .venv/bin/python research/measurements/reach_refined.py fit      # writes research/measurements/reach-refined-fit-2026-09-28.json
    .venv/bin/python research/measurements/reach_refined.py table    # writes head_clearance_refined.npz
    .venv/bin/python research/measurements/head_reach.py validate --model refined

`reachy_reach` checks this file only when the refined model is chosen, and refuses it if its
SHA-256 differs from the line below. Evidence and validation are in
`research/measurements/reach-refined-2026-09-28.md`.

- File: `head_clearance_refined.npz` (61103 bytes)
- Refined table checksum (sha256): `4d79611c896c40921e2203eceb42c171784718e73d2c2a9799edfd54169859a0`
