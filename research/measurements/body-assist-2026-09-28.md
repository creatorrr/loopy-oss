# Body-yaw gaze assist (2026-09-28, branch `claude/body-yaw-assist`)

Status: an offline prototype for Diwank to evaluate. It is off by default (`--body-assist off`) and
has not been run on the robot. It is not merged.

## Why

The head–shell envelope merged in b6104c6 keeps the head at least 3 mm from the shell. That cut the
head's yaw relative to the body to about ±33° level, 19° at pitch 10 and 11° at the pitch cap of 17
(it was ±50°). The body only followed past 65° of head yaw, so it never helped. A person more than
about 33° to the side was not faced; the head stopped at the edge. At pitch 10 the writer also gave
up the pitch to keep the yaw, so a face at (45°, 10°) was held at (32.9°, 0°).

## Design

**Frames.** The writer commands head yaw in the world frame, and the SDK turns the Stewart platform
to hold it while the body turns. So turning the body under a held gaze does not move the gaze. It
only changes yaw − body, which is what the envelope limits.

**One writer.** The assist is a body-yaw offset added inside `Motion.step`, on top of whatever the
composer, a recorded take or a handoff brake authors. It adds no writer, no `goto_target` and no
`play_move`, and it never calls `set_automatic_body_yaw`. A test runs `Motion.run` against a fake
robot and sees only `set_target`. Composition, takes and brakes all work from the authored pose, the
command minus the offset. With the assist off or at home the two are the same.

**When it turns the body (`reachy_assist.BodyAssist.plan`).** It moves pose-to-pose:

- **Out.** It acts only while a sustained gaze owns the head: face tracking, an object track, or a
  pinned ER look (for a look it plans for the destination at once). When the gaze comes within a
  lead of the envelope edge, the body picks a new stance. The edge is the full-pose reach (pitch,
  roll, x, y, z, via `reachy_reach.rel_reach`). The lead is 3°, plus 0.4 s of the gaze's outward
  speed. The new stance puts the gaze `comfort` inside the edge: 10°, or half the reach if that is
  less. The body then holds until the gaze crosses the lead line again. That gap (10° vs 3°) is the
  hysteresis, so a target hovering at the edge moves the body once.
- **Back.** Once the gaze has stayed inside the home stance's comfort zone for 1.5 s, the body goes
  home in one move. Home is the authored body, usually 0, so the assist only undoes what it did. If
  the gaze swings fast toward the far edge of the turned stance, the body starts home at once.
- **Anything else** may only bring the body toward home, never away. That covers poses, gestures,
  specials, holds and glances, meaning non-pinned looks and searches. A glance stays a head turn,
  as the canon has it: a body turn reads as whole-body attention, a head turn as a glance.

**How it moves.** There is one acceleration-limited profile: 35°/s peak (under SLEW body 40) and
60°/s² (the writer's handoff brake). It is re-planned from the current state each tick, so a new
stance mid-move blends in without a jerk, and it stops exactly on the stance. The body clamp stays
±45° (CLAMP body).

**The head during a turn.** For a sustained gaze beyond the edge, the head keeps its pitch and waits
at the edge while the body turns, the way object tracks already do. `pose_clamp` alone would keep
the yaw and give up the pitch. The head stays within 50° of the body (CLAMP yaw, now relative), and
the world yaw limit widens from 50° to 70°.

**Shell clearance stays authoritative.** The body goal is set first. The head goal is clamped
against this tick's slewed body. Then the unchanged `pose_clamp` and the "toward the shell only
while clear" hold run as before. The assist only turns the body toward the gaze or back home, and
the writer's checks decide every command.

**Takes, brakes, wake and sleep.**
- **Head requests.** A head request (nod, pose, look, take) waits for the body to stop, as it
  already waits for the head. `head_is_still` counts the assist's motion.
- **Brakes and takes.** While a take plays or a brake runs, the assist stops on its own profile and
  holds. A take plays its own body path from the settled command, tick for tick as without the
  assist. That includes a cut at CLAMP body or SLEW.
- **Wake, sleep and holds.** These are absolute trajectories. The assist resets to zero, and the
  trajectory is identical tick for tick to a writer without the assist.

**ER.**
- `Motion.gaze_reachable` and `GeometryPolicy.body_assist` let `validate_look` and the tracker's
  `out_of_reach` accept targets the body can turn to: |yaw| ≤ 45° + the head reach at that pitch,
  capped at 70°, and still inside ER's own 60°/35° box.
- Track targets clamp to that assisted reach.

**Flag.** `loopy_app.py --body-assist on|off`, default off. It is plumbed to
`Motion(body_assist=...)`. With it off the writer never calls the assist (a test patches it to
raise), and ER's reach is unchanged.

### Parameters (`reachy_assist.py`)

| name | value | meaning |
|---|---|---|
| `GAZE_YAW_MAX` | 70° | world yaw a gaze may take with the assist on (CLAMP yaw 50 without) |
| `REL_MAX` | 50° | head yaw relative to the body (the old CLAMP yaw) |
| `BODY_MAX` | 45° | CLAMP body |
| `LEAD_DEG`, `LEAD_S` | 3°, 0.4 s | start turning this far inside the edge, plus 0.4 s of outward gaze speed |
| `COMFORT_DEG` | 10° (≤ half the reach) | where a turn leaves the gaze, and the home zone for the return |
| `RETURN_DWELL_S` | 1.5 s | the gaze stays in the home zone this long before the body returns |
| `SPEED`, `ACCEL` | 35°/s, 60°/s² | body profile |

The assisted world reach for a neutral head: 70° level (the cap), 64° at pitch 10, 56° at pitch 17.
That is back past the old ±50° at every pitch the writer allows.

## Offline comparison

`python research/measurements/body_assist_sim.py --compare --json research/measurements/body-assist-2026-09-28.json`

**Setup.**
- The real writer at 50 Hz, with simulated detections every 0.1 s.
- Tracking speed 18°/s (the app default).
- Every step target appears at t = 1 s.
- "Faced" means the head's world yaw (= body + yaw relative to the body) is within 2.5° of the
  target for face tracking, whose attention stops about 2° short, and within 0.5° otherwise.
- Minimum clearance is the table's predicted gap over every command.

| scenario | assist | time to face (s) | yaw error at end | pitch error at end | body travel | body moves / reversals | min clearance (mm) |
|---|---|---|---|---|---|---|---|
| face 45° level | off | never | 12.1 | 0 | 0 | 0 / 0 | 3.0 |
| | on | 2.52 | 0 | 0 | 23.5 | 1 / 0 | 5.6 |
| face 60° level | off | never | 27.1 | 0 | 0 | 0 / 0 | 3.0 |
| | on | 3.34 | 0 | 0 | 38.2 | 1 / 0 | 5.5 |
| face 45° pitch 10 | off | never | 12.1 | 10 | 0 | 0 / 0 | 3.0 |
| | on | 2.52 | 0 | 0 | 33.8 | 1 / 0 | 4.5 |
| face 60° pitch 10 | off | never | 27.1 | 10 | 0 | 0 / 0 | 3.0 |
| | on | 3.34 | 0 | 0 | 45.0 | 1 / 0 | 3.7 |
| face −60° pitch 10 | off | never | 18.7 | 10 | 0 | 0 / 0 | 3.0 |
| | on | 3.80 | 0 | 0 | 42.9 | 1 / 0 | 5.3 |
| ER look 60° pitch 10, 6 s hold | off | never | 27.1 | 10 | 0 | 0 / 0 | 3.0 |
| | on | 1.60 | 0 | 0 | 45.0 | 1 / 0 | 3.0 |
| ER look 45° level, 6 s hold | off | never | 12.1 | 0 | 0 | 0 / 0 | 3.0 |
| | on | 0.76 | 0 | 0 | 27.8 | 1 / 0 | 3.0 |
| ER look 60° pitch 10, 1.5 s hold (app default) | off | never | | | 0 | 0 / 0 | 3.0 |
| | on | 1.52, held 0.72 s | | | 90.0 | 2 / 1 | 3.0 |
| object track 60° pitch 5 | off | never | 34.5 | 2 | 0 | 0 / 0 | 3.0 |
| | on | 3.52 | 0 | 0 | 43.9 | 1 / 0 | 5.8 |
| sweep 0 → 60 → −60 → 0 at 10°/s | off | | mean 8.7, max 27.1 | | 0 | 0 / 0 | 3.0 |
| | on | | mean 6.9, max 8.2 | | 113 | 5 / 2 | 4.2 |
| hover 29 ± 2.5° level, 0.4 Hz, 25 s | off | | | | 0 | 0 / 0 | 3.0 |
| | on | | | | 7.6 | 1 / 0 | 5.5 |
| hover 16 ± 2.5° pitch 10, 25 s | off | | | | 0 | 0 / 0 | 3.1 |
| | on | | | | 3.2 | 1 / 0 | 4.8 |
| out to 60° for 8 s, then back to 0 | off | | | | 0 | 0 / 0 | 3.0 |
| | on | | | | 76.5 | 2 / 1 | 5.3 |

**Reading it.**
- **Face tracking.** The 18°/s tracking speed paces the time to face. The body turns once, faster
  than that, and holds. With the assist the pitch is kept. Without it the writer drops a pitch-10
  gaze to 0 at the edge.
- **ER looks** are paced by the body. The head waits at the edge, at exactly the 3 mm the envelope
  allows, while the body turns.
- **The app's default look hold (1.5 s) is short for this.** The body turns all the way out (45°),
  the look is faced for only 0.72 s, and then face tracking takes the gaze back. The body returns
  1.5 s later, 90° of travel for one look. Use `--er-look-hold 3` or more with the assist, or decide
  that short looks should not turn the body.
- **The sweep.** The body steps out with the target and holds while the target comes back. It goes
  home as the gaze crosses the centre, then out on the other side: 5 moves and 2 reversals for two
  full swings. The idle roll of 3° makes the two sides differ by a few degrees.
- **Hovering at the edge** moves the body once (8° and 3°), and it is then still for the rest of
  the 25 s. There is no chatter.
- **Flag off is unchanged.** All 13 scenarios with the assist off command the same path as
  `origin/main`, tick for tick, with a largest difference of 0.0 (`--compare`).
- **Cost.** A writer tick takes 0.31 ms off and 0.70 ms on, including two or three full-pose reach
  searches.

## Tests

`test_body_assist.py` has 36 tests:
- **Wide targets are faced.** Face tracking at ±45° and ±60°, level and at pitch 10, is faced by
  head plus body, with the pitch kept, in one turn and no reversal. With the flag off the head
  stops short.
- **Looks and tracks.** A pinned ER look at 45°, 60° and −60°, level and at pitch 10, is faced
  within 2 s, brake included, and held. Object tracks at 60°/0°, 60°/10° and −50°/15° are faced.
- **Clearance and limits.** Every command stays at least 3 mm clear: in all of the above, in 24
  random wide gaze targets (tracking and looks over ±75°, pitch −15 to 25), in the hover and in the
  return. Body speed, acceleration, SLEW, CLAMP body, |yaw − body| ≤ 50 and |yaw| ≤ 70 hold
  throughout.
- **No chatter.** A target hovering at the edge (level at 29° and 31°, and pitch 10 at 16°) gives
  exactly one body move and then 15 s of stillness.
- **Return.** Out and back gives two moves and one reversal. A gaze that settles in the home zone
  waits the 1.5 s dwell. A 0.8 s look back does not bring the body home.
- **Flag off.** The assist is never consulted (it is patched to raise). The body stays 0, the world
  yaw stays within 50°, and the track clamp is the same as before.
- **Glances.** A non-pinned look and `look_left` never move the body.
- **Takes.** A recorded take that turns the body, including past CLAMP body, plays its own path
  from the settled command. The offset is frozen during it.
- **Brakes.** A nod requested mid-turn waits for the body to stop smoothly.
- **Wake and sleep.** Both run tick for tick like a writer without the assist, and reset it.
- **One writer.** `Motion.run` only ever calls `set_target`, and `body_yaw` is the commanded body.
- **ER.** `validate_look` rejects 40°/0°, 55°/0° and 40°/10° with the flag off and commands them
  with it on. `Embodied._reachable` follows the writer.
- **App flag.** It defaults to off.

Full suite: 1702 passed, 4 skipped (1666 before, plus 36 new).

## Risks and open questions

- **Head tracking fault during body turns.** `loopy_app` withdraws motion after three health reads
  with head error above 15° + 0.08·ω, where ω is the head's speed only.
  - In the motion auditions (`154524Z`, `163139Z`) the body followed its command with a best-fit
    lag of 0.2 s, telemetry included, and an error of up to 9.8° at 40°/s.
  - A head held in the world frame while the body turns shows that lag as head yaw error. Add the
    ±7° yaw backlash and a 35°/s body turn could approach 15° for a moment.
  - Three reads in a row are unlikely within one 1–1.6 s turn. Watch for it. If it trips, lower
    `SPEED`, or count the body's speed in ω (a fault-logic change, not made here).
- **Short ER looks** (see above): the default 1.5 s hold makes the body swing out and back.
- **Absolute tool looks.** `look_left`/`look_right` and poses are absolute world yaw. With the body
  turned 36°, "look left 30" turns the head slightly right relative to the body. Poses and
  `center` put the head at their world yaw at once. The body then follows home: at once if the head
  would otherwise pass the edge, otherwise after the dwell.
  Should tool looks and poses become relative to the body when the assist is on?
- **Glances stay head-only by choice.** The brief listed expression looks among the targets; only
  pinned (ER) looks turn the body here. Making glances turn it too is a one-line change in
  `Expression.gaze_sustained`.
- **Parameters are guesses.** The speed, lead, comfort and dwell come from the canon (pose-to-pose,
  holds, ends on stillness), not from watching the robot. The 1.5 s return dwell and the 35°/s peak
  are the ones to tune by eye.
- **Asymmetric reach from the idle roll.** The rest pose's 3° roll gives the +yaw side about 27° of
  level reach and the −yaw side about 41°. So for the same target the body turns about 14° more
  on the +yaw side.
- **Sustained assist turns are unseen.** The auditions drove the body at up to 41°/s, but only in
  short recorded clips. Nobody has yet watched or heard repeated 20–45° attention turns.

## Attended check (Diwank present)

The body turns up to 45° either way. Clear everything within reach of the head and antennas all
round before starting, and keep a hand near the power switch.

1. Run the app as usual with `--body-assist on` added, recorded as always. The log should say
   "Body assist on".
2. **Face tracking, level.** Stand in front, then walk slowly to about 45° and then 60° to one side.
   Stop at each.
   - The head turns first and the body joins as the head nears its limit. Loopy ends facing you,
     then the body holds still.
   - Say "touch" at any contact.
   - Repeat on the other side.
3. **Pitch.** Sit down at about 45°, so the gaze drops about 10°. The body should turn further and
   the head keep looking down at you, not level.
4. **Edge hover.** Stand at about 30° and sway a little. Expect one small body move, then stillness,
   with no hunting.
5. **Return.** Walk back to the front and stay. The body should come home in one smooth move about
   1.5 s after the head settles, while the head keeps looking at you.
6. **During a turn.** While the body is turning, ask for a nod or trigger an expression. The body
   should stop smoothly first, then the gesture plays. If `--er` is on, ask Loopy to look at
   something about 50° to the side, once with the default look hold and once with
   `--er-look-hold 3`. Judge whether the out-and-back is acceptable.
7. **Goodnight while turned.** The tuck should bring the body home within the sleep trajectory. Wake
   should be normal.
8. **Throughout,** watch for a `head_tracking_fault` during body turns, any contact, and body motor
   noise.
9. **Afterwards**, from the session:
   - `python research/measurements/head_reach.py check <session>`: the edge holds should read at
     least 3 mm.
   - Compare commanded and measured `body_yaw` in `targets.jsonl` and `robot_state.jsonl` for lag
     and overshoot.

## Update: worst-case envelope and the cross-review (2026-09-28, branch `claude/motion-safety-review`)

The envelope is now the worst case of sag and ±7° backlash (S2). The head's own reach is:
- ±19° level;
- 7° at pitch 10;
- 1.4° at pitch 15;
- 15.1° level and 4.8° at pitch 10 toward the idle roll.

So the assist matters more, and some of it changed. Details are in
`er-local-tracker-design-2026-09-27.md`, "Worst-case envelope".

- **Assisted reach:**
  - stances stay 2° inside CLAMP body, so a drifting authored body never has the clamp
    cut a moving body dead;
  - the world reach is 62° level, 56° at pitch 5 and 50° at pitch 10;
  - a 60° target at pitch 10 is out of reach now.
- **Hysteresis:**
  - the lead is capped at half the comfort, so a stance always leaves a band;
  - a still body needs a new stance at least 2° from its own;
  - a stance switched inside the braking distance is passed and returned to at ACCEL,
    no longer snapped onto.
- **Low down it steps.** At pitch 10, face tracking to 45° turns the body in about 4
  steps with no reversals, because each stance can lead the head's travel by only a few
  degrees. The attended A7 "one move per approach" holds level and not at pitch 10.
- **Lagged body (S4):**
  - a pinned look also stays clear of the body as commanded 0.25 s ago, up to 3° inside
    it while turning;
  - face and object pursuit do not (it made the body stop and restart); they are
    measured instead.
  - The recorded turns show the head's yaw relative to the body trailing by the same
    0.17–0.20 s as the body, so the lag should not reach the shell. A7 should confirm it
    from `robot_state.jsonl`, measured head yaw minus measured body yaw against the
    command.
- **Tracking fault (S5):** the allowance now counts the body's speed (0.3 s of it, held
  0.6 s).
- **Face targets are reach-clamped before the follower,** as object tracks are. The head
  now slows into the edge instead of stopping in one tick (up to 900°/s² before).

`python research/measurements/body_assist_sim.py` (the last column is against the body
as commanded 0.25 s earlier):

| scenario | time to face (s) | body moves / reversals | min clearance (mm) | vs lagged body (mm) |
|---|---|---|---|---|
| face 45 level | 2.52 | 1 / 0 | 4.55 | 2.16 |
| face 60 level | 3.34 | 1 / 0 | 3.0 | 2.16 |
| face 45 pitch 10 | 4.04 | 4 / 0 | 3.0 | 0.29 |
| face 60 pitch 10 | out of reach (50°) | 4 / 0 | 3.0 | 0.29 |
| ER look 45 level, 6 s | 1.40 | 1 / 0 | 4.92 | 3.71 |
| ER look 60 pitch 10, 6 s | out of reach | 1 / 0 | 3.01 | 3.01 |
| ER look 60 pitch 10, 1.5 s | out of reach | 2 / 1 | 4.4 | 3.62 |
| track 60 pitch 5 | 7.4° short (reach 56°) | 1 / 0 | 3.0 | 0.31 |
| sweep 0 → 60 → −60 → 0 | mean error 6.9°, max 8.2° | 7 / 2 | 4.11 | 3.78 |
| hover 29 ± 2.5 level | | 1 / 0 | 4.55 | 2.16 |
| hover 16 ± 2.5 pitch 10 | | 1 / 0 | 3.0 | 0.46 |
| out 60, back to 0 | | 2 / 1 | 3.0 | 2.16 |

A writer tick takes 0.59 ms with the assist off and 0.68 ms with it on. The off case
now includes the face-target reach clamp.
