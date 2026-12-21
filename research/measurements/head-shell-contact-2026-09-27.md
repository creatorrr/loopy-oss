# Head–shell contact on Loopy (2026-09-27/28)

Where the head hits the body shell, what the measurements show, and what the SDK offers to prevent
it. Status: an envelope has been merged to main (b6104c6, 2026-09-28) and is pending an attended re-sweep.
See "Resolution" at the end of this note.

## Shell geometry (user renders of the Reachy Mini 3D model, 2026-09-28)

The renders are kept outside git in `~/loopy-data/reference/shell-renders-2026-09-28/`:
`render-13.png` is the side, `render-14.png` the front three-quarter, and `render-15.png` the back.

- The top edge of the shell is **not level**. It is cut like a cracked eggshell:
  - a tall point at the **front**, just under the chin, which comes closest to the head;
  - a high **back**, just under the rear of the head;
  - **dips at the sides**, where the Stewart rods show through.
- The cut looks **asymmetric** left to right. That has not been measured; check it against the mesh.
- The head is a rounded box, wider than it is deep, so turning swings its lower corners over
  different parts of the edge.
- Consequence: clearance depends on where the underside of the head sits over the edge. That means
  yaw relative to the body, pitch, roll and z together, not pitch alone and not symmetric in yaw.
  This matches the user's report: "whenever the head was low and turned quite a bit this happened
  occasionally (30-40% of the time)".

## What was observed

**The user saw contact:**
- In the motion audition, on clips #2 (look down), #4 (glance aside) and #13 (shy duck) of
  `~/loopy-data/sessions/20260927T154206Z-motion-audition/`. The head's lowest measured pitch in
  those clips was 28.9°, 22.9° and 24.6°.
- In about a third of later clips where the head was low and turned (the body batches
  `...154524Z-...` and `...163139Z-...`). These are not labelled per clip.
- In normal app sessions: conversation, ER looks and tracking. The user says the hits are "not too
  harsh on the motors so far".

**The current model misses them.** By the pitch/yaw line in main (`REACH_CONTACT`), every audition
clip stayed 5–54° inside the limit. The clips that hit reach |roll| 16–22° and z −13 to −15 mm, and
those are not in the model.

**Reach sweep** (`research/measurements/reach_sweep.py` on branch `claude/reach-sweep`; session
`~/loopy-data/sessions/20260927T162447Z-reach-sweep/`, run by the user from a tmux pane):

- **Pitch sag.** The head sits about 3° lower than commanded at pitch 5–20, and 4.4–5.8° lower at
  pitch 0. A command of 20° measured 22.6–23.8°, which is at the ~23° contact onset. Command
  limits must be set in commanded units; the cap needs to be about 17°.
- **Yaw offset.** The yaw error depends on the direction of approach, is steady, and is about ±7°.
  "Centre" landed at +7.4° after the head came from the + side and at −6.6° after it came from the −
  side. It stays flat for more than 7 s, so it is not lag; the servos settle short of the target. The
  user saw this ("center brings it back but like a few degrees off"). The motor gains are not ours to
  change, so any fix has to be in software.
- **Yaw reach.** The head fell short of the commanded limits, and not symmetrically:
  - at pitch 10, ±45.5° commanded reached +42.9° and −37.3°;
  - at pitch 15, ±34.5° reached +27.4° and −28.8°;
  - at pitch 20, +25.5° stalled at 15.0°, and pitch dipped to 28° with roll 5° on the way. The
    sweep's watchdog aborted there, likely because the head was pressing on the shell.

**Earlier data:** in tracker stage B, a command of yaw 50° / pitch 19.8° stopped at yaw 31° / pitch
18.4° (both measured) and raised `head_tracking_fault`.

## What the SDK has (reachy_mini 1.10.0)

- The robot daemon runs `AnalyticalKinematics` with collision checking off. `GET /api/kinematics/info`
  returns `{"engine": "AnalyticalKinematics", "collision check": false}`. Nothing below Loopy's writer
  stops contact.
- `reachy_mini.kinematics.placo_kinematics.PlacoKinematics(urdf, check_collision=True)`:
  - loads `descriptions/reachy_mini/urdf/robot_simple_collision.urdf` and pairs the head collider
    with every torso collider;
  - `compute_collision(margin=0.005)` returns a bool;
  - the IK can add a hard avoid-self-collision constraint with a 1 mm margin.
- Placo does not import in the shared `.venv`: `liburdfdom_sensor.so.4.0` is missing, while the
  venv's `cmeel.prefix/lib` has urdfdom `.so.6`. Use a separate scratch venv. Do not modify the
  shared one; the app runs from it.
- The "simple" collision model may use primitives or convex hulls for the shell, which would fill in
  the side dips. Check it against the fine meshes (`urdf/assets`, `mjcf/`). MuJoCo also
  convex-hulls its mesh colliders, so prefer coal/hpp-fcl or trimesh distance on the raw STL for the
  non-convex shell.

## Plan

1. `claude/reach-recalibration` (background subagent):
   - build a clearance envelope in commanded units over (yaw − body, pitch, roll, z), from the SDK
     meshes and calibrated on the contacts above;
   - the envelope may be asymmetric in yaw;
   - the writer enforces it the same way it enforces `reach_clamp`;
   - tests, plus a report of what expressive range it costs.
2. Merge, then have the user re-run the reach sweep, updated to the new limits and with a check of
   the centring error from both sides.
3. No more motion-library auditions until then.
4. Later: software trim for the ±7° centring error, for example approaching targets from a
   consistent side or a closed-loop trim from the daemon's `head_pose`. The ER look accuracy work
   (the ~20% vertical calibration error) should be re-read in light of the ~3° pitch sag.

## Resolution (merged b6104c6, 2026-09-28; attended re-sweep pending)

Details are in the "Reach recalibration (2026-09-28)" section of `er-local-tracker-design-2026-09-27.md`.

**The offsets come from the motors, not the kinematics.**
- The daemon reports fk(present angles) and drives to ik(target) with the same analytical model, and
  fk(ik(T)) round-trips to 0.01°. So any gap between commanded and measured is the motors not
  arriving.
- The Stewart motors run a P-only loop (PID 300, 0, 0).
- stewart_2 and stewart_5 sag 3–9° under gravity. That puts the head's pitch about 3° deeper than
  commanded; it is 2.3–2.9° from above and 4.4–5.8° from below.
- Friction gives about ±7° of yaw backlash, and x and z also sit off by a few mm.

**Contact model.**
- It uses the SDK's own head and shell triangle meshes, measured with coal (already in `.venv`).
- MuJoCo's convex-hull head collider and `robot_simple_collision.urdf` were both rejected, because
  they fill in the rim's dips.
- Validated against what was seen:
  - the three clips the user saw hit are that run's three closest;
  - about 30–35% of the rated clips come within 1 mm, against the user's estimate of 30–40%;
  - the stage B stall and the sweep's edge holds read 0.0–1.0 mm.
- The four p10 and p15 yaw extremes in the sweep were light contacts, not just servo error.

**New writer limits, in commanded units** (`reachy_reach.py`, `assets/reach/head_clearance.npz`):
- `PITCH_DOWN_MAX = 17`.
- `CLEARANCE_MM = 3.0` over yaw−body, pitch, roll, z and x, with the physical pose predicted as the
  command plus 4° of pitch and 2 mm lower.
- The level-gaze reach drops from ±50° to about ±33°; it is 19° at pitch 10 and 11° at pitch 17.

**Costs:**
- A person more than about 33° to the side is no longer faced; the body only follows past 65°. A
  body-yaw assist would recover this.
- The sulk pose already touched the shell, so it loses most of its droop.
- Of the audition keepers, tail chase is reshaped on 61% of its samples, felting counter on 43% and
  tether pull on 22%. Over-shoulder is untouched.

**Next attended step:**
- Run `research/measurements/reach_sweep.py run --apply` (65 steps, about 8 min; it now records
  `head_joints`), then `head_reach.py check <session>` and `reach_sweep.py analyze <session>`.
- Edge holds should read ≥ 3 mm, and the sag at the cap should read 19.3–20.8°.
- Widening the reach later needs a separate attended rim test.

**Update: worst case looking up (2026-09-28, branch `claude/worst-lookup-fix`).** Details are in the
"Worst case looking up" section of `er-local-tracker-design-2026-09-27.md`.
- Since the worst-case envelope (cdf3b58), the table takes every pose the head may hold for a command.
  That set assumed the head sits lower than commanded. Looking up, it sits *higher*: gravity pulls a
  raised head back, and coming down it stops short.
- Across every recorded session the head sat up to 11° higher looking up and 5° level. On 416 samples
  the table read up to 2.70 mm more than the mesh measured. Nothing touched, but most of the 3 mm
  margin was gone.
- The pitch set now reaches 14° above the command looking up and 8° level or down (the most measured,
  plus a 2.5° held-out margin). The table's SHA-256 is `6cebdcd5…`. `CLEARANCE_MM` stays 3.0.
- Every recorded measured pose now reads at least as much gap as the table predicts (+0.49 mm at
  worst looking up). No recorded contact would be allowed.
- **Cost:** looking up straight ahead stops at −14.3° commanded, instead of CLAMP's −30; turned, at
  −13.5°. A third of the recorded gaze commands looked higher than that. Dream loses its droop and is
  held at the limit. Level and down, the reach is unchanged.
- **Next attended step:** the reach sweep now looks up to the limit, straight and turned, and
  `reach_sweep.py analyze` fails if the head rises past the model. Relaxing the limit needs its own
  consented looking-up test, like the rim test.
