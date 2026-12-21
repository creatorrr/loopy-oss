# Grounded Live body tools

2026-10-18. Replaces Gemini's `robot_motion` and `robot_express` menus with
`move_view`, `queue_moves` and `set_emotion`, all nonblocking. Internal performances remain available to the behavior
controller. Sleep, search, sound and coordination tools retain their existing
capability rules.

## Intentional view

`move_view({vertical, horizontal})` uses camera-relative degrees, right/up
positive. Both numbers are required. Bounds are vertical [-30,30], horizontal
[-70,70]; runtime validation rejects extra keys, nonfinite numbers and booleans.
The HUD rulers and tool prompt describe these same coordinates.

The geometric reference is the commanded pose frozen when planning starts,
including camera mounting rotation and head roll. The ray uses tangent angular
coordinates, matching the camera rulers. A repeated relative call is a new move;
a repeated call ID is not. Head yaw/pitch are solved while roll/translation stay
fixed. Torso yaw supplies extra reach within the existing joint and shell limits.
The planner prefers the current torso position, then the smallest feasible turn.
It checks the interpolated path, including a lagged torso, against a snapshot of
the active shell model. If needed, it reduces both requested angular components
by one fraction to retain direction. Planning runs in a worker thread on frozen
inputs. The sole existing motor loop remains responsible for all target writes.

The path uses a quintic transition at 1.25x the original pace (20% less time),
bounded by existing per-axis slew limits. Its angular planning acceleration is
93.75 deg/s² (60 × 1.25²); linear planning acceleration is 0.125 m/s².
The nominal speed ceiling is 43.75 deg/s, further capped by each axis's slew
limit. Existing final shell checks still apply on every tick. Braking does
not reinterpret the request relative to a later camera pose. A held view persists
through conversation turns; local head gestures and tracking yield.
Antennas continue independently. Provider construction rehydrates any surviving
body state, but the existing fault/recovery path clears it. Sleep also clears the hold. Cancellation
of an in-progress move brakes and holds rather than resuming its old destination.

Receipts include requested/accepted offsets, clamp reason and a readable message.
They are delivered as Gemini function results and Pi system transcript events,
with later writer corrections as separate events and idle model context. All
receipts explicitly leave physical completion unconfirmed. Status and frame-bound
HUD context carry the held state, last movement receipt and emotion.

## Queued movements

Gemini Live supports function calls using the shared function-parameter schema,
including `ARRAY` properties with typed `items` and item-count bounds. References:
[Live tool use](https://ai.google.dev/gemini-api/docs/live-api/tools) and
[Schema reference](https://ai.google.dev/api/generate-content#Schema), checked
2026-10-18. This is an array inside tool arguments, independent of the session's
audio output modality.

`queue_moves({moves: [...]})` admits one ordered sequence of 1–8 movements.
Each movement requires `vertical` and `horizontal`, using the same degree units
and right/up-positive convention as the HUD and `move_view`. For example:

```json
{"moves": [
  {"vertical": 10, "horizontal": 0},
  {"vertical": -20, "horizontal": 0},
  {"vertical": 20, "horizontal": 0},
  {"vertical": -10, "horizontal": 0}
]}
```

These deltas visit +10, -10, +10, 0 vertically relative to the starting view.
The planner freezes that camera frame and accumulates all waypoints before
motion admission. It checks head/torso travel and the whole path, including
torso lag across segment boundaries. One common scale applies to every delta
when necessary, preserving a zero-sum return to the starting head and torso pose.
Individual bounds match `move_view`; cumulative offsets also fit within
horizontal ±70 and vertical ±30 degrees. The planned duration is at most 20 s.
The controller chooses timing using the deliberate-transition profile above;
this example plans about 4.75 s from the neutral command pose. This is planned
command timing, not a measured physical performance.

No segment runs until the complete array has been validated and planned.
One effect owns the sequence; duplicate call IDs do not replay it. A new
`move_view` or `queue_moves` replaces unfinished motion rather than appending.
Interruption, cancellation, sleep or a new clearance restriction discards the
remaining steps. Clearance stops report the stopped step and cancelled tail
through the existing Gemini/Pi receipt path. The final view stays held and
emotion/antenna expression remain independent. Status reports remaining steps.
The prompt includes the example, ordered/delta semantics, clamp handling,
replacement and cancellation rules, and the explicit HUD unit correspondence.

## Emotion

`set_emotion({emotion, valence})` selects joy, trust, fear, surprise, sadness,
disgust, anger or anticipation. Valence ranges from unpleasant (-1), through
neutral (0), to pleasant (+1). Zero does not clear the emotion, and negative
values do not reduce intensity or switch to an opposite emotion.

The selected demeanor persists until replaced or sleep. Internal strength is
0.5, further governed by existing expressiveness. Profiles use the existing
composer: happy, grateful, shy, surprised, sad, averse, firm and curious.
Valence modifies openness and antenna symmetry independently of strength.
Transcript reactions retain their semantic meaning; discretionary playful cues
become restrained/reflective for guarded or unpleasant states. No additional
inference calls are introduced. Observed user affect cannot overwrite this state.
A held view always outranks an emotion's head expression.

The frame-matched video HUD and native Pi sensor header show the selected
emotion and valence concisely (for example `JOY +0.7`), with no placeholder
when unset. This represents robot state, not recognition of a person's affect.

## Acceptance

Offline tests cover schema bounds, rolled-camera geometry, joint reach, held
view ownership, interruption, duplicate IDs, state lifetime and transcript
routing. Loaded schema verification and actual physical acceptance are recorded
separately in agents.local.md. Physical travel and emotional readability require
an attended trial; simulation is not evidence of actual servo arrival.

Implementation verification on 2026-10-18: 178 focused provider/host/geometry/HUD
tests and 275 motion, safety, recovery, expression and HUD tests passed. The
host/behavior integration run passed 164 tests. Coordinator tests passed 175/175;
the final rebuild and 11 live-feed tests also passed. These runs overlap.
Ruff and diff whitespace checks passed. The synthetic transport's exact setup
is saved at `/tmp/loopy-embodiment/setup.synthetic.json`; it declares `move_view`,
`set_emotion`, `sound_emoji`, `runtime_sleep`, and the three background task tools,
alongside Google Search. This does not claim cloud acceptance of a live session.

Managed restart `fb457a73-b473-4460-85e8-d55f41131cda` completed asleep at saved
revision 28, with no runtime, motion or health fault, recording
`~/loopy-data/sessions/20261018T130323Z-managed/`. Body status reports no active
view hold or selected emotion at startup. No physical movement trial was run.
An already-open Pi window needs `/reload` to load the rebuilt transcript handler.

Queue extension verification: 371 integration tests plus 161 safety/recovery/HUD
tests passed. Array order, all-or-nothing validation, shared clamping, zero-sum
return, duration bounds, cancellation/replacement, duplicate admission and final
writer corrections were exercised without hardware I/O. The exact new synthetic
setup is `/tmp/loopy-queued-moves/setup.synthetic.json`; no live cloud acceptance
or physical performance is claimed. Local one-shot planning timings were 11 ms
for the four-step nod, 50 ms for a clamped nod and 941 ms for a deliberately
oversized eight-step path. Planning remains outside the motor/receive loop.

Queue extension restart `1727a62f-d08c-4770-87cc-51eba3cf3c45` completed at
revision 28 into `~/loopy-data/sessions/20261018T131248Z-managed/`: asleep,
no runtime/health/motion faults, and `queued_moves_remaining: 0` confirmed.

The follow-on emotion badge passed 29 existing Python HUD checks, five Pi HUD
checks and the TypeScript build. All eight labels fit; the longest was visually
reviewed using a cached sleeping camera frame and example metadata. Restart
`e556d344-ab01-4f95-8c53-a0797c62722d` loaded the badge asleep at revision 28,
recording `~/loopy-data/sessions/20261018T131515Z-managed/`, no reported faults.
Pi windows already open need `/reload`. No physical movement trial was run.

The first user-run queued nod exposed a third-leg stop caused by the planner
reusing starting servo history across reversals. Chronological candidate
validation, held-view reaction suppression and duplicate receipt cleanup are
documented in [the recorded-run diagnosis](measurements/queued-nod-clearance-2026-10-18.md).
The corrected path completes offline; its physical acceptance is pending.
