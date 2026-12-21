# Expressive motion — locked decisions

Status: integrated into the supervised runtime. Updated 2026-09-20; the latest
exclusive-motion policy and handoff repairs have offline validation only.

## Current motion policy — 2026-09-20

The user's latest decision supersedes earlier additive-layer proposals below:
one head/body path at a time. A gesture freezes its commanded origin; tracking,
named poses and speech cannot bend that path. Independent antenna cues remain.
The primary app disables continuous breathing and speech bobbing. Requested
nods use the accepted 1.3-second, up-to-12-degree trajectory. LOW / Laomedeia is
the attended voice choice.

Head replacements brake in the existing writer before starting the next full
gesture clock. The latest pending request wins and must still be valid when
braking finishes. Cancellation holds the resulting commanded pose. `center`
targets absolute neutral head/body and stays there. Fault/lifecycle ownership
still takes precedence. Handoff deceleration is 60 deg/s² angular and 0.08 m/s²
translation; this is a software transition policy, not measured motor limits.

A replacement also retires a stationary special pose's timer, so a held sulk
cannot swallow a newly accepted gesture. Recorded requests validate their local
asset before changing ownership, then use the same latest pending head request.
Their playback clock starts after braking, with relative offsets anchored to
one frozen commanded origin. Unavailable/invalid assets leave the current path
intact. Recorded libraries remain disabled in the primary app.

Tracking resumes after settlement and a fresh observation. Its comfort zone is
4 degrees per axis, with 150 ms persistent fresh-frame drift, a 2-degree return
margin and immediate admission for shifts of at least 10 degrees. Preserve the
18 deg/s and 60 deg/s² follower, 4 Hz correction admission, 15 Hz detector,
0.45-second freshness and 65% face-height aim.

Attended trial, 2026-09-21: the user reports very slow tracking. Keep 18 deg/s
as the default, but expose a bounded `--tracking-speed 24` trial (allowed range
1–30 deg/s), retaining 60 deg/s² acceleration and all freshness/ownership gates.
This is a software following-speed experiment, not a motor gain change; await
the user's verdict before making it the default.

The [attended record](measurements/robust-attended-2026-09-20.md) distinguishes
accepted voice/nod behavior from the subsequent offline changes. The
persona handoff (retired; in git history at 139f75a) records the
review repairs. The next attended check is quiet tracking, nod, interruption
and tracking resumption. Physical tucked sleep/wake and recorded moves remain
separate acceptance work. Current stand-down is in `../agents.local.md`.

Priority: **expressiveness > latency >> cost**. Conversational presence (fast replies) counts as expressiveness, so we do not add speech delay to buy motion lead.

**Who Loopy is:** [personality/hexaco/loopy-profile.md](personality/hexaco/loopy-profile.md) is the trait bank and behavioural canon. Motion in this note must not contradict it. Choreography grammar (snap → hold → turn → stillness; antennas lead ~100 ms; body last) is [snoopy-anatomy.md](personality/snoopy-anatomy.md) §6.4. Do not copy Snoopy names, catchphrases, or likeness into product strings.

Architecture overlay still applies: one asyncio process, frozen intents into `Motion`, one `set_target()` writer, no `goto_target`/`play_move`. Dual-live partition is not implemented. The composer selects one head/body path; antenna cues remain independent.

2026-09-20 body overlay: [local lifecycle](body-lifecycle.md) adds held, waking,
awake, winding-down and tucked-asleep states. Lifecycle paths override expression
and gaze; their SDK-derived sleep targets have a separate envelope. Ordinary
scoped gesture admission preserves current prosody and compatible held channels.
Only interruption/sleep/fault revokes a generation; expiring one semantic action
releases its channel without clearing speech. Full secondary speech-motion
blending remains the [attention plan's stretch refinement](visual-attention-live-actions.md#stretch-bonus-speech-driven-head-motion).

The plan at `~/.claude/plans/want-to-make-reachy-streamed-quail.md` is superseded where it disagrees with this note (clips-under-speech default, extra Python lookahead, freeze-then-deadpan startle, continuous sway as the character).

## Product

- **Pose-to-pose, not oscillator soup.** Named hold poses. Announce (snap) → hold → turn → deadpan hold. End on stillness, not a return-to-neutral drift.
- **Antennas lead ~100 ms**, head follows, body yaw last. Asymmetric antennas are the eyebrow. Rest pose is slightly untidy (Organization 2.0).
- **Empathy gain high.** User emotion moves mood on `EMPATHY_ATTACK_S` (0.35 s). Mirror first, lighten second.
- **Familiarity gate.** `AtEase` starts shy (~0.2). Drops on a guessed/told new person or a new face. Rises over ~60 s of friendly talk. A child (voice or "she's six") sets it to 1. Low: peeking, smaller amplitude, antennas down. High: full range; personas only if `at_ease ≥ 0.7`.
- **Startle → orient, not freeze.** Fast antennas-up recoil + tremble, then within ~1 s a forward lean toward the source with one antenna cocked. Tremble and approach overlap.
- **Command pause.** Curt imperative → 0.6–1.0 s still hold, head slightly back.
- **Sulk.** Averted yaw 20–30°, antennas low, 20–30 s, self-ending look-back. Hurt is real; no score-keeping.
- **Noticing.** One antenna up + held gaze. **Check-in** after a joke. **Chore sigh** before a dull task, then snap back to the daydream pose.
- **Idle is fantasy.** Night Watch = slow lighthouse yaw with long holds, antennas low. Sleep = dreaming (slow antenna drift, twitch), not powered-down. Goodnight = wistful look, then the dream pose.
- **Personas** (draft, profile §11; only when at ease): detective, explorer, counsel as one-gesture costumes. Crooner/Night Watch are moods more than snaps.
- Classifier always on. It drives mood + a pose snap. Recorded library takes play at turn end or on explicit request. `--clips-under-speech` is opt-in (fights holds).
- Lookahead is the mixer lead already paid plus `--sway-lead-ms`. Default `--motion-lookahead-ms 0`.
- Speech sway is disabled in the primary app. Its experimental opt-in owns the head only while tracking and other head paths are inactive. Automatic discrete cues start at stillness. The optional same-stream sound mix is also disabled; see [playback.md](personality/sound-emoji/playback.md).

## Limits

```python
CLAMP = dict(roll=20, pitch=30, yaw=50, body=45, right=110, left=110, x=0.012, y=0.012, z=0.012)
SLEW  = dict(roll=55, pitch=70, yaw=80, body=40, right=250, left=250, x=0.05, y=0.05, z=0.05)  # /s
ANTENNA_LEAD_S = 0.10
BODY_LAG_S = 0.08
EMPATHY_ATTACK_S = 0.35
AT_EASE_WARMUP_S = 60.0
SULK_S = 25.0
COMMAND_PAUSE_S = 0.8
```

Hardware remains pitch/roll ±40°, yaw ±180°, body ±160°, head−body Δ 65°. Watchdog 15° base is never lowered. `fit < 0.25` → not auto. Signs: pitch + = down, yaw + = left, x + = forward, z + = up. `ant(up)` → right=-up, left=+up.

## Behavior sources

Held pose, familiarity and mood select posture/antenna cues; startle, sulk,
command pause, looks, discrete gestures and recorded takes are competing
head/body paths. They are not summed with tracking. Recorded takes are disabled
in the primary app. Completed takes may hold their final pose; dances may return.

`laughing*` may auto at turn end. Hostile denylist unchanged. `keep_gaze=False` on look-around poses, explorer/detective, and dances. Body follow off while a take is active.

## Initial wiring (2026-09-19; superseded where noted above)

`Motion.step` composes `Expression` (held pose, at_ease, mood, startle/sulk/command, quiet sway, beats) then slews with `CLAMP`/`SLEW`. One `set_target()` in `Motion.run`. Playback: `BufferedPlayback.push` returns lead seconds; `AudioBridge` feeds `hear_playback(pcm, monotonic + lead)` so motion tracks audible time, not packet arrival. `--motion-lookahead-ms` stays 0; do not add a second delay line.

Live: `robot_express` beside `robot_motion`; heuristic cues on output text; optional `--cue-model` classifier. `--clips-under-speech` opt-in. Watchdog geodesic error, allowance `15° + 0.08·|ω|`. Identity/ownership fatal; motion-enabled sessions have no HTTP grace.

At initial wiring the measured pose was tilted (~−16° roll, +17° pitch, +22° yaw)
with `control_mode=enabled`. This is historical evidence, not the current robot
state or authorization; consult `../agents.local.md` before physical work.

The voice prompt and `GREETING` live in `loopy_prompt/`. Music o'clock is not in this module.

## Not in this note

Confirm or cut profile §11 personas in the character bible, not here. Dual-live Gemini partition. WSL/dllhost socket cleanup.

## Attention and invitation integration (2026-09-19)

The owner narrowed the first layer to attentive listening and one `play_invite`.
Partial input transcripts establish attention; complete sentences still drive
character cues. Listening quiets automatic flourishes while retaining available
local face tracking. Antennas lead the attentive hold. A question uses one held
antenna accent rather than a sweeping pose (no articulated eye movement).

The invitation is a 3.2 s parametric antenna accent and small head dip/lift with
a hold/release. All amplitudes and timings are untested. Automatic selection
requires both a playful user request and a playful reply, then an audible turn
end, familiarity >= 0.7, and no pending speech, delegation or competing gesture.
At most once per session; interruption cancels it, ignored bids do not recur.
The existing `robot_express(name, intensity)` accepts `play_invite` for explicit
replay. Existing clamps, slew rates, playback scheduling and sole motor writer
are unchanged. No motion or live acceptance until the recovery session clears
the motor issue.

## Requested nod visibility — 2026-09-20

User requested more prominent nods after uncertain rapid-study movement.
Keep the accepted 12-degree, 1.3-second nod and existing slew/clamps. Explicit
tool nods retain their requested amplitude through familiarity and expressiveness
scaling (when expression is enabled); automatic nods remain scaled. Listening
already preserves tool beats. This makes a requested nod consistent across
listening/speaking states without raising motor gains or global motion limits.
Offline composition checks are not physical acceptance.
# Attended curiosity revision — 2026-09-21

The first local curiosity cue reused `deadpan`: roll5 degrees, reduced to2
while shy. A command was emitted but the user saw no tilt. Use a dedicated
relative roll gesture: 12 degrees at ease, 4.8 while shy, 0.5 s entry,
1.2 s hold and 0.7 s return. Preserve the current gaze origin, familiarity,
single writer, existing slew limits and deliberate-action priority. This is
an experimental visibility adjustment, pending physical acceptance.
