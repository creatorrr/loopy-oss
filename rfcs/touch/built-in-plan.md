# Implementation plan · Feel with what she already has

**Proposed · 31 December 2026** · [Read the RFC](rfc.md)

Loopy has a motion sensor in her head and two antennas that know when they aren't
where they were sent. That is enough to feel a knock, a pat with some weight, and
a hand on an antenna. It can't feel a gentle stroke. The [shell plan](shell-plan.md)
is for that.

The first thing to build isn't a reaction. It is one honest stream of what the
robot feels, saved with every session. Everything else in this RFC reads from it.

Some of what follows builds on *the working version*, the code that runs on our
robot and is still being brought into this repository.

## What is there today

| Piece | Where | What is missing |
| --- | --- | --- |
| A reaction to being petted: settle, lean in, or a delighted wiggle | rule `pet` in [rules.py](../../src/loopy/judgment/rules.py) | A sensor. Its only source is the look reader, which isn't supplied |
| Lift and turn sensing | `Balance` in [footing.py](../../src/loopy/perception/footing.py) | It runs only with `--body-motion stream` and a camera |
| The last 0.6 s of commanded poses, antennas included | `Motion.written` in [motion.py](../../src/loopy/motion/motion.py) | Nothing. Use it |
| 50 Hz recording of commands, joints and motion | [ladder.py](../../tools/robot/ladder.py) | Ordinary sessions here don't save the motion sensor. The working version keeps about 33 readings a second, without gap marks, antennas or most of the head pose |
| Antenna push and bump detectors | [Reachy Alive](https://huggingface.co/spaces/HTurlet15/reachy_alive), Apache-2.0 | They go quiet while the robot moves itself |

`feel_moved` reads the SDK's last motion sample every 30 ms. The robot sends one
every 20 ms, so about a third are never seen. If the link stalls, the same sample
is read again as if it were new. In simulation, a stall that begins while she is
turning slowly looks like being moved, again and again.

## Milestone 1 · One feed, recorded

**New `src/loopy/devices/telemetry.py`.** One passive connection to the robot's
existing `/ws/sdk` socket, on its own thread. The daemon already sends joints,
head pose and motion on it, in that order, once per tick.

- Stamp every message on arrival. Close a tick when the motion sample arrives.
  Pair it with a head pose received since the last one, never an older one.
- The messages have no robot clock and no sequence number. Mark gaps and bursts.
  After a gap, detectors start again and stay quiet until the flow is steady.
- Hand out one frozen `Reading`: time, nine joint and pose values, acceleration,
  rotation, orientation, gap. Put it in `src/loopy/contracts/telemetry.py`.
- No motion sample for half a second means *unknown*. It never means *still*.
- It always runs, whatever the HUD, camera or body engine. It sends nothing.

Then replace what it makes redundant: the socket in `Perception.telemetry` and the
poll in `feel_moved`. `Lookout.feel` takes the reading's own pose and time, and so
does the sense of [being held](pickup-and-power-plan.md). Leave `read_pose`,
`health_watch` and link recovery alone. Add the service to `LOCAL_SERVICES`, or its
failure will be logged as "other".

`Balance` here compares against a fixed 9.81 m/s², so a steady error of 0.1 m/s²
reports a lift again and again. The working version learns what the sensor reads
at rest. Bring that over first.

**Record it.** Extend the working version's motion recording with all nine joint
and pose values and gap marks, rather than adding a second file. Expect about
60 MB an hour. `targets.jsonl` already holds the commands on the same clock. The
existing privacy rules apply: recordings stay out of git.

**Replay it.** `src/loopy/recording/telemetry_replay.py` turns a session, or a
ladder file, back into readings. Detectors are pure functions of readings,
commands and time, so tests, replay and Play run the same code.

| Test | Must show |
| --- | --- |
| A sample frozen in the middle of a slow turn | Nothing is felt and the sense becomes unknown |
| A 300 ms stall, then a burst | No event |
| A tick whose head pose was dropped | The motion sample isn't paired with an old pose |
| The feed fails | Play goes on |

**First check on the robot, read only.** Count messages by type for a minute. Log
the gaps. Confirm that acceleration at rest is near 9.8 m/s². The robot's daemon
is newer than our SDK and nobody has counted since the update.

### The recording session

About an hour and a half with somebody present, in two sittings: touches first,
lifts second. It feeds this plan and the [pickup plan](pickup-and-power-plan.md).

1. Nobody touches her: motors on and held still for a minute, then ordinary Play
   with body turns, a dance and loud speech.
2. Ten of each on a shown prompt: soft pat, firm pat, slow stroke, push on each
   antenna, knock on the desk.
3. Lifts and set-downs, as the pickup plan lists them.

`tools/robot/touch.py` shows the prompts and writes `labels.jsonl` on the same
clock. It runs beside Play and never connects to the robot, so it must not take
Play's lock. Give it a `--dry-run`. Before it starts, somebody confirms that only
the person taking part is within her reach.

For this session run `--head-tracking-watchdog monitor`, because a firm hand can
trip the normal limit. **She can't give way yet, so keep every press and push under
two seconds.** If an antenna doesn't come back, stop and run `loopy end`. Its motor
may have switched itself off, and the app won't say so.

## Milestone 2 · Detectors in log mode

`src/loopy/perception/touch.py` publishes contacts: what, where, side, start, end
and how sure. In log mode it records them and nothing moves.

**Antenna push.** Compare each antenna with the range of positions it was sent
between 40 and 400 ms ago. Outside that range is a push. This needs no exception
for her own movement. In simulation it stayed quiet at Loopy's top antenna speed
when it judged only fresh messages.

- Start at 8° to begin and 5° to end. Reachy Alive uses 5° and 3°.
- This robot's left antenna has stood up to 8° off with nobody near it, and once
  dropped 5.6° by itself. That is as much as the starting bar. So also require that
  the *antenna* moved away from the command. If the command left the antenna
  behind, that is a sticky gear.
- The cost: a hand that only holds an antenna still isn't reported as a push.
- An error that stays after she has given way is a possible motor fault, or
  something leaning on her. Count no more pushes on that side until it clears, and
  report it. It is never a long touch.

**Knock or pat.** Subtract a short running average from acceleration and look at
the size of what is left. Reachy Alive tests only the length of the vector. On its
own recording that finds four of six knocks and misses a firm one from the side.
The difference finds five.

- Raise the bar with her own head speed: start from 2.0 m/s² plus 0.03 for each
  degree a second.
- A knock on the desk and a pat on the head can jolt her equally. They may differ
  in how far they turn her. On the one labelled recording, from another robot with
  its head low, three desk knocks turned the head by at most 5.5° a second and
  three head knocks by at least 11°. Six knocks prove nothing yet.
- Until the recording settles it, call it a **jolt** and say what is known:
  something bumped her or the desk. It becomes a pat when the turn is clear or a
  skin pad agrees.

Every number here comes from another robot or a simulation. Replace them with ones
from the recording. Port Reachy Alive's range, trigger and about 25 tests, with
credit and its licence in [NOTICE.md](../../NOTICE.md).

**Gate:** ten hours of ordinary Play in log mode with no false antenna push, and no
pat that nobody gave. In the labelled session, at least nine of ten pushes on each
side, eight of ten firm pats and eight of ten knocks. No desk knock is called a pat.

## Milestone 3 · Give way first

**This comes before any cute reaction, because contact can already do harm.**

- A head held about 15° off for three checks, two seconds apart, switches motion
  off until somebody recovers it. It also stops `loopy end` from tucking her in.
- An antenna motor that strains against a hand can switch itself off. That has
  happened on this robot, with no fault shown. The cause wasn't established.
- The streaming body reads a resting hand as sag and pushes back. In simulation
  the head command rose by 6° in ten seconds.

In [`Motion.step`](../../src/loopy/motion/motion.py), after the engine has chosen a
pose and before `goals` is built, ease the target towards where the head or
antenna really is.

**When it starts.** An antenna gives way once Milestone 2 calls it pushed. The head
gives way when it has been about 10° outside the range it was sent 40 to 400 ms ago
for a third of a second. She normally trails by up to about 9°, and following that
would shrink every nod. The watchdog acts at 15°, so there isn't much room between.
Check on the recording that a clear nod keeps its size.

**When it ends.** Once she has given way she stays there. Now and then she tries to
go back slowly, and stops as soon as the hand is felt again. Without an end she
would push and yield in pulses. Without a fresh reading she stops easing.

- It replaces the target. It never adds to it. The engine continues from the last
  pose it sent, so an offset would grow every tick.
- Antennas first. Then pitch, yaw and torso. Not roll: the streaming body adopts a
  borrowed roll as its new resting pose and stays tilted.
- Pause sag correction (`_weigh`) and copying people's head tilts while a hand is
  on her. In the same simulation that kept her command within a degree.
- It stays off during wake, sleep and link recovery.
- The watchdog stays as it is. Test that a simulated 20° push in pitch or yaw never
  reaches the third miss when she gives way, and does when she doesn't. It measures
  roll as well, so a long push that tilts her head sideways can still switch motion
  off. Say so in the guide.
- A lighter hand on her head isn't felt without the [skin](shell-plan.md). Record
  how far she still pushes back.

Never do this by changing gains, current or torque.

## Milestone 4 · React

One detector feeds both bodies. The reactions differ.

**Streaming body.** The reaction exists. Give it an input.

1. **At contact**, `stream.reflex(now, "catch", …)` at about half size, towards the
   side that was touched. In the offline app it showed in the commanded pose
   0.12–0.16 s later. It works during a dance and with the camera covered.
2. **Then the judgment decides.** Add `LiveScene.touch(…)`, a `felt` field beside
   what is seen and heard, and a small method on the watcher. Don't reuse
   `scene.notice`: each call replaces everything the look reader said.
3. **Add a lasting `stroke`.** Today a pat and an eight-second stroke get the same
   single answer. A stroke should settle her and keep her settled until the hand
   leaves. No wiggle under the hand, and none while she is being held.
4. **Claim the sound.** A pat can be loud. The same pat heard as a bang makes her
   startle half a second after enjoying it. Drop bangs, claps and unnamed sounds
   that fall within a contact. A bang two seconds later must still startle her.

**Planned body, the default.** It has no judgment. She gives way and the voice is
told. A small authored answer can go in the slot beside `PuppyTilt`, built from a
pose captured at contact. Don't use `submit("antennas")` or `express("startle")`:
in Play they report success and move nothing. Do this only if the planned body is
still the default when touch ships.

Rules for both:

- Requests, holds, sleep and wake win. "Hold still" means still.
- Never move the head away from a hand. [In one
  study](https://arxiv.org/abs/2409.12338) somebody read that as the robot not
  liking her.
- Ignore the antenna detector while her own reaction moves that antenna.
- Keep antennas slow while a person speaks and just after. Fast ones have [coincided
  with false turns](../../research/measurements/live-mishearing-2026-09-27.md).
- Repeated pats already fade: six answers, then none until 15 s without one.

## Milestone 5 · Tell the voice, quietly

One note per episode, through `enqueue_context(…, response=False)` with a short
expiry and the **fixed** provenance `touch`. A new name for every pat would
eventually force the voice session to restart.

> Somebody pushed your left antenna. Your body has answered.

Say what was felt and where, not who or why. In the prompt, add a paragraph only
while a sense works: name the parts that feel, say that nothing else can, and ask
her to leave it unsaid unless somebody asks or it belongs in the moment. If a
person says they touched her and nothing was felt, she believes them.

A silent note isn't guaranteed silence. Check by ear.

| Try, with somebody present | Pass |
| --- | --- |
| Ten pushes on each antenna, shuffled with ten knocks and five near misses | 9 of 10 a side. No near miss counts |
| Hold an antenna for five seconds | She gives way. No motor fault |
| Rest a hand on her head for ten seconds | She doesn't push back. Motion stays on |
| Pat her while she talks, and while you talk | No cut-off, no extra turn |
| "Did you feel that?" three times after a touch, three after none | Six honest answers |
| "Hold still", then pat | Her head moves less than 2° |

Ask separately whether it felt answered and whether anything annoyed. Telemetry
can't say.

## Milestone 6 · A pat wakes her

Asleep, she keeps her motors on, her head tucked and the motion sensor running, so
a pat can be felt. After `loopy end` the app is gone and a pat does nothing. Say so
plainly.

Waking her has two costs. A voice session is paid by the minute, and nothing ends
one by itself today. So she wakes in two steps.

1. **She lifts her head.** Local, silent and free. It takes two pats, 0.15 to 1.5 s
   apart, that turn her clearly more than a desk knock would. With a
   [skin](shell-plan.md), one stroke or pat is enough, since a desk can't make one.
2. **She opens the voice** if, within about eight seconds, somebody touches her
   again, or speaks with a face in view. Otherwise she lies down again.

Everything before step 2 stays on the computer, like listening for her name.

- `src/loopy/perception/pat.py`, pure, fed from the shared feed while she is asleep
  and still, and again while she waits with her head up. Skip the lift itself, which
  shakes the sensor. The streaming body doesn't run then, so this can't live there.
- The host gets one entry beside the one for her name. It uses the same checks:
  parking, faults, robot away, antennas folded the wrong way.
- **The thump of a pat must not count as speech.** The last 0.8 s of sound is kept
  for a wake by name. After a wake by touch alone, clear it, or it can stop her
  greeting. After a wake by touch and speech, keep it.
- One quiet note: somebody woke you with a pat.
- **A session opened by a pat ends itself** after 45 s without a word from anybody.
  Every other wake stays as it is.
- More than 0.6 s of steady turning is a lift, not a pat.
- Not for 20 s after she tucks, and at most once a minute. After three unanswered
  pats in ten minutes, only her name wakes her until somebody has used it.
- Don't invite people to wake her by the antennas. They are folded, and holding one
  strains a motor that has failed before.

At night, a pat should move one ear and no more, and her name still wakes her. The
hours are a setting, off unless somebody sets them.

| Try | Pass |
| --- | --- |
| Ten hours asleep in log mode: typing, drawers, a mug and a laptop set down, music | At most one lift of the head. No voice session |
| Single and double knocks on the desk, ten each, limits reset before each | No voice session. At most one lift of the head |
| Ten double pats, limits reset before each | She lifts her head for at least eight |
| Two pats, then "good morning" | She answers, and the greeting isn't said twice |
| Two pats, then nothing | She lies down again. Nothing was paid for |
| A lift while asleep | She isn't woken, and knows she is being held |

`--pat-wakes off|log|on`, off by default. The false rate on this robot's own desk
decides whether step 1 can work without the skin.

## Settings and rollback

`--give-way off|on` and `--touch off|log|on`, both off by default. Giving way can be
on while touch still only logs, and stays on if the reactions are switched off. It
runs the detectors it needs. Saved profiles take the parser's default, so turning
either on needs an explicit `loopy apply`. `tools/robot/launch.sh` doesn't read the
saved profile, so every new switch has to be added there too. With `--touch off` there
is no reaction, no note and no prompt paragraph.

The feed has no switch. It only listens. Reverting its commit brings back the two
readers it replaces.

## Not in this plan

- **Stroking.** That needs the [skin](shell-plan.md).
- **Head push as a sense.** Her head normally trails its command by several
  degrees. That is enough to give way by, not to call a touch.
