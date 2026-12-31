# Implementation plan · In somebody's hands, and what she runs on

**Proposed · 31 December 2026** · [Read the RFC](rfc.md)

Pick Loopy up and her body stops turning. Her head and antennas go on. She knows
she's in somebody's hands, so she doesn't offer to turn round or claim that she
did. Put her down and she gets her body back, without trusting where things used
to be. When she can't tell, she asks.

She should also know whether she's on power or on her battery, and say when it is
low. She can't give a percentage, and shouldn't.

The first trial is a lift from the desk in the middle of a sentence, without
anybody announcing it.

> **Some of the code this builds on isn't in this repository yet.** The version
> that runs on our robot has a first form of this, off by default. It is being
> brought over. File links will follow, and this plan says *the working version*
> where it means that code.

## Part one · In somebody's hands

### What is there

| | This repository | The working version |
| --- | --- | --- |
| Notices that she was moved | Yes, with the streaming body and a camera | The same, and it learns what the sensor reads at rest |
| Knows she is still being held | No | Yes, once **somebody says so** and the sensor feels it |
| Keeps her torso still | No | Yes, by itself with the streaming body and a camera |
| Tells the voice | One note that she was moved | Once at each end, with how far she was turned |
| Knows she has been put down | No | Yes. She rests for a few seconds and feels for sway |

That last one is the hard part, and resting is the answer. While she moves, her
own breath shakes the sensor, probably more than calm hands would. So now and then
all of her goes still. At rest on a desk, our robot swayed by less than 0.05° a
second over two seconds or more.

**Nobody has recorded hands on this robot yet**, only a desk. On [another robot's
public recording](https://huggingface.co/spaces/HTurlet15/reachy_alive) of a lift,
the head swayed by 12° a second or more in the hand. A braced arm or a quiet lap
could be far calmer. In simulation, she wrongly decided that she stood every time
the hand swayed by 0.15° a second or less, and once in twelve at 0.2°.

### What is missing

1. **A lift without a word goes unnoticed.** In 72 simulated silent lifts she
   never knew. Asked for a far look, she then turned her torso 31° in the hand.
2. **Told to sleep while held, she turns home and tucks.** In the offline app her
   torso went from 43° to 0°. The hold sits above the part of the writer that
   sleep and waking use.
3. **`loopy end` doesn't check.** If she is already tucked, it cuts torque in
   somebody's hands.
4. **She never asks.** Without a sign of hands or desk she lets go of the idea after a
   while, and says nothing.
5. **A new voice session isn't told.** The note is sent once.
6. **The planned body, which Play uses by default, has none of it.**

### 1 · Notice a silent lift

Give the existing sense one more state: she **wonders**.

```mermaid
stateDiagram-v2
    [*] --> Standing
    Standing --> Wondering: moved, or somebody mentions it
    Wondering --> Standing: she rests and feels a desk
    Wondering --> Held: she rests and feels hands
    Wondering --> Unsure: 30 s of rests have told her nothing
    Standing --> Held: moved, and somebody said so
    Held --> Standing: she rests and feels a desk
    Held --> Unsure: two rests and 25 s have told her nothing, or the readings stop
    Unsure --> Standing: she rests and feels a desk, or a person or the operator says so
    Unsure --> Held: clear new movement, or a person says not yet
```

Her torso is locked in every state but `Standing`. A needless lock is invisible,
so it comes at once. While she wonders she rests for about three seconds, one to
settle and two to measure, and the sensor decides. The four seconds in the table are
for later, once she counts as held. Nothing is said while she only wonders. In every
other state she goes on feeling for a desk.

In a simulated trial of this, all 32 ordinary and brisk silent lifts were caught at
each noise level tried, and 120 false alarms on a desk led to no wrong answer. A
slow, level, silent lift mostly stayed hidden. She noticed 4 of 16. The sensor that
starts all this feels a brisk lift. In simulation it noticed 15 cm in one second and
missed the same height in a second and a half.

Each action waits as long as a mistake would cost:

| Action | Waits for | Starting value |
| --- | --- | --- |
| Lock the torso | the first sign | at once |
| Tell the voice | rest, and sway that no desk makes | two seconds of rest |
| Unlock the torso | rest, and a desk | four seconds, tried every ten |
| Ask | two rests that told her nothing | 25 s without a sign |
| Ask again | another pickup | never in the same one |

Keep these beside the thresholds that exist, not in a second settings object. She
needs a stronger sign to begin than to go on, so she doesn't flicker.

### 2 · Ask

> "Am I back on the table?"

- Only from `Unsure`, once per pickup, at a pause, and not soon after anything else
  she said unasked. Never while anybody talks, never asleep.
- Waiting is harmless. Her torso stays locked and the rest of her carries on.
- **The answer wins.** For about twelve seconds after the question, "yes", "you're
  down" and "you're on the table" set her down. "No", "not yet" and "I've still got
  you" keep her in hands and end the asking. A clear new movement overrules a yes.
- "I'm putting you down" makes her hold still and feel for a desk. She waits for the
  desk, not the words.
- No answer, or no voice there to ask: she stays unsure, her torso stays locked, and
  she goes on feeling for a desk. `loopy status` says why. A new operator command,
  `loopy set-down`, is the way out.
- Save only the label beside the readings: down, still held, or no answer. It makes
  that moment useful for tuning. What was said follows the usual recording rules.

The app already reads every line as it is spoken, so this needs a small parser and
no new function for the voice model. Where a hosted model may read what is said, the
working version already understands "up you go" without a list of phrases. Let it take
the answer there too, and keep the parser for everywhere else.

She can use the same manners when the room no longer matches what she remembers:
"Did you turn me round?" She never asks about a pat.

### 3 · Hold in the writer too

Keep the hold that the working version has in the streaming body. Its looks and
requests already respect it. Then add one in
[`Motion.step`](../../src/loopy/motion/motion.py), after the engine has chosen a
pose and before anything is clamped. It catches what gets round the first: sleep,
waking, link recovery and the planned body.

- While locked, reverse the rule that turns the body to follow a far head. The head
  comes in instead.
- Sleep and waking need a path that doesn't wait for the body to come home, or they
  never finish.
- For the planned body, plan views for the head alone. Otherwise a view of 30° or
  more stops after a fraction of a degree and blames the shell.
- Ease the torso back afterwards. Her first turn is a slow one.
- In somebody's hands, a pat never makes her wiggle.

### 4 · Sleep, End and waking

Give her a reason not to lie down while somebody holds her.

- **Asked to sleep while held:** she says good night and the voice closes. She keeps
  still, goes on feeling for a desk, and lies down once she stands. If she never
  feels one, she stays up with her motors on. `loopy status` says why, and
  `loopy set-down` lets her lie down.
- **`loopy end` while held:** wait 25 seconds, then refuse. "I'm being held. Put me
  down and run `loopy end` again." Somebody who has looked can override it. Every
  refusal must clear the block on waking, or she stays deaf to her name.
- **Woken in the hand:** she lifts her head. The torso waits until she has felt a
  desk. Today a lift in her sleep isn't counted and waking forgets the hold.

### 5 · Tell the voice, and keep telling it

> You are in somebody's hands. Your body keeps still for them, and only your head
> looks about a little.

The notes exist. Add the lasting state under its own key, so a new or shortened
voice session hears it too. Don't add it to `sensor_report`: that is limited to 500
bytes, drops facts to fit, and is skipped without a word when it can't. A request
for a turn or a dance comes back with the reason.

### Safety

- **Every figure for the gap between head and shell assumes she is upright.** None
  was measured in a tilted hand. Keep head movements small and centred. Pinch force
  is unknown. Measure it with something soft before calling this safe.
- **Put her down before switching her off.** From its source, the robot's own
  software seems to turn the body home, tuck and cut torque when it shuts down.
  Nothing here can stop that. Say so in the operating guide.
- The body motor holds its place while locked. What happens when somebody twists
  her against it is unknown. Falls aren't modelled at all.
- If the readings stop while she's held, keep her torso locked and treat it as
  `Unsure`. If they stop while she stands, leave her free.

### Steps

| Step | Go on when |
| --- | --- |
| 0. Bring the working version over | Its tests for being held, for stopping in somebody's hands and for being moved pass here |
| 1. Record hands | The session below, on the [shared feed](built-in-plan.md#milestone-1--one-feed-recorded) |
| 2. Sleep, End and the writer's hold | At 43° in somebody's hands, sleep moves the torso by less than 0.1° |
| 3. Wondering, only written down | 9 of 10 ordinary silent lifts make her wonder. Ten hours of Play show how often she wonders for nothing |
| 4. Wondering, switched on | In 20 lifts of at least half a minute, some with a braced arm, her torso never comes free in the hand. After each set-down on a table she stands again within 30 s. At most one false hold in ten hours. She neither promises nor claims a turn in ten tries |
| 5. Asking | At most one question per pickup. None in ten hours without one |

Written down, wondering can be judged only by its first sign. She doesn't rest for it
then, so she feels neither hands nor the desk. The hold that starts from words stays on
meanwhile.

**Record**, with somebody present: a minute held still with motors on, busy Play
with body turns, a dance, petting, desk knocks and a shove, turning her in place,
and ten each of brisk, ordinary and very careful lifts, silent and announced. Set
her down on a table, a sofa and a lap. Rest an elbow while holding her.

Riding on a wheeled base will look like hands. Leave this off there until that
movement has been recorded.

## Part two · Power

### What can be known

The robot doesn't report its battery. [Pollen says
so](https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/troubleshooting.md)
and a [request to add
it](https://github.com/pollen-robotics/reachy_mini/issues/1398) is open. Each motor
does report the voltage it gets, and our diagnostics already read it.

| Question | Answer from motor voltage |
| --- | --- |
| Is she on external power? | Probably. 7.2–7.3 V when plugged in here. [Another robot](https://github.com/pollen-robotics/reachy_mini/issues/1402) read 6.4–6.5 V on battery |
| Is the battery low? | Perhaps, after one measured discharge |
| What percentage? | No. This kind of cell barely changes voltage between 80% and 20%, and the motors read in steps of 0.1 V |
| Is it charging, or full? | No. External power hides the battery |

There is no labelled reading of this robot on its battery.

### Milestone 1 · Log it

`src/loopy/devices/supply.py` reads one fixed motor every five seconds through the
read-only helper in
[reachy_motor_readings.py](../../tools/diagnostics/reachy_motor_readings.py). Off
by default.

- Skip while maintenance has the motors or the robot is unavailable.
- A garbled reply gets one retry. A timeout counts as a failure. After three in a
  row, stop for the session and say *unavailable*.
- **Don't wrap it in `optional_service`.** That restarts a stopped service every
  five seconds, for ever. End the way `feel_moved` does. Test that nothing is sent
  after the third failure.
- Below 4 V, or older than two minutes, means *unknown*.

**This needs a decision.** Each read stops the robot's daemon for a few
milliseconds. From its source, an unlucky log message during a read could freeze
it. The motors would hold their last pose, and only the power switch would help.
We found no report of that happening. Loopy already uses the same route briefly at
End, to check that the motors are off. A reader that runs all day is new exposure.

A better answer is upstream. The motor controller already reads every voltage once
a second and the daemon keeps it to itself. Asking Pollen to publish that would
retire our reader.

### Milestone 2 · One measured discharge

With somebody present: charge fully, log ten minutes plugged in, unplug, let it
settle, then run ordinary Play and log. Stop at the first of these: the light turns
red, voltage stays at 6.1 V or less for half a minute, or any reading is 5.8 V or
less. These are cautious starting values, not measurements. Then tuck her and switch
her off. Note the light's colour at each change. Never run her down until she cuts off
by herself.

That gives this robot's levels, its sag under load and a rough running time. Until
then, `loopy status` shows volts and age, and the voice is told nothing new.

### Milestone 3 · Say it

`external`, `battery`, `low`, `critical` or `unknown`, each with an age. No
percentage, no "charging".

- **Unknown:** she says that she can't feel her battery and that there is a light
  on her. That is also the answer when the reading is old.
- **Low:** she mentions it once per discharge, at a pause. She may be a little
  calmer, because it's true. She never acts tired on a guess.
- **Critical:** one sentence, then a tuck, unless she's being held. Then she only
  asks to be put down. Finish the sentence first, since the tuck closes the voice
  session. The computer still drains the battery afterwards, so she asks somebody
  to plug her in or switch her off.
- **Power returns:** "I have power", not "I'm charging".
- **On a [charging base](charging-base-plan.md):** set down, then a rise in voltage,
  means she has power. Without a rise she can't tell the base from a table, so she
  says nothing. If somebody has just told her that she's on the charger, she says
  once: "I'm not getting power. Can you check?"

The automatic tuck stays off until the discharge has been measured and approved.

| Try | Pass |
| --- | --- |
| Unplug and plug in five times each | Right every time, within 15 s |
| One full discharge | One low note, no flicker |
| Robot unreachable | Unknown within two minutes. No tuck |
| "How's your battery?" with no reading | She says she can't tell |

## Settings and rollback

Being held keeps the switch it has in the working version, where it is on by itself
with the streaming body. Off removes the hold, the notes and the prompt lines. The
motion readings are still recorded.

Two switches are new, and both start off. `--wonder off|log|on` is for silent lifts, so
that trying them never turns off the hold that works. `--power-watch off|on` is for
power. With it off, no motor is asked for its voltage.
