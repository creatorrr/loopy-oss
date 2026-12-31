# RFC · Let Loopy feel when you touch her

**Proposed · 31 December 2026** · Plans:
[built-in senses](built-in-plan.md) ·
[skin and jumper](shell-plan.md) ·
[pickup and power](pickup-and-power-plan.md) ·
[charging base](charging-base-plan.md)

Pat Loopy and nothing happens, unless it was loud enough to startle her. Pick her
up without a word and she may try to turn round in your hands. She can see, hear
and talk, and she hardly feels anything. Should we give her a sense of touch, let
her know when she's in somebody's hands, and tell her what she is running on?

The first trial should let somebody nudge an antenna, rest a hand on her head and
lift her off the desk in the middle of a sentence. She gives way, settles, stops
turning, and says nothing silly about it. Later, asleep, two pats bring her head
up. The hardest question is whether she can tell a hand from her own movement,
since she is moving most of the time.

> Part of this builds on *the working version*, the code that runs on our robot. It
> is ahead of this repository and is being brought over first. These documents say
> so wherever it matters, and links will follow.

A few words used below. *Play* is ordinary use. She has two ways of moving in it.
The *planned body*, the default, makes one planned movement at a time. The
*streaming body*, optional, moves her continuously and has the *judgment*: written
rules on the computer that choose a reaction. In *log mode* she writes down what she
would have felt and does nothing about it.

## Decision requested

Agree on the design. Then approve these separately. None of them implies the next.

| | Approve | Why it is separate |
| --- | --- | --- |
| 1 | One recorded stream of joints, head pose and motion | Software only. Nothing moves |
| 2 | About an hour and a half of recording, in two sittings, with somebody touching and lifting her | A person has to be there |
| 3 | Giving way to a hand, and holding her torso still in somebody's hands | Changes how she moves. Worth having without the rest |
| 4 | Reactions, telling the voice, and asking whether she's back on the table | Changes what she does and says. Waits for ten quiet hours of logging |
| 5 | Waking on a pat | It can open a paid voice session |
| 6 | Pads taped to the outside of the shell | First hardware. Nothing is altered |
| 7 | A reader that asks one motor for its voltage every five seconds | A small risk of freezing the robot's own software |
| 8 | Measuring the power adapter, and how she copes when power comes and goes | One step unplugs her while she's awake, and her head might drop. Building a base is a later decision |

Every sense, reaction and reader ships switched off. The stream in row 1 always runs,
and it only listens. The one-writer rule, motor gains and the vendored
SDK don't change.

## Why now

- **She already knows how to be petted.** The judgment has a rule for it: settle,
  lean in or a delighted wiggle, with a mood and a note. Its only input is a camera
  model that [isn't supplied](../../docs/v70.md). In the offline app, one made-up
  touch event was enough to make the whole chain answer.
- **The parts are half there.** The motion sensor already feeds a check for being
  moved, in the optional streaming body. The working version also keeps her torso
  still in somebody's hands, once they say so. [Reachy
  Alive](https://huggingface.co/spaces/HTurlet15/reachy_alive) has open detectors
  for knocks and pushed antennas.
- **Touching her can already go wrong.** A head held off course for several seconds
  switches motion off until somebody recovers it. The streaming body pushes back
  against a resting hand. `loopy end` can cut motor torque while she is in
  somebody's hands. Giving way is worth doing without any charm on top.

## What she would feel

| What happens | Felt by | Her body | The voice hears |
| --- | --- | --- | --- |
| A hand arrives | skin | the near antenna lifts, at once | nothing |
| A pat | skin, with the motion sensor | settles, leans in or wiggles | once |
| A stroke | skin | settles, and stays settled under the hand | once |
| An antenna is pushed | the antenna itself | gives way, then looks | once |
| A knock | motion sensor | a short start | once: her or the desk, unknown |
| Being picked up | motion sensor and head pose | body locks, head and antennas go on | in somebody's hands, then standing again |
| Two pats, asleep | motion sensor, or the skin | lifts her head and looks | opens only if somebody is there |

**The skin** is three to six copper pads on the outside of her shell. A small board
with its own battery sends what they feel to the computer. Paint or a jumper goes over
them. The pads stay on the shell, so clothes can slip without moving them, and the
jumper hides the board and its battery. The first trial is only tape.

**The charging base** would let somebody put her down and have her charge, with no
plug. Charging is controlled inside her, so the base only passes power on. We
measure first.

**Power** comes from one motor's voltage: plugged in, on her battery, low or unknown.
She mentions a low battery once.

Those seven are enough. In [tests with
strangers](https://link.springer.com/article/10.1007/s12193-016-0232-9) even dense
sensor grids mixed up pats with taps and rubs with strokes. She answers the body.
She doesn't name the gesture.

Without the skin she feels only the last four, and a firm pat when it turns her head
enough to tell it from a knock on the desk. Putting clothes on her isn't a touch. She
learns her skin's rest level again.

## How it fits together

```mermaid
flowchart TD
    R[Robot: joints, head pose, motion, 50 a second] --> F[One stamped feed]
    S[Skin board] -->|Bluetooth helper, its own process| T
    F --> T[Touch: contacts]
    F --> P[Standing, held or unsure]
    F -->|asleep| Z[Two pats: head up, look, then the voice]
    F --> L[Session recording and replay]
    V[One motor's voltage] --> W[Power: external, battery, unknown]
    T -->|give way, reflex| M[The one motor writer]
    T -->|pet, stroke| J[Existing judgment and rules]
    J --> M
    P -->|hold the torso| M
    Z --> M
    T --> N[One quiet note per episode]
    P --> N
    W --> N
    N --> G[Voice]
    P -->|only when unsure| Q[Am I back on the table?]
    Q --> G
```

- **Detectors are pure.** They take readings, commands and a time. Tests, replay
  and Play run the same code.
- **The body answers first.** A reflex never waits for a model or the network
  beyond the robot's own link. The voice finds out afterwards.
- **One writer.** Giving way and the body lock are steps inside it, not a second
  thing that moves her.
- **No reading means unknown.** It never means still, resting or unplugged.

## How sure she has to be

The cost of being wrong sets the wait. Locking her body for nothing is invisible,
so it happens at once. Telling the voice takes longer, because she may say it
aloud. Unlocking takes four seconds of real rest. A wrong question is the most
annoying of all, so it waits longest. Waking comes in two steps for the same
reason: lifting her head is free, and a voice session isn't.

When the sensors can't settle whether she has been put down, **she asks**, once,
at a pause: "Am I back on the table?" The person holding her knows. Their answer
wins, and it labels the recording for next time. She doesn't ask about pats. A
missed one can pass.

A missed stroke is a small disappointment. An invented one breaks a promise the
prompt already makes, never to invent a sight, sound or movement. When in doubt,
miss.

## Rules she keeps

- Requests, holds, sleep and wake come first. "Hold still" means still.
- She never moves away from a hand, or pushes back.
- She never thanks anybody for a pat, asks for more, or minds the lack of one.
- She claims only the parts that work. If somebody says they touched her and she
  felt nothing, she believes them.
- She doesn't name a battery percentage or act tired on a guess.
- Two pats wake her, or one stroke on the skin. She looks first. The paid voice
  session opens only when somebody she can see speaks, or somebody touches her
  again.

## Order of work

| Stage | Work | Evidence to go on |
| --- | --- | --- |
| 0 | Finish bringing the working version into this repository | The full test suite passes here. Both ways of starting her run from this checkout, with one lock on the robot |
| 1 | Shared feed, recording, replay. Stop a stalled link from looking like a lift | Offline tests. A read-only count on the robot |
| 2 | The recording session | Labels line up with readings |
| 3 | Antenna push in log mode, then give way to a hand. Hold the torso through sleep, waking and End | Ten quiet hours for the antennas. No motion fault from a ten-second hand. The torso stays still in every state |
| 4 | Knock, pat, silent lift and waking pat in log mode | Ten quiet hours each, and the hit rates in the plans |
| 5 | Reactions, notes, asking and waking | An attended session: honest answers, no extra turns, no session in an empty room |
| Beside | Skin, from tape onwards | A stroke five times above her own noise |
| Beside | Voltage log, then one measured discharge | Labelled readings, plugged in and not |
| Beside | Charging base, measurements only | The adapter table filled in |

Ten hours with no false event only shows fewer than about one in three hours. Where a
plan allows one, it shows fewer than about one in two. That is enough for a sense that
can be switched off. It isn't proof that it never happens.

**Open release risk.** Nobody has recorded hands on this robot. We know how still
she is on a desk. We don't know how still she is in a careful hand, or how hard a
desk knock turns her. Almost every rate here comes from simulation or another
robot, and the checks run for this RFC overturned several. Tune nothing to them.

## Where it applies

`loopy play` uses the planned body unless somebody chooses `--body-motion stream`.
The launcher in `tools/robot` starts with the streaming body. The feed, giving way,
the torso hold, waking and the notes are for both. The full reaction to a pat
belongs to the streaming body, where the judgment lives. The planned body gets a
small authored answer only if it is still the default when touch ships.

Simulators have no motion sensor and follow every command perfectly, so nothing
here can fire in them by itself. Tests play recorded or made-up readings.

## Privacy

Touch, holding and voltage join the private session folder and its existing rules.
Who touched or carried her is never published. When she asks whether she is back on
the table, only the kind of answer is kept for tuning. Test data in this repository
is made up or credited to its public source.
The skin board only sends. It is bonded to one computer, takes no commands and knows
no passwords. A forged touch can make her settle. If waking on a pat is on, two of
them could also open a paid voice session, which ends itself after 45 seconds without
a word.

## Alternatives and verdict

| Idea | Verdict |
| --- | --- |
| Run Reachy Alive beside Loopy | No. Two apps would drive the same motors. Adapt its detectors, with credit |
| Ignore touch while she moves | No. She would be numb most of the time |
| Feel a push through the head's own error | Only to give way. It normally trails by several degrees |
| A touchscreen round the body | No. It bends one way, the body curves two, and paint would hide it |
| Sensors in the jumper | No. Fabric shifts. Pads stay on the shell and the jumper covers them |
| Soften the motors | No. That changes gains or torque |
| A battery percentage from voltage | No. The numbers aren't there |
| A second reaction system for touch | No. Hers exists |

## Questions for the owner

1. When does the streaming body become the default? It decides whether the planned
   body deserves its own reaction.
2. A stranger's pat makes her freeze or go shy. The rule itself marks that as open.
3. After six pats close together she stops answering until there is a pause. Right
   for her, or cold?
4. Should a pat at night only move an ear? These plans make the hours a setting and
   leave it off.
5. If the battery is critical while she's being held, should she only ask to be put
   down? These plans say yes.
6. May we ask Pollen to publish motor voltage, and to say whether she may run while she
   charges?

## Credit

Antenna and knock detection builds on Reachy Alive by Hugo Turlet, Apache-2.0.
Its test recordings gave the only real knocks and the only real lift used here. If
any of them enter our tests, they get a row in [NOTICE.md](../../NOTICE.md).
Shell and foot measurements come from the part files in [Pollen Robotics'
SDK](https://github.com/pollen-robotics/reachy_mini). The SDK is Apache-2.0 and its
hardware design files are CC BY-SA-NC. We treat the parts as the second.
