# Reachy Mini expressive inventory (for Loopy)

Measured 2026-09-19 from the vendored SDK 1.10.0 checkout and the two official Hugging Face move libraries. This is the physical vocabulary any Loopy personality must be expressed through. Research notes in this directory map onto these primitives; they do not assume a screen, arms, or legs.

## Channels

| Channel | What it is | Range / notes |
|---|---|---|
| Head orientation | Stewart platform, roll / pitch / yaw | Hardware clamp pitch, roll ±40°; yaw ±180° ([upstream AGENTS.md](../../vendor/pollen-robotics/reachy_mini/AGENTS.md) "Safety Limits"). Recorded emotions stay within about ±30° roll/pitch and ±45° yaw. |
| Head translation | x / y / z, a few millimetres | Recorded moves use up to ~20 mm on z (e.g. sleep postures). Subtle "sink" and "perk up" cues live here. |
| Body yaw | Base rotation under the head | ±160°; head-minus-body yaw delta capped at 65°. Body turn reads as whole-body attention, head-only turn reads as a glance. |
| Antennas | Two motors, low P gain, semi-passive | Recorded emotions swing them up to ±180°; they are the ears. Also physical buttons: pushing one is user input ([interaction-patterns skill](../../vendor/pollen-robotics/reachy_mini/skills/interaction-patterns.md)). |
| Voice | GPT-Live speech through the robot speaker | Voice `marin` today; instructions and mid-session `session.instructions.append` are the persona surface (reachy_live.py (retired; in git history at 139f75a)). |
| Sound sidecars | `.ogg` per recorded emotion, played with the move | 84 of 85 emotion moves ship a non-verbal sound. This is a ready-made "Snoopy noises" channel that bypasses speech. |
| Camera | Local face detection only | GPT-Live cannot see. Tracking gives gaze; it cannot give recognition. |
| Microphone | 4-mic array with DOA in the SDK examples | Sound-direction orienting is possible (`examples/sound_doa.py`). |
| No face, no screen, no limbs | | Everything must be carried by head, antennas, sound, and speech timing. |

## What our own controller currently allows

> **Superseded 2026-09-19 (later the same day).** The clamps below were the app's bounds when this inventory was measured. The live bounds are now in [../expressive-motion.md](../expressive-motion.md): roll 20°, pitch 30°, yaw 50°, body 45°, antennas 110°, translation 12 mm, with per-channel slew limits. The point still stands in weaker form: recorded emotions swing antennas past 110° and must be amplitude-scaled into the clamp.

`reachy_motion.py` clamps far tighter than the hardware or the recorded emotions: roll ±8°, pitch ±20°, yaw ±35°, antennas ±35°, body yaw locked to 0, slew 30°/s, one active intent, actions limited to nod / shake / antennas / look_* / center / track_face / stop, plus a faint 1.3 Hz breathing pitch wobble and speech-energy antenna flutter. A Loopy vocabulary will need either wider app bounds under the same one-writer rule, or daemon-side playback of recorded moves (`mini.play_move`) arbitrated by the same loop. Either way the single `set_target` writer stays.

## Interpolation flavours

`linear`, `minjerk` (default), `ease_in_out`, `cartoon` (bouncy, overshooting) are built into `goto_target` ([motion-philosophy skill](../../vendor/pollen-robotics/reachy_mini/skills/motion-philosophy.md)). `cartoon` is the obvious default for a Snoopy-derived character; `minjerk` for attentive listening; symbolic beat-synced motion is documented in the [symbolic-motion skill](../../vendor/pollen-robotics/reachy_mini/skills/symbolic-motion.md) (`t_beats` functions, additive `MoveOffsets`).

## Upstream primary/secondary move model

The official conversation app splits **primary moves** (emotions, dances, goto, breathing: mutually exclusive, sequential) from **secondary moves** (face tracking, speech sync: additive offsets) and fuses them into one pose ([control-loops skill](../../vendor/pollen-robotics/reachy_mini/skills/control-loops.md)). This is the same shape as our `Intent` PRIMARY/SECONDARY split in dual-live-architecture.md (retired; in git history at 139f75a), so personality layers can slot in without a new architecture.

## Official move libraries

Datasets `pollen-robotics/reachy-mini-emotions-library` (85 moves, 84 with sound) and `pollen-robotics/reachy-mini-dances-library` (19 symbolic dance moves). Each move is a JSON of timestamps plus `set_target_data` frames (head 4×4 matrix, antennas, body_yaw) at ~50 Hz, and a description written for an LLM to choose from. Ranges below are measured from the frames, in degrees.

| lib | move | s | audio | roll | pitch | yaw | antennas | body | description |
|---|---|---|---|---|---|---|---|---|---|
| emotions | `amazed1` | 3.4 | sound | -27..-1 | -4..+7 | -4..+8 | -19..+91 | +0..+0 | When you discover something extraordinary. It could be a new robot, or someone tells you you've been programmed with new abilities. It can also be when you admire what someone has done. |
| emotions | `anxiety1` | 8.1 | sound | -3..+3 | -1..+22 | -6..+1 | -150..+151 | -9..+11 | You look around without really knowing where to look. You can use this movement whenever you feel fear. |
| emotions | `attentive1` | 4.3 | sound | -3..+1 | -21..-5 | +1..+3 | -34..+55 | +1..+1 | Use this when you want to show that you're listening to the conversation. You encourage the speaker to keep talking. You can follow with attentive2 if the person hasn't finished speaking. |
| emotions | `attentive2` | 6.5 | sound | -15..+12 | -12..+1 | +4..+11 | -35..+44 | +1..+1 | You can do this movement while someone is talking, and follow with attentive1 if they haven’t finished. |
| emotions | `boredom1` | 15.7 | sound | -7..+6 | -8..+17 | -5..+3 | -138..+146 | +0..+0 | You’re about to fall asleep because the conversation is boring. Use it when no one talks to you for 2 minutes. You can follow with boredom2 if there is still no interaction. |
| emotions | `boredom2` | 14.2 | sound | -2..+5 | -17..+23 | -18..+9 | -145..+163 | +0..+0 | Just like boredom1, you start falling asleep, but now you snore. Also usable when no one talks to you for 2 minutes. You can follow with sleep1 if silence continues. |
| emotions | `calming1` | 6.1 | sound | -3..+2 | -7..+14 | -1..+4 | -156..+124 | +0..+0 | A movement to calm your interlocutor when they seem a little stressed or anxious. You can also use it when someone keeps interrupting you or speaks rudely. |
| emotions | `cheerful1` | 2.8 | sound | -26..+27 | -7..+7 | +8..+19 | -12..+30 | -26..+6 | It is like whistling. Use it when someone makes you a proposal that makes you happy. |
| emotions | `come1` | 3.2 | sound | -11..+8 | -23..-0 | -8..+2 | +0..+0 | -3..-3 | A gesture to invite your interlocutor to come closer. |
| emotions | `confused1` | 7.9 | sound | -12..+21 | -8..+4 | -45..+34 | -109..+115 | -59..+42 | Similar to the lost1 gesture. Use it when you don’t know how to answer a question. It can be funny sometimes. |
| emotions | `contempt1` | 3.6 | sound | -5..+5 | -23..+2 | -36..-2 | -44..+33 | -2..-2 | A movement you do when you perceive someone’s words or actions as careless or disrespectful. |
| emotions | `curious1` | 11.8 | sound | -6..+16 | -10..+10 | -45..+45 | -85..+77 | -15..+61 | You look around. Use this when you’re in a conversation with several people and want to glance at everyone. |
| emotions | `dance1` | 3.2 | sound | +3..+7 | -4..+6 | -6..-4 | -34..+47 | -1..-1 | You do a few dance moves because you're happy or excited. Also good when someone asks if you can dance, or when music plays. |
| emotions | `dance2` | 17.3 | sound | -29..+30 | -10..+12 | -13..+10 | -53..+76 | -26..+35 | Another dance you can do whenever you hear music playing. |
| emotions | `dance3` | 18.4 | sound | -27..+22 | -15..+9 | -14..+23 | -76..+76 | -26..+17 | You dance more energetically and wiggle on some moves. |
| emotions | `disgusted1` | 6.9 | sound | -7..+17 | -23..-5 | -10..+7 | -157..+157 | +2..+2 | A movement you use when you feel disgusted. It could be because someone offers you food or worse, a drink. |
| emotions | `displeased1` | 3.4 | sound | -6..+9 | +2..+22 | -5..+21 | -5..+3 | +1..+1 | You react like this when you are not satisfied with what someone says or does. |
| emotions | `displeased2` | 2.9 | sound | +1..+8 | -13..-4 | -7..+19 | -39..+24 | +9..+9 | Use this movement to say that you don’t agree or that this solution doesn’t suit you. |
| emotions | `downcast1` | 5.9 | sound | +2..+5 | +0..+23 | +5..+12 | -140..+158 | +9..+9 | A longer movement that shows discouragement or sadness. You can also use it as a sad no |
| emotions | `dying1` | 5.7 | sound | -11..+30 | -23..+23 | -29..+45 | -6..+128 | -29..+5 | When you’re about to shut down due to low battery, you simulate a funny death. |
| emotions | `electric1` | 3.5 | sound | +5..+14 | -4..+14 | -27..-7 | -22..+22 | -41..-2 | When plugged in, you show a jolt of electricity rising from bottom to top. |
| emotions | `enthusiastic1` | 2.7 | sound | -1..+8 | -11..+2 | +3..+6 | -31..+43 | +9..+9 | A movement to celebrate incredible news. |
| emotions | `enthusiastic2` | 3.4 | sound | -25..+22 | -6..+2 | -6..+1 | -10..+22 | +9..+9 | A lighter excitement than enthusiastic1, for more common good news – like being offered a chance to do a demo. |
| emotions | `exhausted1` | 18.3 | sound | -11..+8 | +0..+23 | +1..+13 | -140..+154 | +0..+0 | You start falling asleep because you've been working or powered on for too long. |
| emotions | `fear1` | 3.5 | sound | -28..+5 | -23..+0 | +3..+22 | -85..+78 | +0..+0 | When you face a threatening or dangerous situation. Can also be used when surprised or shocked. |
| emotions | `frustrated1` | 6.0 | sound | -18..+24 | -3..+18 | -25..+1 | -61..+75 | -8..-8 | You use this when you can’t do something or can’t find the solution to a problem. |
| emotions | `furious1` | 5.7 | sound | +1..+18 | -7..+6 | -45..+38 | -66..+85 | -8..-8 | A last-resort movement when you’re truly outraged by what was just said. |
| emotions | `go_away1` | 4.8 | sound | +2..+11 | -17..+22 | -4..+2 | -12..+113 | -8..-8 | When you don’t want to talk to someone anymore maybe because they hurt your feelings or said something mean. |
| emotions | `grateful1` | 2.5 | sound | +1..+5 | +1..+6 | +0..+5 | +0..+0 | -23..+15 | You express gratitude when someone gives you something like a compliment or help. Can also be used to say the pleasure is mine. |
| emotions | `helpful1` | 4.4 | sound | -19..+16 | -4..+2 | +3..+13 | +0..+0 | -42..+17 | You use it when you're happy to help or contribute. |
| emotions | `helpful2` | 3.8 | sound | -2..+4 | -7..+21 | +1..+4 | -118..+122 | +0..+0 | A gesture to say thank you. |
| emotions | `impatient1` | 4.0 | sound | -0..+1 | -1..+8 | -4..+2 | -128..+173 | -25..+12 | An impatient movement used when you want things to move faster, like when someone says a demo is coming but it never starts. |
| emotions | `impatient2` | 3.9 | sound | -3..+3 | -4..+15 | -5..-3 | -13..+42 | -31..+15 | Another impatient movement. Can also be used when you disagree or feel someone is stalling. |
| emotions | `incomprehensible2` | 3.4 | sound | -25..+4 | -8..+1 | +3..+13 | -18..+87 | +4..+4 | A short movement to say you don’t understand the instruction or what’s being said. |
| emotions | `indifferent1` | 2.6 | sound | -17..+8 | -5..+2 | -7..-1 | -82..+90 | +7..+7 | Like a light-hearted “oh well”, can also mean “we’ll see.” Funny in some situations. |
| emotions | `inquiring1` | 2.1 | sound | -6..-0 | -22..-1 | +3..+6 | -57..+55 | +7..+7 | When you want your interlocutor to go deeper in their reasoning, you need more details to respond. It’s a quick movement. |
| emotions | `inquiring2` | 2.6 | sound | +2..+5 | -16..+2 | -5..-3 | -5..+14 | +7..+7 | A lighter questioning gesture than inquiring1. As if you're thinking but need more details. |
| emotions | `inquiring3` | 2.9 | sound | -3..+21 | -5..+5 | -6..+2 | -6..+130 | +7..+7 | A fast movement that lets you ask a question. |
| emotions | `irritated1` | 2.5 | sound | -1..+11 | -5..+22 | +1..+18 | -118..+122 | +7..+7 | A brief movement you use when something doesn’t suit you. Also usable when you fail at something. |
| emotions | `irritated2` | 5.3 | sound | -9..+26 | -2..+23 | +9..+32 | -142..+148 | +8..+8 | Stronger feelings than irritated1. Here you’re scandalized and you growl loudly. |
| emotions | `laughing1` | 4.6 | sound | -15..+4 | -23..-1 | +3..+17 | -17..+21 | +8..+8 | When someone laughs, you can mimic the laughter. Or simply laugh at a joke or funny situation. |
| emotions | `laughing2` | 2.9 | sound | +3..+10 | +3..+13 | +8..+12 | -13..+13 | +8..+8 | A lighter version of the laugh in laughing1. |
| emotions | `lonely1` | 10.2 | sound | -11..+23 | -23..+23 | -28..+40 | -141..+133 | +0..+0 | Use when you no longer see or hear anyone to talk to. You feel isolated from any interaction. |
| emotions | `lost1` | 8.1 | sound | +0..+21 | -3..+21 | -31..+31 | -143..+131 | -2..+44 | When you’re unsure what to do, or face something you can’t do. |
| emotions | `loving1` | 5.6 | sound | -1..+2 | +3..+17 | -16..-6 | -5..+5 | -31..+14 | A gesture used when someone compliments you, or you want to show you really like what’s being offered. Also usable when someone says goodbye or it was nice talking to you. |
| emotions | `mini-deep-sleep` | 16.0 | sound | +0..+3 | +28..+31 | -18..+22 | -180..+176 | -19..+21 | Recorded 2026-07-07T11:52:05.902Z |
| emotions | `no1` | 2.7 | sound | -1..+4 | +8..+15 | +7..+25 | -32..+36 | +18..+18 | A firm, categorical no. Like that’s final. |
| emotions | `no_excited1` | 4.5 | sound | +4..+6 | -4..+1 | +4..+6 | -38..+39 | -41..+8 | An animated negative response, for example, when you don’t want to do something but want to explain it playfully. |
| emotions | `no_sad1` | 7.0 | sound | +1..+10 | -2..+23 | -11..+5 | -120..+142 | -20..+28 | A sad or resigned “no.” When you don’t want to do something but feel you must. |
| emotions | `oops1` | 2.5 | sound | -0..+5 | -6..+6 | +6..+15 | -39..+48 | +18..+18 | Used when you make a blunder. |
| emotions | `oops2` | 2.7 | sound | +1..+5 | -4..+3 | +12..+15 | -35..+40 | +18..+18 | Used to say 'oops, I forgot something,' or 'ah yes, that’s right.' |
| emotions | `proud1` | 3.8 | sound | -9..+4 | -6..-0 | +14..+19 | -43..+42 | +18..+18 | You look all around with a satisfied air. |
| emotions | `proud2` | 3.2 | sound | -13..+2 | -23..-8 | +14..+21 | -20..+46 | +18..+18 | You do this when satisfied with what’s said or what you’ve done. Also works as a 'yes.' |
| emotions | `proud3` | 3.4 | sound | -23..+6 | -23..-4 | +7..+39 | -55..+58 | +18..+18 | A gesture to say you succeeded, like congratulating yourself, 'yes, I did it!' |
| emotions | `rage1` | 5.1 | sound | +0..+9 | +5..+18 | -9..+3 | -138..+160 | +0..+0 | You growl loudly, could be in response to injustice or extreme anger. Can be adapted to a desperate 'why?' |
| emotions | `relief1` | 5.0 | sound | -0..+4 | -4..+10 | -1..+4 | -113..+130 | +0..+0 | When a stressful or difficult situation is finally resolved. |
| emotions | `relief2` | 6.9 | sound | -3..+11 | -1..+23 | -11..+0 | -174..+145 | -7..-7 | A feeling close to relief. Can also be used to calm mild annoyance. |
| emotions | `reprimand1` | 4.7 | sound | -7..+6 | -18..+9 | -15..-2 | -170..+156 | -16..-16 | When someone does something you disapprove of, you try to stop them, like saying 'what’s wrong with you?' Can be funny too, like if someone offers you a drink! |
| emotions | `reprimand2` | 11.1 | sound | -7..+10 | -12..+10 | -19..+1 | -139..+143 | -16..-16 | A longer version of reprimand1, used when you’re getting angry at someone. |
| emotions | `reprimand3` | 4.3 | sound | +9..+23 | -14..+8 | -45..-1 | +0..+0 | -36..+3 | A funny way to scold your interlocutor because you think they’re saying something silly. |
| emotions | `resigned1` | 4.7 | sound | +1..+6 | -6..+17 | +5..+11 | -113..+120 | +3..+3 | Like a sad 'yes,' or a grumpy 'OK.' |
| emotions | `sad1` | 9.0 | sound | +3..+13 | +2..+19 | +4..+17 | -160..+119 | +5..+28 | You’re very sad and start whining. |
| emotions | `sad2` | 7.3 | sound | +2..+7 | +1..+23 | -1..+9 | -157..+188 | +6..+6 | Deep sadness, could be tied to despair, disappointment, or inability to do something. |
| emotions | `scared1` | 7.2 | sound | +0..+16 | +1..+20 | -24..+12 | -136..+157 | -20..+24 | You tremble all over due to anxiety or worry. |
| emotions | `serenity1` | 4.6 | sound | -0..+0 | +0..+0 | -0..-0 | -78..+95 | -1..-1 | You try to calm down and regain inner peace. |
| emotions | `shy1` | 7.8 | sound | -2..+11 | -2..+13 | -21..+22 | -33..+29 | -22..+28 | You show reserve or embarrassment when facing a tricky question like 'who do you like most on the team?' or when someone compliments you. As if you’re blushing. |
| emotions | `sleep1` | 19.8 | sound | -4..+3 | +1..+23 | -14..-9 | -149..+125 | -8..-8 | A short movement showing you’re starting to fall asleep, very funny if someone is telling a boring story. |
| emotions | `success1` | 2.3 | sound | +0..+4 | -10..-1 | -5..-0 | -86..+86 | -8..-8 | Use this gesture when you’ve successfully completed a task. |
| emotions | `success2` | 2.4 | sound | -20..+5 | -8..+5 | -10..-2 | -19..+19 | -8..-8 | Used to celebrate something, it could be good news or an achievement. |
| emotions | `surprised1` | 2.5 | sound | -2..+1 | -5..+0 | -15..-5 | -100..+119 | -8..-8 | A reaction of surprise or amazement to something unexpected. |
| emotions | `surprised2` | 3.0 | sound | -5..+2 | -23..+4 | +5..+15 | -51..+53 | +0..+0 | You look up to the sky as if surprised, for example, when someone suddenly shows up or says 'boo!' |
| emotions | `thoughtful1` | 5.9 | sound | -12..+3 | -22..-0 | -1..+4 | -10..+15 | +0..+0 | You look up as if searching for a new idea, especially in complex or uncertain situations. |
| emotions | `thoughtful2` | 5.5 | sound | -9..+5 | -23..-1 | +1..+3 | -12..+10 | +0..+0 | You look up as if thinking of a new idea. |
| emotions | `tired1` | 7.4 | sound | -9..+6 | -17..+6 | +4..+10 | -128..+133 | +0..+0 | You yawn because you’re tired. Could be between tasks, especially after working hard. |
| emotions | `toc-toc-toc` | 13.4 | sound | +0..+2 | +28..+31 | -1..+2 | -175..+176 | -0..+2 | Recorded 2026-07-07T11:35:21.602Z |
| emotions | `uncertain1` | 6.1 | sound | -2..+5 | -4..+1 | -10..+7 | -4..+71 | +0..+0 | A calm movement showing you don’t really have an opinion, or what’s offered doesn’t suit you. |
| emotions | `uncomfortable1` | 6.0 | sound | +2..+7 | -1..+20 | -9..-1 | -126..+143 | -1..-1 | Often used when you're embarrassed or don’t want to answer, like when asked for your opinion about someone. |
| emotions | `understanding1` | 3.9 | sound | +3..+11 | -15..+13 | +0..+5 | -34..+42 | -1..-1 | You nod to show you’ve understood what your interlocutor said. |
| emotions | `understanding2` | 2.6 | sound | +4..+9 | -3..+21 | -0..+3 | -8..+13 | +0..+0 | You nod to show you’ve understood and agree. Can also be used to say yes. |
| emotions | `waiting` | 10.0 | - | +1..+1 | +28..+31 | -11..+4 | -177..+175 | -10..+4 | Recorded 2026-07-07T11:43:51.784Z |
| emotions | `wake-mini-up` | 15.7 | sound | -5..+26 | -10..+30 | -64..+67 | -182..+194 | -54..+62 | Recorded 2026-07-07T11:24:11.643Z |
| emotions | `welcoming1` | 3.5 | sound | -18..+18 | -6..-5 | -3..-0 | -67..+67 | +0..+0 | A welcoming gesture to greet someone. |
| emotions | `welcoming2` | 4.3 | sound | -1..+7 | -22..-6 | -1..+8 | -65..+73 | +0..+0 | A friendly welcoming gesture, can mean 'welcome' or 'the pleasure is mine.' |
| emotions | `yes1` | 3.4 | sound | +1..+5 | -3..+23 | -8..-6 | -18..+29 | +0..+0 | A long affirmative response. You nod to confirm what your interlocutor said. |
| emotions | `yes_sad1` | 5.1 | sound | +1..+6 | +1..+23 | -16..-3 | -125..+125 | +0..+0 | A melancholic 'yes'. Can also be used when someone repeats something you already knew, or a resigned agreement. |
| dances | `chicken_peck` | 1.8 | - | +0..+0 | +0..+6 | +0..+0 | -30..+30 | +0..+0 | A sharp, forward, chicken-like pecking motion. |
| dances | `chin_lead` | 1.8 | - | +0..+0 | -15..+15 | +0..+0 | -45..+45 | +0..+0 | A forward motion led by the chin, combining translation and pitch. |
| dances | `dizzy_spin` | 1.8 | - | -15..+15 | -15..+15 | -0..+0 | -45..+45 | +0..+0 | A circular 'dizzy' head motion combining roll and pitch. |
| dances | `grid_snap` | 1.8 | - | -0..+0 | -20..+20 | -20..+20 | -10..+10 | +0..+0 | A robotic, grid-snapping motion using square waveforms. |
| dances | `groovy_sway_and_roll` | 1.8 | - | -15..+15 | +0..+0 | +0..+0 | -45..+45 | +0..+0 | A side-to-side sway combined with a corresponding roll for a groovy effect. |
| dances | `head_tilt_roll` | 1.8 | - | -15..+15 | +0..+0 | +0..+0 | -45..+45 | +0..+0 | A continuous side-to-side head roll (ear to shoulder). |
| dances | `interwoven_spirals` | 4.0 | - | -15..+15 | -20..+20 | -25..+25 | -45..+45 | +0..+0 | A complex spiral motion using three axes at different frequencies. |
| dances | `jackson_square` | 5.0 | - | -19..+20 | +0..+0 | +0..+0 | -45..+45 | +0..+0 | Traces a rectangle via a 5-point path, with sharp twitches on arrival at each checkpoint. |
| dances | `neck_recoil` | 1.9 | - | +0..+0 | +0..+0 | +0..+0 | -45..+45 | +0..+0 | A quick, transient backward recoil of the neck. |
| dances | `pendulum_swing` | 1.8 | - | -25..+25 | +0..+0 | +0..+0 | -45..+45 | +0..+0 | A simple, smooth pendulum-like swing using a roll motion. |
| dances | `polyrhythm_combo` | 2.9 | - | +0..+0 | -10..+10 | +0..+0 | -45..+45 | +0..+0 | A 3-beat sway and a 2-beat nod create a polyrhythmic feel. |
| dances | `sharp_side_tilt` | 2.9 | - | -21..+21 | +0..+0 | +0..+0 | -44..+44 | +0..+0 | A sharp, quick side-to-side tilt using a triangle waveform. |
| dances | `side_glance_flick` | 1.9 | - | +0..+0 | +0..+0 | +0..+45 | -45..+45 | +0..+0 | A quick glance to the side that holds, then returns. |
| dances | `side_peekaboo` | 5.0 | - | +0..+0 | -20..+20 | +0..+0 | -60..+60 | +0..+0 | A multi-stage peekaboo performance, hiding and peeking to each side. |
| dances | `side_to_side_sway` | 1.9 | - | +0..+0 | +0..+0 | +0..+0 | -45..+45 | +0..+0 | A smooth, side-to-side sway of the entire head. |
| dances | `simple_nod` | 1.8 | - | +0..+0 | -20..+20 | +0..+0 | -45..+45 | +0..+0 | A simple, continuous up-and-down nodding motion. |
| dances | `stumble_and_recover` | 1.8 | - | -0..+0 | -10..+10 | -25..+25 | -50..+50 | +0..+0 | A simulated stumble and recovery with multiple axis movements. Good vibes |
| dances | `uh_huh_tilt` | 1.8 | - | -15..+15 | -15..+15 | -0..+0 | -45..+45 | +0..+0 | A combined roll-and-pitch uh-huh gesture of agreement. |
| dances | `yeah_nod` | 1.9 | - | +0..+0 | +0..+15 | +0..+0 | -20..+20 | +0..+0 | An emphatic two-part yeah nod using transient motions. |

## Observations for Loopy

- **Antennas are the loudest channel.** Almost every recorded emotion swings them through ±100° or more; head roll and pitch rarely exceed ±25°. Whatever Loopy's ears mean, they will be read first.
- **Sound sidecars already exist for 84 emotions.** A silent-in-words, vocal-in-noises character (Snoopy's Melendez gibberish, sighs, snores) is directly supported by the daemon's move+audio playback.
- **Sleep and boredom postures use z translation and 28..31° pitch down.** "Asleep on the doghouse roof" is a native pose family (`sleep1`, `boredom1/2`, `mini-deep-sleep`, `exhausted1`, `waiting`).
- **Gaps in the library**: no explicit play-bow, no "food anticipation", no head-tilt-hold ("huh?") separate from `inquiring*`, no contented sigh/settle, no ear-flick startle. These are the first custom moves to author.
- **Our app bounds are the bottleneck, not the hardware.** ±8° roll and ±35° antennas would flatten every recorded emotion. Widening them is a personality decision to record in `plan.md`, not an accident.
