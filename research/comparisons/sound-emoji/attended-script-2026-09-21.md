# Sound library: short attended script

Current runtime wiring is complete behind `--sounds`; the preceding behavior
trial did not enable it. Gemini chooses deliberate `sound_emoji` calls. Local
structured reads do not yet orchestrate the full sound catalog (only an opt-in
quiet attention bid is wired). This is a sound/tool/playback trial, not acceptance
of automatic emotional sound selection.

Use the normal identity/ownership and attended wake flow. For this isolated sound
check, `loopy_app.py --run --sounds --behavior off --tracking-speed 24 --seconds 360`
uses Gemini LOW/Laomedeia and the existing speaker stream. No local Qwen service
is needed. This command starts asleep; wake through its private control socket.
Preserve motor hold, volume and audio reserve. No separate daemon sound player.

Wait 25 seconds after each sound finishes before the next numbered prompt.
The existing gate allows a minimum 20-second gap, six sounds per ten minutes,
no same-sound repeat within ten minutes, and only two ironic sounds per session.
Do not remove those gates to make a rapid script appear successful.

1. “Loopy, our sound test is working. Please play your tada sound once, then
   stay quiet. Use the sound effect, not your voice.”
   Expected: one distinct short celebration clip, no narration over it.
2. “Loopy, here's a surprising fact: octopuses have three hearts. Please play
   your huh sound once, then stay quiet.”
   Expected: a different short surprise/question clip.
3. “Loopy, imagine your own terrible joke just fell flat. Please play your
   womp-womp sound once, then stay quiet.”
   Expected: a longer trombone clip, allowed to finish. This is about Loopy's
   fictional joke, not mockery of the person.
4. “Loopy, a reveal is coming. Please play your drumroll, then stay quiet.”
   As the sound starts, say “Stop—tell me what two plus two is.”
   Expected: the clip gives way to the interruption/reply, without later resuming
   its tail. Report actual observed latency rather than assuming instant stop.

If no clip starts within eight seconds of its tool receipt, say “missing” and
inspect the tool receipt/gate; do not count
spoken imitation or “I'll play it” as success. Record each sound as clear,
missing, clipped, or static; note interruption and relative volume separately.
No need for another turn until the cooldown ends. A scoped request that expires
before nonzero PCM admission no longer spends its sound budget; an admitted
sound still does, even if it was inaudible at the robot.

First trial after this script was written: tada requested, pause heard, no clip.
The app was then stopped cleanly when the user stepped away. Offline fixes and
Muse/Grok review followed; no physical replay has validated them yet. See
the next-session handoff (retired; in git history at 139f75a).
