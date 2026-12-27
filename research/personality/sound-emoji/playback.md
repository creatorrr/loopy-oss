# Sound-emoji playback mix

Date: 2026-09-20. Status: implemented in `loopy_sound/`, untested on the robot speaker.

Attended trial, 2026-09-21: user requested tada but heard no clip. Current
runtime wiring is enabled only with `--sounds`; prior consumer wake-up fixes
are integrated. A real decoder/audio-consumer replay confirmed another issue:
the host's two-second start deadline expires while waiting for a 2.1-second
speech gap, producing "Sound queued" and zero audio buffers. Deliberate sounds
now have an eight-second bounded wait and a sixteen-second total lease, enough
for the existing speech reserve and the longest catalog clip. They still start
only at idle, never resume after interruption and never bypass the speech queue.
This reproduces a failure mechanism; it does not prove the missing live tada's
cause. Expose bounded tool receipts, mixer state and admitted sound counters for
the retry. Volume, cooldown durations, repeat limits and audio reserve remain unchanged.

Muse/Grok offline review follow-up, 2026-09-21:
- Enforce the start deadline while polling an ineligible waiting clip, even if
  no idle PCM can be produced. Report `expired_before_start` separately.
- For scoped runtime sounds, spend the gate budget only when the first nonzero
  PCM is admitted. Quiet padding or an expired offer does not consume a repeat.
  Legacy unscoped callers still commit on offer. Neither timestamp proves the
  remote speaker was audible; admission precedes it by the playback reserve.
- Local pending/audible speech, queued provider PCM and user listening still
  block start. Provider `IN_PROGRESS` alone does not: a deliberate sound may
  play while the model thinks in silence. New speech still takes over.
- Brief loss of eligibility before mixing preserves a waiting clip within its
  deadline; revocation, expiry and active playback interruption still cancel it.
- `speaker_voiced` now ages from its timestamp without needing another frame.
  SDK-stat exceptions no longer hide local counters or break status; the error
  class is reported without private exception messages.

Validation and reviewer dispositions are in
the cross-review (retired; in git history at 139f75a).

Historical primary takeover review (2026-09-20, superseded by the fixes above
and the earlier consumer-wake fix): keep sounds disabled in the supervised
runtime. Two offline reproductions then remained before enabling this optional
path: an offer made after playback starts waiting on an empty queue does not
wake that consumer, and `speaker_voiced` does not age out without another
playback frame. Its current admission timestamp also precedes actual sound by
the playback reserve. These flags must not replace the runtime's existing
audible/pending timing for wake suppression or interruption. The sounds-off
path passed focused regression checks; this does not establish sound acceptance.

## Her own little noises, 26 December 2026

In Play with `--sounds` and the streaming body, a local collection can add a shout on a big moment of a song. `src/loopy/sound/cheers.py` has the rules. The synthetic clips used in this experiment are omitted from the public tree.

- They are Loopy's own voice and not library2. Asked in the middle of a talk GPT-Live shouts "Woohoo!" just as well and says nothing else, but
  1.0 to 1.2 s after it is asked, and with the playback reserve and the way to the robot 2.1 s later than the moment. A recorded one is heard on
  the next beat that is at least 0.56 s away.
- Of library2 only the vocal sounds would do, and they are another voice. The model's own tool for them stays off with GPT-Live.
- A sound of the app is given to the speaker 0.15 s ahead and not 0.8 s (`SOUND_RESERVE_S`), so that little of it is heard after a stop. The
  loudspeaker is 0.31 s behind the SDK's time (`SPEAKER_S`), which a noise that is to land on a beat has to be ahead of.
- During music, the streaming body checks for a voice distinguishable from the music before suppressing a cheer.
- The voice is told that a shout escaped it and not which. Told of "a woohoo" it shouted "Woohoo!" itself two seconds later, every time, in 4 of
  20 talks. Told of "a little shout of joy" it did so in none of 12, and still knows what is meant by "what was that noise?".
- Suppress cheers for 8 s after speech to Loopy and 12 s after her reply. This gives the line reader time to detect sad news.
- One in a silent room is 5 dB softer than one in a song. At the same level the judge jumped at the "yay" after the last note.

## Humming on after a song, 26 December 2026

Five blind trials used Codex as the judge on 105 clips, each the end of a song and what she does afterwards. Charm and voice are out of 10. The last column is measured.

| What she does | Clips | Charm | Like a living voice | Time on notes of the song's key |
|---|---|---|---|---|
| GPT-Live hums on by itself when the app asks it to | 28 | 7.4 | 8.8 | .56 to .58, which is chance |
| the song's tune, made of swings of her voice from one long note | 12 | 5.7 | 4.1 | 1 |
| the tune, whistled by a synthesizer | 10 | 4.1 | 4.1 | 1 |
| the tune, each note another real note of hers | 10 | 5.1 | 4.5 | 1 |
| hums that the live voice once made up, played after another song | 11 | 6.7 | 6.5 | .58 |
| a whole hum of hers, bent into the song's key, time and tune, first choice of hums | 22 | 6.7 | 6.9 | .93 |
| the same with better hums | 12 | 7.1 | 7.5 | .90 |

So the live voice hums charmingly, a different hum each time, and holds no tune, also when it is told the notes by name. It needs one to two
seconds, may gasp or giggle, and cannot be asked to stop at once. Bending a hum costs it no charm, and the judge heard no gain in it either: what
counts is which hum it is. The last row was used in the trial, without the two hums that did worst.

A sixth trial had all 14 of them, each after a song that suits it, and five a second time, a semitone away from the song's key: 7.6 for charm and
7.7 for being in tune, against 6.4 and 7.0. In four of the five pairs the judge hardly told the wrong key from the right one. The one that "honks" (5
and 5) is out since. On six old tunes whose key is known .79 of the time was on its notes, and .57 before the bending: three times the key heard was
the one a fifth away, which differs in one note.

`src/loopy/sound/tune.py` catches the tune from the last 20 s in the process of the ears, which then forget them: nine tenths of it was right on six
old tunes, and all of it in key. Where it is not plain the hum keeps to the key. `src/loopy/sound/hum.py` moves one of 13 hums of hers to it, in 20 to
30 ms. Any voice, a word to stop and new music end it. She does not hum along while a song still plays, because under her own voice her ears
cannot tell that it has stopped, and the freeze dance lives on that.

library2 is the catalog. This note is the mix verdict so the next session does not
re-open volume, duration, or offset as model parameters.

## Path

Clips mix into the existing 24 kHz WebRTC speaker PCM (`AudioBridge` sidecar),
the same clock as live speech. Do not call SDK `play_sound()` for these: that
is a second GStreamer playbin / daemon POST onto the same speaker, and it will
fight the live stream.

## What the model may choose

`sound_emoji(sound, about)` only. `about` is `self`, `situation`, or `person`.
`beat` is a silent pause. Take, gain, trim, and start time are app-owned.

## Volume

library2 takes are 48 kHz, already levelled near −21 to −25 dBFS RMS (clap is
quieter because it is sparse impulses). After trim they are resampled to 24 kHz
and scaled to sit about **8 dB under** a speaking reference of RMS 0.12
(about −18 dBFS), with a small per-primary offset from
`_notes/hri-affect-sound.md` implication 4, then a **peak cap of 0.45** so
impulsive takes cannot clip the sum.

| Primary | Extra vs the −8 dB seat |
|---|---|
| Joy, surprise | +2 dB |
| Trust, fear, sadness | −2 dB |
| Disgust | −1 dB |
| Anger, anticipation | 0 |
| Hero (`womp-womp`, `snore`, `drumroll`) | extra −2 dB |

Speech is never ducked. If a new Loopy utterance starts, the clip fades out in
one 20 ms frame. Heroes (`womp-womp`, `snore`, `drumroll`) are best-effort: a
following utterance will cut them.

These numbers are design judgements. On-bot, compare sting vs Laomedeia speech
and move the global seat, not the catalog.

## Duration

Play the trimmed take. Do not let the model crop it.

Trim trailing (and most leading) silence below −40 dB, with 20 ms pad, 8 ms
fade in and 40 ms fade out. `womp-womp` keeps up to 200 ms of lead so the
trombone pickup survives. Typical audible length is 0.3–1.3 s; snore ~2 s;
trombone ~3.5 s.

## Offset

Start only after an unvoiced gap: **160 ms** after Loopy speech, **400 ms**
for hero sounds. Gemini already injects 160 ms of silence on `turnComplete`,
so a tool call mid-utterance lands as a sting on the tail.

Do not start while the person is speaking. `SoundPlayer.attach(audio)` uses the
expression envelope's listening state when available, with an expression-less
fallback to `audio.mic_voiced and not audio.speaker_voiced`. Distress gating is
host-called (`note_distress`); the Gemini path does not infer it from text.
Handle fails closed unless the mixer is attached as `audio.sidecar`. Gate
budget for scoped runtime clips is spent on first nonzero PCM admission, as
described above. A second offer while one clip is waiting is refused.

Barge-in cancels the clip with the speaker flush. One clip at a time.
Rationing stays in `loopy_sound.gate` (20 s between sounds, same sound once
per ten minutes, six per ten minutes, two ironic sounds per conversation).
