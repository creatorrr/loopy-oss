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
