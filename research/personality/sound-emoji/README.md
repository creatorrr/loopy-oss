# Loopy's sound emoji

Started 2026-09-20. A small library of short non-speech sounds that the voice model
can fire through a tool call, the way a person drops an emoji into a message:
"womp-womp", a tiny "ta-da", one small pair of hands clapping. Brief from Diwank:
three or four sounds per primary emotion on Plutchik's wheel, cute, not over the
top, and in keeping with Loopy. The project is for personal use only.

**Status (end of 2026-09-20): `library2/` is the current library, chosen by ear.** 29 sounds,
three takes each, with `manifest.json` (use / never / body lines, source and licence per sound)
and `ATTRIBUTION.md`. Listen with `audition-final.html`. Prompt, gate and speaker mix:
`loopy_sound/` and [playback.md](playback.md). Default live session still has sounds off.

**Retention (2026-09-20).** The selected `library2/` assets (29 sounds, 87 OGG
takes), manifest, credits, source mappings, generation ledger and audition
decisions are versioned with the runtime code. Earlier audio exports, embedded
audition pages and the spectrogram sheet remain locally preserved and ignored;
no files were deleted. Rebuilding historical rounds requires that retained media
and the external source cache referenced by the scripts. A fresh clone contains
the complete runtime sound library, but not every historical generation input or
`audition-final.html`. Keep `library2/ATTRIBUTION.md` with the selected assets.

| Primary | Sounds |
|---|---|
| Joy | `tada` · `clap` · `giggle` · `rimshot` (ironic) · `yay` · `snore` |
| Trust | `mm-hm` · `got-it` · `purr` · `aww` |
| Fear | `eep` · `shiver` · `gulp` |
| Surprise | `squeak` · `boing` · `huh` · `sparkle` |
| Sadness | `sigh` · `womp-womp` (ironic) · `there-there` |
| Disgust | `bleh` · `pbbt` (ironic) |
| Anger | `hmph` · `grumble` · `steam` · `ahem` |
| Anticipation | `ooh` · `drumroll` · `psst` |

How it got here. Draft 1 (everything synthesised; described in the rest of this file) was
auditioned by Diwank: right emotions and slots, audio "generally garbage and very mediocre";
ten kept, five slots dropped (tiptoe, dun-dun-dun, crickets, slow-clap, tick-tock). Draft 2
(`draft2.py`) offered real recordings per slot and he picked the instrument and sting sounds
from those. For the voice-like sounds he found the paid cute-robot packs "meh"
([_notes/paid-sources.md](_notes/paid-sources.md)) and liked ElevenLabs Sound Effects, run
through fal.ai (`eleven.py`, `eleven2.py`; about US$0.18 in total, ledger in `eleven/`). Round 1
was "too shrill" because the shared voice description said "high-pitched"; round 2's
description ("warm, soft, mellow, mid register… never squeaky") was "much better" and supplies
most of the vocal sounds. One synth sound survives (`purr`). Later rounds (`eleven3.py`, `eleven4.py`): `ahem` became a
generated closed-mouth hum; `pbbt` became a CC0 creature clip Diwank heard as a raspberry; a
rubber-duck `squeak` and a three-take `snore` were added; `nuh-uh` was dropped after four
rounds of bad takes (sass does not survive the generator), which leaves disgust with two sounds. Verdicts are in `checks/`;
`assemble.py` records which file fills which slot. `womp-womp` is the real 3.5 s sad
trombone, over the length cap by choice: treat it as a rare hero sound. The small-speaker
treatment and "nothing is sampled" rule of draft 1 no longer apply; what holds the set
together now is one generated voice for the vocal sounds.

**Draft 1: unheard when written.** The 32 sounds exist and their shapes were checked
by eye on spectrograms, but nobody has listened to them yet. Open `audition.html`
(one file, audio embedded), mark each sound keep / tweak / drop, and paste the
verdicts back. Nothing is wired into the app.

## How this sits with the earlier research

The personality notes already decided three things about sound, and this library
is built to fit them rather than reopen them:

- **Ration sound; keep Loopy's own nonverbal palette under ten** ([snoopy-anatomy](../snoopy-anatomy.md) rule 13).
  The emoji are a second, *quoted* layer: props Loopy holds up, not its voice. The
  rationing is enforced by the app, not left to the model (`gate.py`).
- **One source voice, one transform, original, no borrowed audio even as a
  placeholder** ([walle-anatomy](../walle-anatomy.md) rules 2 and 14). Every emoji is
  played on the same four-voice instrument and put through the same small-speaker
  treatment (`synth.py`). Nothing is sampled.
- **Feeling in body and sound, content in speech, never both in one beat**
  ([README](../README.md) decision 4). Each emoji lists a paired body move and the
  gate refuses to play while anyone is speaking.

The "under ten" palette of Loopy's *own* voice (the almost-words) is still unbuilt.
Sixteen of the 32 entries here are marked `own`; the ones that survive audition
are candidates for it.

## What the research said

Three notes, written for this task, in `_notes/`:

- [animation-craft.md](_notes/animation-craft.md): cartoon sound effects describe
  the speaker's own state (boing, slide whistle, tiptoe) and cannot insult anyone;
  comic stings (sad trombone, rimshot, crickets, slow clap) are *verdicts*, almost
  always ironic now, and harsh when aimed at a person. **Translate, do not sample**:
  keep the gesture of a famous sting and shrink its body. About three sincere sounds
  to each ironic one. Pause, then sound, then look away. It recommends leaving out
  the literal slow clap, the brass sad trombone, buzzers, airhorn and laugh track.
- [hri-affect-sound.md](_notes/hri-affect-sound.md): a short sound reliably carries
  arousal and valence, not an emotion label (about 30 to 40% alone, about 70% with
  body and context; the Reachy Mini study already in the repo found 30.5%). Joy,
  sadness, surprise, interest and annoyance can stand alone; trust, tenderness,
  disgust and anything ironic need context, a body move or a conventional icon.
  Stay in Plutchik's mild ring. Within an emotion, make the sounds differ by
  rhythm and note count before pitch shape. 150 to 800 ms, cap 1.2 s, 6 to 10 dB
  under speech. Incongruent sound is worse than silence.
- [sources.md](_notes/sources.md): where licence-clean recordings can be had, and
  what was downloaded to `~/reachy-sound-candidates/` (outside the repo).

Both research notes flag several claims as unverified; read their ledgers before
quoting them.

**Pollen's own library** (`pollen-robotics/reachy-mini-emotions-library`, Apache-2.0)
ships 84 `.ogg` clips paired with motions: mostly cute human or processed vocal
sounds, 2.1 to 18.8 s (median 4.6 s) at about −25 LUFS, labelled by situation
("oops1", "proud2", "lonely1"). By label they cover the wheel well (anger alone has furious, rage,
irritated, frustrated, displeased and three reprimands), but they are reactions
several seconds long timed to a gesture, not half-second punctuation, and they are
someone else's character ([walle-anatomy](../walle-anatomy.md) rule 1). Useful as
the body half of a pairing; not the emoji themselves. What they actually sound
like is unverified (see "What is not known").

## The library

Four per primary, all mild ring. `own` = Loopy's voice; `quoted` = a small version
of a sound everyone knows. Ironic sounds may be about Loopy or the situation,
never the person. The "use" and "never" lines in `library/manifest.json` are
written for the model and go straight into the tool description.

| Primary (mild ring) | Sounds |
|---|---|
| Joy (serenity) | `tada` three-note music-box rise · `clap` one small pair of hands, six claps · `giggle` five bouncing whistle notes, only after the person laughs · `rimshot` two wood taps and a tiny bell, for Loopy's own pun (ironic) |
| Trust (acceptance) | `mm-hm` two settled notes · `got-it` one soft two-note chime · `purr` low rolled hum · `aww` rise and gentle fall to a level note |
| Fear (apprehension) | `eep` one tiny upward squeak · `shiver` quiet chatter under a trembling note · `gulp` falling blip and a low tock · `tiptoe` four soft rising steps |
| Surprise (distraction) | `boing` small spring · `huh` rising question · `sparkle` five-note twinkle for something wonderful · `dun-dun-dun` three tiny low notes of mock drama (ironic) |
| Sadness (pensiveness) | `sigh` airy note falling a third · `womp-womp` two small falling toots, for Loopy's own flop (ironic) · `crickets` one cricket, twice, for Loopy's own dead joke (ironic) · `there-there` two level notes, the second ending slightly up; sympathy |
| Disgust (boredom) | `bleh` short damped fall · `pbbt` tiny raspberry (ironic) · `nuh-uh` two staccato notes, high then low · `slow-clap` three spaced small claps, self or situation only (ironic) |
| Anger (annoyance) | `hmph` two quick low toots · `grumble` low wobbling mutter · `steam` small rising hiss with a whistle on top · `ahem` two soft throat-clearing puffs |
| Anticipation (interest) | `ooh` rising note, held · `drumroll` finger roll on wood, no cymbal · `tick-tock` four alternating ticks · `psst` two soft puffs, one bid only |

Plus `beat`: a deliberate silence, which is the strongest "crickets" there is.

Six of 32 are ironic, inside the three-to-one guide. `slow-clap` is kept because
Diwank asked for it by name, against the animation note's advice; it is three
small claps, and the gate will not play it about a person.

Every sound is 0.2 to 1.3 s, three takes each (±0.7 semitone, ±7% pace), levelled to
the same loudness.

## The tool and the gate

`gate.py` holds a function-tool schema (`sound_emoji(sound, about)`, with `about`
one of `self`, `situation`, `person`) and a reference policy the app should
enforce whatever the model asks:

- never while anyone is speaking; never two sounds within 20 s; the same sound at
  most once in ten minutes; six per ten minutes; two ironic sounds per conversation;
- ironic sounds refused when `about` is `person`;
- after the person has sounded low, two minutes with no negative or ironic sound
  (only `there-there` passes);
- a mute; a random take each time.

These numbers come from the notes' design judgements, not from measurement.

## What is not known

- **How any of it sounds.** I cannot hear. I tried using Gemini audio models as
  ears (`listen.py`); they transcribe speech correctly but described the same short
  sound three different ways on three calls, so their descriptions of non-speech
  sounds are not evidence, and `checks/blind-*.jsonl` should be read that way.
  What was checked: durations, loudness, and rhythm and pitch contour by eye on
  `checks/sheet.png`.
- Synthesised claps, crickets and raspberries are the likeliest to disappoint. If
  they do, replace their sources with recorded ones from `_notes/sources.md` and keep
  the scores and the small-speaker treatment.
- The animation note prefers human-made sources (mouth, hands, small objects) over
  synthesis. This draft is synthesis because that was what could be built and
  inspected here; treat it as the score for a later recorded version.
- Level against Loopy's speaking voice, and how the sounds come out of the
  robot's own speaker.

## Files

| | |
|---|---|
| `audition.html` | Listen and mark (generated by `audition.py`) |
| `library.py`, `synth.py` | The scores and the instrument; `python library.py` re-renders everything |
| `library/` | 32 × 3 takes as `.ogg` and `.wav`, plus `manifest.json` |
| `gate.py` | Research-only schema and rationing sketch (reads `library2/manifest.json`) |
| `playback.md` | Mix verdict: volume, duration, offset, same-stream sidecar |
| `library2/`, `assemble.py`, `audition-final.html` | The current library, how it is assembled, and a page to hear it |
| `draft2.py`, `eleven.py`, `eleven2.py`, `audition2–4.html`, `checks/*.json` | The audition rounds and Diwank's verdicts |
| `sheet.py`, `checks/sheet.png` | Spectrogram contact sheet |
| `listen.py`, `checks/blind-*.jsonl` | The model-as-ears experiment (unreliable for non-speech) |
| `_notes/` | The three research notes |
