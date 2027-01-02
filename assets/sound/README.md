# Listening with the streaming body

These CPU models contain parameters. The training recordings stay outside
this repository. See [credits and training sources](../../NOTICE.md).

| File | Purpose | Training inputs |
| --- | --- | --- |
| `ear.npz` | Speech, sudden sounds, music and beat evidence | Synthetic scenes with generated music, voices and CC0 or CC BY FSD50K sounds. A second pass simulates a small loudspeaker. |
| `beat.npz` | Tempo, changes in energy and the end of a song | The gym's generated songs and scenes as heard through the ear |
| `names.npz` | Sound categories such as applause or an animal | Whisper encoder updates and a classifier trained on simulated rooms |
| `room.npz` | Bangs, taps and applause | Simulated sounds mixed with private room recordings |

<p align="center">
  <a href="../../docs/illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/illustrations/small/skip-still.webp">
    <img src="../../docs/illustrations/small/skip.webp" width="400" alt="Two tape reels turn. Loopy flicks an antenna on the high notes and freezes at the last plink.">
  </picture></a>
</p>

Only `room.npz` used recordings from home, with the owners' permission for
its weights. No such recording is distributed.

For sound names run `python -m loopy.sound.names fetch` with the Python of
the Play environment. This downloads the pinned Whisper encoder separately.
Without it, basic sound and music detection continue.

## The ear for stops is not here

The code can use two more files. `stop.npz` listens all the time for "stop",
"freeze" and a few words like them, and `stop_look.npz` checks with the
Whisper encoder whether it was one. Both learned from speech made with Piper
voices. The voice with most of the speakers, `en_US-libritts_r-medium`, was
fine-tuned from another one whose recordings are licensed for research only,
and eleven of the 18 speakers of `en_US-arctic-medium` come without a licence
statement. So these weights stay out. Without them everything else works, the
log says so when the body starts, and a stop counts once its words are written
down. `research/body-gym/body_gym/v70/stops.py` teaches a new pair. Read the
card of every voice before you use it.

The [gym](../../research/body-gym/body_gym/v70/) contains the training code.
After changing the ear, rebuild the beat decoder and its backward pass with
`beat.py`. The runtime reads the models in `src/loopy/sound/`.

## Optional voice clips

The public tree omits the synthetic shouts and hums. Dancing, stopping and
ordinary sound effects work without them. A local collection of cleared clips
can supply `cheers/manifest.json` with its Ogg takes, or `hum/hums.ogg` and
`hum/hums.json` with timing and pitch marks. See `player.py` and `hum.py`.

## Kore's short replies

With `--live-model gemini-live-1` Loopy speaks with Kore, one of Google's ready-made voices. Nine short sentences and a giggle can then be played from
files instead of being made by the model. **They are not supplied**, because ours came out of that paid model. They belong into `assets/sound/kore/`, as
mono FLAC files with 24,000 samples a second. What she says in them is in `src/loopy/sound/kore.py`.

| Files | What for | Without them |
| --- | --- | --- |
| `ask`, `ask2`, `theirs`, `own`, `roll`, `privacy` | Somebody asks what another person said or whether they were here. The model is not trusted to turn that down, so its answer is held back and one of these is played | It is told to leave every premise open and turns the question down in its own words. What it had begun to say before is not played |
| `hmm`, `wait`, `second` | She looks something up and it takes a moment | She waits without a word |
| `giggle` | A movement comes with a giggle, and the model has missed its cue | The movement comes without it |

The six count only together. Each of the others counts for itself. The log says once which ones are missing.

```sh
PY=~/.local/share/loopy/simulator-venv/bin/python
$PY tools/dev/body_sounds.py replies Kore ~/replies     # one session with GEMINI_API_KEY from the environment, and up to two more for what went wrong. A few cents
mkdir -p assets/sound/kore
cp ~/replies/*.flac assets/sound/kore/
```

It compares what the model wrote down of itself with the sentence, tries each up to three times and says which it could not get. Run it again for those. Listen to all of them
before you copy them, because nobody else has. Keep the folder out of what you publish until you have read the terms of the voice.

## Noises of her body

With `--body-sounds on` she can be heard to sneeze, yawn, snore, hiccup, sigh,
whistle and clear her throat. **Those sounds are not supplied**, because ours came
out of a paid voice model. Without them she makes the same movements in silence
and isn't told that she could make a noise. The log says what is missing.

`tools/dev/body_sounds.py` makes them in the voice that she speaks with. It asks
GPT-Live for each noise and cuts out the best. The whistles it builds itself.

```sh
PY=~/.local/share/loopy/simulator-venv/bin/python
$PY tools/dev/body_sounds.py record marin ~/noises      # four short sessions with OPENAI_API_KEY from the environment, about 60 cents
$PY tools/dev/body_sounds.py make marin ~/noises        # writes noises.ogg and noises.json
$PY tools/dev/body_sounds.py heard ~/noises ~/listen    # one WAV for each noise
mkdir -p assets/sound/body/marin
cp ~/noises/noises.ogg ~/noises/noises.json assets/sound/body/marin/
```

Instead of `marin` name any voice that `--voice` takes, and the folder after it.
For `Kore` it asks Gemini Live 1, with `GEMINI_API_KEY`.
A voice without a folder uses that of `marin`. A folder counts only if all seven
noises are in it, and `make` says which it could not find. Record more sessions
then, or choose and cut takes yourself with `--picks`. Do listen to them first:
nobody has chosen the best ones for your voice by ear. Keep the folder out of
what you publish until you have read the terms of the voice.
