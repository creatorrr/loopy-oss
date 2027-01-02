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
A voice without a folder uses that of `marin`. A folder counts only if all seven
noises are in it, and `make` says which it could not find. Record more sessions
then, or choose and cut takes yourself with `--picks`. Do listen to them first:
nobody has chosen the best ones for your voice by ear. Keep the folder out of
what you publish until you have read the terms of the voice.
