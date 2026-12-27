# Listening with the streaming body

These CPU models contain parameters. The training recordings stay outside
this repository. See [credits and training sources](../../NOTICE.md).

| File | Purpose | Training inputs |
| --- | --- | --- |
| `ear.npz` | Speech, sudden sounds, music and beat evidence | Synthetic scenes with generated music, voices and CC0 or CC BY FSD50K sounds. A second pass simulates a small loudspeaker. |
| `beat.npz` | Tempo, changes in energy and the end of a song | The gym's generated songs and scenes as heard through the ear |
| `names.npz` | Sound categories such as applause or an animal | Whisper encoder updates and a classifier trained on simulated rooms |
| `room.npz` | Bangs, taps and applause | Simulated sounds mixed with private room recordings |
| `stop.npz` | Early warning for a possible stop | Generated speech and public speech, noise and music, with additional training over private room sound |
| `stop_look.npz` | Check if the word really was an order | Encoder updates and a classifier trained on the public and synthetic mixture, including confusing examples |

Only `room.npz` and `stop.npz` used recordings from home. Permission covers
the weights of those two networks. No such recording is distributed.

For sound names and the second check on a possible stop, run
`python -m loopy.sound.names fetch` in the Play environment. This downloads
the pinned Whisper encoder separately. Without it, basic sound and music
detection continue. Some stops must wait for words from another recognizer.

The [gym](../../research/body-gym/body_gym/v70/) contains the training code.
After changing the ear, rebuild the beat decoder and its backward pass with
`beat.py`. The runtime reads the models in `src/loopy/sound/`.

## Optional voice clips

The public tree omits the synthetic shouts and hums. Dancing, stopping and
ordinary sound effects work without them. A local collection of cleared clips
can supply `cheers/manifest.json` with its Ogg takes, or `hum/hums.ogg` and
`hum/hums.json` with timing and pitch marks. See `player.py` and `hum.py`.
