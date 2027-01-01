# Persistent local voice recognition

`perception/voice.py` knows people by their voice, on this computer alone and only those
who have said yes. How it works stands at the top of that file, how to enrol somebody in
[docs/operation.md](../docs/operation.md), who speaks in
[docs/architecture.md](../docs/architecture.md). It needs speaker tracking, which is off by
default, and two downloads that are not in this repository. Without them, or while nobody is
in the gallery, voices have no names, and a line is given to somebody by its direction and
their lips.

## How a turn gets its name

Each turn is looked at after 0.6 s of speech, again whenever there is twice as much, and once
more when it is over. A turn too short to tell is whoever that voice of the diarizer's has been.
Sound in which two speak, or Loopy herself, is left out, and the rest counts.

An earlier rule asked for three seconds of one voice without a pause, twice in a row, and for a
similarity of 0.65. People hardly ever speak like that. And a profile that was recorded another
way than through Loopy's own microphones stayed far below it. In ordinary talk nobody was named.

## What it reached

A small trial with profiles from Loopy's own microphones, always tested on another day than the
one they come from. All enrolled people are counted together.

- The same person was usually above the limits in `perception/voice.py`, after one second of
  speech as well as after three.
- About 19 in 20 turns got the right name, one to two seconds after they began. None got a wrong one.
- No singer out of a loudspeaker got a name.

Strangers are from Common Voice (CC0), with an invented room and a recorded noise. This is how
alike they were to somebody in the gallery:

| Speech | 98 % of the strangers stay below | strangers |
|---|---|---|
| 0.6 s | 0.25 | 551 |
| 1 s | 0.28 | 532 |
| 2 s | 0.34 | 373 |
| 3 s | 0.35 | 146 |

With the limits as they are, about 2 in 100 strangers would be taken for somebody after one
second, 3 in 100 after two and 5 in 100 after three. A name is no proof of who somebody is.

ResNet34-LM is kept. CAM++, ResNet152, ResNet293 (WeSpeaker), CAM++ and ERes2NetV2 (3D-Speaker) and
TitaNet-L (NVIDIA) were no better in this trial. CAM++, the only one of them that was also
tried with strangers and singers, took these for somebody more often.

## Setup

```sh
uv venv .venv-voice
uv pip install --python .venv-voice/bin/python -r tools/dev/voice-requirements.txt
.venv-voice/bin/python tools/diagnostics/loopy_voice.py fetch
```

Set up [speaker tracking](speech-diarization.md) and switch it on (`--diarization on`). Then put
people into the gallery with `tools/dev/voices.py`. Keep recordings and the gallery outside Git.
`voices.py remove` takes somebody out for good, and a gallery with nobody in it is deleted.

## Model and stream contract

Official [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM)
ONNX weights (CC BY 4.0), revision `f0c48c298fd835726c27956a5d617bad7115627e`,
26.53 MB, SHA256 `7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068`.
The worker verifies the hash and uses two ONNX CPU threads. It consumes 16 kHz
mono PCM16, computes 80-bin Kaldi features (25 ms Hamming, 10 ms shift, temporal
mean normalization), and returns normalized 256-dimensional speaker embeddings.
It has no microphone or SDK handle. Audio and embeddings stay on this machine;
configured HUD/text output can include the matched name upstream.

The diarizer supplies the clock and the intervals. Sound stays 12 s in memory. Timeout or failure of
the worker leaves anonymous voices. A similarity is no probability, and a name lets nobody in anywhere.
