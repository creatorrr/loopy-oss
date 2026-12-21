# Attended microphone direction calibration — 2026-10-11

The user stood approximately one metre from Loopy at front, left 45 degrees,
right 45 degrees and rear positions. Positions were estimated, not surveyed.
Hardware identity `configure-your-reachy` was verified before capture. Loopy remained
asleep; measured head yaw stayed about -2.08 degrees and torso yaw +0.18 degrees.
No motor writes, audio parameter changes or configuration changes were made.

Raw timestamped direction/speech flags and start/end measured poses, capture
script and SHA-256 manifest are saved outside Git at
`~/loopy-data/calibration/20261011-doa/`. Polling used the read-only daemon
`/api/state/doa` endpoint. Repeated values can be correlated; counts below are
observations, not independent acoustic trials.

| Position | Poll attempts | Read errors | Speech-positive samples | Median bearing |
| --- | ---: | ---: | ---: | ---: |
| Front | 68 | 2 | 13 | +2 degrees |
| Left about 45 degrees | 110 | 3 | 8 | +39 degrees |
| Left repeat, continuous speech | 134 | 3 | 17 | +3 degrees |
| Right about 45 degrees | 125 | 0 | 31 | -38 degrees |
| Rear | 187 | 1 | 22 | -5.5 degrees |
| Left louder, interrupted | 148 | 6 | 14 | +2 degrees |
| Left louder, solo repeat | 100 | 0 | 38 | +26 degrees |

The side captures contain clusters near +41 and -41 degrees, but also readings
near center. The user confirmed continuous speech during the left repeat and
reported a somewhat loud desktop CPU fan, which could not be moved far.
Its contribution is not established; louder repeats kept it in place.

The first louder repeat was interrupted by a second voice on Loopy's right,
reported about 20 seconds into speaking. Exclude the whole run from offset
fitting: that relative time is not synchronized precisely with capture time.
The user then confirmed that the other speaker was quiet and repeated the
left position. This used a reused HTTP connection at 2 Hz instead of opening
a new connection on each nominal 10 Hz poll. All 100 reads succeeded, with
38 speech-positive observations. Those still alternated between a left
cluster around +26 to +31 degrees and center around 0 to +3 degrees. Polling,
vocal volume and approximate physical position differed, so do not attribute
the improved read success or increased sample count solely to louder speech.
No constant correction is supported by these mixed clusters. No calibration
was enabled and no motor movement was commanded.

The rear capture maps near the front. This agrees with the pinned SDK's
`media/audio_doa.py` documentation: pi/2 represents **front/back**, and the
advanced-media guide describes a linear array. Do not display this reading as
an unambiguous front or rear source, or attribute it to a visible person.

Calibration is **not accepted**. Left/right sign is supported, but a fixed
offset cannot explain intermittent center readings. No moving-head reference
check, camera timing calibration or optical calibration has been completed.
The current single `HudCalibration.accepted` flag also enables camera alignment;
audio-only acceptance must not certify that unrelated calibration. Before
enabling sound in the video/Pi view, represent front/back ambiguity and keep
audio acceptance separate from camera timing/geometry acceptance.
