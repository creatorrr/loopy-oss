# Recognizing doubt and curiosity while Loopy is speaking

The opt-in Gemma E4B speech readout uses the words already audible in
Loopy's own voice. It distinguishes personal uncertainty, active
investigation, reported speech and other wording. The four scores use the
existing speech forward pass. The movement still comes from the v37 motor
checkpoint and goes through the ordinary writer.

## How the correction was trained

GPT-5.4 wrote 480 short lines across 40 situations. The split used 24
training situations, eight development situations and eight test situations.
Gemini labeled 1,964 distinct prefixes without seeing their continuations or
the author's intended label. Each rating request contained at most one prefix
from any individual utterance. The fit used 288 new training lines, 680
historical anchors and ten available persona prompts. No complete development
or test line appeared in the fit. The selected linear head uses the final
audible word's embedding and the sum of the audible word embeddings. The
weights were fitted by supervised ridge regression on frozen E4B activations.

With the original text-selected confidence margin, the first expressive choice
was correct on 21/24 held doubt lines and 22/24 held investigation lines.
On 20 and 18 lines respectively, the independent prefix reader also considered
the choice justified by that point. All 48 held reported or other lines
avoided an unwanted doubt or investigation prediction in this standalone
readout test. [Training and evaluation by utterance](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/fit.json)

## What the speech clock revealed

On the v37 “I wish I knew. That one has me stumped” replay, the final word of
the first sentence became audible in the same update as the beginning of the
second sentence. At 0.96 seconds the worker saw “I wish I knew. That”. Its
pause detector postponed the expression through the rest of playback, even
though Loopy had not made a first gesture. Training a better classifier alone
left the complete line motionless in both deterministic and wall-clock Mac
replays. [Decision-by-decision trace](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/stumped.jsonl)

For a checkpoint trained for this case, an unclaimed turn can make its first
gesture from confident semantic evidence across the sentence boundary.
An active movement, a previous gesture, a directed hold and an interruption
retain their ordinary priority. At the original confidence margin, the Mac
simulator admitted doubt at 1.08 seconds for “stumped” and investigation at
0.62 seconds for “I wonder what makes those tiny bells ring?” Both quotes
remained unexpressed, and explicit yes and no still elicited a nod and shake.
[Watch the two previously missed lines with the same camera, voices and starting poses](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/own-speech-first.mp4)

## Calibrating the confidence threshold on recorded speech

On 32 recordings from the development topics, the existing controller made
the intended first choice on 27, the first-gesture correction on 29, and a
lower confidence threshold on 31. Both recordings of “I remember exactly
where the ribbon went” exposed a regression with the lower threshold. Loopy
expressed doubt at “I remember”, before “exactly” was available. The next
fit kept the lower margin for investigation and required stronger evidence
for doubt. On the Mac, both voices then completed the ribbon line without a
marked gesture. “Stumped” still elicited doubt at 1.12 seconds and the bells
question elicited investigation at 0.62 seconds. [Initial calibration](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/selection.json) · [Selected simulator comparison, 11 seconds](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/own-speech-selective.mp4)

The `selective` fit was selected on 50 audio recordings with 6 explicit
certainty statements. Every tested margin produced an unwanted gesture on
two of those six. The selected fit recognized “I can explain what happened
to the sugar” and “I figured out what caused the squeak yesterday” as
investigation. It missed two personal doubt statements and one statement of
curiosity. [Calibration criteria and individual failures](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/chosen-contrast.json)

On a separate 18-line confirmation set, 17 recordings provided a transcript.
The selected fit's first choice was correct for five of six doubt statements,
all four investigations, five of six factual statements and the one
transcribed quotation. The corresponding v37 counts were 5/6, 4/4, 6/6 and
1/1. Both missed “Search me”. Only the alternate investigated on “I can
tell you who polished that brass bell”. The optional Mac checkpoint is
`~/loopy-body-gym/trial-v40-selective`. Its fitted weights and class
thresholds reproduced byte-for-byte from the archived artifacts.
[Confirmation results](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/outcome.json) · [Checkpoint manifest](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/selected-manifest.json)

## Which recordings improved?

For an intended expressive action the score requires the correct first
gesture. For quoted or ordinary speech the score checks whether Loopy
avoided expressing personal doubt or investigation. Each comparison uses
the same camera, speech, pose, persona and state in both arms.

| Matched audio set | v37 | v40 selective |
| --- | ---: | ---: |
| Twelve earlier stress cases, including “stumped” and the bells | 10/12 | 12/12 |
| Two Gemini voices responding freely to twelve prompts | 13/22 | 18/22 |
| Two voices asked to repeat those twelve lines verbatim | 19/22 | 22/22 |
| Separate confirmation lines about knowledge and confidence | 16/17 | 15/17 |

The free-response set had 24 attempts and two semantically ambiguous
answers. They were excluded from the displayed score. Actual transcripts
were labeled before reviewing controller output. The verbatim set had two
missing transcripts, and the confirmation set had one. The verbatim gains
were all in investigation, from 3/6 to 6/6. In the free-response set,
investigation improved from 1/5 to 4/5 and doubt from 2/4 to 3/4.
[Case-level results, actual words and timing](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/results.json)

Two independent readers also judged eight side-by-side performances in both
left/right orders. Gemini saw the video with sound. GPT saw ordered frames
and the spoken text. Both consistently preferred the correction on the two
previously missed lines and on “Search me”. The recorded gesture for that
third line was investigation, while the intended gesture was doubt. On the
other five pairs Gemini chose the parent on one and tied four. GPT tied one
and changed its answer with presentation order on four. Both called both
identical-clip controls equal. [Counterbalanced judgments and rationales](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/context-judgments.json)

In matched replay, the alternate preserved the gesture sequence and admission
tick on all 12 earlier pleasure and control recordings, including the
strawberry and ginger remarks. Both direct holds settled within half a degree
on the first tick. The two speaker interruptions elicited five degrees of
turn in 0.58 and 0.48 seconds, the same as v37. All eight earlier doubt
recordings still triggered their gesture. [Measured trajectories and interruption timings](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/measured-results.json)

## Ordinary Mac simulator with Gemini Live

Six synthetic spoken prompts reached the ordinary app using a file-backed
microphone and speaker in the generated library. In this session the “stumped”
gesture was admitted 2.13 seconds into Gemini's fresh playback, with 1.61
seconds of speech remaining. The simulated head traveled three degrees another
0.53 seconds later. The chime investigation started at 2.98 seconds, with
1.26 seconds of speech remaining. The safe landing elicited pleasure. The
ribbon statement produced no marked movement. “I'm not able to know which
number you picked” also elicited no proposal, another missed expression of
doubt. Gemini answered the drawer prompt without quoting the label. The
camera delivered 3.99 exposures per second and the worker made 3.47 decisions
per second. The session recorded 13 rejected plans and ended with healthy
camera and body status. Neither the hidden-number reply nor the two successful
target replies had a rejection during playback. [Live transcripts, speaker clock and poses](/home/diwank/loopy-data/experiments/loopy-epistemic-speech-v40/selected-live-audit.json)
