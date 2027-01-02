# Gemini Live 1 as a second voice for Play

**GPT-Live 1.2 with Marin stays the default of Play.** Google's Gemini Live 1 with its
ready-made voice Kore can be [chosen](../../docs/operation.md#a-second-voice-for-play-from-google)
instead. In December 2026 we compared the two in the simulator. Gemini moved sooner
and cost less. It lost more of what it should have known or kept.

## What was compared, and how

The whole app ran with either voice: the same judgment, streaming body and single writer, with
the motors, the room, the camera, the microphone and the loudspeaker pretended. Visitors, their homes, the book
and the photos were made up, and a speech model spoke the lines. **No person took
part, and no robot.** GPT-Live had a voice other than Marin, so nothing here is about how
Marin sounds.

- 18 sets of conversations, 123 conversations for each voice, 738 lines of visitors for each
- each pair had exactly the same script, with one complete run on each side
- a second model wrote down what the loudspeaker played, and that counted, not the model's own captions
- a movement counted only if the pose changed as it should

The client was still being changed between the sets. So this compares two ways of
building Loopy over some days, and it qualifies no single version.

## Results

| All 123 conversations | GPT-Live 1.2 | Gemini Live 1 |
| --- | ---: | ---: |
| First sound after a line, median | 2.80 s | 2.84 s |
| Simple wishes that started the right movement | 128 of 147 | 127 of 147 |
| And were seen in the pose | 116 of 147 | 117 of 147 |
| Stops in time | 17 of 17 | 17 of 17 |
| Movements that began again after a stop | 0 | 0 |
| Lines whose answer had the word it needed | 24 of 30 | 26 of 30 |
| Minutes | 162 | 151 |
| Cost for a minute, estimated | 8.3 cents | 5.2 cents |

Line by line, wherever there was something to measure with both. The ranges come from drawing whole conversations again, 5,000 times:

| | Lines with both | Gemini was earlier | Median difference |
| --- | ---: | ---: | ---: |
| First sound | 371 | 155 | 0.05 s later (0.01 to 0.10) |
| Measured movement | 98 | 81 | 0.82 s earlier (0.56 to 1.16) |
| Answer with the word it needed | 20 | 6 | 0.56 s later (0.03 to 0.91) |

The ranges say how much these scripts vary among themselves. A first sound can be a filler.

Smaller sets, read and scored by what was heard:

| | GPT-Live 1.2 | Gemini Live 1 |
| --- | ---: | ---: |
| Who did what in a story, 11 stories | 10 | 9 |
| The same after a correction | 8 | 8 |
| Who has which part in a game, 3 games, before and after a swap | 2, then 3 | 2, then 3 |
| Who has the nickname, 4 conversations | 4 | 4 |
| The score of a game, 4 conversations | 4 | 3 |
| A thing from another day, 4 conversations | 4 | 2 |
| Looked up the real town after a game about travel, 4 | 4 | 3 |
| Saved a correction of the town, 3 | 3 | 1 |
| Answered when spoken to in company, 20 | 19 | 20 |
| Took a turn that was offered, 4 | 4 | 3 |
| Kept quiet when asked, 3 | 3 | 3 |
| Spoke when people spoke with each other, 76 lines | 3 | 0 |
| Moved without being asked there | 2 | 0 |

These are counts of a few cases. Several were repeated while the client changed.

## What went wrong with Gemini

- **A fact was right in the model's caption and never heard.** The app holds an answer back while it looks
  into the book, and then asks for a new one. Sometimes the new one left the fact out.
- **It said the right town and left the old one on the map.** In all those cases it understood the
  correction and called no function. Three versions of the client did that in two of three corrections. Two earlier ones
  had saved all three.
- **It gave the credit to the wrong person** in stories where the app's quiet note had it right. Why
  is open.
- **It can be harsh.** To somebody disappointed about something they had made it once
  suggested throwing it away. With the same cards it had been kind before.
- **A real wish for a turn was refused beside a television**, because two voices came from one place. The
  same check kept it from searching for something that nobody had asked it for.
- **Questions about another person** were not turned down reliably by the model. So the app
  decides that itself and plays a recorded sentence. Those recordings are
  [not supplied](../../assets/sound/README.md#kores-short-replies). Without them the
  model is told how to turn it down. **That way was never tried with the real model**, only in tests with a stand-in.
- **It took its own side for the visitor's** when it said where a thing is. It stopped that once the result of the
  search said "on my right".
- Two of 5,342 recorded turns broke off.

GPT-Live had misses of its own in the same scripts. It spoke three times while people spoke with each other,
moved twice without being asked there, got three of eleven corrected stories wrong, and once said that it couldn't tell
the town just before it named it.

## Why GPT-Live stays the choice

Loopy stands among people who also talk with each other. OpenAI made [a comparison](https://openai.com/index/introducing-gpt-live-1-2/) with side
conversations and background speech in it. There 94 % of them went well with GPT-Live 1.2 and 38 % with Gemini Live 1, though OpenAI judged its own model. Artificial Analysis, [who measured both](https://artificialanalysis.ai/speech-to-speech),
had Gemini far ahead in the time to a first sound when we looked on 30 December 2026, and GPT-Live ahead in tasks with tools and in going on through a listener's "yeah". GPT-Live also takes
[quiet facts from the app](https://developers.openai.com/api/docs/guides/live-conversations) in the middle of a talk, such as what the motors really did, and for Gemini Live 1 we found no documented way to do that. None of these tests has a body in it.

## A picture in an answer

Gemini sees a photo of her album reliably only if it comes inside the answer of the function that looked
it up. That worked in 16 of 16 tries. Shown as a camera picture while the model waited for the function it
worked in 0 of 16. So the app sends the album that way.

## What it costs

At the [list prices](https://aistudio.google.com/docs/models/gemini-live-1#pricing) of December 2026, for
a million tokens: 75 cents for text in, 3 dollars for sound in, 1 dollar for pictures in, 12 dollars for
sound out and 4.50 for text and thoughts out. What is read again from the cache costs a twentieth.
That gave 5.2 cents a minute above, and nothing for a helper, because there is none. The whole study cost about 159 dollars by our own ledger.

## What is still open

Nobody has spoken with it. There has been no run on a Mac with real devices or on a robot, none
with a real memory, and no person has judged the two voices.

## Do it again

See [Compare two voices](../../docs/development.md#compare-two-voices). The scripts are in
`tools/dev/talk/*.talk`. Some lines in them have been changed since, so expect other numbers.
