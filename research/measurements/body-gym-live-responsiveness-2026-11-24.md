# Gemini Live response timing with the Gemma body

We compared standard Gemini 3.8 Live with Extended Thinking at LOW in the Mac simulator. On the eight matched recordings with a reply from both models, each was quicker to speak four times. Standard sent its two correct body instructions in 1.24 and 1.98 seconds. Extended sent four correct instructions in 7.03–8.24 seconds. The small trial favors keeping speech-timed reactions in System 1 and keeping both Live options available for deliberate instructions. Google describes standard Live as using interleaved reasoning and Extended Thinking as supporting configurable background reasoning. [Google's model comparison](https://aistudio.google.com/docs/live-api/capabilities#model-comparison)

| Measurement | Standard | Extended LOW |
| --- | ---: | ---: |
| Scheduled recordings | 10 | 10 |
| Recordings with voiced input and an audible reply | 8 | 10 |
| Median time to provider audio after the speaker finished, on eight matched recordings | 2.10 s | 1.90 s |
| Median time to simulator speaker audio after the speaker finished, same pairs | 2.12 s | 1.93 s |
| Replies that began while the recorded speaker was still talking | 2/8 | 0/10 |
| Explicit requests reaching the provider | 5 | 6 |
| Explicit requests with a body call preserving the requested movement, count or hold | 2/5 | 4/6 |
| Of those correct calls, plans the local writer admitted within the recorded turn | 2/2 | 3/4 |

One standard session had no voiced input on the wire for its last two scheduled recordings. The cause is undetermined. For split utterances we scored the first audible packet following the final voiced input packet, keeping earlier interjections as a separate measure. The median paired difference in speaker timing was under 1 ms. There was considerable variation, including a 9.04-second response from Extended. Windowing stops at the next input or 15 seconds from the start of the recording. Body admission means the writer accepted the simulated plan. Independent System 1 reactions can also occur during a turn. [Per-turn audio, transcripts and tool arguments](/home/diwank/loopy-data/experiments/loopy-live-responsiveness-v46/results.json)

Standard turned one requested tilt into a turn, sent a stillness instruction during a double-nod turn, and omitted the hold from a later right tilt. Extended handed off all three tilts correctly and one of the three double nods. One missed nod was transcribed as “not twice”. On its successful nod in the first session, Extended started speaking after 1.74 seconds, sent the tool after 7.32 seconds, and the writer admitted its plan after 9.09 seconds. [Raw standard session](/home/diwank/loopy-data/experiments/loopy-live-responsiveness-v46/standard-1/wire.jsonl) · [Raw extended session](/home/diwank/loopy-data/experiments/loopy-live-responsiveness-v46/extended-1/wire.jsonl)

Each variant received the same four synthesized WAVs in forward and reverse order in separate conversations. A third conversation per model repeated just the nod and tilt. All six sessions used the real Gemini API, Loopy's production persona, one generated library room, file-based audio, 600 ms end-of-speech silence, identical speaker settings, native history, and coordination off. The local E4B policy was `trial-v45-prefix-priority` with its HUD and 4 fps camera. The cloud video limit was 1 fps, reduced to 0.5 fps during speech. The physical robot stayed tucked. To use standard, add `--live-model gemini-3.8-live` to the usual simulator command. [Audio fixtures and hashes](/home/diwank/loopy-data/experiments/loopy-live-responsiveness-v46/fixtures.json) · [Experiment scripts and traces](/home/diwank/loopy-data/experiments/loopy-live-responsiveness-v46) · [Simulator options](../../docs/operation.md)
