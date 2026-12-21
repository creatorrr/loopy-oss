# Does the same doubt look different under different personality prompts?

Six Mac simulator replays use the same recorded Gemini utterance, initial pose and camera. Four prompts are independent character paraphrases and two are the canonical shy-companion and outgoing-explorer prompts. The initial prompt can already affect idle motion before speech begins. All six admitted the speech gesture 680 ms into the simulated audio timeline. [Watch the six synchronized performances with sound](/home/diwank/loopy-data/experiments/loopy-uncertainty-personalities-v8/blend/one-voice-six-personalities.mp4)

Two candidate performance libraries use the same frozen Gemma E4B, partial-word classifier, timing models and motor writer as the existing uncertainty checkpoint. Both were built from simulated demonstrations. The first gives ten personalities their own sequences. The second preserves the first two beats of the previous gesture more closely and lets personality affect the timing and ending. It adds 570 verified first-utterance demonstrations and reuses the earlier library for subsequent speech clauses. Relative to the previous checkpoint, only the performance library file differs. The separate SFT experiment updates Gemma weights.

## Blinded comparisons

Gemini saw silent video with shuffled positions and no identifying labels. For the emotion task, it selected among eight possible meanings. For the style task it selected which robot better conveyed a specified attitude, with the option to call a tie. The motion-size control equalized each pair's peak excursions in roll, pitch, the antennas and height for rendering only. Claude Fable 5.2 suggested a crossed amplitude control. This test uses the narrower equalized version.

| Trial | Previous controller on same panel | Personality candidate |
|---|---:|---:|
| First design, movements read as doubt | 45/60 | 16/60 |
| First design, correct personality in a pair | 10/30 | 19/30 |
| Revised design, movements read as doubt on fresh starts | 21/60 | 31/60 |
| Revised design, correct personality in a pair | 10/30 | 14/30 |
| Revised design, correct personality with excursions equalized | — | 14/30 |

Each panel used six starting poses crossed with ten personalities. They produced 42 and 40 distinct reference movements and 60 distinct candidate movements per panel. Raw scores should be compared within a panel. On five intentionally identical pairs, the judge correctly answered tie three times on the first panel and twice on the second. This limits its value as a scalar reward for personality. GPT-5.4 independently picked the intended personality on 8/12 native frame comparisons for each candidate, using three distinct pairs presented in both orders and both question directions. On the six native speech performances, its separate emotion read called five previous motions doubtful, two from the first candidate, and three from the revision. Human recognition of these gestures remains open.

## Motion and control checks

On ten new poses crossed with ten personalities and two arousal values, the revised controller completed 200/200 clean simulated retreats. The previous controller completed 199/200. Across another 14 poses used during the redesign, the corresponding counts were 260/280 and 261/280. The first design had 16 slew rejections during multi-clause improvised replies. Preserving the existing transition demonstrations for subsequent clauses removed those rejections. The revised controller passed the same 89, 86, 89 and 96 single-sentence objectives on four panels of 96. Both clauses passed on 39/44 aligned scripted replies and 35/48 improvised replies scored against the actual words. Its 480 replays had zero stale or rejected decisions.

In the separate native trial, the toddler prompt produced five rejected pre-speech idle proposals on every checkpoint, including the previous one. Instrumenting the revised checkpoint identified the app's clearance check at ticks 0, 12, 24, 36 and 48. Speech starts at tick 50. The other five prompts had zero rejections. There was no physical robot trial. The revised checkpoint is an optional simulator experiment. [Previous uncertainty checkpoint](body-gym-uncertainty-motion-2026-11-23.md)
