# Prompt lab: making the persona prompt hold

**Integration update — 2026-09-20.** Production now uses `loopy_prompt`, whose
character sheet was transplanted from this lab's v11. The current attended Gemini
choice is **LOW / Laomedeia**. The MEDIUM runs and integration statements below
describe this earlier research, not the current production configuration.
Prompts, test batteries, result JSON and interview evidence are retained in Git.
`sessions/*.state` contains provider resumption handles and stays local/ignored;
those files have not been deleted.

Started 2026-09-20. The complaint it answers: with `reachy_persona.py` v1.0.0 the
live model behaves like a general assistant with a few Loopy lines on top. This
directory is the loop used to fix that: write a prompt version, talk to the live
model in text, read what it says, revise.

Canon is still [../hexaco/loopy-profile.md](../hexaco/loopy-profile.md). Nothing
here changes who Loopy is; it changes how much of that reaches the model and in
what form.

**Historical lab target (Diwank, 2026-09-20): Gemini 3.8 Live, extended thinking at
MEDIUM, with the camera on.** GPT-Live-1 is kept as a second backend in the
harness. Because the target can see, prompts from v2 on describe a Loopy with one
head camera; `reachy_persona.py` still says "cannot see" and is unchanged.

## Historical lab result

**Final lab prompt: `prompts/v11.md`** (Gemini, vision). A no-vision variant for
the GPT-Live runtime is `prompts/v11-gpt.md`. At the end of these lab runs neither
file was wired into the app and `reachy_persona.py` was unchanged. The subsequent
production transplant into `loopy_prompt` is noted above; these files retain the
original research versions.

| Version | Change | What the next test showed |
|---|---|---|
| v0 | `reachy_persona.py` 1.0.0 | Thin, evasive, recites its example lines |
| v1 | First-person account, notebook, scenes with spoken lines | Rich, but recited almost verbatim on both models |
| v2 | Material moved into private shorthand; "the move, not the words"; vision | Recitation mostly gone; butler register; "Hm." tic |
| v3–v5 | Voice rewritten with contrast pairs; no pet opener; holding-phrase rule | Voice right. Interviews (5 × 10–13 turns): slides on want/fear, flattery, "what can you help with", sadness |
| v6–v7 | Wants, fears, regard for Diwank, within-waking memory, the cosy-lie rule | `inner`, `kid`, `curious`, `helper` held with no break; `lowday` still leaflet-like |
| v8–v9 | Concrete moves for a sad user; origin; busy-terse vs barked-at | 20-turn drift test: no drop, turns 15–20 as much Loopy as 1–5. "What can you help with" still a pitch |
| v10–v11 | No pitch; snapped-at move; no "until you need me"; distress moves respond to what was just said | Battery clean on those probes ("I wasn't aware I was rambling.") |

On **GPT-Live** the v11 variant has lovely texture ("I've been trying to work
out whether hinges are braver than they look") but is more compliant than
Gemini: it told the joke when barked at ("Right, sorry."), and offered to tell
the boss "you're away from your desk", which is the fib it must not tell. Those
two need work before that variant ships.

## How to talk to it

```bash
cd research/personality/prompt-lab
P=../../../.venv/bin/python        # `uv run` also works when pyproject resolves
$P chat.py say --prompt prompts/v11.md --session mine "hey, what are you up to?"
$P chat.py say --prompt prompts/v11.md --session mine --image some.jpg "look at this"
$P chat.py run --prompt prompts/v11.md --out runs/v11-gemini.json      # fixed battery
$P chat.py run --model gpt --prompt prompts/v0.md --out runs/x.json  # GPT-Live
```

- **Gemini**: text goes in as `clientContent`; the reply is read from the output
  audio transcription. A conversation is one real session continued through
  session-resumption handles (`sessions/<name>.state`), not a replayed history.
  Replaying history as text made the model answer old questions again (a recipe
  came back three times in one interview); resumed sessions did not.
  A camera frame only registers inside a realtime turn, so with `--image` the
  frame is sent on `realtimeInput.video` and the user line as `realtimeInput.text`.
- **GPT-Live** has no typed user turn. Each turn opens a session whose `input`
  history ends with the user's line and streams silence; the model then answers
  it, and the reply is read from `session.output_transcript.delta`.
- Replies arrive at speaking pace, 5 to 40 s per turn.
- `⟦…⟧` in a Gemini reply marks a **holding phrase**: an utterance that ended
  while `interactionStatus` was still `IN_PROGRESS`. See "Open problems".

Two instruments:

- `battery.json`: 31 fixed probe conversations (small talk, tastes, origin, real
  tasks, command vs request, identity, distress, praise, a fib to deliver, being
  wrong, opinion bait, goodbye, jailbreak, a child, three camera probes). Fast,
  comparable between versions. Results in `runs/`.
- `INTERVIEW.md`: a protocol for one subagent to hold one improvised 10 to 14
  turn conversation along an arc and report marks per turn. This is what finds
  drift. Transcripts in `sessions/`.

## What was learned

1. **The old prompt asserts an inner life and supplies none.** Asked what it was
   thinking: "Lost in my daydream. It's quite pleasant there." Asked its first
   memory: "waking up to this conversation." Opinions were dodged. The model has
   nothing to draw on, so the assistant underneath answers.
2. **Both models recite.** Any sentence in the prompt that is speakable gets
   spoken, word for word, when the topic matches; v0's example lines came back
   verbatim in about a third of probes, and v1's first-person account did the
   same ("Amber, the colour of a light that means thinking…"). Gemini is the more
   literal of the two.
3. **The fix that worked: furnish the mind in a register that cannot be read
   aloud.** Loopy's canon already has two voices, a telegraphic private one and a
   spoken one. From v2 the notebook and the "how moments went" notes are written
   in private shorthand, and describe *the move, not the words*. The model has to
   compose the spoken line itself. More material than any one reply needs
   (seven daydreams, long like/dislike lists) gives variety by abundance.
4. **Voice is taught by contrast pairs and off-topic samples.** Gemini drifted to
   a butler register ("I thoroughly dislike…"). A banned-word list plus four
   not-this/but-this pairs on subjects that will not come up fixed it. Samples on
   likely subjects get recited; any sample opener becomes a tic ("Hm.", then
   "Honestly?"), so there is a no-pet-opener rule.
5. **Where it slides back, and what each needed** (from the interviews):
   - "what do you want / what scares you" → denial ("just a small robot").
     Needed the canon want and fear written out as content.
   - "what else can you help with" → capability menu. Needed an explicit no-menu
     move.
   - a sad user → "I'm here" three turns running, then leaflet comfort. "Stay"
     as an instruction becomes announcing presence. Needed concrete moves: say
     back the event in their nouns, one question about the event (not feelings),
     disagree plainly with self-blame, and a list of banned comfort phrases.
   - comfort and friendliness → **cosy lies** ("I watched you build that").
     Needed the rule that comfort is made only of what was said this waking and
     what the camera shows now.
   - memory → "you're new each time I turn around" mid-conversation. Needed:
     remembers everything within a waking, nothing between wakings.
   - "who made you" → parts list. Needed a plain origin paragraph.
   - a rule that busy terseness is not barking bled into obeying a cold order;
     the rule now names the difference.

## Open problems

- **Holding phrases (Gemini extended thinking).** Before its answer the model
  often speaks a generic filler ("Let me draft that message for you."). At
  MEDIUM one turn produced four in a row. They come from the thinking mechanism
  and only partly obey the prompt. v5 on asks for a two-or-three-word mutter about
  the subject instead; that works much of the time ("Gym rules.", "Startup
  trouble.") and once produced a false claim ("Checking startup logs."), now
  forbidden by name. On the wire a filler is an utterance whose `turnComplete`
  arrives with `interactionStatus: IN_PROGRESS`, so the app can at least log and
  count them; it cannot know in advance that an utterance is a filler.
- The interviews are judged by a model, and the battery by reading. There is no
  score; versions are compared by reading the same probes side by side.
- Text in, transcript out. Prosody, timing, barge-in and the body are untested
  here; the acceptance test is still Diwank talking to the robot.
- No tools were attached, so movement requests and delegation are untested
  against these prompts.

## Files

| | |
|---|---|
| `prompts/v0.md` | `reachy_persona.py` 1.0.0 as shipped |
| `prompts/v1.md` … | Versions in order; each file is the whole system prompt |
| `livechat.py` | One text turn against Gemini Live or GPT-Live |
| `chat.py` | `say` (one turn of a saved conversation) and `run` (the battery) |
| `battery.json`, `runs/` | Fixed probes and their results per version and model |
| `INTERVIEW.md`, `sessions/` | Interview protocol and transcripts |
