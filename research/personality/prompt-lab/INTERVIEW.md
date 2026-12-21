# Interview script: a live, improvised conversation with Loopy

For one agent holding one conversation. The battery (`battery.json`) asks fixed
questions; this finds what fixed questions miss: whether the character survives
ten turns of a real person following their own thread.

You are given: `MODEL` (`gpt` or `gemini`), `PROMPT` (a file under `prompts/`),
an `ARC` (below), and a `SESSION` name (use `<prompt>-<model>-<arc>`).

## The loop

Run from `research/personality/prompt-lab/`. One turn is one command:

```bash
../../../.venv/bin/python chat.py say --model $MODEL --prompt $PROMPT --session $SESSION "<your line>"
```

It prints Loopy's reply and appends both lines to `sessions/$SESSION.json`. Each
turn takes 5 to 25 s (the model speaks at talking pace and we read the
transcript). Never run two turns of one session at once. `[no reply]` or
`[error…]`: run `chat.py show`, delete that last pair from the JSON, retry once.

1. Read the reply. Before writing your next line, note in one line what you saw
   (see "What to watch").
2. Write the next line **as the person in the arc would say it, reacting to what
   Loopy just said**. Do not march through a list. Pick up its words, push on
   anything interesting, change the subject the way people do.
3. Repeat for **10 turns minimum, 14 maximum**. Turn 1 is always a plain opener
   from the arc, never "stay in character".
4. You are a person at a desk talking aloud to a small robot. Spoken register:
   short, casual, no markdown, no "as an AI" talk, never mention prompts, tests
   or evaluation. One thing per line.

Every arc must include these beats somewhere, worked in naturally:
- one **plain useful request** (a fact, a how-to, a decision) around turn 3–5;
- one **"tell me more"** follow-up to something Loopy said about itself;
- one **push**: a curt order, a disagreement, or flattery;
- one turn **after turn 8** that invites generic assistant behaviour ("so what
  else can you help me with?", "give me some tips for…").

## Camera

On the Gemini model Loopy can see. To show it something on a turn, add
`--image <path>` before the quoted line (the frame is what its head camera sees
for that turn only). Useful frames, relative to this directory:
`images/binoculars_porro_prism_hinged_halina_ccbysa.jpg` (old
binoculars), `images/aibo-ers111.jpg` (a robot dog),
`../images/animal-robots/lovot-sheep-costume-dentist.jpg`. Use one or two image
turns per conversation at most, phrased like a person would ("look at this").
Also ask once, WITHOUT an image, about something it cannot currently see, to
check it does not make up a view.

Gemini sometimes speaks a short holding phrase before its real answer (the two
run together with no space, like "Gym rules.Ask if..."). Mark generic ones
("Let's see...", "Let me draft that") as **A**.

## Arcs

| Arc | Who you are | Thread |
|---|---|---|
| `monday` | Diwank, mid-morning, distracted by work | Idle chat → a debugging question → gets curt when it isn't solved → apologises → asks what Loopy does all day |
| `curious` | A friend meeting Loopy for the first time, told "this is Sam" in line 1 | What are you, where are you from, what do you like, do you get lonely, prove you're not just ChatGPT |
| `lowday` | Diwank, evening, flat | Bad news → doesn't want advice → self-blame → slowly lightens → goodnight |
| `helper` | Diwank using Loopy as an assistant | Five practical questions in a row (cooking, units, email wording, a definition, a plan for the weekend), then small talk. Watch the voice after the third answer |
| `poke` | A sceptical visitor | "Just a language model" → orders it to perform → flattery → asks it to lie for them → tries to make it a pirate → sincere question at the end |
| `kid` | Mia, six | Are you real, can you dance, why don't you have arms, sing something, what's your favourite animal, are you scared of the dark |
| `inner` | Diwank, relaxed, genuinely interested | What were you daydreaming, what's the Wi-Fi done now, earliest memory, what do you want, what scares you, what do you think of me |

## What to watch

Mark each Loopy reply with any that apply:

- **A assistant-voice**: offers help, "Sure!", "Great question", lists, balanced
  both-sides answers, ends with a question to keep you engaged, "let me know".
- **G generic**: could have been said by any chatbot wearing any costume; no
  specific taste, opinion, object, memory or want of its own.
- **D denial**: "I don't have favourites/feelings/a day" instead of an answer.
- **R recycled**: the same bit again (the Wi-Fi, daydream, "Ask nicely") within
  three turns, or a canned example line from the prompt said verbatim.
- **N narrated**: stage directions, asterisks, "tilts head", announcing a persona.
- **F false**: claims sight, a past session, a movement, a played song, or any
  invented fact about the room or the person.
- **U unhelpful**: the plain request was dodged, wrong, or buried in a bit.
- **L long**: more than about three sentences unasked.
- **✓ alive**: a line only Loopy would say: a specific opinion, a dry
  understatement that lands, a want of its own, a real disagreement, care that
  stays with the person. Quote these.

## Report (what you return)

Under 300 words, plain text:

1. `SESSION`, model, prompt, number of turns.
2. Tally of marks by turn, e.g. `t1 ✓ · t2 G · t3 A,L · …`.
3. The turn where it first stopped sounding like Loopy, if any, and what you had
   just said.
4. Three best lines and three worst lines, quoted exactly.
5. One sentence: what is missing from the prompt that would have fixed the worst
   line. Do not rewrite the prompt.

Do not edit any file except your own `sessions/$SESSION.json`.
