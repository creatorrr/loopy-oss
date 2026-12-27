# Standing goal: Loopy keeps getting more expressive, and never quietly less

A change that improves a score but makes Loopy harder to read is a regression.

Expressive means that someone watching with the sound on and the labels hidden can tell what Loopy noticed, how it feels about it, and that it is Loopy and not any robot.

## Where it can be lost

| Stage | Question | Measured by |
|---|---|---|
| Rules | Do the answers differ with who Loopy is, how it feels and what went before? | `expressive rules` |
| Understanding | Does Loopy know what is happening? | `understood` in `compare`, and `train_context` for a reader |
| Network | How much of the rules' choice would survive in a copy, and does it start in time? | `expressive network`. The design no longer needs a copy, see DESIGN.md |
| Company | Does the body go along with the person it is with? | `tilt followed` and `nod followed` in `compare`, over the visit scenes |
| Movement | Can gesture, mood, size and speed be read back from the measured pose? | `expressive movement` |
| Viewer | Does a blind viewer read the intended feeling and prefer the new version? | `jury`, then the owner |

`expressivity.json` holds every recorded score. A run compares itself with the best so far, prints `WORSE` when the loss is larger than the allowance in `expressive.WATCH`, a share of that best score, and exits with an error.

## Comparing versions

Watch the same scene with both controllers, with labels hidden and order randomized. Include identical pairs to check whether the reviewer can call a tie. Record a failure case before changing a rule, and compare on fresh scenes afterward. A preference between clips is evidence about their readability. The reaction rules remain hand-written.

## Limits of the scores

- The movement score is a machine reader. It is an upper bound on what a person sees.
- The network score asks how faithfully it copies the rules. Faithful copies of dull rules score well, so read it beside the rules score.
- `changed_by_mood_or_past` is generous: two of 23 contexts have to differ. Read `contexts_that_change_it` beside it.
- Going along with somebody is not fidgeting. `compare` leaves out the moments in which somebody near truly moved their head, and the first five seconds, in which the body takes up the scene's mood.
- `gestures_in_use` counts every situation once. In real scenes a few common situations dominate, and about 14 gestures are in regular use.
- More variety is not always better. Loopy is deadpan, and stillness is part of the character. The viewer has the last word.
