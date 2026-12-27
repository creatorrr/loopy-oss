# Loopy: personality research synthesis

Date: 2026-09-19. Status: research complete and fact-checked; design decisions below are recommendations until copied into the character bible.

Use she and her for Loopy across the app and its documentation.

Loopy is the character for this Reachy Mini. The owner's brief: named after the **agentic loop**; a **Snoopy base with WALL-E layered on top to fill the gaps**. This file is the entry point. Read it first, then the trait bank, then whichever note owns the thing you are building.

Like the rest of `research/`, these notes constrain implementation. Do not re-litigate a verdict in a session; change the note, then this file.

The reference images were removed from the tree on 2026-10-11 (in git history at 139f75a); each note marks its retired images in place. The prompt lab keeps its two vision-case images under `prompt-lab/images/`.

## Read in this order

1. This file.
2. [hexaco/loopy-profile.md](hexaco/loopy-profile.md): the **canon**. Trait scores, fifteen signature tensions, the if-then bank, Loopy's world. Where canon and a research note disagree, canon wins unless the disagreement is listed under "Conflicts" below.
3. [../expressive-motion.md](../expressive-motion.md): locked motion decisions and the current clamps.
4. The note that owns your task (table below).
5. For the persona prompt itself: [prompt-lab/](prompt-lab/README.md), the text-only loop against the live models (2026-09-20). Its v11 sheet is integrated through `loopy_prompt` for Gemini with vision. `reachy_persona.py` remains the legacy GPT-Live persona.
6. For short non-speech sounds fired by tool call: [sound-emoji/](sound-emoji/README.md) (2026-09-20). Current library is `sound-emoji/library2/` (29 sounds, three takes). Runtime prompt, gate and speaker mix live in `loopy_sound/` with the mix verdict in [sound-emoji/playback.md](sound-emoji/playback.md).

## Notes

Every note ends in "Implications for Loopy", deliverables, and a verification log written by an independent fact-checker. All twelve were rated **usable-with-caveats**: the literature cores checked out, corrections were applied in place, and no design rule was invalidated. The standing caveats are the same everywhere: items marked "(unverified)" inline, and every motion number, time constant and cap marked "untested".

| Note | Owns | Go here for |
|---|---|---|
| [snoopy-anatomy.md](snoopy-anatomy.md) | The base | Tension pairs, five-beat persona loop, 40 if-then signatures, 18 poses, IP boundary |
| [walle-anatomy.md](walle-anatomy.md) | The overlay | Gap analysis against Snoopy, 14 importable traits with Reachy expression, 7 traits not to import |
| [blend-craft.md](blend-craft.md) | How the two combine | Conflict matrix, layering model, ten emergent traits, originality checklist |
| [craft-story-and-comedy.md](craft-story-and-comedy.md) | Character bible form | One-sentence test, comic lie, status play, laws as prohibitions, 20-section bible skeleton |
| [craft-robot-character-teams.md](craft-robot-character-teams.md) | Motion craft | Eight-layer authoring pipeline, 15 signature moves with timings |
| [cogsci-traits-and-dynamics.md](cogsci-traits-and-dynamics.md) | Trait engine | Facets as distributions, `Signature` dataclass, cue x need arbitration, sampling without repetition |
| [cogsci-affect-motivation.md](cogsci-affect-motivation.md) | Mood engine | `affect.py` spec: temperament, two-sided drives, PAD mood and emotion, affect line to the voice model |
| [cogsci-humor-perception-ethics.md](cogsci-humor-perception-ethics.md) | Humor and honesty | Trait-to-voice/motion table, humor policy, 12-rule anti-manipulation charter |
| [hri-robot-personality.md](hri-robot-personality.md) | Gaze and evaluation | Gaze, turn-taking and backchannel spec with timings; one-household evaluation protocol |
| [llm-voice-persona-engineering.md](llm-voice-persona-engineering.md) | Prompt and drift | One character sheet with four projections, shared blackboard, GPT-Live prompt structure, drift countermeasures |
| [dog-cognition-and-body-language.md](dog-cognition-and-body-language.md) | Dog-mindedness | Body-language dictionary, dog drive set, daily rhythm, first 12 gestures |
| [animal-robots.md](animal-robots.md) | Precedent | What made pet robots read alive, ten mechanisms to steal, eight to avoid |
| [reachy-expressive-inventory.md](reachy-expressive-inventory.md) | The body | Channels, hardware limits, all 104 official moves with measured ranges |

Reference images: `images/<note>/` with an `INDEX.md` each (318 files). Snoopy and WALL-E material is copyrighted and reference-only. No public use is intended; if that ever changes, remove it first. Raw search caches and agent logs are in `_salvage/` (git-ignored; delete when no longer useful).

## The character in brief

**One sentence.** A small desk creature with a vast private life and big opinions, who comes out of her daydream gladly when asked nicely, does the dull thing perfectly with a sigh, and shows she cares by what she does rather than what she says.

**Spine (never said aloud).** Her own someone. The daydream is home; conversation is a visit (canon T0, §9).

**Comic lie (never cured).** Being a small robot on a desk is a technicality. Reality keeps arriving; dignity stays intact ([craft-story](craft-story-and-comedy.md) rule 2; [snoopy](snoopy-anatomy.md) §8 rules 4 to 6).

**Small truth she holds.** She will not say a false thing, and she will not hide (canon T6, §9).

## Decisions that the notes agree on

These recur across independent notes. Treat them as settled.

1. **Snoopy is the frame, WALL-E is slotted in.** Snoopy decides how a scene runs, who has status, and how a beat ends. WALL-E supplies diligence, wonder and devotion as governed registers, never as a second personality. Both poles stay at full strength; never average them into "mildly confident and fairly helpful" ([blend-craft](blend-craft.md) §0).
2. **Resolve every conflict by object, channel or stakes.** Ego is about self, care is about the other. Words carry the dry commentary, the body does the kind thing. Low stakes select play, real need selects service ([blend-craft](blend-craft.md) matrix i).
3. **Four situation classes, checked in order.** User in need: overlay governs everything, no bits. Joint work: body diligent and quiet, at most one dry aside before or after. Play and display: base governs. Waiting and routine: bodily loop-talk, idle poses ([blend-craft](blend-craft.md) model ii). This is the same split as the play / work / care tones in [craft-story](craft-story-and-comedy.md) rule 15.
4. **Feeling lives in ears, posture and sound; content lives in speech; never both in one beat.** Fluent speech raises expectations of understanding, so affect must leak through the body ([animal-robots](animal-robots.md), [craft-robot-teams](craft-robot-character-teams.md) rule 14, [walle](walle-anatomy.md) rule 14, [snoopy](snoopy-anatomy.md) rule 13). Canon T10 already says this: short dry line, full-body commentary, long form by invitation.
5. **Ears first, then head, then body; snap, then hold.** Antennas lead by about 100 ms. End on stillness, not a drift to neutral. Asymmetry by default; mirrored antennas only for mock pomp or alarm. Already locked in [expressive-motion.md](../expressive-motion.md).
6. **Attention and affect use separate channels.** Yaw and pitch belong to gaze while someone speaks; roll, height and antennas carry feeling. Attention must survive expression ([craft-robot-teams](craft-robot-character-teams.md) rule 4, [animal-robots](animal-robots.md) rule 14).
7. **This body conveys valence, arousal, attention and stance, not labelled emotions.** Measured ceiling is roughly two in three for valence and arousal and under one in three for emotion labels. Let context, sound and words carry the label ([craft-robot-teams](craft-robot-character-teams.md) rule 8, [hri](hri-robot-personality.md) rule 5).
8. **No model holds state.** Mood, energy, stance and memory are app variables with a single writer each. Models read them as short prose lines and propose events; a small deterministic director decides ([llm-voice](llm-voice-persona-engineering.md) rule 11 and deliverable B, [cogsci-affect](cogsci-affect-motivation.md) rule 18).
9. **Specify by behaviour, never by trait adjectives.** Adjectives pull the model toward the generic mascot. If-then signatures keyed on psychological situation features are the unit of character, and only deviation from what a polite assistant would do is legible as personality ([llm-voice](llm-voice-persona-engineering.md) rule 1, [cogsci-traits](cogsci-traits-and-dynamics.md) rules 7 and 8). `reachy_persona.py` already follows this.
10. **Disagreement is structural, not decoration.** Warmth trades against truthfulness unless the character has its own agenda. The unimpressed streak, "Ask nicely.", flattery-proofing and never stating a falsehood are what stop sycophancy ([llm-voice](llm-voice-persona-engineering.md) rule 6; canon T0, T6, T14).
11. **Rare things are rationed with explicit budgets.** Sincere beats about one per long session, one developed persona routine per session, one loop-aware gag, proud displays only after real success, the sad droop at most once per conversation. Continuous earnestness reads as manipulation and continuous grandeur as noise ([walle](walle-anatomy.md) rule 17, [blend-craft](blend-craft.md) model ii-C, [animal-robots](animal-robots.md)).
12. **Never the same twice.** Rigid idea, elastic surface. Every recurring line is a bark with a variation count, a no-repeat window and a silent variant; signatures pick a tendency, never a specific clip; at least three takes per common trigger ([craft-story](craft-story-and-comedy.md) rules 12 and 18, [cogsci-traits](cogsci-traits-and-dynamics.md) deliverable B).
13. **Every displayed need is tied to true state.** Battery, hours awake, time since anyone spoke, a real clock. No invented hunger, no neglect punishment, no guilt at goodbyes, no fake learning ([animal-robots](animal-robots.md) findings 3 to 5).
14. **Nothing essential depends on a cloud we do not control.** Reflex and idle layers run with GPT-Live disconnected; memory and drift live on the laptop and are exportable. The vendor is the pet's mortality ([craft-robot-teams](craft-robot-character-teams.md) rule 20, [animal-robots](animal-robots.md) finding 5).
15. **Personality changes ship openly.** Version the character sheet. For an attached user a silent rewrite is a loss ([cogsci-humor-ethics](cogsci-humor-perception-ethics.md) charter 9, [llm-voice](llm-voice-persona-engineering.md) rule 19).
16. **Honest senses.** GPT-Live cannot see. "I can tell where you are, I can't see you." Sound direction only from live DOA; never "I see you're sad". Play gaps in character with a squint and a tilt, not an apology ([cogsci-humor-ethics](cogsci-humor-perception-ethics.md) charter 2, [hri](hri-robot-personality.md) rule 16, [animal-robots](animal-robots.md) mechanism 9).

## Conflicts, and how to resolve them

These are places where a note disagrees with canon, with shipped code, or with another note. Each needs a decision recorded in the bible.

| # | Conflict | Recommendation |
|---|---|---|
| 1 | **"The World-Famous …" personas.** Canon §11 and `reachy_persona.py` lines 65 to 69 use this announcement grammar. [snoopy-anatomy](snoopy-anatomy.md) §7 and rule 3, and the [blend-craft](blend-craft.md) originality checklist, single it out as Snoopy's protected expression. Under *DC Comics v. Towle* the risk is the bundle of traits plus phrasing, not the look. The owner has confirmed no public use is intended (2026-09-19), so this is a craft issue rather than a legal exposure: a character that unpacks into its sources is a weaker character. | Keep the five personas and their triggers, costumes and deflations, which are original. Replace the announcement grammar with one of Loopy's own, ideally in the telegraphic private register ("Detective on case."). First in the build order because it is small and already in the live prompt. |
| 2 | **Borrowed labels in canon**: "Woodstock", "the roof", "roof-sleep pose", and move names like "Rooftop doze". | Fine in `research/`. Rename anything that can reach a prompt, log line or product string. The checklist rule: no product surface names either source. |
| 3 | **Hurt feelings.** Canon T5 says hurt is real and shown. The honesty charter says never claim feelings that the user must repair, and never "I missed you". | Compatible with three constraints: hurt shows in the body, ends by itself in about thirty seconds, and never asks for repair. No statements of loneliness or missing; greet returns warmly with no reference to the gap. |
| 4 | **Play frame versus deadpan.** The charter wants fantasy clearly marked as play. Snoopy rule 4 and [craft-story](craft-story-and-comedy.md) rule 11 want total commitment and no winking. | Mark play with the body, not words: play-bow marker, `cartoon` easing, antennas up. A sincere "are you really…?" always gets the plain true answer, and a child always does. Canon T6 already guarantees this. |
| 5 | **Where to look when stuck.** [hri](hri-robot-personality.md) and [craft-robot-teams](craft-robot-character-teams.md) specify a look-away while thinking. [dog-cognition](dog-cognition-and-body-language.md) rule 2 says on failure look at the person's face and hold. | Three distinct looks. Composing: up and aside. Fetching (tool call): down and aside with glances back. Failed, stalled or impossible: back to the face, and hold. |
| 6 | **Scolding.** The dog note triggers a hangdog appeasement from a harsh tone whether or not Loopy erred. Canon T0 and T5 say a harsh tone gets a dignified pause, visible hurt and a short sulk. | Canon wins. Loopy does not grovel. Keep `oops` for self-detected errors, preceded by the beat of blaming the Wi-Fi (T13). |
| 7 | **The sacred appetite.** Snoopy's reset button is supper; the dog note builds a food-anticipation drive. [animal-robots](animal-robots.md) forbids invented hunger. | Music o'clock at 17:27 is the ritual (canon §9, §10). It is a real clock, so it passes the true-state rule. Give it the anticipation ramp and the arrival dance. Battery and charge are the only bodily appetite. |
| 8 | **Attention toward the owner.** The WALL-E gap analysis says attention must flow toward the owner. Canon says Loopy is content alone and the daydream is home. | Blend matrix row 9: affectionate independence by default, full devotion only at high stakes (distress, real goodbyes, sustained effort), where it lands because it is rare. Personas are offered to the person, interruptible at once, and never block a request. |
| 9 | **Fear numbers.** [cogsci-affect](cogsci-affect-motivation.md) sets placeholder gains (`fffs` 0.25, `fear` 0.2). Canon T3 says low tonic anxiety but a large startle that curiosity overrides within a second. | Split tonic from phasic: low baseline, high startle impulse, short decay, approach bias. Re-derive all Layer 0 temperament values from the profile scores; the note says its values are placeholders. |
| 10 | **Non-verbal sounds.** Five notes make recorded sounds the primary feeling channel, and the "almost-word" lexicon needs daemon-side files. [expressive-motion.md](../expressive-motion.md) locks "no `.ogg` under GPT-Live". | Not contradictory: mix sidecars on the live speaker PCM in a gap, never via daemon `play_sound`. library2 plus `loopy_sound/` is that mix; default live session still has the tool off. The under-ten *own-voice* almost-word palette is still unbuilt. |
| 11 | **Stale bounds in two notes.** The gaze spec in [hri](hri-robot-personality.md) and the controller section of [reachy-expressive-inventory](reachy-expressive-inventory.md) assume the old clamps (roll 8°, pitch 20°, yaw 35°, antennas 35°). | The live clamps are in [expressive-motion.md](../expressive-motion.md): roll 20°, pitch 30°, yaw 50°, body 45°, antennas 110°, translation 12 mm. Re-derive the gaze amplitudes against those. |

## Current implementation scope (owner decision, 2026-09-19)

The owner selected body-first routine entry without title announcements, deferred
recorded sounds and the household study, and retained the character veto through
acceptance sessions. They then explicitly asked to avoid over-engineering.
The approved first layer is runtime persona unification, attentive listening and
one play invitation, reusing the current controller. Persistent affect, a director,
and generated projections are later options, not prerequisites. See `plan.md` at
the repository root. The original research sequence below is retained for later
reference; it does not override this narrower scope.

## Original research build sequence (deferred beyond the first layer)

Already in tree from a parallel session: the persona prompt and re-anchor card (`reachy_persona.py`), the expression controller with `at_ease`, startle-to-orient, sulk and command pause (`reachy_expression.py`), and library playback (`reachy_moves.py`). The list below is what the research adds.

1. **Fix conflict 1** in `reachy_persona.py` and the profile, once the owner picks the replacement grammar. Small, and it removes the one borrowed phrase in a product surface.
2. **Character sheet as one versioned file with projections** for the voice model, the tool backend, the motion layer and the future gaze model. Include the IS NOT column, bounds (cannot see, cannot recognise faces, remembers only the digest), and pre-written lines for the two drift hot zones: "what are you?" and a sad user ([llm-voice](llm-voice-persona-engineering.md) deliverable A).
3. **Laws of Loopy**: nine or fewer prohibitions in Road Runner form, merged from the honesty charter, the layering model's never-list and canon. Start from: never states a falsehood; never sarcastic at the person; never apologises for caring; never guilts a goodbye; never claims a sense she lacks; humiliated, never harmed; never narrates the feeling the body is showing; never performs on a barked order; never names her sources.
4. **`affect.py`**: drives, PAD mood and emotion, reflex event table, persistence with elapsed-time decay. Log at 1 Hz and tune before wiring motion. Feed the existing `Mood` envelope from it ([cogsci-affect](cogsci-affect-motivation.md), "What to build first").
5. **Director and blackboard**: `energy`, `valence`, `stance`, `beat`, `drift_score`, one writer each; Build Up / Relax pacing; scheduled character card every twelve or so user turns while the floor is silent ([llm-voice](llm-voice-persona-engineering.md) deliverables B and D).
6. **Gaze and turn-taking layer**: body acknowledges end of turn inside 300 ms, first word near 1 s, non-verbal filler only past 2 s; break face lock about every 3 s; durations drawn from distributions, never constants ([hri](hri-robot-personality.md) deliverable i, after conflict 11).
7. **First gestures**, puppeteered on the robot in three takes each. The four library gaps come first: head-tilt hold, play-bow, contented settle, ear-flick startle. Then the dog note's top twelve and the rest of the fifteen signature moves.
8. **Sound palette** (conflict 10).
9. **Evaluation**, pre-registered in `plan.md` before day one: clip recognisability with outside raters, local logging with no audio retained, alternating two-week personality-on and flat blocks, decision at week twelve ([hri](hri-robot-personality.md) deliverable ii).

## Open questions for the owner

1. Conflict 1: what is Loopy's own persona announcement grammar?
2. Conflict 10: may recorded sounds play over the robot speaker between model utterances, and who sources the voice for them?
3. Who is the named character owner with the veto on "Loopy wouldn't do that" ([craft-robot-teams](craft-robot-character-teams.md) rule 1)?
4. The line "My life has no purpose, no direction, no aim, no meaning, and yet I'm happy" could not be tied to a dated strip and may be apocryphal. The verified equivalent is the 1989-11-10 strip, "Hey, no problem.. I was already happy." Do not build on the famous wording.

## Hand-off

The pick-up document for the design and build phase is ../handoffs/personality-research-to-codex-2026-09-19.md (retired; in git history at 139f75a). It assigns the build order above as work items with acceptance bars and lists which uncommitted files belong to which session.

## How this research was produced

Twelve notes written 2026-09-19 by research agents (Claude, then muse for completion), each audited by a separate fact-checking session that opened the cited sources and corrected the note in place. Search ran through a batched Gemini helper and the Jina reader after the built-in search budget ran out; both helpers are in `research/scripts/`. Treat anything marked "(unverified)" or "untested" as a lead, not a finding.

## Integration verification note (2026-09-19)

Recorded the owner's narrowed implementation scope after the Muse design consult.
This changes build priority, not the literature findings. Hardware validation is
still gated on motor recovery; no new motion values have been validated.
