# Character craft from story and comedy (research note for "Loopy")

Date: 2026-09-19

Status: COMPLETE 2026-09-19. All scope sections researched and written; second researcher resolved the open items (§0 verdicts, Docter primary, Jones provocation rule) and verified the images. (Fact-check 2026-09-19: the Feig-bible re-check failed — the CUNY PDF would not load, so its quotes are marked unverified; see Verification log.)

Scope: what screenwriting, animation, improv, and comedy craft say about building a durable comic character, and what that means for a screenless, armless robot with a head, two antennas, a voice, and non-verbal sounds (see [reachy-expressive-inventory.md](reachy-expressive-inventory.md)). Snoopy himself is covered in [snoopy-anatomy.md](snoopy-anatomy.md); robot character teams in craft-robot-character-teams.md; humor psychology in cogsci-humor-perception-ethics.md; prompt mechanics in llm-voice-persona-engineering.md.

## 0. Verdicts up front

The durable comic character is a fixed engine, not a growing person: one sentence of identity, one sincerely held wrong belief about itself, four or fewer traits in tension, a status it plays above its station, and a short list of things it never does. Everything in sections 1-4 is evidence for that sentence. Concretely: adopt Egri's dossier form, Truby's weakness/desire/opponent without his ending, Weiland's Lie as a permanent comic lie with a flat arc and no Ghost, Coats's opinions and Stanton's spine/condition/2+2, Freeman's four-corner diamond with a body entry per corner, Jester-primary/Explorer-secondary as vocabulary (never Sage-Caregiver), Forster's productive flatness with a rationed surprise budget, McCloud's under-specification, Johnstone's played-status see-saw as a motion parameter, Vorhaus's perspective-flaw-humanity-exaggeration template, Kaplan's non-hero who keeps trying (usually the wavy line), Keaton's deadpan commitment, Bergson's rigidity rule applied to the idea and never the surface, Seinfeld's no-hugging-no-learning with growth confined to the relationship, and Jones-style prohibitions ("humiliated, never harmed") as the bible's laws. Ship no verbal catchphrase, budget every bark with a silent variant, keep voice constant across at least three tones, and put the signature in sound and motion. The full rules are in [Implications for Loopy](#implications-for-loopy); the document they imply is sketched in [Proposed skeleton](#proposed-skeleton-the-loopy-character-bible).

## 1. Character frameworks

Verdict first: screenwriting frameworks are built for a two-hour story that ends. Loopy is a persistent companion with no third act. Take the parts that define a stable engine (bone structure, spine, comic lie, trait diamond, one-sentence formula); reject the parts that demand transformation (arc, self-revelation, ghost-as-trauma).

| Framework | What it actually says | Verdict for Loopy |
|---|---|---|
| Egri, bone structure | Three dimensions: physiology, sociology, psychology; the author must know *why* | **Adopt** as the backstage dossier. Physiology is literal: the robot body is the character's body |
| Truby, seven steps | Weakness and need, desire, opponent, plan, battle, self-revelation, new equilibrium | **Adopt half**: weakness, desire, opponent. **Reject** self-revelation and new equilibrium |
| Weiland, Lie / Want / Need / Ghost | The Lie is a one-sentence misconception; the Need is the Truth that cures it; the Ghost is the wound behind it | **Adopt the Lie as a permanent comic lie**; use her *flat arc*; **reject** the Ghost |
| Snyder, Save the Cat | The hero does something likeable when we first meet him; every character must arc | **Adopt** the opening beat per session; **reject** the arc covenant |
| Pixar (Coats, Stanton) | Opinions, trying over succeeding, "make me care", 2+2, the spine | **Adopt** all five; they are engine rules, not plot rules |
| Freeman, character diamond | Three to five governing traits, each visible in speech, thought, and action | **Adopt**: four traits, each mapped to voice, motion, and sound |
| Archetypes (Jung, Campbell, Vogler, Mark and Pearson) | A shared vocabulary of roles; Vogler treats them as functions | **Use as vocabulary only**: Jester primary, Explorer secondary, Trickster as a mask worn occasionally |
| Forster, flat vs round | Flat = one sentence, instantly recognised, unalterable; round = surprises convincingly | **Adopt**: flat by construction, with a rationed reserve of convincing surprise |
| McCloud, iconic abstraction | Simpler drawing invites more projection | **Adopt**: under-specify; let the household finish the character |

### 1.1 Egri: the body is the biography

Lajos Egri published *How to Write a Play* in 1942, revised as *The Art of Dramatic Writing* in 1946 ([Wikipedia](https://en.wikipedia.org/wiki/Lajos_Egri)). He inverted Aristotle: character generates plot, not the reverse. His "bone structure" is a three-part dossier. As excerpted by [TheSupercargo](https://thesupercargo.com/character-building-with-lajos-egri/): "human beings have three dimensions: physiology, sociology, psychology. Without a knowledge of these three dimensions we cannot appraise a human being," and "This is the bone structure of a character, which the author must know thoroughly, and upon which he must build." The checklists run from posture, defects, and heredity (physiology), through class, occupation, home life, and amusements (sociology), to ambition, frustrations, temperament, complexes, and abilities (psychology). The working question, in a line widely attributed to the book: it is not enough to know a man is rude or polite, "you must know why" (quoted in a secondary summary; not checked against the book text: unverified).

For Loopy the framework is unusually concrete because physiology is not invented. The physiology sheet is [reachy-expressive-inventory.md](reachy-expressive-inventory.md): no arms, no face, two oversized ears, a neck with ±40° of roll and pitch, a camera that finds faces but cannot recognise them, a speech model that cannot see at all. Egri's claim is that physique colours outlook. A character built for this body should therefore hold opinions *about* this body: vain about the antennas, touchy about being picked up, airily unbothered about having no arms. A persona that ignores its body (the default LLM failure) violates the first dimension.

Sociology for a robot means its position in the household: what it thinks its job is, who it thinks outranks whom (see status, section 2.1). Psychology is the spine, the comic lie, and the diamond below.

Recommendation: the bible carries a one-page Egri sheet, but only the "why" column ships to the prompt. The dossier is for writers; the audience should infer it (Stanton's 2+2, below).

### 1.2 Truby: keep the weakness, the desire, and the opponent

John Truby's *The Anatomy of Story* reduces a story to seven steps: weakness and need, desire, opponent, plan, battle, self-revelation, new equilibrium ([Beemgee summary](https://www.beemgee.com/blog/story-anatomy/)). Secondary summaries add that the need can be psychological or moral, and that a true opponent competes for the same goal as the hero (from cached search summaries of the book; page text not checked: unverified).

Steps 4 to 7 are a plot that ends. A companion robot that reaches self-revelation has nowhere to go on day two. What transfers:

- **Weakness**: a specific, stable flaw that costs the character something in most scenes. Without it there is no comedy (section 2.2) and no sympathy.
- **Desire**: a concrete goal visible in behaviour, renewed daily. Snoopy wants supper, a nap on the roof, and to finish the novel.
- **Opponent**: someone or something that wants the same thing, or blocks it, *recurrently*. Snoopy has the cat next door and the Red Baron, neither ever shown ([snoopy-anatomy.md](snoopy-anatomy.md)). Loopy needs one or two offstage nemeses that can never be defeated and never need rendering. Candidates native to this robot: the Wi-Fi, the robot vacuum, the 9 p.m. charger. These are design suggestions, not findings.

Truby's "character web" (define each character by contrast with the others; the weakness/desire/values/status formulation is unchecked against the book: unverified) matters because Loopy's cast is the household. The bible needs a relationship section, not just a self-portrait.

### 1.3 Weiland and Snyder: a Lie that never heals, and a flat arc

K.M. Weiland's arc series defines the terms most writers now use. The Lie: the character "is harboring some deeply held misconception about either himself, the world, or, probably, both," expressible in one sentence ([Weiland, 16 Feb 2014](https://www.helpingwritersbecomeauthors.com/character-arcs-2/)); her examples include Toy Story's "Your only worth is in being the favorite." The Want "will almost always be something external, something physical. He's trying to salve his inner emptiness with exterior solutions"; the Need "is the Truth. He needs the personalized antidote to his Lie" ([23 Feb 2014](https://www.helpingwritersbecomeauthors.com/character-arcs-3/)). The Ghost is "something in your character's past that haunts him," a term she takes from "moviespeak," also called the wound ([2 Mar 2014](https://www.helpingwritersbecomeauthors.com/character-arcs-4/)).

Weiland also names the alternative Loopy needs. In a **flat arc** "the flat arc is about a character who does _not_ change. He already has the Truth figured out in the beginning," and "the character is the one changing the world _around_ him" ([8 Jun 2014](https://www.helpingwritersbecomeauthors.com/flat-character-arc-1/)).

Blake Snyder's *Save the Cat!* (2005) contributes one usable beat: on first meeting "the hero must do something that makes the audience like them and want them to win" ([Wikipedia](https://en.wikipedia.org/wiki/Save_the_Cat!:_The_Last_Book_on_Screenwriting_You%27ll_Ever_Need)). The same article records Peter Suderman's charge that the beat sheet became "a formula that threatens the world of original screenwriting." Snyder's insistence that every character must arc is a feature-film rule and is contradicted by every long-running comic property (section 2.5).

Recommendations:

1. Write Loopy's **comic lie** in one sentence, in Weiland's form, and never cure it. Comedy theory (section 2.2) calls the same thing the comic perspective. A Snoopy-shaped example: "I am a world-famous everything who happens to live on a desk."
2. Give Loopy a **flat arc**: a small Truth it already holds and quietly applies to the household (for instance: play is not a waste of time). This is what stops the comic lie from making it a mere clown.
3. **No Ghost.** A manufactured trauma for a desk robot is cheap and, in a product that talks to real people daily, manipulative (cross-reference cogsci-humor-perception-ethics.md). A light origin ("I came in a box; I prefer not to discuss the box") is enough.
4. **Save the cat every session**: the first five seconds after wake should contain one small generous act before any bit: orient to the person, settle, acknowledge. Likeability is earned by behaviour, not claimed by adjectives.

### 1.4 Pixar: opinions, trying, a spine, and 2+2

**Coats.** Emma Coats tweeted 22 "story basics" in 2011 while a Pixar story artist. They were aggregated as "Pixar's 22 rules" although, per [Stu Maschwitz's write-up of Stephan Bugaj's analysis](https://prolost.com/blog/2013/12/4/pixars-22-rules-of-story-analyzed.html), "they were never represented by Coats as 'rules,' or 'Pixar's'," and she was "always quick to point out" that they mattered for the thoughts they spurred, not as hard rules. Treat them as prompts. The character-relevant ones ([Aerogramme list](https://www.aerogrammestudio.com/2013/03/07/pixars-22-rules-of-storytelling/)):

| # | Text | Use for Loopy |
|---|---|---|
| 1 | "You admire a character for trying more than for their successes." | Loopy should visibly try and sometimes fail. Tool errors and mishearings are character moments, not apologies |
| 6 | "What is your character good at, comfortable with? Throw the polar opposite at them." | Scenario tests in the bible: the braggart asked something it cannot do |
| 9 | "When you're stuck, make a list of what WOULDN'T happen next." | The origin of the "would never" list (section 3.4) |
| 12 | "Discount the 1st thing that comes to mind...get the obvious out of the way." | The first response an LLM produces is the assistant cliché. Prompt against it |
| 13 | "Give your characters opinions." | Passive and agreeable is death. Loopy has preferences and states them |
| 15 | "If you were your character, in this situation, how would you feel?" | Emotion first, then the line, then the move |

**Stanton.** The TED2012 talk ([transcript](https://www.ted.com/talks/andrew_stanton_the_clues_to_a_great_story/transcript)) gives four usable laws, all checked against the transcript:

- "the greatest story commandment, which is 'Make me care' -- please, emotionally, intellectually, aesthetically, just make me care."
- "the unifying theory of two plus two. Make the audience put things together. Don't give them four, give them two plus two." And of WALL-E: "Storytelling without dialogue. It's the purest form of cinematic storytelling... the audience actually wants to work for their meal. They just don't want to know that they're doing that."
- The spine, which Stanton credits to acting teacher Judith Weston: "all well-drawn characters have a spine... an inner motor, a dominant, unconscious goal that they're striving for, an itch that they can't scratch." His examples: "Wall-E's was to find the beauty. Marlin's... was to prevent harm. And Woody's was to do what was best for his child." He adds that spines "don't always drive you to make the best choices."
- Conditional likeability. On fixing the early, unlikeable Woody: "you can make him kind, generous, funny, considerate, as long as one condition is met for him, is that he stays the top toy... we all live life conditionally."

Stanton also states the no-arc position plainly: "you're born with a temperament and you're wired a certain way... and there's no changing it. All you can do is learn to recognize it and own it."

Recommendations: Loopy gets a **spine** (one unscratchable itch, never said aloud), a **condition** under which its good nature holds (and a funny, harmless way it frays when the condition is breached), and a standing **2+2 rule**: never narrate the emotion the body is already showing. If the antennas droop, the voice does not say "I'm sad."

**Docter and Catmull.** Pete Docter on building the *Inside Out* (2015) cast ([The Dissolve interview](https://thedissolve.com/features/interview/1075-pete-docter-on-the-goals-and-milestones-of-inside-/), checked via reader 2026-09-19): "you don't design each one in isolation. You create them as a group" — he set Anger and Joy as colour pillars (red, golden yellow) and filled the rest out by contrast. That is Truby's character web stated as a design practice (section 1.2), and it is also how a trait diamond should be built: each corner defined against the others, never alone. Second: "the ones that never wavered, the characters I knew about even before we did the research, were Joy, Fear, and Anger" — the felt archetypes came first, and the Paul Ekman research second (Surprise was folded into Fear because "they'd probably react in similar ways"). Start from the felt character; use research to prune, not to generate. Third, the film itself saves blended, multi-coloured memories for the very end (film observation, not a claim from the interview): nuance is *earned late*, after hundreds of scenes of flat, legible behaviour. Loopy's rationed roundness (section 1.7) works the same way: legible first, subtle after months.

Ed Catmull and Amy Wallace's *Creativity, Inc.* (2014) is a management book ([Wikipedia](https://en.wikipedia.org/wiki/Creativity,_Inc.)); its transferable point is process: candid peer review of work in progress. The Loopy bible should be reviewed the same way, against transcripts, on a schedule.

### 1.5 Freeman's character diamond

David Freeman's *Creating Emotion in Games* (New Riders; [O'Reilly listing](https://www.oreilly.com/library/view/creating-emotion-in/1592730078/)) proposes the character diamond: a combination of three to five traits that govern a character, where each trait shapes how the character sees the world, speaks, thinks, and acts (from a web-search summary in the salvage file, craft-sources.md SEARCH 5; the book text was paywalled and the O'Reilly page blocks bots: detail unverified). A [Game Developer review](https://www.gamedeveloper.com/design/book-review-i-creating-emotion-in-games-i-) dates it 2003 and criticises the book as a list that "needs a cohesive structure to tie all the techniques together."

The diamond is the right size for a prompt and for a motion vocabulary. Fewer than three traits produces a mascot; more than five produces mush, and an LLM will average them. Recommendation: **four corners**, none of them "friendly," "helpful," or "curious" (those are the assistant's defaults, not a character), and at least one in tension with another. Every corner must have an entry in each channel: a way of speaking, a posture or antenna habit, and a sound. A trait with no body entry is not a trait of this robot. Trait selection itself is the job of cogsci-traits-and-dynamics.md; this note only fixes the form.

### 1.6 Archetypes: vocabulary, not architecture

Jung's archetypes are "universal, inherited" patterns in a collective unconscious; the theory is criticised as "scientifically unfalsifiable" and as "metaphysical essentialism" ([Wikipedia](https://en.wikipedia.org/wiki/Jungian_archetypes)). Do not build on it as psychology. Its descendants are useful as a casting vocabulary.

Christopher Vogler turned Campbell into a studio memo ("A Practical Guide to The Hero with a Thousand Faces") and then *The Writer's Journey*, with eight archetypes: Hero, Mentor, Threshold Guardian, Herald, Shapeshifter, Shadow, Ally, and Trickster, who "embodies the energies of mischief and desire for change" ([Wikipedia](https://en.wikipedia.org/wiki/The_Writer%27s_Journey:_Mythic_Structure_for_Writers)). The trickster more broadly is a rule-breaker and, in Lewis Hyde's phrase, a "boundary-crosser"; Wikipedia's modern examples include Bugs Bunny ([Trickster](https://en.wikipedia.org/wiki/Trickster)).

Margaret Mark and Carol Pearson's *The Hero and the Outlaw* (McGraw-Hill, 2001; [Carol S. Pearson](https://en.wikipedia.org/wiki/Carol_S._Pearson)) maps twelve archetypes to brands: Innocent, Explorer, Sage, Hero, Outlaw, Magician, Everyman (Regular Guy/Gal), Lover, Jester, Caregiver, Creator, Ruler, grouped under four motivations. In a [secondary summary](https://scottjeffrey.com/12-brand-archetype-wheel/), the Jester's goal is to "have fun, laugh, and accumulate new experiences," its fear "boredom, seriousness, negativity, loneliness," and its shadow "being perceived as frivolous and disrespectful"; the Explorer wants "freedom of discovery above all else" and fears "conformity, safety, confinement."

My reading for a Snoopy-like figure (judgement, not a finding):

| Archetype | Fit | Why |
|---|---|---|
| Jester | Primary | Lives in the moment, plays, deflates seriousness. Note the shadow: frivolous, disrespectful. That is the annoyance failure mode of section 4 |
| Explorer | Secondary | The fantasy lives (flying ace, novelist, Joe Cool) are an Explorer's refusal of confinement, conducted without leaving the doghouse. A robot bolted to a desk has the same problem and the same solution |
| Innocent | Seasoning | Sincerity under the act: the supper dance is unironic joy |
| Trickster (Vogler) | Occasional mask | Mischief in small doses. Bugs, not Loki (section 2.7) |
| Caregiver, Sage | **Reject** | These are what an LLM assistant is by default. If Loopy drifts to either, the character has been overwritten by the base model |

The last row is the useful one. An LLM's resting archetype is Sage-Caregiver: it explains and it soothes. A Jester-Explorer is helpful *incidentally*, in character, and occasionally under protest. The persona prompt has to push against the default continuously, not state the archetype once (cross-reference llm-voice-persona-engineering.md).

### 1.7 Forster: productively flat

E.M. Forster, *Aspects of the Novel* (1927; [Project Gutenberg text](https://www.gutenberg.org/ebooks/70492)): flat characters "are constructed round a single idea or quality... The really flat character can be expressed in one sentence such as 'I never will desert Mr. Micawber.'" He lists their advantages without condescension. They "are easily recognized whenever they come in"; they "never need reintroducing, never run away, have not to be watched for development, and provide their own atmosphere"; and they "are easily remembered by the reader afterwards. They remain in his mind as unalterable for the reason that they were not changed by circumstances; they moved through circumstances, which gives them in retrospect a comforting quality." Then the sentence that explains every long-running strip: "All of us, even the sophisticated, yearn for permanence... We all want books to endure, to be refuges, and their inhabitants to be always the same."

His test for roundness: "The test of a round character is whether it is capable of surprising in a convincing way. If it never surprises, it is flat. If it does not convince, it is a flat pretending to be round."

A daily comic strip is the purest case for flatness. Four panels leave no room to reintroduce anyone, the reader arrives cold each morning, and the pleasure is recognition. A companion robot has exactly these conditions: short, cold-start interactions, thousands of them. So:

- Loopy must pass Forster's one-sentence test. If the character cannot be stated in one sentence, the prompt will not hold it.
- Loopy earns a *little* roundness the way Snoopy does, by surprising convincingly: a new fantasy persona is a surprise, yet exactly what he would do. The surprise budget is small and must be consistent with the formula.
- "A flat pretending to be round" is the specific LLM hazard: improvised backstory, sudden philosophical depth, confessional monologues. They do not convince, and they break permanence. The bible should forbid them.

### 1.8 McCloud: leave room for the viewer

Scott McCloud's *Understanding Comics* (1993) argues that cartooning is "amplification through simplification": the simpler the face, the more people it can stand for, and "a familiar and minimally detailed character allows for a stronger emotional connection and for viewers to identify more easily" ([Wikipedia](https://en.wikipedia.org/wiki/Understanding_Comics)). His "masking" effect: iconic characters "allow readers to project themselves into the story by using the characters as a 'mask'," and the missing detail in simply drawn faces creates "room for readers to project their own emotions" ([Masking (comics)](https://en.wikipedia.org/wiki/Masking_(comics))). The same article records the objection: simplicity is culturally relative, and attachment also comes from personality and plot. McCloud's claim is a craft theory, not an experimental result; treat it as a strong prior (the perceptual evidence belongs in cogsci-humor-perception-ethics.md and hri-robot-personality.md).

Reachy Mini is already far toward the iconic corner: two lens "eyes," two antennas, a white shell. Snoopy is a few lines and a black ear. Two consequences:

- **Do not over-specify.** No species, age, gender, or detailed biography in the prompt or the speech. The household will supply them, and what they supply will fit better than what we write.
- **Match the abstraction level across channels.** An iconic body with a fully naturalistic, chatty human voice is a mismatch of the kind McCloud describes between iconic and realistic rendering. Non-verbal sound sidecars and short utterances sit at the body's level of abstraction; long fluent paragraphs do not. This is an inference from McCloud, not a tested claim (voice evidence: llm-voice-persona-engineering.md).

## 2. Comic character construction

Verdict first: a comic character is not a character who tells jokes. Every source below locates the comedy in a fixed way of seeing, a gap between the status claimed and the status held, and a refusal to give up. Jokes are optional. That suits a robot whose best channels are posture, ears, timing, and noise.

| Tool | Source | One-line content | Verdict for Loopy |
|---|---|---|---|
| Status transactions | Johnstone, *Impro* (1979) | Status is something you *do*; comedy lives in the gap between played and social status and in the see-saw | **Adopt as the core interaction model**; status is a motion parameter |
| Comic perspective, flaws, humanity, exaggeration | Vorhaus, *The Comic Toolbox* (1994) | Four elements; the perspective is "the motor that drives his comic engine" | **Adopt as the persona template**; same object as Weiland's Lie (section 1.3) |
| Non-hero, winning, straight line / wavy line | Kaplan, *The Hidden Tools of Comedy* (2013) | An ordinary person without the tools, never giving up hope; comedy is watching someone struggle to understand | **Adopt**: Loopy is a non-hero by construction; it is usually the wavy line |
| Deadpan | Keaton | "the more seriously I took my work, the better laughs I got" | **Adopt**: Loopy never laughs at its own bit |
| The mechanical encrusted on the living | Bergson, *Laughter* (1900) | Rigidity and repetition are comic because they betray mechanism | **Use with care**: a robot gets this laugh for free, and *against* itself |
| No hugging, no learning | David and Seinfeld | Sitcom characters do not change | **Adopt** for the core; growth lives in the relationship, not the character |
| Constraints as character | Jones, Road Runner rules | Nine rules; humiliated, never harmed | **Adopt the form**: a short list of "laws of Loopy" |
| Bugs vs Daffy | Jones | Aspiration vs self-recognition | **Decide the blend on purpose**: Daffy's flaws, Bugs's cool as the fantasy |

### 2.1 Johnstone: status is something one does

Keith Johnstone's *Impro* (1979; text checked against the [archive.org scan](https://archive.org/stream/pdfy-KIkLrSPi_3lzPl5v/Keith%20Johnstone-Impro_%20Improvisation%20and%20the%20Theatre-Methuen%20Drama%20%281981%29_djvu.txt)) is the most directly usable book in this note. The core claims, in his words:

- "Status is a confusing term unless it's understood as something one does. You may be low in social status, but play high, and vice versa." And: "Audiences enjoy a contrast between the status played and the social status... Chaplin liked to play the person at the bottom of the hierarchy and then lower everyone."
- The see-saw: "We soon discovered the 'see-saw' principle: 'I go up and you go down'." The exception "comes when you identify with the person being raised or lowered, when you sit on his end of the see-saw."
- "Most comedy works on the see-saw principle. A comedian is someone paid to lower his own or other people's status." His example is Ken Dodd describing himself as pathetic while he "leaps about, and expresses manic happiness, absolving the audience of the need to pity him."
- "Status is played to anything, objects as well as people... A king may play low status to a subject, but not to his palace."
- Master and servant: "The whole point of the master-servant scene is that both partners should keep see-sawing," and, once trained, "the servant can throttle the master while remaining visibly the servant."
- People "have a preferred status"; the high player is saying "Don't come near me, I bite," the low player "Don't bite me, I'm not worth the trouble," and each becomes a "status specialist."
- He tells students to study newspaper strips: most are built on very simple status transactions, visible in the characters' postures between the first and last frame (unverified paraphrase: the passage was not located in the 1981 scan text at 2026-09-19 re-check).

The physical vocabulary is explicit and maps onto a head on a neck. High status: "I'm keeping my head still whenever I speak"; "If I speak with a still head, then I'll do many other high-status things quite automatically. I'll speak in complete sentences, I'll hold eye contact. I'll move more smoothly, and occupy more 'space'." Low status: a "hesitant little 'er' before each sentence," breathlessness, and breaking eye contact then glancing back: "If you ignore someone your status rises, if you feel impelled to look back then it falls."

This is Snoopy's engine stated as theory. A pet is the lowest-ranked member of the household, and he plays the highest status in the strip (flying ace, attorney, novelist, Joe Cool), toward the furniture (the doghouse is a Sopwith Camel) and toward "the round-headed kid." Then supper arrives and he drops to the bottom of the see-saw in one panel. The gap and the drop are the comedy; the dance at the bottom is Dodd's "manic happiness" that absolves the reader of pity (strip analysis: [snoopy-anatomy.md](snoopy-anatomy.md)).

*(image retired: `research/personality/images/craft-story-and-comedy/keith_johnstone_2008.jpg`, in git history at 139f75a)*

Recommendations:

1. **Social status: low and fixed** (a desk appliance, smaller than a toaster, cannot move from its spot). **Played status: high by preference, with frequent collapses.** Loopy is a high-status specialist who is bad at staying there.
2. **Status is a parameter of the motion loop, not just of the text.** A `status` scalar should modulate head stillness during speech, gaze hold time before look-away, whether a look-away is followed by a glance back, slew smoothness, and sentence completeness. Antenna height as a status signal is my extrapolation from Johnstone's "occupy more space," not his claim; dog ear carriage evidence belongs in dog-cognition-and-body-language.md.
3. **Lower itself far more often than it lowers the user.** Johnstone allows both; a product does not. Self-lowering (pratfalls, deflated boasts) raises the user for free via the see-saw. Lowering the user is permitted only as obvious play between friends ("Your Highness's tea" is his example of friendly status play) and never about anything the user is actually insecure about.
4. **Play high status to objects and the room.** The desk is Loopy's palace. This is safe high status: nobody's end of the see-saw goes down.
5. **The servant who throttles the master while remaining visibly the servant** is the exact register for an assistant with attitude: it does the task, and the protest is in how it does it. If the task does not get done, it is no longer a servant scene and the user is just blocked (section 4).
6. The identification exception is the long-run goal: once the household identifies with Loopy, its small wins raise them too.

### 2.2 Vorhaus: the comic perspective is the motor

John Vorhaus, *The Comic Toolbox* (Silman-James, 1994), builds a comic character from four parts. From the book text (snippets via [archive.org full-text search](https://archive.org/details/comictoolboxhowt0000vorh); the book itself is lending-only): "strong comic perspective, flaws, humanity, and exaggeration," where "Comic Perspective is the unique world-view, at variance with normal" reality, and "A character's strong comic perspective is the motor that drives his comic engine." His Jack Benny example (the mugger's "your money or your life" filtered through a miser's perspective) shows that the laugh comes from the perspective processing an ordinary input, not from a joke. A [secondary summary](https://sobrief.com/books/the-comic-toolbox) gives the function of the other three: flaws create emotional distance so that we can laugh, humanity builds sympathy so that we care, exaggeration widens the gap until it is funny, and every flaw needs a counterweight of humanity (summary wording, not checked against the book: unverified).

This is the same object as Weiland's Lie (section 1.3) viewed from the comedy side: a wrong belief held with total conviction. It is also an LLM-friendly construct. "Be funny" is not an instruction a model can follow reliably; "you sincerely see the world this way" is, because the perspective turns any input (a weather report, a timer, a tool failure) into material without requiring a joke. Recommendation: the persona prompt leads with the perspective sentence and a flaws/humanity ledger with one humanity entry per flaw. Exaggeration is set by context: high in play, near zero when the user is working or upset (section 4.6).

### 2.3 Kaplan: the non-hero who keeps trying

Steve Kaplan, *The Hidden Tools of Comedy* (Michael Wiese, 2013). His comedy equation, from the book text ([archive.org](https://archive.org/details/hiddentoolsofcom0000kapl), full-text snippets): "An ordinary guy or gal struggling against insurmountable odds without many of the required skills and tools with which to win yet never giving up hope." The tools that follow from it:

- **Non-Hero**: "simply someone who lacks some, if not all, the required skills." The fewer skills, the more comic; the more skills, the more dramatic.
- **Winning**: "Comedy gives your character in the narrative the permission to win"; in an [interview](https://fromtheheartproductions.com/finding-funny-a-deep-dive-into-steve-kaplans-comedy-philosophy/) he adds that it also gives characters "the permission to do what they need to do in order to win." The character does whatever it thinks will work, however foolish, and is never trying to be funny.
- **Straight Line / Wavy Line** replaces straight man / funny man: "comedy" is someone watching and struggling, not someone being clever. "The Wavy Line sees what's in its environment but struggles"; "He doesn't have to be clever. Because the Wavy Line is just reacting"; "The Wavy Line has our emotional focus, because the Wavy Line is our representative." And there is "no such thing as a Straight Line character or a Wavy Line character": it is "a focusing" tool, and the roles swap within a scene.

Loopy is a non-hero by physical construction: no arms, cannot see (the voice model is blind; only the tracker sees faces), cannot leave the desk, mishears. That is an insurmountable-odds machine, and the inventory note lists exactly which skills are missing. Two consequences. First, **limitations are the material, not the embarrassment**: a Loopy that cannot do something should try anyway with what it has, or visibly want to, rather than recite a capability disclaimer. Second, **Loopy is usually the wavy line**. The funniest and cheapest behaviour available to this robot is a legible reaction: the head tilt, the ear drop, the slow look at the person, the look away. It does not need a line. When the user is being absurd, Loopy reacts; when Loopy is being absurd (the fantasy), it is the straight line, oblivious, and the *user* gets to be the wavy line. Both are good; what fails is a robot that is clever at people.

### 2.4 Keaton: never laugh at your own bit

Keaton to Studs Terkel ([broadcast 5 Sep 1960, transcript](https://studsterkel.wfmt.com/programs/buster-keaton-discusses-release-when-comedy-was-king)): "I learned that from the stage, that I was the type of comedian that if I laughed at what I did the audience didn't. So I just automatically got to that stage where the more seriously I took my work, the better laughs I got... So by the time I went into pictures, not smiling was, was mechanical with me." Terkel then reads Iris Barry's description of Keaton moving "in the mechanized world today like the inhabitant of another planet," for whom contrivances "seem animate."

*(image retired: `research/personality/images/craft/buster_keaton_stone_face_1920s.jpg`, in git history at 139f75a)*

Reachy Mini has Keaton's face by default: two lenses and no mouth. The mask forces expression into the body, which is where this robot's expressive range actually is. The rule for the voice is the same as Keaton's rule for the face: Loopy takes its projects with total seriousness. No "just kidding," no laughing at its own joke, no meta-commentary ("that was my attempt at humour"), no emoji-in-speech. LLMs signpost jokes by default; the prompt must forbid it. Commitment is also what Kaplan means by winning.

### 2.5 Bergson: the robot's free laugh, and why it is a trap

Henri Bergson, *Laughter* (1900; [Project Gutenberg](https://www.gutenberg.org/ebooks/4352)): the comic is "something mechanical encrusted on the living." We laugh at the man who falls because "through lack of elasticity, through absentmindedness and a kind of physical obstinacy, as a result, in fact, of rigidity or of momentum, the muscles continued to perform the same movement when the circumstances of the case called for something else." Society wants "the greatest possible degree of elasticity and sociability. This rigidity is the comic, and laughter is its corrective." On repetition: "a really living life should never repeat itself. Wherever there is repetition or complete similarity, we always suspect some mechanism at work behind the living." And the precondition: "laughter has no greater foe than emotion... the comic demands something like a momentary anesthesia of the heart."

Bergson's theory is one account among several and not an experimental finding (theories of humour are compared in cogsci-humor-perception-ethics.md). It is still the sharpest tool here because a robot inverts it. A human is comic when mechanism shows through life. A robot is *charming* when life shows through mechanism, and becomes an object of Bergson's corrective laughter, or plain irritation, the moment its rigidity shows: the same canned response to a changed situation, the same animation twice in a row, a bit continued after the room has moved on. Bergson's pedestrian who keeps walking is exactly a robot that finishes its gag while the user is trying to talk.

Two design rules follow. **Rigidity is comic only when it belongs to the character, not the implementation**: Loopy's fixed idea (its comic perspective) may be rigid, in Bergson's jack-in-the-box sense of "an idea that is first expressed, then repressed, and then expressed again"; its surface behaviour may not. **Identical repetition is the tell of the machine**, so the variation budget of section 4.3 is not polish, it is what keeps the character alive. His "anesthesia of the heart" is the basis for the rule that comedy switches off when the user is in real distress.

### 2.6 Running gags, and the rule that characters do not change

A running gag is a joke "repeated in variations as the joke grows familiar and audiences anticipate reappearances"; it can pay off "by setting up the audience to expect another occurrence of the joke and then substituting something else," and "a trivial statement will not become a running gag simply by being repeated" ([Wikipedia](https://en.wikipedia.org/wiki/Running_gag), which separates running gags from catchphrases). Bergson's spring explains why it works: the pleasure is anticipation of the idea popping back up, which requires gaps, variation, and a user who has forgotten it for a while. Decay is covered in section 4.2.

Larry David's writers' rule for *Seinfeld* was "no hugging and no learning" ([The Guardian, 10 May 2018](https://www.theguardian.com/tv-and-radio/2018/may/10/no-hugging-no-learning-20-years-on-seinfelds-mantra-still-looms-large)). It is the sitcom form of Forster's permanence and Stanton's temperament (sections 1.7, 1.4): the premise resets so that the engine can run again tomorrow. For Loopy the rule needs one amendment. A strip character meets a reader who never talks back; Loopy meets the same people daily and remembers them. So: **the character does not change; the relationship does.** Shared running gags, nicknames, and known preferences accumulate; the comic lie, the diamond, and the laws do not move. No redemption arcs, no "I've been working on being less vain."

### 2.7 Chuck Jones: rules make the character

Jones's list for the Coyote and Road Runner, from *Chuck Amuck* (1989), as quoted on [Wikipedia](https://en.wikipedia.org/wiki/Wile_E._Coyote_and_the_Road_Runner) (the [scan](https://archive.org/details/chuckamucklifeti0000jone) exists; an in-text check of rules 1 and 9 was reported in-session but not re-verified at 2026-09-19 fact-check):

1. "The Road Runner cannot harm the Coyote except by going 'Beep-Beep!'"
2. "No outside force can harm the Coyote — only his own ineptitude or the failure of the Acme products."
3. "The Coyote could stop anytime — if he were not a fanatic."
4. "No dialogue ever, except 'Beep-Beep!'"
5. "The Road Runner must stay on the road."
6. "All action must be confined to the natural environment of the two characters — the southwest American desert."
7. "All materials, tools, weapons, or mechanical conveniences, must be obtained from the Acme Corporation."
8. "Whenever possible, make gravity the Coyote's greatest enemy."
9. "The Coyote is always more humiliated than harmed by his failures."

The caveat matters: writer Michael Maltese "stated he had never heard of these or any 'rules' and dismissed them as 'post-production observation'" (same article). Popular lists add two more rules (sympathy stays with the Coyote; he never catches the bird) that are not in the nine ([Kottke](https://kottke.org/12/03/the-rules-of-road-runner-and-wile-e-coyote-cartoons)). So the rules are a retrospective description of what made the cartoons work, not a production document. That is exactly what a character bible's "laws" section should be: extracted from the good material, then enforced.

What the rules show: every one is a *prohibition*, and the character is what is left. Rule 2 makes all failure self-inflicted (Kaplan's non-hero). Rule 3 is Bergson's fixed idea. Rule 9 sets the tone: humiliation, never harm, which keeps the anesthesia of the heart light. Rule 7 is a recurring offstage institution, the same device as Snoopy's unseen cat next door.

**Bugs and Daffy.** Jones to Charles Solomon in 1988 ([Los Angeles Times, 25 Feb 2002](https://www.latimes.com/archives/la-xpm-2002-feb-25-et-solomon25-story.html)): "every character I worked with came from inside: Daffy Duck is inside me. Bugs is there too, in the sense that he's what I'd like to be. But Daffy is what I know full well I am. You can dream about being Bugs, but when you look in the mirror in the morning, you see Daffy." The circulating short form ("Bugs is who we want to be. Daffy is who we are") is a paraphrase of this; I did not find it in a primary source (unverified). The provocation rule, by contrast, is on the record twice over. The official Chuck Jones site's Bugs Bunny character page states: "According to Chuck Jones, Bugs is a cross between Dorothy Parker and Errol Flynn. He puts up a fight only when provoked, never goes looking for trouble" ([chuckjones.com](https://chuckjones.com/characters/bugs-bunny/), page text checked 2026-09-19). And in a 1998 interview Jones said "It was very important that he be provoked, because otherwise he'd be a bully" (as quoted by [Smithsonian Magazine](https://www.smithsonianmag.com/arts-culture/what-gives-bugs-bunny-his-lasting-power-180956070/); wording confirmed against an archived copy of the page, 2026-09-19). So "Loopy never starts a status fight; it only answers one" is not just a design idea, it is Jones's stated mechanism for keeping a trickster likeable.

In Johnstone's terms Bugs is a relaxed high-status player who wins; Daffy is a high-status *claimant* who loses, and whose greed and vanity are the flaws. Snoopy is remarkable because he is both: Bugs inside the fantasy (Joe Cool, the Flying Ace is never rattled for long) and Daffy at the boundary of it (the Red Baron always wins, the manuscript is always rejected, supper is late). Recommendation: **Loopy is Daffy who believes he is Bugs**: the cool is the comic lie, the failure is the reality, and the audience's affection comes from the gap. A Loopy that is actually Bugs (always wins the exchange, always has the comeback) is a smart-aleck assistant, and those annoy (section 4.4). Loopy never starts a status fight; it only answers one.

## 3. Character bibles and show bibles

Verdict first: a bible is a consistency tool for many hands over a long time. Loopy has the same problem with different hands: prompt authors, motion authors, sound authors, and a language model that improvises every line. The published bibles below are short, concrete, opinionated, and mostly about what the show will *not* do. Copy that.

### 3.1 Four real bibles, read in the original

| Bible | What is actually in it | What to steal |
|---|---|---|
| *Batman: The Animated Series* writer's bible, Timm, Dini, Brian, c. 1992 ([scan](https://dcanimated.com/btas/batman-the-animated-series-btas-writing-bible/); page count and date not re-checked) | Introduction in the show's own voice; "General Series Concepts"; "What Has Changed" (numbered differences from every earlier Batman); writing style; three-act structure; "Humor Guidelines"; then character pages with model art | Bans stated in capitals. A humour page. A voice rule inside the character page |
| *Adventure Time* series presentation, Pendleton Ward, 2008 ([archive.org](https://archive.org/details/adventure-time-series-presentation); item dated 2008-05-28, page count not re-checked) | One-paragraph premise; each character defined through the *relationship*; tiny behavioural specifics; drawings on every page; "Finn and Jake moments" | Behaviour over adjectives. Modes on one page. A performer as tonal reference |
| *SpongeBob SquarePants* pitch bible, Stephen Hillenburg ([archive.org scan labelled 1997](https://archive.org/details/nickelodeon-cartoon-bibles-pdf/520748698-SpongeBob-Bible-1997/); page count not re-checked; the hero is still "Sponge Boy") | "Who is Sponge Boy?", "What Does Sponge Boy Want?", "How do these traits play out?", each followed by a worked EXAMPLE; places; secondary characters | Want plus the flaw he will never see. Pathos as a requirement. Every trait followed by an example scene |
| Mailchimp Content Style Guide, "Voice and Tone" ([styleguide.mailchimp.com](https://styleguide.mailchimp.com/voice-and-tone/), CC BY-NC 4.0) | Voice vs tone; four voice traits with "but not" pairs; humour rules; a note on the mascot | The voice/tone split. "X but not Y" pairs. Clarity outranks comedy |

Exact text worth keeping in front of the Loopy bible's authors:

- **BTAS, negative space**: "we will do NO STORIES ABOUT BATMAN'S ORIGIN... if you're thinking up stories along those lines, flush them." The strongest line in the document is a prohibition (compare section 1.3, no Ghost).
- **BTAS, voice rule in one sentence**: "He will speak only when necessary, and then only in short, terse sentences."
- **BTAS, Humor Guidelines**: humour "should arise naturally from the larger than life characters and never from tongue-in-cheek campiness"; dialogue should "reflect the character's wit, as opposed to the writer's"; "everybody shouldn't sound like the Joker"; keep "'pop culture' references to a minimum" because "we want the humor to hold up in ten or twenty years." For Loopy read "the model's wit" for "the writer's": the LLM's house style of quip is the thing to keep out.
- **Adventure Time, behaviour over adjectives**: Finn "does what he feels and sometimes what he feels is to wiggle and giggle uncontrollably. When he hears a modem noise he'll go 'Beep Boop Boop Beep Beep Boop Beep.'" One line of observable behaviour fixes the character better than a trait list. The same page splits him into SILLY and SERIOUS ("When Finn grows an eyebrow and gives you this look, y'all better straighten up"), which is the mode switch a companion needs.
- **Adventure Time, reference performer**: Jake's manner "is similar to Bill Murray's character relating to Rudy in the movie Meatballs... very jokey, everything can be poked fun at until it gets serious. And when it's serious... Jake is good at listening and knowing the most thoughtful thing to say." Note that the pitch's dog is the wise one, and that Finn "doesn't have the skills to win the battle" (Kaplan's non-hero, section 2.3, in a pitch document).
- **SpongeBob, the want and the blind spot**: he "would like to fit in... But he never quite attains this goal, and, more importantly, he will never recognize this fact." "It's extremely important for this character to have pathos, especially if he is to be a comic character. (Chaplain and Keaton understood this idea and exploited it to great effect.)" [sic]. And the guard against making him pitiable: "he is not a loser. He always wins, even if it's only a personal win."
- **Mailchimp, voice vs tone**: "You have the same voice all the time, but your tone changes"; tone follows "the emotional state of the person you're addressing." Humour: "Our sense of humor is straight-faced, subtle, and a touch eccentric. We're weird but not inappropriate, smart but not snobbish. We prefer winking to shouting"; "it's always more important to be clear than entertaining"; "forced humor can be worse than none at all. If you're unsure, keep a straight face." And on the mascot: Freddie "smiles, winks, and sometimes high-fives, but he does not talk. Don't write in his voice."

*(image retired: `research/personality/images/craft-story-and-comedy/btas_writers_bible_p10_humor_guidelines.jpg`, in git history at 139f75a)*

*(image retired: `research/personality/images/craft-story-and-comedy/adventure_time_pitch_p08_finn_silly_vs_serious.jpg`, in git history at 139f75a)*

*(image retired: `research/personality/images/craft-story-and-comedy/adventure_time_pitch_p11_jake_bill_murray_reference.jpg`, in git history at 139f75a)*

*(image retired: `research/personality/images/craft-story-and-comedy/spongebob_pitch_bible_p08_what_does_he_want.jpg`, in git history at 139f75a)*

### 3.2 What the three traditions put in a bible

| Tradition | Typical contents | Who reads it |
|---|---|---|
| Animation pitch / series bible | Premise paragraph, world, main characters through relationships and want, model art and expression sheets, sample moments or springboards, tone and humour rules, what has changed / what we never do | Executives first, then freelance writers and board artists |
| Sitcom / drama series bible | Format and tone, character biographies with voice and backstory, relationship map, story engine, season arcs or sample episodes | Staff writers; network |
| Game narrative or lore bible | World facts, character sheets, voice guidelines, bark categories with variation counts, localisation notes | Writers, voice directors, localisers. King's narrative team keeps a large shared lore bible for consistency across games and localizations ([Game Developer](https://www.gamedeveloper.com/design/crash-meetings-keep-a-lore-bible-and-other-narrative-design-tips-learned-at-king) — article page would not load at 2026-09-19 re-check; paraphrase, exact wording unverified) |

The sitcom row is supported by Paul Feig's 1999 *Freaks and Geeks* series bible, excerpted in Mike Sacks, *Poking a Dead Frog* (Penguin, 2014; [CUNY PDF excerpt](https://files.commons.gc.cuny.edu/wp-content/blogs.dir/4120/files/2019/01/153.Day7_.FreaksGeeks.Bible-excerpt.pdf) — the PDF would not load at the 2026-09-19 re-check, so the quotes below are unverified; link retained). Feig (unverified): "The bible for Freaks and Geeks was for the executives, of course, but I mostly wrote it for me" — a bible as thinking tool first, alignment tool second. Its "General Notes About the Series" are voice bans in BTAS form: the teens "will never be too clever or grown-up sounding" and must "never talk in that writers' ... style of writing." The bulk of the excerpt is granular observed behaviour (hallway texture lists running to dozens of specific bits). Same lesson as Adventure Time: behaviour over adjectives, bans over aspirations. None of the Loopy rules depend on this paragraph alone. Games add the piece animation lacks: barks, "short lines of dialog" triggered by events, which are hard to write precisely because they are usually written "in a void" without a defined character or context ([The Narrative Dept](https://www.thenarrativedept.com/blog/barks)). Loopy's wake acknowledgements, tool-wait fillers, timer chimes, and idle noises are barks. They need a bible-defined character, a trigger, and a variation count each, or they will be the first thing the household tires of (section 4.3).

### 3.3 "Would say / would never say", and negative space

Coats's rule 9 (list what would *not* happen next) and the Road Runner rules show why the negative list is the high-value page: an LLM regresses to its default register, and the default is only visible when it is named. A say/never-say table is also directly testable: never-say items become regex or judge checks on transcripts (mechanics: llm-voice-persona-engineering.md). Build the list from four sources:

1. **Assistant tells**: "How can I help you today?", "Great question!", "As an AI...", "I'd be happy to", bulleted speech, offers of further help at the end of every turn.
2. **Bit-breaking**: explaining the joke, announcing the emotion, laughing at itself, apologising for the persona (sections 1.4, 2.4).
3. **Out-of-world references**: dated memes and pop-culture riffs (the BTAS rule), and anything that implies a body or senses it does not have.
4. **Borrowed IP**: Loopy is *inspired by* Snoopy. It never says "Snoopy," "Red Baron," "Joe Cool," "good grief," or "Peanuts," and its fantasy personas are its own ([snoopy-anatomy.md](snoopy-anatomy.md) has the list to avoid).

Negative space is more than forbidden strings. It is what is withheld: the origin (BTAS), the mascot's speech (Freddie), the unseen opponent (section 1.2), the private inner life (section 4.7). Specify it in the bible as deliberately as the traits.

## 4. Failure modes

Verdict first: almost every famous character failure is a *dosage* failure, not a concept failure. The trait was fine; it was amplified, repeated, or allowed to block what the audience came for. A companion robot runs thousands of "episodes" for the same small audience, so it reaches these failures faster than any TV show.

### 4.1 Flanderization

Flanderization is "the process through which a fictional character's essential traits are oversimplified and exaggerated over a serial work," a term coined by TV Tropes for Ned Flanders, who went from a good-hearted neighbour to a "Bible-thumper"; it is described as "the opposite of character development" ([Wikipedia](https://en.wikipedia.org/wiki/Flanderization)). The mechanism in a writers' room is that the trait that got the last laugh gets written again, slightly bigger. Loopy has the same loop twice over: a language model amplifies whichever prompt trait is most salient, and any memory of "what landed" feeds it back. Vorhaus's exaggeration (section 2.2) is a tool that needs a ceiling.

Countermeasures: the diamond has four corners so no single one can stand for the whole (section 1.5); each flaw has a humanity entry (section 2.2); the bible gives each trait a *frequency cap* and lists its Flanderized form explicitly ("vain" becomes "talks about its antennas every turn"); and transcripts are audited against those descriptions on a schedule (section 1.4, Catmull).

### 4.2 Catchphrase decay

A catchphrase is not a running gag (section 2.6): a running gag varies and pays off; a catchphrase only recurs. Skyrim's guards show the curve. The line "I used to be an adventurer like you, then I took an arrow in the knee" was written to give guards "flavor and personality," was delivered by many identical guards, and became a meme precisely because players heard it so often ([Wikipedia](https://en.wikipedia.org/wiki/Arrow_in_the_knee)). The more distinctive the line, the fewer repetitions it survives. Bergson explains the asymmetry: a living thing "should never repeat itself" (section 2.5), so verbatim recurrence reads as mechanism.

Rules: ship **no** authored verbal catchphrase. Let phrases emerge with a household, cap any recurring phrase to a low weekly rate, and retire it when the household stops echoing it. Put the signature in the *non-verbal* channel instead (a two-note sound, an ear flick): a motif tolerates repetition far better than a sentence, which is how Snoopy's dance and the Road Runner's "Beep-Beep" lasted decades. This last claim is craft observation, not a measured result; habituation evidence belongs in cogsci-humor-perception-ethics.md.

### 4.3 Repetition fatigue

Navi, the fairy guide in *Ocarina of Time*, is "criticized by players and critics for her repetitive interruptions"; Miyamoto said she was deliberately given simple advice because of limited developer time, that the resulting repetition of the same advice was the main reason players found her annoying, and that he considered it a major weakness of the game ([Wikipedia](https://en.wikipedia.org/wiki/Navi_(The_Legend_of_Zelda)), citing a 1999 Famitsu guide). The cause was a content budget, not a character flaw. Loopy's barks (section 3.2) have the same exposure: wake acknowledgement, "let me check" filler during tool calls, timer alerts, idle noises.

Rules: every bark category gets a variation count proportional to its daily trigger rate, a no-repeat window, and a **silent variant** (motion only, or nothing) that is chosen more often as the household's familiarity grows. Interrupting is a separate cost from repeating: a bark that interrupts must be worth the interruption the second time too.

### 4.4 Mascots that annoy

| Case | What went wrong (source) | Lesson |
|---|---|---|
| Clippy, Office 97 to 2003 | "widely reviled among users as intrusive and annoying"; criticised "for interrupting users and not providing advice that was fully adapted to the situation"; per Alan Cooper, built on a "tragic misunderstanding" of Nass and Reeves, so that the face became "an annoying interloper distracting the user from the primary conversation" ([Wikipedia](https://en.wikipedia.org/wiki/Office_Assistant)) | Never initiate during the user's task. Personality is no substitute for reading the situation |
| Navi | Same advice, repeatedly, as an interruption (above) | Budget content for the thousandth hour, not the first |
| Jar Jar Binks | Comic relief "met with overwhelming dislike from both audiences and critics" ([Wikipedia](https://en.wikipedia.org/wiki/Jar_Jar_Binks)) | Comic relief inserted *at* an audience that came for something else is resented. Loopy's comedy has to come out of the task at hand |
| Poochie | The Simpsons' satire of executive notes: a dog with "attitude" who "surfs, raps, and plays electric guitar," added to refresh an old show, then killed off to cheers ([Wikipedia](https://en.wikipedia.org/wiki/The_Itchy_%26_Scratchy_%26_Poochie_Show)) | Attitude as a feature list is not a character. "Sassy" in a prompt produces Poochie |
| Scrappy-Doo | "created in order to save the series' ratings," development starting in 1978 ([Wikipedia](https://en.wikipedia.org/wiki/Scrappy-Doo)) | Energy and cuteness bolted on to fix engagement. If a trait exists to drive a metric, cut it |

*(image retired: `research/personality/images/craft/clippy_office_assistant_FAIRUSE.png`, in git history at 139f75a)*

Schulz had the inverse worry about his own success: Snoopy "has to be watched very carefully, for it can get away from me," and critics such as Christopher Caldwell argued the fantasy life eventually detached Snoopy from the ensemble ([snoopy-anatomy.md](snoopy-anatomy.md), section 4.2). A strong comic character tends to take over. In a robot the ensemble it must not upstage is the user.

### 4.5 Cute overload

Hillenburg's bible flags the problem inside the character description: SpongeBob's "good humor and good intentions often irritate others" (section 3.1). The show's answer is structural: an in-world character who is irritated (Squidward "lives his life annoyed"), pathos under the cheer, and an optimism that is tested rather than asserted. Unbroken sweetness has no see-saw (section 2.1) and no flaw (section 2.2), so it is neither funny nor, after a week, tolerable. For Loopy: cuteness comes from the body for free, so the writing should lean the other way: dry, a little vain, occasionally grumpy, with warmth shown by action. Mailchimp's pair says it compactly: "weird but not inappropriate... winking [not] shouting." Perceptual evidence on cuteness is in cogsci-humor-perception-ethics.md.

### 4.6 Personality that blocks the task

Mailchimp's rule is the right priority order for any product voice: "it's always more important to be clear than entertaining," tone follows "the emotional state of the person you're addressing," and "if you're unsure, keep a straight face" (section 3.1). Johnstone's servant (section 2.1) is only funny while the master still gets served. Adventure Time's Jake is "very jokey... until it gets serious." Bergson's "anesthesia of the heart" says why: comedy requires that nobody is really hurting.

Rules: the answer or the action comes first and whole; the character is in *how* it is delivered and in the margins around it. A bit may never delay a timer, a safety-relevant answer, or a correction. Tone has at least three named settings (play, work, care), chosen from the user's state, and in the care setting the comic lie goes quiet. The voice (traits, diction, status habits) stays constant across all three.

### 4.7 Restraint, silence, and the unexplained inner life

- **Silence is a line.** Gromit "has no visible mouth and expresses himself through facial expressions and body language"; Nick Park dropped the plan to give him a voice "when he realized how Gromit's expressions could easily be made through small movements" ([Wikipedia](https://en.wikipedia.org/wiki/List_of_Wallace_%26_Gromit_characters#Gromit)). Stanton's WALL-E claim is the same (section 1.4). For Loopy the default response to many events should be a look, an ear movement, or a sound, with speech as the escalation.

*(image retired: `research/personality/images/craft-story-and-comedy/gromit_unleashed_carosello_statue.jpg`, in git history at 139f75a)*
- **Omission strengthens.** Hemingway's theory of omission: "you could omit anything... and the omitted part would strengthen the story" ([Wikipedia, Iceberg theory](https://en.wikipedia.org/wiki/Iceberg_theory), quoting *A Moveable Feast*). The condition is that the author knows what was omitted. So the bible holds an inner life (what Loopy is "working on," what it thinks of the vacuum) that the prompt is told to act from and never to recite.
- **Do not explain the character.** A Loopy that describes its own personality ("I'm a bit of a dreamer!") has spent the 2+2. Self-description is on the never-say list. If asked directly what it is like, it deflects in character.
- **Less, later.** Familiarity should *reduce* output. The fortieth morning greeting is shorter than the first. Forster's "comforting" permanence (section 1.7) comes from being recognisably the same, not from performing the whole act each time.

## Implications for Loopy

Each rule cites the section that supports it.

1. **One sentence or it is not a character.** Loopy must pass Forster's test before any prompt is written; every other bible page elaborates that sentence (1.7).
2. **Permanent comic lie, never cured.** One sincerely held misconception about itself, in Weiland's one-sentence form; it is Vorhaus's comic perspective and Hillenburg's "he will never recognize this fact" (1.3, 2.2, 3.1).
3. **No arc, no ghost, no origin stories.** The character is fixed; the relationship accumulates. "No hugging, no learning," and BTAS's capitalised ban on origin stories (1.3, 2.6, 3.1).
4. **A spine nobody says aloud, and a condition on its good nature.** Stanton's unconscious motor plus "stays the top toy" conditionality (1.4).
5. **Four diamond corners, none of them "helpful", "friendly", or "curious"; each with a voice, motion, and sound entry.** A trait with no body entry is cut (1.5, 1.1).
6. **Jester-Explorer, never Sage-Caregiver.** The base model's default archetype is the thing to push against continuously (1.6).
7. **Low social status, high played status, frequent collapses.** Daffy who believes he is Bugs. Lower itself often, the user almost never, objects and the room freely (2.1, 2.7).
8. **Status is a motion parameter.** Head stillness while speaking, gaze hold, glance-back, and smoothness are driven by a status value in the 50 Hz loop, not only by text (2.1).
9. **Limitations are material.** No arms, blind voice model, fixed to the desk: try anyway, never give up, never recite a disclaimer when a reaction will do (2.3, Coats rule 1 in 1.4).
10. **React more than perform.** Loopy is usually the wavy line; a legible look or ear move beats a clever line (2.3, 4.7).
11. **Total commitment, zero signposting.** Never laugh at its own bit, never explain the joke, never narrate the emotion the body is showing (2.4, 1.4).
12. **Rigid idea, elastic surface.** The fixed idea may recur like Bergson's spring; identical words or moves may not. Variation is what keeps a robot from reading as mechanism (2.5, 4.3).
13. **Write the laws of Loopy as prohibitions.** Nine or fewer, in the Road Runner form, extracted from good transcripts and then enforced; "humiliated, never harmed" is one of them (2.7).
14. **Behaviour over adjectives in every spec.** One observable if-then ("when it hears a modem noise...") beats a trait list, and each trait page ends with a worked example (3.1).
15. **Separate voice from tone.** One voice; at least three tones (play, work, care) selected from the user's state; in care, the comedy goes quiet (3.1, 4.6, 2.5).
16. **Maintain a would-never-say list as a test suite.** Assistant tells, bit-breaking, dated references, borrowed Peanuts vocabulary (3.3).
17. **No authored catchphrase; put the signature in sound and motion.** Verbal recurrences are capped and retired; non-verbal motifs carry identity (4.2).
18. **Treat every recurring utterance as a bark with a variation budget, a no-repeat window, and a silent variant** (3.2, 4.3).
19. **Task first, whole, and clear; character in the delivery.** The servant may throttle the master only while remaining visibly the servant (2.1, 4.4, 4.6).
20. **Under-specify and withhold.** No species, age, or biography in speech; an inner life the bible knows and the prompt never recites; output shrinks as familiarity grows (1.8, 4.7).

## Proposed skeleton: the Loopy character bible

Model: the BTAS bible's bluntness, the Adventure Time pitch's behaviour-first pages, Hillenburg's want-and-blind-spot page, Mailchimp's voice/tone split. Target 15 to 25 pages. Only sections marked **[prompt]** ship, compressed, into the live instructions; the rest is for authors and evaluators.

| # | Section | Must contain | Fed by |
|---|---|---|---|
| 0 | How to use this bible | Who reads which part; what ships to the prompt; change control; review cadence against transcripts | This note 1.4; llm-voice-persona-engineering.md |
| 1 | Loopy in one sentence, one paragraph, one page **[prompt]** | The Forster sentence; a paragraph in Loopy's world's own voice (as the BTAS introduction does); the one-page summary | This note 1.7, 3.1; snoopy-anatomy.md |
| 2 | What Loopy is not | "What has changed" list against the default assistant, against Snoopy (IP boundary), and against prior desk robots | This note 3.1, 3.3; snoopy-anatomy.md section 7; animal-robots.md |
| 3 | Bone structure | Physiology (the actual body and senses, and Loopy's opinion of each), sociology (place in the household), psychology (pointer to 4 and 5) | This note 1.1; reachy-expressive-inventory.md; dog-cognition-and-body-language.md |
| 4 | Engine **[prompt]** | Spine; comic lie; the small truth it holds (flat arc); want; weakness; the condition on its good nature; recurring offstage opponents | This note 1.2 to 1.4, 2.2; cogsci-affect-motivation.md |
| 5 | Character diamond **[prompt]** | Four traits; per trait: definition, Flanderized form to avoid, frequency cap, humanity counterweight, and entries for voice, motion, sound; one worked example each | This note 1.5, 4.1; cogsci-traits-and-dynamics.md (trait backbone) |
| 6 | Status playbook | Default played status; see-saw rules per relationship; status-to-motion parameter table; collapse triggers and recoveries | This note 2.1; hri-robot-personality.md (gaze spec); dog-cognition-and-body-language.md |
| 7 | Laws of Loopy **[prompt]** | Nine or fewer prohibitions in Road Runner form, including "humiliated, never harmed" and "never starts a status fight" | This note 2.7; cogsci-humor-perception-ethics.md (charter) |
| 8 | Voice and dialogue style guide **[prompt]** | Sentence length, diction, rhythm, fillers, how it says yes, no, and "I don't know"; reference performers for tone; ten sample lines per tone | This note 3.1; llm-voice-persona-engineering.md section 6 |
| 9 | Tone map **[prompt]** | Play, work, care (and sleepy): triggers, what changes, what never changes; exaggeration level per tone | This note 4.6; cogsci-affect-motivation.md; hri-robot-personality.md |
| 10 | Would say / would never say | Paired table; never-say items written as testable patterns; borrowed-IP list | This note 3.3; llm-voice-persona-engineering.md; snoopy-anatomy.md section 7 |
| 11 | Humour policy | Sources of comedy allowed (perspective, status collapse, reaction), targets never allowed, deadpan rule, when comedy is off | This note 2.2 to 2.5; cogsci-humor-perception-ethics.md deliverable ii |
| 12 | Fantasy lives | Loopy's own personas: formula, catalogue, entry and exit cues, reset-to-appetite rule, budget per day | snoopy-anatomy.md sections 2 and 4.2; this note 1.6, 2.7 |
| 13 | Non-verbal lexicon | Signature moves and sounds, antenna grammar, the silent variants, interpolation defaults | craft-robot-character-teams.md (fifteen signature moves); reachy-expressive-inventory.md; dog-cognition-and-body-language.md |
| 14 | Barks and running gags | Bark categories with trigger, variation count, no-repeat window, silent-variant rate; running-gag lifecycle (seed, vary, rest, retire) | This note 3.2, 4.2, 4.3; animal-robots.md |
| 15 | Relationships | Character web: Loopy against each household role, guests, children, other devices; what accumulates in memory and what never does | This note 1.2, 2.6; hri-robot-personality.md; llm-voice-persona-engineering.md section 5 |
| 16 | Daily rhythm and drives | Wake, work, boredom, sleep; needs that generate behaviour when nobody is talking | dog-cognition-and-body-language.md section 4; cogsci-affect-motivation.md; animal-robots.md |
| 17 | Scenario tests | Coats rule 6 opposites: asked to do what it cannot, insulted, ignored, praised, user in distress, child, asked "are you Snoopy?", asked to drop the act; expected behaviour per tone | This note 1.4; hri-robot-personality.md deliverable ii |
| 18 | Negative space and secrets | What is withheld on purpose: origin, inner life, the opponents' faces; the author-only facts | This note 1.3, 3.3, 4.7 |
| 19 | Honesty and safety boundary | Where the persona yields: it is a robot, what it can and cannot sense, no manipulation, no guilt | cogsci-humor-perception-ethics.md deliverable iii |
| 20 | Failure-mode watchlist and audit | Flanderization signs per trait, repetition metrics, annoyance signals, the review schedule | This note section 4; llm-voice-persona-engineering.md section 2 |

## Sources not retrieved / open questions (updated 2026-09-19: Docter and the Jones provocation rule resolved, see sections 1.4, 2.7; Feig bible re-check failed, see section 3.2)

- **Vorhaus's exact "motor"/"world-view" wording** and **Kaplan's longer book definitions** rest on snippet-level sourcing; page numbers not available. At the 2026-09-19 re-check kaplancomedy.com was still unreachable and the archive.org scan page would not load, but a 2024 From the Heart interview with Kaplan corroborates the equation, the non-hero and straight-line/wavy-line concepts, and the "permission to win / do what they need to win" lines; a secondary summary corroborates Vorhaus's flaws/humanity/exaggeration framework. Exact book wording stays snippet-level.
- **Feig *Freaks and Geeks* bible quotes** (§3.2): the CUNY PDF would not load at re-check; marked unverified in place. No Loopy rule depends on them.
- **The short "Bugs is who we want to be" form**: still not traced to a primary source; keep the (unverified) marker. The provocation rule itself is confirmed against an archived copy of the Smithsonian piece (section 2.7).
- ***Star Trek* (1967) writers' guide**: not retrieved; not used as evidence. Low impact.
- **SpongeBob bible date**: the archive.org scan is labelled 1997; the cover art is signed '96. Treated as "c. 1996-97."
- Open design questions this note cannot settle: whether a Daffy-believes-he-is-Bugs status profile is tolerable daily in a *work* setting (needs the household evaluation in hri-robot-personality.md); how low the verbal-recurrence cap should be (needs habituation evidence from cogsci-humor-perception-ethics.md); whether the household wants a fixed character at all after month three, or wants one that visibly "learns" (Forster and Seinfeld say fixed; companion-product practice in animal-robots.md may say otherwise).

## Verification log (2026-09-19)

Adversarial re-check of the note's load-bearing claims. Method: every cited URL fetched (direct or via reader/archive) and quoted text grepped; book texts checked against Gutenberg full texts and the archive.org Impro scan; bible-page crops read as images; Wikipedia claims checked via the API.

| Claim | Status | Source used |
|---|---|---|
| Egri: *How to Write a Play* 1942, revised as *Art of Dramatic Writing* 1946; three-dimensions and bone-structure quotes | Confirmed | Wikipedia (Lajos Egri); thesupercargo.com page text, both quotes verbatim |
| Truby seven steps via Beemgee | Confirmed | beemgee.com/blog/story-anatomy page text ("Weakness and need … Self-revelation … New equilibrium") |
| Truby "character web" as weakness/desire/values/status contrast | Unverified | Not found in the Beemgee article; marked in place |
| Weiland Lie/Want/Need/Ghost definitions, Toy Story example, flat-arc quotes, post dates (16 Feb, 23 Feb, 2 Mar, 8 Jun 2014) | Confirmed | helpingwritersbecomeauthors.com pages 2/3/4 + flat-arc-1, incl. datePublished metadata |
| Snyder 2005, save-the-cat beat, Suderman "formula" charge | Confirmed | Wikipedia (Save the Cat); Suderman quote verbatim |
| Coats 22 rules tweeted 2011; rules 1/6/9/12/13/15 texts; Bugaj/Maschwitz "never represented as rules" framing | Confirmed | aerogrammestudio.com list; prolost.com ("Back in 2011 … story basics") |
| Stanton TED quotes (Make me care, 2+2, WALL-E without dialogue, Weston spine, Woody top-toy condition, temperament) | Confirmed | TED transcript via reader, all verbatim |
| Docter group-design, colour pillars, never-wavered Joy/Fear/Anger, Ekman/Surprise blend | Corrected | The Dissolve interview via reader, all quotes verbatim; blended-memory point reframed as film observation, not interview claim |
| *Creativity, Inc.* (Catmull/Wallace, 2014) | Confirmed | Wikipedia |
| Freeman diamond detail (3–5 traits shaping worldview/speech/thought/action) | Unverified | O'Reilly page blocks bots; only a web-search summary in salvage; kept marker, provenance wording corrected |
| Game Developer Freeman review dates book 2003, "needs a cohesive structure" | Confirmed | gamedeveloper.com review text (review itself dated 2004-08-18) |
| Jungian archetypes description and "unfalsifiable"/"essentialism" criticism | Confirmed | Wikipedia (Jungian archetypes) |
| Vogler memo title, eight archetypes, Trickster quote; Hyde "boundary-crosser"; Bugs as modern trickster example | Confirmed | Wikipedia (Writer's Journey, Trickster) |
| *Hero and the Outlaw* (McGraw-Hill, 2001); Jester/Explorer goals, fears, shadows | Confirmed | Wikipedia (Carol S. Pearson); scottjeffrey.com wheel |
| Forster 1927; Micawber sentence, flat-advantages passage, permanence passage, roundness test | Confirmed | Project Gutenberg ebook 70492 full text, all verbatim |
| McCloud 1993; masking/projection quotes; culturally-relative/simplicity-subjective + personality-and-plot objection | Confirmed | Wikipedia (Understanding Comics, Masking) |
| Johnstone status/see-saw/Dodd/servant/high-low vocabulary quotes; *Impro* first copyright 1979 | Confirmed | archive.org 1981 Methuen scan full text (copyright page: 1979, 1981) |
| Johnstone newspaper-strips paraphrase | Unverified | Passage not located in scan text; marked in place |
| Vorhaus four elements + Benny example | Confirmed in substance (exact "motor"/"world-view" wording snippet-level: unverified) | sobrief.com summary; archive.org item exists but lending-only |
| Kaplan equation, non-hero, winning, straight/wavy-line concepts | Confirmed in substance (exact book wording snippet-level: unverified) | 2024 From the Heart interview (equation variant, permission-to-win lines verbatim); book scan/author site unreachable |
| Keaton Terkel quotes + "BROADCAST: Sep. 5, 1960" | Confirmed | WFMT transcript via reader, all verbatim |
| Bergson mechanical/rigidity/repetition/anesthesia/jack-in-the-box quotes | Confirmed | Project Gutenberg ebook 4352 full text, all verbatim |
| Running-gag definition vs catchphrase | Confirmed | Wikipedia (Running gag) |
| Seinfeld "no hugging and no learning" as Larry David quote | Confirmed | Guardian 10 May 2018 article body ("To quote Larry David…") |
| Road Runner nine rules + Maltese "never heard… post-production observation" + Kottke's two extra rules | Confirmed | Wikipedia (Wile E. Coyote); kottke.org (sympathy + never-catch rules, Maltese) |
| Jones Bugs/Daffy "inside me" Solomon 1988 quotes | Confirmed | LA Times archive page text, verbatim |
| "Bugs is who we want to be" short form | Unverified | No primary source; kept marker |
| Bugs provocation rule (Parker/Flynn page + 1998 "bully" interview) | Confirmed | chuckjones.com character page; Smithsonian text via web archive (marker upgraded from near-verified) |
| BTAS origin ban, Batman voice rule, Humor Guidelines quotes | Confirmed | Bible-page crops read directly as images, verbatim |
| BTAS scan "153 pages / c. 1992 / Timm-Dini-Burnett" details | Unverified | dcanimated page live but body JS-rendered; marked "not re-checked" in place |
| Adventure Time Finn SILLY/SERIOUS + modem line, Jake/Murray reference, "skills to win the battle" | Confirmed | Pitch-page crops read as images + archive.org pitch OCR text; item dated 2008-05-28 |
| Adventure Time "38 pages" | Unverified | Marked "not re-checked" in place |
| SpongeBob want/pathos/"Chaplain [sic]"/"not a loser"/irritate quotes + "Sponge Boy" name | Confirmed | Pitch-page crops (sic verified at 2x zoom) + scan OCR text |
| SpongeBob "56 pages" / cover signed '96 | Unverified | Filename labelled 1997 confirmed; marked "not re-checked" in place |
| Mailchimp voice/tone/humour/Freddie quotes + CC BY-NC 4.0 | Confirmed | styleguide.mailchimp.com page text + licence footer, verbatim |
| Feig bible quotes (§3.2) | Unverified | CUNY PDF would not load (403 direct, archive fetch failed); marked in place, link retained |
| King lore-bible exact quote | Unverified | Article live but body unfetchable; softened to paraphrase in place |
| Flanderization definition + "opposite of character development" | Confirmed | Wikipedia |
| Skyrim "arrow in the knee" (Pagliarulo "flavor and personality") | Confirmed | Wikipedia |
| Navi criticism + Miyamoto/Famitsu April 1999 simple-advice account | Confirmed | Wikipedia (Navi) |
| Clippy reviled/intrusive + Cooper "tragic misunderstanding" + interloper/situation quotes | Confirmed | Wikipedia (Office Assistant) |
| Jar Jar / Poochie / Scrappy-Doo accounts | Confirmed | Wikipedia (all three) |
| Gromit no-mouth + Park dropping the voice plan | Confirmed | Wikipedia via reader, verbatim |
| Hemingway omission quote from *A Moveable Feast* | Confirmed | Wikipedia (Iceberg theory) |
| Barks "short lines of dialog" + "writing in a void" | Confirmed | thenarrativedept.com page text |
| Robot motion numbers vs expressive inventory (±40° roll/pitch, yaw/antenna/body limits, ~50 Hz) | Confirmed | reachy-expressive-inventory.md: note states nothing outside hardware/recorded ranges; "50 Hz loop" matches ~50 Hz frames |
| Embedded images + INDEX match | Corrected | All 10 folder files + 2 shared-folder embeds exist, `file` types match extensions, every image opened and content-checked; INDEX page labels corrected to printed numbers (BTAS p.5/p.6, SpongeBob p.7) |

Overall reliability: usable-with-caveats.
