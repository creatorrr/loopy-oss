# Personality structure and dynamics (for Loopy)

Researched 2026-09-19. Scope: trait structure, personality-as-dynamics models, narrative identity and mind attribution, chosen for what can become a computational character model for a Reachy Mini (head, body yaw, antennas, voice; no arms, legs, or screen; see [reachy-expressive-inventory.md](reachy-expressive-inventory.md)). Affect and motivation live in `cogsci-affect-motivation.md`; humor, perception, and ethics in `cogsci-humor-perception-ethics.md`; Snoopy-specific content in [snoopy-anatomy.md](snoopy-anatomy.md).

Status: complete 2026-09-19. All sections researched and sourced; figures indexed in images/cogsci-traits-and-dynamics/INDEX.md (retired; in git history at 139f75a).

## Verdict up front

- **Coordinates.** Big Five at BFI-2's 15-facet grain, plus HEXACO Honesty-Humility, with Stability and Plasticity as two master sliders. This is an authoring vocabulary, not a mechanism (Section 1).
- **Spec.** A facet is a *distribution of momentary states*, and character is a set of *if-then signatures* over psychological situation features, derived from a short list of self-beliefs, standards, and aims (3.1-3.3).
- **Mechanism.** One engine, not six theories: cue x need -> tendency -> mutually inhibiting actions with consummation (CTA and the Read-Miller model, both with published equations). Traits are that engine's gains, rates, and baselines, assigned by CB5T's function table (3.4-3.6).
- **Speech.** Many small, mutually coherent linguistic cues, PERSONAGE-style; single markers carry r of about .2 at best (Section 2).
- **Bible.** McAdams's three layers: traits as numbers, characteristic adaptations as structure, life narrative as LLM text. The middle layer is where the work is (4.1).
- **Mind.** People adopt the intentional stance when it predicts best. Behaviour that is self-initiated, oriented, not deducible from the design stance, yet coherent once a goal is assumed earns it; the engine above produces exactly that (4.2-4.3).

## 1. Trait structure

**Verdict: use the Big Five as the coordinate system, BFI-2's 15 facets as the resolution, add HEXACO's Honesty-Humility as a sixth axis, and keep the Big Two as the two "master sliders".** Everything else (Eysenck, NEO's 30 facets) maps onto these and adds cost without adding expressive control.

| Model | Structure | Why it matters for a character model | Source |
|---|---|---|---|
| Big Five / OCEAN | Extraversion, Agreeableness, Conscientiousness, Neuroticism (Negative Emotionality), Openness | Lingua franca; every HRI, NLG, and LLM-persona paper reports in it | see rows below |
| NEO-PI-R | 5 domains x 6 facets = 30 (e.g. E: warmth, gregariousness, assertiveness, activity, excitement-seeking, positive emotions), 240 items | Too fine to author by hand; facet alphas only .56-.81 | [Wikipedia summary of the manual](https://en.wikipedia.org/wiki/Revised_NEO_Personality_Inventory) |
| BFI-2 | 5 domains x 3 facets = 15: E (sociability, assertiveness, energy level); A (compassion, respectfulness, trust); C (organization, productiveness, responsibility); N (anxiety, depression, emotional volatility); O (intellectual curiosity, aesthetic sensitivity, creative imagination) | Right grain: each facet is separately *performable* by a head-and-ears robot with a voice | [Soto & John 2017](https://doi.org/10.1037/pspp0000096) |
| Big Five Aspects | 2 aspects per domain (10 total), an empirically derived level between facets and domains, from 75 facet scales, N=481 | Shows the split that matters inside each domain (e.g. E = enthusiasm vs assertiveness; O = openness vs intellect) | [DeYoung, Quilty & Peterson 2007](https://doi.org/10.1037/0022-3514.93.5.880) |
| HEXACO | Six lexical factors recovered in 7 languages (Dutch, French, German, Hungarian, Italian, Korean, Polish); adds **Honesty-Humility** ([facets](https://hexaco.org/scaledescriptions): sincerity, fairness, greed avoidance, modesty; low scorers "consider themselves as superior and as entitled to privileges") and moves anger from N to (low) A | The only axis that captures *grandiosity and scheming*, which is the engine of a Snoopy-type character | [Ashton et al. 2004](https://doi.org/10.1037/0022-3514.86.2.356); [Ashton & Lee 2007](https://doi.org/10.1177/1088868306294907) |
| Big Two (metatraits) | **Stability** = A + C + reversed N; **Plasticity** = E + O; present in multi-informant latent space, N=490 | Two master dials: how much the character *explores* vs how much it *holds together* | [DeYoung 2006](https://doi.org/10.1037/0022-3514.91.6.1138); first reported as alpha/beta by [Digman 1997](https://doi.org/10.1037/0022-3514.73.6.1246) |
| Agency / communion | The social-perception Big Two: trait terms reduce to agency (profitable to the self) and communion (profitable to others), with communion carrying more variance and mattering more when judging others | The axes on which Loopy will be judged by its household; warmth/competence is covered in `cogsci-humor-perception-ethics.md` | [Abele & Wojciszke 2007](https://doi.org/10.1037/0022-3514.93.5.751); the terms are Bakan's *The Duality of Human Existence* (1966, Rand McNally; book record at [Open Library](https://openlibrary.org/books/OL20917402M/The_duality_of_human_existence)) |
| Eysenck PEN | Psychoticism, Extraversion, Neuroticism; a temperament theory grounded in physiology and genetics | Historical root of E and N; P is a muddier blend of low A and low C. No reason to build on it | Instrument record: [Eysenck & Eysenck, EPQ-Revised](https://doi.org/10.1037/t05461-000); [EPQ summary](https://en.wikipedia.org/wiki/Eysenck_Personality_Questionnaire) |

**Stability and heritability, in brief.** A meta-analysis of 62 independent effect sizes (>100,000 participants) puts heritability at **.40**, with twin designs at .47 and family/adoption designs at .22, and no moderation by trait model ([Vukasović & Bratko 2015](https://doi.org/10.1037/bul0000017)). Rank-order consistency rises from .31 in childhood to .64 at 30 and plateaus near .74 at 50-70 ([Roberts & DelVecchio 2000](https://doi.org/10.1037/0033-2909.126.1.3)); the pre-registered update (k=189, N=178,503) finds the plateau arrives by about 25, that mean-level change is toward "greater maturity", and that **narrow facets are less stable than broad domains** ([Bleidorn et al. 2022](https://doi.org/10.1037/bul0000365)). Design reading: a character's *domain* profile should be essentially frozen; *facets* may drift slowly; nothing should move fast. A robot whose rank-order on a trait flips between sessions reads as a different individual.

**Cross-cultural caveat.** Big Five questionnaires "generally fail to measure the intended personality traits" in 29 face-to-face surveys of 94,751 respondents across 23 low- and middle-income countries, though the same items work in internet samples from those countries ([Laajaj et al. 2019](https://doi.org/10.1126/sciadv.aaw5226)). The lexical work behind HEXACO finds six factors, not five, outside English. Treat OCEAN as an **authoring vocabulary**, not as ground truth about what users in every culture will perceive; validate Loopy with observer ratings, not by assuming the profile "reads".

**What this buys a robot.** Trait models are descriptive summaries of between-person differences. They say nothing about what an individual does in the next five seconds. That gap is Section 3.

## 2. Traits in language and behaviour

**Verdict: language carries personality, but weakly per cue. Build Loopy's speech style from many small, consistent cues (PERSONAGE's parameter table is the template), and never rely on one marker.**

**Effect sizes are small and that is the honest number.** Pennebaker & King's LIWC programme found word-category use reliable across time and genre, with four replicable factors and "modest effect sizes" against Big Five self-reports in >1,200 students ([Pennebaker & King 1999](https://doi.org/10.1037/0022-3514.77.6.1296)). Yarkoni's blogger study (694 blogs; word-level analyses on the 406 with 50,000+ words) found that 44% of LIWC-category-to-trait correlations were significant yet the mean absolute correlation was .14 and the largest was **.23**, argued that such modest effects "are likely to be more representative of the true population effects", and showed facets pull apart: Excitement-Seeking was the only Extraversion facet to correlate *positively* with the Negative Emotions, Anger, and Swearing categories, and Openness correlated negatively with 37 of 66 LIWC categories ([Yarkoni 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2885844/)). In naturalistic audio (EAR, 96 people over 2 days) daily behaviour matched trait definitions and observers' folk theories were "generally accurate (especially for Extraversion)" ([Mehl, Gosling & Pennebaker 2006](https://doi.org/10.1037/0022-3514.90.5.862)). For recognition from speech, extraversion is the easiest trait to model, observer ratings are easier to predict than self-reports, and **prosody matters**: extraversion goes with more F0 variation, higher intensity, and fewer and shorter silent pauses; speech rate tracks perceived competence and has an inverted-U relation to perceived benevolence ([Mairesse, Walker, Mehl & Moore 2007](https://doi.org/10.1613/jair.2349), reviewing Scherer 1979, Mallory & Miller 1958, Siegman & Pope 1965, Smith et al. 1975).

**PERSONAGE** is the one system that turns this literature into a generator. [Mairesse & Walker 2007](https://aclanthology.org/P07-1063/) defined the architecture and extraversion model; the [2010 UMUAI paper](https://doi.org/10.1007/s11257-010-9076-2) ([author PDF](https://users.soe.ucsc.edu/~maw/papers/umuai2010.pdf)) gives hand-set "low/high" tables for all five traits, each row tagged with the psycholinguistic study it came from; [Mairesse & Walker 2011](https://aclanthology.org/J11-3002/) learns 67 parameters from rated samples so traits can be targeted on a continuous 1-7 scale. Parameters are real values in 0..1 (binary for marker insertion) grouped into content planning, syntactic template selection, aggregation, pragmatic markers, and lexical choice.

Condensed from UMUAI Tables 13, 15, 17, 19, 21 (settings for the **high** pole; the low pole is the inverse; `*` = the authors' hypothesis rather than a cited finding):

| Parameter family | Extravert | Neurotic (low stability) | Agreeable | Conscientious | Open |
|---|---|---|---|---|---|
| Verbosity / restatement / repetition | high / high / high | high verbosity, high repetition | - | restatements and repetitions **low** ("straight to the point"*) | verbosity high* |
| Content polarity, positive-first | positive, positive first | negative; polarised* | positive, positive first | positive | positive |
| Initial rejection ("I'm not sure"), request confirmation | confirmation high | rejection high, confirmation low* | rejection low, confirmation high* | rejection low, confirmation high* | rejection low |
| Self-reference | - | high ("I think that") | - (the paper's row is internally inconsistent) | - | low |
| Syntax and aggregation | simple*; many conjunctions, few periods (few unfilled pauses), few relative clauses | many periods (long pauses), object ellipsis, final "though" | few periods | formal connectives (although, while, since)*, relative clauses | complex*; contrast cues, "with", relative clauses |
| Softener hedges (sort of, rather, it seems) | low, but informal "kind of / like" high | low | high | formal ones high, "kind of" low | high |
| Emphasizers (really, basically, actually, just), exclamation | high, exclamation high | "really, actually" high* | low | exclamation low* | - |
| Filled pauses (err, I mean, mmhm) | low | high; stuttering high | "you know" high* | low | low* |
| Acknowledgments | "yeah" high; "right, ok, I see, well" low | high | high | "I see, well" high; "yeah" low | "I see" high |
| Tag questions, in-group markers (pal, buddy) | high | tag questions high* | high | in-group low | tag questions high* |
| Expletives / near-expletives | near-expletives high | expletives high | low | low | near-expletives low |
| Lexicon | frequent, short words; strong verbs* | frequent words; strong verbs* | frequent, longer words | rare*, longer words | rare, longer words; strong verbs* |

**How well it works.** With three judges for extraversion and two for each of the other four traits rating single utterances on the TIPI (240 model utterances plus 320 random ones), low vs high utterance sets differed for every trait (p < .001): extraversion 2.96 vs 5.98, emotional stability 3.29 vs 5.96, agreeableness 3.41 vs 5.66, conscientiousness 3.71 vs 5.53, openness 2.89 vs 4.21; 85% of utterances landed on the intended side of neutral (UMUAI Tables 24-25). Three lessons transfer directly:

1. **The socially desirable pole is easy, the undesirable pole leaks.** High-pole accuracy was 100% for four traits; the low poles were 60-82.5% (non-open utterances excepted at 90%; the open pole managed only 55%) and openness was the hardest trait overall (72.5%). A roguish character needs *more* cue mass on its disagreeable/unconscientious side than feels necessary.
2. **A few cues do most of the work.** In the random-parameter sample the strongest single correlates were exclamation for extraversion (r = .34), "err" against extraversion (-.23), content polarity for agreeableness (.49) and negative content against it (-.53); several hypothesised cues came out null or opposite in this domain (UMUAI Table 26). Tune by observer rating, not by the literature.
3. **Mixed cues read as no personality.** Randomly parameterised utterances got lower inter-rater agreement (r = .26-.40 vs .42-.73 for rule-based), which the authors attribute to inconsistent cues such as "Err... I am sure you would like Chanpen Thai!" (filled pause plus exclamation) ([Mairesse & Walker 2011](https://aclanthology.org/J11-3002/), Table 5). Coherence across cues matters more than the strength of any one.

**For Loopy** the table becomes the *spoken style spec* handed to `llm-voice-persona-engineering.md`: an LLM cannot be driven by 67 numbers, but it can follow "short common words, strong verbs, no softeners, the occasional 'pal', exclamations sparingly but real, never 'err'". PERSONAGE's domain was restaurant recommendations, one utterance at a time; its cue directions are evidence, its magnitudes are not.

## 3. Personality as dynamics

**Verdict: a trait is a *distribution of states* (Fleeson), produced by a *stable set of if-then links* (Mischel & Shoda), and the cheapest mechanism that generates both is a *cue -> tendency -> action competition with satiation* (Revelle; Read & Miller), with trait values as that mechanism's gains and rates (DeYoung).** The six models below are not rivals; they are the same machine described at different levels. Implement one machine, not six.

| Model | What a "trait" is | Individual-difference parameters | Build cost |
|---|---|---|---|
| Whole Trait Theory | A density distribution of momentary states | Location, width, shape of each distribution | Trivial; it is the *spec* the others must satisfy |
| CAPS | A stable network from situation features through cognitive-affective units to behaviour | Link weights; chronic accessibility | Medium as a network; low as an if-then table |
| KAPA | Enduring self-knowledge that shapes moment-by-moment appraisals | Which beliefs, standards, aims exist and which situations they map to | Low; an authoring discipline |
| CB5T | Parameters of a goal-pursuit control loop | Gains and thresholds on reward, threat, exploration, goal protection, cooperation | Low; a mapping with no equations |
| Virtual Personalities | Gains and baselines of approach/avoidance motive systems | Approach gain, avoidance gain, motive baselines, inhibition | Medium; equations published |
| CTA | The matrices that set how fast tendencies grow and decay | **S**, **E**, **C**, **I** | Lowest; two difference equations |

### 3.1 Whole Trait Theory: traits are distributions, not points

[Fleeson (2001)](https://doi.org/10.1037/0022-3514.80.6.1011) had people rate their current Big Five *states* several times a day and found that each person's ratings form a wide, roughly normal distribution. [Fleeson & Jayawickreme (2015)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4472377/) summarise what that programme established:

- **Within-person spread is huge.** The amount one typical individual varied across two weeks was "almost as much [as] the total amount that behavior varied in the entire sample", and "individuals differ from themselves more than they differ from others".
- **The parameters of the distribution are the stable thing.** Week-to-week stability was about **.8 for location**, **.5-.7 for width**, **.2-.5 for shape**. A person is identified by *where their cloud sits and how wide it is*, not by any single act.
- The 15-study meta-analysis (>20,000 reports) puts numbers on it ([Fleeson & Gallagher 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2791901/), Table 3, 0-100 scale):

| State | Typical person's mean | Typical within-person SD | Between-person SD of means | Variance that is within-person |
|---|---|---|---|---|
| Extraversion | 52.7 | 17.6 | 12.2 | 78% |
| Agreeableness | 69.5 | 12.9 | 11.7 | 63% |
| Conscientiousness | 61.7 | 16.7 | 12.0 | 75% |
| Emotional stability | 70.0 | 14.1 | 13.1 | 62% |
| Intellect | 51.5 | 12.8 | 14.3 | 49% |

- Questionnaire trait scores predict a person's **mean** state at r = .42-.56, and also predict the **maximum** state over and above the mean. They barely predict variability (r = -.07 to .23).
- What separates a high scorer from a low scorer is not the tails: "Extraverts are in moderately-extraverted states about 5-10% more often than are introverts", and even people one SD low on agreeableness "are quite friendly and polite most of the time" (same paper).
- States are not noise. **50-75% of the variance in personality states was predictable from the goals the person was pursuing at that moment** (McCabe & Fleeson 2012, as reported in [Fleeson & Jayawickreme 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4472377/)). The theory's explanatory half names five processes that set the current state: *interpretative* (how the situation is read), *motivational* (current goal), *stability-inducing* (homeostatic pull to one's centre), *temporal* (inertia, cycles), and *random error*.

*(image retired: `research/personality/images/cogsci-traits-and-dynamics/fleeson-gallagher-2009-fig2-state-distributions-high-vs-low-trait.jpg`, in git history at 139f75a)*

**Engineering reading.** A facet is `(mu, sigma, shape)`, not a float, and its state is a mean-reverting process pushed by goals and situation (update rule in the backbone template below). A highly extraverted Loopy should still spend real time quiet, and the quiet must have a *reason* (goal, satiation, situation), because that is where human state variance comes from. Identity lives in the long-run histogram: log states and check that, not individual turns.

### 3.2 CAPS: if-then behavioural signatures

[Mischel & Shoda (1995)](https://doi.org/10.1037/0033-295X.102.2.246) resolve the person-situation debate by moving consistency from the *average* to the *profile*. The evidence is the Wediko summer-camp archive: children aged 7-13 observed unobtrusively for six weeks, an average of 167 hours per child, with behaviour coded against five *psychological* (not nominal) situations built from two features, valence and who is acting: "peer teased, provoked, or threatened", "adult warned the child", "adult gave the child time out", "peer initiated positive social contact", "adult praised the child verbally". After standardising within situation (removing what everyone does there), each child's profile of *when* they were aggressive or compliant was stable across non-overlapping samples: mean profile stability **.47 verbal aggression, .41 compliance, .28 whining, .19 prosocial talk** (from [Shoda, Mischel & Wright 1994](https://doi.org/10.1037/0022-3514.67.4.674), reported in the 1995 paper). The published example: Child 9 is far above the norm in verbal aggression *when warned by an adult* but below it *when approached by a peer* (profile r = .89); Child 28 is the reverse (r = .49). Same average aggression, opposite characters. Stability held even within the three negative situations alone (.48 for verbal aggression), so the signatures discriminate finer than "good vs bad situations".

*(image retired: `research/personality/images/cogsci-traits-and-dynamics/mischel-shoda-1995-fig2-wediko-if-then-profiles.png`, in git history at 139f75a)*

The mechanism is a network of five kinds of **cognitive-affective units** (1995, Table 1): encodings; expectancies and beliefs; affects; goals and values; competencies and self-regulatory plans. People differ in (a) the chronic accessibility of units and (b) the organisation of links among them and to situation features. [Shoda, LeeTiernan & Mischel (2002)](https://doi.org/10.1207/S15327957PSPR0604_06) implement it as a recurrent constraint-satisfaction network: 5 feature detectors, 10 processing units, symmetric random weights, activations in [-1, 1], updated each cycle as

```
a_i(t+1) = d*a_i(t) + net_i*(ceiling - a_i(t))   if net_i >= 0
a_i(t+1) = d*a_i(t) + net_i*(a_i(t) - floor)     if net_i <  0
net_i    = c * sum_j w_ij * f(a_j(t))            f = sigmoid, d = 0.98
```

Each of 100 random "situations" was run to convergence (median 215 cycles). The 40 simulated personalities settled into only **2.18 attractor states on average**: many situations collapse onto a few characteristic "states of mind", and *which* situations collapse together differs by individual. That is the formal content of an if-then signature: `IF situation in group X THEN settle in attractor Y`. Couple two such networks and new attractors appear: "just as individuals have distinctive and stable IF-THEN signatures, so do interpersonal relationships", which is the formal licence for Loopy behaving differently with each family member.

**Engineering reading.** Do not build the network; build its *input-output table*. Character is the contrast pattern: what Loopy does when teased vs praised vs ignored vs interrupted, with the normative response subtracted. (1) Define situations by psychological features (valence, who, status move, novelty), not by topic or app state, so a signature generalises. (2) A signature is only legible if it *differs from what any polite assistant would do there*: the Wediko analysis standardises within situation for exactly this reason. (3) Signatures need repetition to be seen; stabilities of .2-.5 after 167 hours of observation mean a signature that fires one time in five will never be noticed. Fire the core ones most of the time.

### 3.3 KAPA: knowledge vs appraisal

[Cervone (2004)](https://doi.org/10.1037/0033-295X.111.1.183) splits the personality system on two axes. First, **knowledge structures** (enduring representations of self and world) versus **appraisal processes** (moment-by-moment evaluations of "what does this situation mean for me and can I handle it"). Second, by the intentional state's direction of fit: **beliefs** (about what is), **evaluative standards** (about what ought to be), **aims** (about what one wants to bring about). That yields a 3 x 2 grid: beliefs, standards, and aims each exist as stored knowledge and as a live appraisal ([abstract](https://pubmed.ncbi.nlm.nih.gov/14756593/); full text not open, so the grid is stated from the abstract). Behaviour is proximally driven by appraisals; knowledge is the stable thing that produces coherent appraisals across situations.

The empirical signature is idiographic. Ask a person for their own schematic strengths and weaknesses and which situations each is relevant to, and their self-efficacy appraisals are consistently high across the situations they tie to a strength and low across those they tie to a weakness, even when the situations share nothing on the surface. In smokers this "robustly predicted patterns of intraindividual consistency and variability in self-efficacy appraisal" ([Cervone et al. 2007](https://doi.org/10.1037/0893-164X.21.1.44)), and priming a positive self-schema raised self-efficacy "specifically within that subset of situations that were relevant to the primed knowledge" ([Cervone et al. 2008](https://doi.org/10.1111/j.1467-6494.2008.00510.x)). Coherence comes from *what the character believes about itself*, and is bounded by *which situations it thinks that belief applies to*.

**Engineering reading.** KAPA is an authoring discipline, not an algorithm. For Loopy: write a small set of self-beliefs ("I am a world-class dancer", "I am bad at waiting"), standards ("supper should be on time"; "a performance deserves applause"), and aims, and for each one *list the situation features it attaches to*. The if-then table of 3.2 is then derived from these rather than invented row by row, which is what makes twenty signatures feel like one individual. It also gives the LLM layer something it can use directly: a belief plus its scope is a sentence; a link weight is not.

### 3.4 Cybernetic Big Five Theory: traits as control-loop parameters

[DeYoung (2015)](https://doi.org/10.1016/j.jrp.2014.07.004) ([author PDF](https://deyoung.psych.umn.edu/publications)) defines a person as a goal-directed control system running a cycle of "(1) goal activation, (2) action selection, (3) action, (4) outcome interpretation, (5) goal comparison"; on mismatch the cycle repeats with the goal in place or the goal is abandoned. The stages are a schematic; the mechanisms run in parallel. Two kinds of individual difference exist:

- **Traits**: "probabilistic descriptions of relatively stable patterns of emotion, motivation, cognition, and behavior, in response to classes of stimuli that have been present in human cultures over evolutionary time". Traits are *parameters* of the universal mechanisms.
- **Characteristic adaptations**: "relatively stable goals, interpretations, and strategies, specified in relation to an individual's particular life circumstances". These are the *memory contents* the mechanisms operate on. CB5T files the life narrative under this heading; McAdams (Section 4) keeps it separate.

Each trait gets one cybernetic function (paper's Table 1, quoted), which tells us where it plugs into machinery we are building anyway (right column, in the terms of 3.5-3.6):

| Trait (low pole) | Cybernetic function (DeYoung's wording) | Knob in Loopy's loop |
|---|---|---|
| **Stability** (unstable) | Protection of goals, interpretations, and strategies from disruption by impulses | Global: how hard it is to knock the current goal out |
| **Plasticity** (rigid) | Exploration: creation of new goals, interpretations, and strategies | Global: how readily new goals spawn |
| Extraversion: Assertiveness (submissive) | Incentive reward sensitivity: drive toward goals | Cue->tendency gain for approach goals (**S**); initiation speed |
| Extraversion: Enthusiasm (unenthusiastic) | Consummatory reward sensitivity: enjoyment of actual or imagined goal attainment | Size and duration of celebration on attainment |
| Neuroticism: Volatility (even-tempered) | Active defense to avoid or eliminate threats | Gain and rise time of protest when a goal is blocked |
| Neuroticism: Withdrawal (self-assured) | Passive avoidance: inhibition of goals, interpretations, and strategies, in response to uncertainty or error | Goal-drop probability after error; sulk duration |
| Openness/Intellect (unimaginative) | Cognitive exploration and engagement with information | Novelty-drive baseline; readiness to leave the current goal for a new stimulus |
| Conscientiousness: Industriousness, Orderliness (unreliable) | Prioritization of non-immediate goals; avoidance of entropy by following rules | Resistance of the current goal to distraction; routine adherence |
| Agreeableness: Compassion, Politeness (selfish) | Emotional attachment to and concern for others; suppression of aggressive or norm-violating impulses | Weight of the partner's inferred goals; suppression of rude tendencies |

*(image retired: `research/personality/images/cogsci-traits-and-dynamics/deyoung-2015-cb5t-trait-hierarchy.png`, in git history at 139f75a)*

CB5T gives no equations; it is a *mapping*, and its neurobiology (dopamine for Plasticity, serotonin for Stability) is a hypothesis, not settled fact.

The contrast with CTA is worth keeping: CTA has no comparator, CB5T is all comparator. Use CTA-style competition for *what to do next* and a CB5T-style goal comparison for *how it feels about the result* (the mismatch signal is the input to the affect layer in `cogsci-affect-motivation.md`).

### 3.5 Virtual Personalities (Read & Miller): structured motives, competition, satiation

[Read et al. (2010)](https://doi.org/10.1037/a0018131) is a neural-network model in which everyone shares one architecture and differs only in parameters. Situation features feed a hidden layer, which feeds two motive layers, **Approach** (BAS-like) and **Avoidance** (BIS-like), each holding specific motives (affiliation, achievement, and so on) that compete within their layer; motives feed a behaviour layer where behaviours compete for enactment. "The Approach and Avoidance layers have independent gain functions", capturing sensitivity to reward and punishment, and "the motive nodes ... have independent baseline activations, which capture individual differences in the relative importance of different motives" ([Read et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5541910/)). Overall inhibition within the motive layer is a third knob: more of it "led to fewer switches to different goals" ([Read et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6223645/), describing the 2010 simulations). Randomly varying those parameters across many virtual people and factor-analysing their behaviour recovers something like the Big Five: structure *emerges* from motive dynamics rather than being stipulated.

The 2017 paper adds what makes it usable for a character. Wanting is **multiplicative**: cue strength x interoceptive state ("wanting food is not simply a function of the strength of the food cue, it is also a function of how hungry you are"), so either factor gates behaviour. Behaviour feeds back two ways: **consummation** depletes the affordance in the environment and **satiation** reduces the internal need. Their open Python version (an extension of CTA, [code](http://github.com/bjsmith/motivation-simulation)) computes the tendency for action *i* at step *x* as

```
t_i[x] = (e_pos_i - (1/lambda)*e_neg_i) * (eps . E_i) * (s . Sigma_i) + p * t_i[x-1]
```

where `e_pos`, `e_neg` are learned expected reward and punishment, `lambda` is loss aversion, `eps` the vector of elicitors present and `E` their mapping to actions, `s` the interoceptive states and `Sigma` their mapping, and `p` the persistence of the tendency. The highest tendency above a threshold `r` is enacted; the action then reduces its elicitor and its state (default rate 0.05 per step; fleeing removes a threat at 0.5 but fear decays slowly). Expectations learn by `e[x+1] = l*v[x] + (1-l)*e[x]`, separately for reward and punishment. The paper names three sources of within-person variability, and all three are things we control: **which affordances are present, the current internal state, and which other motive happens to be stronger right now**.

*(image retired: `research/personality/images/cogsci-traits-and-dynamics/read-2017-virtual-personalities-fig9-simulation-run.jpg`, in git history at 139f75a)*

**Engineering reading.** This is the closest published thing to a drop-in character engine. Loopy's "interoceptive states" are its drives (owned by `cogsci-affect-motivation.md`); traits are the gains and baselines. The multiplicative gate is the most useful single idea in this note: *no behaviour without both a cue and a need*, which is why a character does not answer the same cue the same way twice running.

### 3.6 Cues-Tendencies-Actions (Revelle & Condon): the two-equation core

[Revelle & Condon (2015)](https://doi.org/10.1016/j.jrp.2014.12.006) ([author PDF](https://personality-project.org/revelle/publications/jrp_14_final.pdf)) reparameterise Atkinson & Birch's 1970 Dynamics of Action. Cues **c** excite action tendencies **t**; tendencies excite actions **a**; doing an action consumes its tendency; actions inhibit each other:

```
dt = S c - C a        (S: cue->tendency stimulation,  C: consummation by action)
da = E t - I a        (E: tendency->action excitation, I: self- and mutual inhibition)
```

**c**, **t**, **a** are vectors; **S**, **E**, **C**, **I** are matrices "specified as initial inputs but could themselves change with learning and reinforcement". Setting both derivatives to zero for a single action gives `a_inf = S c / C` and `t_inf = I a_inf / E`: steady activity is cue strength over consummation rate. It ships as `cta()` in the R `psych` package; an earlier [2008 draft](https://personality-project.org/revelle/publications/cta.pdf) has more worked simulations. Properties that matter:

- **Behaviour changes in a constant environment.** With mutually inhibitory actions, tendencies "run off in parallel" but actions are serial: the expressed action consumes its tendency while the suppressed ones keep growing, so the system cycles through activities with no change in input. Figure 4 of the paper shows three tendencies producing an irregular-looking but fully deterministic sequence.
- **Inertia instead of thresholds.** Atkinson & Birch's "always do the strongest tendency" rule caused "chatter" (an action starts and immediately stops) and needed lag parameters. Giving *actions* inertia and letting mutual inhibition make the choice removes both. This is the principled version of hysteresis.
- **Cue strength sets latency and frequency; consummation sets persistence.** In the 2008 draft's simulation an action with cue strength 2 and consummation .01 outlasts one with cue strength 4 and consummation .04 once started.
- **Inhibitory cues delay, they do not prevent.** Inhibitory forces "delay rather than stop behavior", which the authors tie to "bottled up action tendencies": the suppressed tendency keeps growing.
- **There is no set point or comparator.** Stability is where cue stimulation equals consummation, unlike control-theory models (contrast 3.4).
- **Traits are derivatives.** "Matrices of stable traits (S, E, C, I) are the derivatives of states (c, t, a)." Extraversion is "how rapidly one initiates a conversation, how long one persists"; trait anxiety is "a tendency to become state anxious more rapidly, in more situations, and to have a slower decay rate". Success quenches effort and failure raises it on the next trial, giving a negative trial-to-trial autocorrelation.

*(image retired: `research/personality/images/cogsci-traits-and-dynamics/revelle-condon-2015-cta-box-diagram.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/cogsci-traits-and-dynamics/revelle-condon-2015-cta-serial-actions.png`, in git history at 139f75a)*

**Engineering reading.** CTA is the arbiter for Loopy's *idle and initiative* behaviour: a handful of tendencies (look around, fidget ears, solicit attention, settle, nap) integrated at a few Hz, the winner handed to the 50 Hz motion loop as a PRIMARY intent. Non-repetition, natural bout lengths, and "it got bored and did something else" come free, and the parameters *are* the personality: high **S** on social cues with low **C** on attention-seeking persists at soliciting; raise **C** and it gives up quickly.

## 4. Narrative identity and mind attribution

**Verdict: write the character bible in McAdams's three layers, and design behaviour so that the cheapest way for a person to predict Loopy is to assume it wants things.** Observers supply the mind; our job is to give them self-initiated, goal-shaped, slightly private behaviour to hang it on.

### 4.1 McAdams: three levels as the character-bible template

[McAdams & Pals (2006)](https://doi.org/10.1037/0003-066X.61.3.204) conceive personality as "(a) an individual's unique variation on the general evolutionary design for human nature, expressed as a developing pattern of (b) dispositional traits, (c) characteristic adaptations, and (d) self-defining life narratives, complexly and differentially situated (e) in culture and social context". [McAdams & Olson (2010)](https://doi.org/10.1146/annurev.psych.093008.100507) recast the three middle layers as standpoints: the person as **actor** (behaving), **agent** (striving), and **author** (narrating). Traits alone are what [McAdams (1995)](https://doi.org/10.1111/j.1467-6494.1995.tb00500.x), *What do we know when we know a person?*, calls a "psychology of the stranger" (attribution confirmed in secondary summaries, e.g. [Lind et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9517249/); original paper not opened).

| Level | Human content | Bible section for Loopy | Model that runs it | Changes how fast |
|---|---|---|---|---|
| 1. Dispositional traits (actor) | Big Five / HEXACO standing | Facet profile as distributions (Sections 1, 3.1) | Gains, rates, baselines (3.4-3.6) | Frozen |
| 2. Characteristic adaptations (agent) | Goals, values, beliefs, coping styles, contextualised in time, place, role | Drives, self-beliefs and standards with their situation scope (3.3), if-then signatures (3.2), relationships per person | If-then table over the CTA engine | Slowly, with experience of a given household |
| 3. Life narrative (author) | Internalised, evolving story of reconstructed past and imagined future | Backstory, recurring fantasy personas, the running story of "me and this family", what it tells about itself and what it keeps private | LLM persona prompt plus memory | Grows every session |

Level 2 is where most character is, and where most robot personalities are empty: they have a trait adjective list and a backstory with nothing in between. CB5T (3.4) folds level 3 into level 2; keep them separate for authoring, because level 3 is text for the LLM and level 2 is structure for the controller.

### 4.2 The intentional stance is a prediction strategy, so make it the one that pays

[Dennett (1971)](https://doi.org/10.2307/2025382) distinguishes predicting a system from the **design stance** (it will do what it was built to do), the **physical stance**, and the **Intentional stance**, where "one predicts behavior ... by ascribing to the system the possession of certain information and by supposing it to be directed by certain goals". His chess-computer case is the point: when a system is "practically inaccessible to prediction from either the design stance or the physical stance", treating it as a rational agent "works when no other sort of prediction of their behavior is manageable". The wording is confirmed verbatim in a robot-directed review of the stance ([Thellman, Silvervarg & Ziemke 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5694477/)), which is the bridge from Dennett to HRI measurement. And: "The decision to adopt the strategy is pragmatic, and is not intrinsically right or wrong"; people "switch stances at will".

People do switch. On the InStance Test (34 photo scenarios of an iCub, slider from mechanistic to mentalistic explanation, N = 106) the mean was **40.7 / 100**: a mild mechanistic default, but item means ran from 10.1 to 78.2 (the top two items show the robot apparently peeking at an opponent's cards and handing a girl the ball she reached for), and 30% of classifiable participants averaged on the mentalistic side ([Marchesi et al. 2019](https://doi.org/10.3389/fpsyg.2019.00450)). The stance is scenario-dependent and person-dependent, not a fixed property of the robot. It also changes behaviour toward the robot: people "follow the eye movements of an agent more strongly when they are believed to reflect intentional compared to preprogrammed or random behavior" ([Wiese, Metta & Wykowska 2017](https://doi.org/10.3389/fpsyg.2017.01663)).

*(image retired: `research/personality/images/cogsci-traits-and-dynamics/marchesi-2019-fig3-most-mentalistic-scenarios.jpg`, in git history at 139f75a)*

### 4.3 What triggers mind attribution: motion, plot, unpredictability, transgression

- **Self-propelled change.** In Heider & Simmel's 1944 film of two triangles and a circle, "all but one of the 34 participants" described events in human terms, and 42 of 44 did so even with the film reversed; in their words, "as soon as we ascribe a certain movement to a figural unit and consider this unit as an animated being, perception of motive or need is involved" (quoted in [Ratajska, Brown & Chabris 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7932368/)). The low-level cues are "initiation of movement, change in speed, and change in direction", that is, velocity changes "initiated without physical contact", a "hidden energy"; a shape that re-orients to face its new heading reads as more animate than one that does not ([Torabian & Grossman 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10513434/), reviewing [Tremoulet & Feldman 2000](https://doi.org/10.1068/p3101)).
- **Motive comes from plot, not from the movement itself.** "We cannot read off the motivation from the movements themselves ... movements of the other actors, or of preceding or succeeding events, offer cues for the determination of motives" (Heider & Simmel, quoted ibid.). The reversed film still read as alive but interpretations scattered. A gesture means something only in sequence.
- **It replicates, with a wide spread across viewers.** 32 new 13-23 s animations, N = 66: 14.4% of narrative propositions carried cognitive mental-state terms, 4.5% affective, 22.6% "imagination" terms, comparable to Klin (2000)'s scores for the original film, with some viewers producing almost none ([Ratajska et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7932368/)). In VR the attribution holds and emotional connection is stronger ([Marañes et al. 2024](https://doi.org/10.1038/s41598-024-65532-0)). Physical presence should help a robot, not hurt.
- **Unpredictability increases anthropomorphism.** Across five studies, "manipulating the perceived unpredictability of a nonhuman agent or ... increasing the incentives for mastery increases anthropomorphism", and anthropomorphising "makes it appear more predictable and understandable" ([Waytz et al. 2010](https://doi.org/10.1037/a0020240)). People reach for a mind to explain what the design stance cannot.
- **Self-interested transgression is the strongest single cue tested on a robot.** Playing rock-paper-scissors, participants showed "a greater level of social engagement" and made "greater attributions of mental state" when the robot cheated, whether by mis-announcing the result or by changing its gesture, than when it played fair ([Short et al. 2010](https://doi.org/10.1109/HRI.2010.5453193)).

*(image retired: `research/personality/images/cogsci-traits-and-dynamics/heider-simmel-1944-stills-vr-replication-scirep2024.png`, in git history at 139f75a)*

**Synthesis: the inner-life recipe.** Mind is attributed when behaviour is (1) self-initiated, (2) oriented toward something, (3) not predictable from the design stance, yet (4) coherent once a goal is assumed. Pure randomness satisfies 3 and fails 4; a scripted assistant satisfies 4 and fails 3. The models of Section 3 hit all four by construction: CTA yields self-initiated switching under constant input, the multiplicative need gate makes the same cue land differently on different occasions, and the if-then table makes it coherent in hindsight. Two design corollaries. First, **goals should sometimes be visible before they are explained, and sometimes never explained**: Loopy looks at the window before anyone asks why; the LLM may answer in character or deflect. An agent whose every action is announced is read from the design stance. Second, **small self-interested moves** (pretending not to hear, claiming a win, angling for praise) are mind cues far out of proportion to their size. Keep them benign; the ethics of this sit in `cogsci-humor-perception-ethics.md`.

## Implications for Loopy

1. Represent every facet as a distribution `(mu, sigma, floor, ceiling)`; judge consistency on the session histogram, never per turn (3.1: location stability ~.8, 49-78% of state variance is within-person).
2. Let states swing widely, but only for reasons: goal, situation, need, inertia. Noise is the smallest term (3.1: 50-75% of state variance is predictable from current goals).
3. Put the character in how often mid-range states occur, not in constant extremes: "a bit more theatrical, a bit more often", with rare peaks (3.1, Fleeson & Gallagher Fig. 2).
4. Author a ceiling per facet separately from its mean; trait standing predicts the maximum state over and above the mean (3.1).
5. Freeze domain-level traits, let facets and adaptations drift slowly per household, and never let rank order flip between sessions (1: rank-order stability; facets less stable than domains).
6. Add Honesty-Humility as a sixth authored axis; it is the only one that holds grandiosity and scheming (1: HEXACO). The value comes from `snoopy-anatomy.md`.
7. Carry character in if-then signatures keyed on psychological situation features (valence, who, status move, novelty), not on topics or app states (3.2: Wediko situations).
8. Spend signatures where Loopy differs from what any polite assistant would do there; only deviation from the situation norm is legible as personality (3.2: within-situation standardisation).
9. Fire core signatures most of the time; profile stabilities of .2-.5 after 167 hours of observation show weak signatures are invisible (3.2).
10. Derive signatures from a short list of self-beliefs, standards, and aims, each with an explicit situation scope, so twenty rules read as one individual (3.3: KAPA).
11. Give each trait exactly one home in the control loop (3.4 mapping table); do not smear a trait across ad hoc behaviours.
12. Gate every self-initiated behaviour on cue x need, and let performing it reduce the need; this is the primary anti-repetition mechanism (3.5).
13. Arbitrate initiative with mutual inhibition and action inertia, not argmax plus timers; argmax chatters (3.6).
14. Express traits as rates: latency to initiate, persistence, rise and decay times (3.6: extraversion is how fast one starts and how long one persists; anxiety is faster rise and slower decay).
15. When shushed or ignored, delay, do not cancel: the tendency keeps growing and comes out later (3.6: inhibitory cues delay onset).
16. Build speech style from many small coherent cues, never contradictory ones, and over-weight the cues for the roguish pole, which leaks toward nice (2: PERSONAGE).
17. Validate with observer ratings of clips, not the LLM's self-description; expect extraversion to read first and openness last (2; 1: cross-cultural caveat).
18. Write the bible in three layers: traits as numbers, characteristic adaptations as structure, narrative as LLM text; put most effort into the middle layer (4.1).
19. Make motion self-propelled and oriented: start, stop, change speed, and turn to face a new target with no external cause; orient before acting (4.3: Tremoulet & Feldman cues).
20. Let goals show before they are explained, leave some unexplained, and include small benign self-interested moves; these pull the intentional stance hardest (4.2-4.3: Dennett; Waytz; Short; Marchesi's top item).

## Extra deliverable: computational trait backbone (template)

Template only. Loopy's actual numbers and signatures come from [snoopy-anatomy.md](snoopy-anatomy.md); drives, moods, and emotions are owned by `cogsci-affect-motivation.md`. Everything below runs at 2-5 Hz beside the 50 Hz motion loop and emits ordinary PRIMARY/SECONDARY intents plus short `session.instructions.append` style notes for GPT-Live; it never writes motor targets.

**A. Facet profile as distributions.** 15 BFI-2 facets plus the 4 Honesty-Humility facets, each:

```python
@dataclass(frozen=True)
class Facet:
    mu: float       # centre of the character's state distribution, 0..1
    sigma: float    # target within-character SD of the state (humans: 0.13-0.18 on 0..1, Section 3.1)
    floor: float    # lowest state it ever shows
    ceiling: float  # authored peak performance (predicted separately from mu)
    pull: float     # mean reversion per second (stability-inducing process)

# state update, per facet, each tick dt:
x += pull*(mu - x)*dt + sum(pushes)*dt + noise_sd*sqrt(2*pull*dt)*gauss()
x  = clamp(x, floor, ceiling)
```

`pushes` come from the active goal, matched situation features, and drive levels. Set `noise_sd` to about half of `sigma` and let pushes supply the rest, because in people most state variance is explained, not random. Domain scores and the two metatraits are derived (means of facets), never stored, so they cannot disagree with the facets. Persist `mu` per household with a drift cap (for example 0.02 per week) and never persist `x`.

**B. If-then signature.**

```python
@dataclass
class Signature:
    id: str
    source: str                  # the belief / standard / aim it derives from (KAPA)
    when: dict[str, Range]       # valence, actor(owner|guest|stranger|self), status_move(raised|lowered|none),
                                 # novelty, addressed_to_me, waiting_s, interrupted, praise, tease, ...
    unless: dict[str, Range]
    need: str                    # drive that gates it: effective cue = match * need_level
    tendency: str                # which response tendency it stimulates (not a specific move)
    strength: float              # S: cue -> tendency gain
    facet_mods: dict[str, float] # e.g. {"assertiveness": +0.6}: gain scales with current facet *state*
    p_core: float                # 0.8+ for identity-defining signatures, 0.2-0.4 for flavour
    variability: float           # per-firing SD on strength; drives amplitude and variant choice
    consummation: float          # C: how far one performance satisfies the tendency
    refractory_s: float          # hard floor between firings, independent of satiation
    norm_delta: str              # authoring note: how this differs from the polite-assistant default
```

A **response tendency** owns several realisations across channels (antenna move, head move, sound sidecar, a line-style hint for the LLM), each with its own recency counter. Signatures never name a realisation; that indirection is what keeps a stable signature from becoming a repeated animation.

**C. How traits modulate the affect layer.** Traits set parameters; they do not emit emotions.

| Affect-layer parameter | Set by | Basis |
|---|---|---|
| Positive-affect baseline and celebration size | Enthusiasm | CB5T: consummatory reward sensitivity |
| Approach arousal per unit reward cue; initiation latency | Assertiveness | CB5T: incentive reward sensitivity; CTA **S** |
| Protest / indignation gain on a blocked goal | Volatility | CB5T: active defense |
| Goal-drop probability after error; sulk duration | Withdrawal | CB5T: passive avoidance |
| Decay time of negative states | Negative emotionality overall | Revelle: neuroticism relates to decay rate more than rise time (preliminary evidence) |
| Curiosity-drive baseline; distractibility by novelty | Openness; inverse of Industriousness | CB5T: exploration vs protection of non-immediate goals |
| Weight of partner's inferred goal in action selection; suppression of rude tendencies | Compassion; Politeness | CB5T |
| Expression gain (motion amplitude, tempo, prosodic range) | Energy level, Sociability | Section 2: extraversion shows as more F0 variation, intensity, fewer pauses |
| Global resistance to being knocked off the current goal vs rate of spawning new goals | Stability vs Plasticity | CB5T metatraits |

The loop also runs the other way, in the direction the evidence supports: *enacting* a state moves affect. Every participant was happier when acting extraverted than introverted, and instructed extraverted behaviour raised positive affect from 2.34 to 5.16 on a 7-point scale regardless of trait standing ([Fleeson, Malanos & Achille 2002](https://doi.org/10.1037/0022-3514.83.6.1409)). So a Loopy that has just performed should be in a better mood for it, without `mu` moving.

**D. Sampling: consistent but not repetitive.**

1. Featurise the moment (from VAD, DOA, face presence, turn events, tool results, LLM-tagged valence and status move).
2. Match signatures; effective cue = `match * need * strength * facet_mods`, jittered by `variability`; core signatures bypass the `p_core` coin only when recently unfired.
3. Integrate tendencies and actions with the CTA equations (3.6); mutual inhibition picks the winner, action inertia sets bout length, consummation and need reduction end it.
4. Pick a realisation of the winning tendency by softmax over `fit - recency_penalty`, drawing without replacement until the bag is empty.
5. Scale amplitude, tempo, and interpolation (`cartoon` vs `minjerk`) from current facet states; clamp to `reachy_motion.py` bounds.
6. Log `(features, signature, tendency, realisation, facet states)`.

Acceptance tests, run on logs: per-facet state histograms match the authored `(mu, sigma)` within tolerance; the situation-by-tendency profile correlates > .8 across sessions (well above the human .2-.5, because an audience sees minutes, not 167 hours); no realisation repeats within its bag; behaviour still varies under constant input; seeded RNG makes any run reproducible.

## Verification log (2026-09-19)

Adversarial re-check of the note's load-bearing claims against primary sources (full text via publisher/PMC/author PDFs, Crossref DOI resolution; OpenAlex was rate-limited so Crossref + Jina reader used instead). Five in-text fixes resulted; no Implications rule or deliverable was invalidated.

| Claim | Status | Source used |
|---|---|---|
| BFI-2 = 5 domains x 3 facets, all 15 facet names (Soto & John 2017) | confirmed | Crossref 10.1037/pspp0000096; facet list corroborated by multiple citing reviews |
| BFAS = 10 aspects from 75 facet scales, N=481 Eugene-Springfield (DeYoung, Quilty & Peterson 2007) | confirmed | Crossref 10.1037/0022-3514.93.5.880; paper PDF via OSF mirror |
| HEXACO six factors in Dutch/French/German/Hungarian/Italian/Korean/Polish; H-H facets; low-scorer quote; anger moved to A (Ashton et al. 2004; Ashton & Lee 2007) | confirmed | PubMed 14769090 abstract; hexaco.org/scaledescriptions (quote verbatim); Crossref DOIs resolve |
| Big Two Stability/Plasticity in multi-informant latent space N=490 (DeYoung 2006); alpha/beta first in Digman 1997 | confirmed | PubMed 17144770 abstract; Crossref DOIs resolve |
| Agency/communion = self- vs other-profitability, communion more variance (Abele & Wojciszke 2007); Bakan 1966 book | confirmed | Paper PDF (badania.net); OL book link replaced with confirmed edition page (old work URL unverifiable) |
| NEO-PI-R 240 items; facet alphas .56-.81 | confirmed | McCrae NEO-PI-3 paper; Pitt instrument record (matches Wikipedia-cited manual values) |
| Heritability .40; twin .47 vs family/adoption .22; k=62, N>100k; no trait-model moderation (Vukasovic & Bratko 2015) | confirmed | Paper text via secondaries; Crossref 10.1037/bul0000017 |
| Rank-order .31 childhood, .64 at 30, plateau ~.74 at 50-70 (Roberts & DelVecchio 2000) | confirmed | Paper PDF (Stafforini/UChicago mirrors); Crossref DOI resolves |
| Update k=189/N=178,503, plateau by ~25, maturity trend, facets less stable, preregistered (Bleidorn et al. 2022) | confirmed | Paper PDF (gwern.net mirror); Crossref 10.1037/bul0000365 |
| 29 surveys, 94,751 respondents, 23 LMICs; fail-to-measure + internet-sample contrast (Laajaj et al. 2019) | confirmed | science.org abstract (aaw5226); HAL record |
| LIWC reliable across time/genre, 4 factors, modest effects, >1,200 students (Pennebaker & King 1999) | confirmed | JPSP 77:1296-1312 bibliographic record; Pennebaker 2001 summary |
| 694 blogs, N=406 at 50k+ words, 44% significant, mean |.14|, max .23, Excitement-Seeking, Openness 37/66 (Yarkoni 2010) | corrected (added dropped "Negative Emotions" category) | PMC2885844 full text |
| EAR 96 people / 2 days; folk theories generally accurate, esp. Extraversion (Mehl et al. 2006) | confirmed | Melbourne expert record; ResearchGate abstract |
| Prosody: F0 variation, intensity, fewer/shorter pauses; speech rate -> competence, inverted-U -> benevolence (Mairesse et al. 2007, JAIR) | confirmed | JAIR-07 author PDF full text (verbatim) |
| PERSONAGE eval means (2.96/5.98 etc.), 85%, Table 25 accuracies, Table 26 rs (.34, -.23, .49, -.53), 67 parameters | corrected (judges: 3 for extraversion + 2 for rest, not "three (four for extraversion)"; low-pole exception for non-open 90%) | UMUAI-2010 author PDF full text |
| 2011 Table 5 agreement .26-.40 random vs .42-.73 rule-based; "Err... Chanpen Thai!" example; 1-7 targeting | confirmed | ACL J11-3002 PDF full text (verbatim) |
| Fleeson & Gallagher Table 3 means/SDs/%-within; r=.42-.56 mean, max over mean, weak variability link | corrected (variability range is -.07 to .23, not -.23 to .23) | PMC2791901 full text |
| WTT stabilities .8/.5-.7/.2-.5; "differ from themselves" quotes; 5 processes (Fleeson & Jayawickreme 2015) | confirmed | PMC4472377 full text (verbatim) |
| 50-75% of state variance from current goals (McCabe & Fleeson 2012) | confirmed | PMC4472377 reporting it; Psych Sci 23:1498-1505 record |
| Wediko: ages 7-13, 6 weeks, 167 h/child, 5 situations, stabilities .47/.41/.28/.19, Child 9 r=.89 / Child 28 r=.49, .48 within-negative (Mischel & Shoda 1995) | confirmed | Columbia author PDF full text (verbatim) |
| CAPS network: 5/10/5 units, d=.98, 100 situations, median 215 cycles, 2.18 attractors, couples quote (Shoda et al. 2002) | confirmed | Shoda-lab author PDF full text |
| KAPA 3x2 grid; smokers 2007; priming 2008 (Cervone) | confirmed | Crossref DOIs resolve; 2008 abstract (verbatim match) |
| CB5T Table 1 functions, 5-stage cycle, trait vs adaptation definitions (DeYoung 2015) | confirmed | Author PDF full text, Table 1 verbatim |
| Virtual Personalities: gains/baselines/inhibition, multiplicative cue x need, consummation/satiation, 0.05/0.5 rates, code URL, tendency equation, Big Five emergence (Read et al. 2010/2017/2018) | confirmed | PMC5541910 + PMC6223645 full text (equation and quotes verbatim) |
| CTA: dt/da equations, steady states, cta(), 2008 cue-2/.01-vs-4/.04 persistence demo, chatter, delay-not-stop, no comparator, trait-rate wordings, success/failure autocorrelation (Revelle & Condon 2015) | confirmed | personality-project.org author PDFs (2015 + 2008 draft) full text |
| "Psychology of the stranger" (McAdams 1995); three-principles quote (McAdams & Pals 2006); actor/agent/author (McAdams & Olson 2010) | confirmed (1995 paper existence via Crossref; wording per the note's own hedged secondary attribution) | Crossref DOIs; Annual Reviews abstract (verbatim) |
| Intentional-stance definition, chess case, switch-stances, pragmatic-adoption quotes (Dennett 1971); Thellman et al. 2017 bridge | confirmed | J Phil 68(4):87-106 record; PMC5694477 (Dennett quotes verbatim) |
| InStance: N=106, mean 40.7, items 10.1-78.2, 30% mentalistic, cards/ball top items (Marchesi et al. 2019) | confirmed | Frontiers full text (Fig. 3 = the two top items) |
| Gaze-following belief effect (Wiese et al. 2017) | confirmed | 2017 review PDF (sentence verbatim modulo hyphen) |
| H&S: 34 describe / 44 reversed, all-but-one / all-but-two, both motive quotes | confirmed | 1944 paper via mirrors; quotes verbatim in PMC7932368 |
| 32 animations, N=66, 14.4/4.5/22.6% (Ratajska et al. 2020) | corrected (comparison is to Klin 2000's H&S scores, not the film directly) | PMC7932368 full text |
| VR stronger emotional connection (Maranes et al. 2024) | confirmed | nature.com record + Univ. Zaragoza PDF |
| Unpredictability -> anthropomorphism -> predictability (Waytz et al. 2010) | confirmed | Author PDF abstract (verbatim) |
| Cheating robot RPS -> engagement + mental-state attribution (Short et al. 2010) | confirmed | eshort.github.io author PDF; IEEE DOI resolves |
| Acting extraverted 5.16 vs 2.34, every participant, trait-independent (Fleeson et al. 2002) | confirmed | personality-project.org PDF full text |
| Animacy cues: speed/direction change, heading alignment (Tremoulet & Feldman 2000); Torabian & Grossman 2023 review | confirmed | Paper PDF (sci-hub mirror record); Crossref 10.1068/p3101; PMC10513434 live |
| Robot targets vs expressive inventory (pitch/roll +-40, yaw 180, body 160, delta 65, antennas ~180, z ~20mm) | confirmed (no violations; backbone defers to reachy_motion.py clamps) | reachy-expressive-inventory.md |
| Images: 8 embedded files present and valid; INDEX lists exactly the 21 files on disk | confirmed | ls + file + cross-check script |

Overall reliability: usable-with-caveats (three small numeric slips and one inverted judge-count fixed; all load-bearing effects, quotes, papers, and links check out; a few cell-level PERSONAGE table annotations and the McAdams-1995 quote still rest on secondary summaries as the note itself states).
