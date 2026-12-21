# Cognitive science of affect and motivation (for Loopy)

Surveyed 2026-09-19, completed 2026-09-19. Status: complete — all scope sections, Implications for Loopy, the layered affect model, images and both INDEX.md files are finished.

Scope: temperament, motivation, emotion and mood, chosen for what can become a computational affect layer on a Reachy Mini (head 6-DoF, body yaw, two antennas, voice, non-verbal sounds; no face, no arms, no screen). Physical vocabulary: [reachy-expressive-inventory.md](reachy-expressive-inventory.md). Sibling notes own adjacent scope: traits and personality dynamics in `cogsci-traits-and-dynamics.md`; humour, perception and ethics in `cogsci-humor-perception-ethics.md`; robot personality in HRI in `hri-robot-personality.md`; dog signals in `dog-cognition-and-body-language.md`; persona prompting in `llm-voice-persona-engineering.md`; Snoopy himself in `snoopy-anatomy.md`.

Method note: links below were opened on 2026-09-19 (publisher page, PMC, PubMed abstract, author PDF, raw source file or Wikipedia) unless the sentence is marked "(unverified)". Numbers and quotes come from the opened page, not from memory. An independent adversarial check on 2026-09-19 re-opened the cited sources; claims it could not confirm are marked "(unverified)" inline, and the full record is in "## Verification log (2026-09-19)" at the end.

## 1. Temperament and motivational systems

Verdict first: **temperament is a small vector of gains and thresholds on a handful of motivational systems, not a list of adjectives.** Every theory below that survives scrutiny says the same thing in different vocabulary: an approach system, a threat system, a conflict or regulation system, and (in mammals) social systems for bonding and play. That is what Loopy's fixed layer should be.

### 1.1 Temperament: reactivity plus regulation (Rothbart)

Rothbart's programme treats temperament as the biologically rooted subdomain of personality: emotional and attentional reactivity plus the capacity to regulate it, but "not specific cognitions" ([Evans & Rothbart 2007, *J. Research in Personality* 41:868-888](https://research.bowdoin.edu/rothbart-temperament-questionnaires/files/2016/09/ATQ2007.pdf)). In children the questionnaires resolve into three broad factors (Surgency/Extraversion, Negative Affectivity, Effortful Control; see the [Children's Behavior Questionnaire description on Rothbart's own site](https://research.bowdoin.edu/rothbart-temperament-questionnaires/instrument-descriptions/the-childrens-behavior-questionnaire/)). In adults Evans & Rothbart found five factors in 258 undergraduates (Orienting Sensitivity, Effortful Control, Extraversion, Affiliativeness, Negative Affect) and six in a community sample of 700, where **aggressive negative affect (frustration) split from non-aggressive negative affect (fear, sadness)**.

Use for Loopy: the split matters. Snoopy is high on frustration and indignation and low on fearfulness; one "neuroticism" dial cannot express that. Effortful Control is the layer that lets a character *hold* a pose, wait, or suppress a reaction, and a dog-like character is funny precisely when that control visibly fails.

### 1.2 Gray's reinforcement sensitivity theory (revised)

Revised RST (Gray & McNaughton 2000) has three systems. Corr's handbook chapter gives the crispest definitions ([Corr 2009, "The Reinforcement Sensitivity Theory of Personality"](http://www.philipcorr.net/uploads/downloads/15.pdf)):

| System | Reacts to | Emotion | Corr's tag line | Behaviour |
|---|---|---|---|---|
| FFFS (fight-flight-freeze) | all aversive stimuli, conditioned or not | fear | "Get me out of here!" | avoid, flee, freeze |
| BAS (behavioural approach) | all appetitive stimuli | "anticipatory pleasure", hope | "Let's go for it!" | approach up the gradient to the reward |
| BIS (behavioural inhibition) | **goal conflict** (approach-avoid, approach-approach, avoid-avoid) | anxiety | "Watch out, be very careful!" | inhibit prepotent action, risk assessment, scanning, exaggerated startle |

Two details are directly buildable. First, the revised BIS is a *conflict detector*, not a punishment system: it fires when BAS and FFFS are co-active and produces cautious approach and scanning. Second, McNaughton & Corr's two-dimensional model adds "defensive direction" (avoid threat = fear, approach threat = anxiety) and "defensive distance": the same threat yields different behaviour as perceived distance shrinks ([McNaughton & Corr 2004](https://pubmed.ncbi.nlm.nih.gov/15225972/)). Psychometrically the three-factor structure is recoverable from questionnaires, shown in the legacy figure below from [Reuter et al. 2015, *Frontiers in Systems Neuroscience*](https://www.frontiersin.org/articles/10.3389/fnsys.2015.00038/full), though RST questionnaires disagree with each other and the BIS/FFFS separation is still argued over in that literature.

*(image retired: `research/personality/images/cogsci/gray_rst_bis_bas_fffs_cfa_reuter2015_frontiers.jpg`, in git history at 139f75a)*

Use for Loopy: BIS is the most *watchable* system on a faceless robot. Approach-avoid conflict is a head that advances and retreats, antennas that split (one forward, one back), a peek-and-withdraw. Give Loopy a high BAS gain, a low FFFS gain and a moderate BIS gain, and hesitation comedy comes for free.

### 1.3 Cloninger

Cloninger's psychobiological model proposes four temperaments (novelty seeking, harm avoidance, reward dependence, persistence), claimed in the abstract to be "independently heritable", plus three characters (self-directedness, cooperativeness, self-transcendence), validated on 300 people ([Cloninger, Svrakic & Przybeck 1993](https://pubmed.ncbi.nlm.nih.gov/8250684/)). The TCI's factor structure has not held up cleanly: in a community sample of n = 727, facet-to-scale confirmatory and exploratory factor analyses "did not support the organization of temperament and character facet scales within their superordinate domains", and "Harm Avoidance, Novelty Seeking, and Self-Directedness items, in particular, were not well differentiated" ([Farmer & Goldberg 2008, *Psychological Assessment*; full text at PMC2810834](https://pmc.ncbi.nlm.nih.gov/articles/PMC2810834/)), with the exchange continuing through Cloninger's comment and the authors' reply ([reply full text at PMC2538625](https://pmc.ncbi.nlm.nih.gov/articles/PMC2538625/)). Verdict: take one idea, **reward dependence as a separate dial from novelty seeking** (how much social approval maintains behaviour), and leave the rest.

### 1.4 Panksepp's primary affective systems

Panksepp's list is seven "primary-process emotional command systems": SEEKING/Expectancy, RAGE/Anger, FEAR/Anxiety, LUST, CARE/Nurturing, PANIC/Sadness and PLAY/Social Joy, written in capitals to separate the brain systems from folk words ([Davis & Montag 2019, *Frontiers in Neuroscience*](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2018.01025/full)). The evidence base is electrical stimulation of subcortical sites, pharmacology and lesions in non-human mammals. Two strands matter here:

- **PLAY is subcortical and robust.** Neonatally decorticated rats still play; Davis & Montag report that when 16 graduate students watched a decorticate and a sham-operated rat pup for 30 minutes, most picked the *intact* animal as the damaged one, while small parafascicular thalamic lesions cut pinning by 73%. Juvenile rats emit 50 kHz ultrasonic chirps during rough-and-tumble play and when tickled ([Panksepp & Burgdorf 2003, "Laughing rats?"](https://pubmed.ncbi.nlm.nih.gov/12954448/)).
- **SEEKING is appetitive, not consummatory.** Davis & Montag gloss it as what prods animals "to explore for resources". It is the anticipation system, the same thing Corr calls "anticipatory pleasure" in the BAS.

The Affective Neuroscience Personality Scales tie these systems to traits. A meta-analysis of 21 samples (N = 9,939) found PLAY-Extraversion r = 0.55, SEEKING-Openness r = 0.47, SEEKING-Extraversion r = 0.34, with FEAR, SADNESS and ANGER loading on Neuroticism ([Marengo et al. 2021, *Scientific Reports*](https://pmc.ncbi.nlm.nih.gov/articles/PMC8018956/); forest plots embedded below).

*(image retired: `research/personality/images/cogsci/panksepp_anps_bigfive_meta_fig1_scirep2021.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/cogsci/panksepp_anps_bigfive_meta_fig2_scirep2021.png`, in git history at 139f75a)*

Critiques, stated fairly. LeDoux accepts conserved "survival circuits" but argues their functions "are not causally related to emotional feelings"; he objects to inferring felt fear or joy from behaviour ([LeDoux 2012, "Rethinking the emotional brain"](https://pmc.ncbi.nlm.nih.gov/articles/PMC3625946/)). Constructionists (section 2.3) deny that such circuits map one-to-one onto emotion categories at all. Panksepp's reply is that animals work to turn the stimulation on or off, which he reads as evidence of affect ([Panksepp 2011, *PLoS ONE*](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0021236)). The ANPS is self-report and correlational. **None of this dispute touches our use.** We are not claiming Loopy feels; we need a taxonomy of mammalian *action systems* whose outward behaviour people already read fluently in dogs. For that purpose Panksepp's list is the best available, and two entries dominate a companion: SEEKING (nose-forward investigation, anticipation, the look of wanting) and PLAY (solicitation, mock attack, the meta-signal "this is not serious"; the dog-specific form is in `dog-cognition-and-body-language.md`). CARE and PANIC/GRIEF give the greeting and the separation protest. LUST is out of scope. RAGE and FEAR should exist only in miniature, as indignation and startle.

### 1.5 Curiosity: Berlyne, Loewenstein, Kidd & Hayden

Berlyne split curiosity along two axes: perceptual vs epistemic, and specific (wanting one piece of information) vs diversive (wanting any stimulation, as in boredom). Loewenstein's 1994 information-gap account treats curiosity as "a cognitive induced deprivation that arises from the perception of a gap in knowledge and understanding"; a small "priming dose" of information increases it and enough information satiates it (both as summarised in [Kidd & Hayden 2015, *Neuron*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4635443/)). The supporting data: Kang et al. 2009 found curiosity about trivia answers peaks at intermediate confidence (least when people had "no clue" or were "extremely confident") and that people would pay for answers; 7- and 8-month-olds' probability of looking away "was greatest on stimulus items whose complexity ... was either very low or very high", the Goldilocks effect ([Kidd, Piantadosi & Aslin 2012, *PLoS ONE*](https://pmc.ncbi.nlm.nih.gov/articles/PMC3359326/)). Kidd & Hayden also flag an open disagreement: in Kang's task curiosity looks pleasurable, in Jepma's blurred-picture task it looks aversive until relieved.

Use for Loopy: curiosity is a drive with an inverted-U input. Something half-identified (a sound from an unexpected direction, a half-heard word, a new voice) should raise it; something fully predictable or pure noise should not. Kismet encoded the same thing: its stimulation drive drifted to "bored" when interaction became "very predictable" and to "confused" when overloaded (section 1.7).

*(image retired: `research/personality/images/cogsci-affect-motivation/kidd2012_goldilocks_lookaway_vs_complexity_plosone_fig3.png`, in git history at 139f75a)*

### 1.6 Need theories: SDT, Reiss, Maslow

- **Self-Determination Theory** posits "three innate psychological needs--competence, autonomy, and relatedness", which "when satisfied yield enhanced self-motivation and mental health" ([Ryan & Deci 2000](https://pubmed.ncbi.nlm.nih.gov/11392867/)). It is a theory about the *human's* needs. Apply it to the user, not the robot: Loopy must leave the person feeling competent and unpressured, which argues against a needy robot that nags for attention.
- **Reiss's 16 basic desires** is a psychometric catalogue. Reiss argued that nothing shown scientifically separates "intrinsic motives" from drives and that his 16 desires "are largely unrelated to each other and may have different evolutionary histories" ([Reiss 2004, *Review of General Psychology*](https://journals.sagepub.com/doi/10.1037/1089-2680.8.3.179)). Useful as a character-writing checklist (which desires are *extreme* in this character? for Snoopy: eating, status, independence, romance, and very low tranquility-seeking), not as a runtime model.
- **Maslow's hierarchy** fails as a strict hierarchy. The standard empirical review, Wahba & Bridwell's "Maslow reconsidered" (*Organizational Behavior and Human Performance* 15:212-240, [doi](https://doi.org/10.1016/0030-5073(76)90038-6)), reviewed ten factor-analytic and three ranking studies and found "only partial support for the concept of need hierarchy", with cross-sectional studies showing "no clear evidence for Maslow's deprivation/domination proposition" (abstract wording). Across 123 countries need fulfilment predicts well-being, but "largely independent of whether other needs were fulfilled" ([Tay & Diener 2011](https://pubmed.ncbi.nlm.nih.gov/21688922/)). Maslow never drew the pyramid ([Bridgman, Cummings & Ballard 2019, via Wikipedia](https://en.wikipedia.org/wiki/Maslow%27s_hierarchy_of_needs)). Kenrick et al.'s renovation keeps overlapping, situation-triggered motives and drops strict prepotency ([Kenrick et al. 2010](https://journals.sagepub.com/doi/10.1177/1745691610369469)). Verdict: **parallel drives with situational triggers, never a ladder.**

### 1.7 Homeostatic drives as engineering: Kismet and The Sims

Kismet's motivation system is the template for a robot. In the 1998 paper each drive is "a separate process with a temporal input", drifts when unattended, and is partitioned into "an under-whelmed regime, an over-whelmed regime, and the homeostatic regime"; the four drives then were social (lonely to asocial), stimulation (bored to confused), security and fatigue, the last of which forces "sleep" past a threshold ([Breazeal (Ferrell) 1998, AAAI-98](https://cdn.aaai.org/AAAI/1998/AAAI98-008.pdf)). Later Kismet write-ups settle on three drives: "a social drive that motivates Kismet to interact with people, a stimulation drive that motivates Kismet to play with toys, and a fatigue drive that motivates Kismet to rest" ([MIT homeostatic regulation page](http://www.ai.mit.edu/projects/sociable/homeostatic-regulation.html), fetched 2026-09-19; see also [Breazeal 2003](https://doi.org/10.1016/S1071-5819(03)00018-1)). The two-sided regime is the important idea: too *much* interaction is as corrective as too little, which gives the robot a principled reason to look away, withdraw or nap.

The Sims is the same idea turned into an action selector. Sims carry decaying needs ("energy, comfort, hunger, hygiene, bladder, room, social, fun, mood" in [Forbus & Wright's notes on programming Sims objects](https://www.qrg.northwestern.edu/papers/Files/Programming_Objects_in_The_Sims.pdf)) and objects *advertise* how much of each need an interaction will satisfy, scaled by personality points. Zubek's write-up gives the scoring rules: score an advertisement by the attenuated need delta, `score = sum over needs of A(current) - A(future)`, with a non-linear attenuation such as `A(x) = 10/x` so that urgent needs dominate, then pick by "weighted-random ... from the top n (eg. top 3)" because winner-takes-all looks "unpleasantly deterministic" ([Zubek, "Needs-Based AI"](https://robert.zubek.net/publications/Needs-based-AI-draft.pdf)). He also names the failure mode: false advertisements create action loops.

Verdict: Loopy's drives should be Kismet-style two-sided homeostats, and idle behaviour selection should be Sims-style: candidate behaviours advertise drive deltas, scored with a convex attenuation, sampled from the top three.

## 2. Emotion and mood

Verdict first: **run the state in a dimensional space, fire named emotions as appraisal-triggered impulses into it, and never claim the named emotions are natural kinds.** That design is compatible with every camp in the controversy below, which is the main reason to choose it.

### 2.1 Dimensional models: Russell, Watson & Tellegen, Mehrabian

Russell's circumplex places affect words around a circle defined by valence and arousal, and the neuroscience restatement proposes that all affective states arise from two systems, "one related to valence ... and the other to arousal" ([Posner, Russell & Peterson 2005](https://pmc.ncbi.nlm.nih.gov/articles/PMC2367156/)). Russell's later "core affect" is the part that matters for engineering: states "experienced as simply feeling good or bad, energized or enervated" that are always present, and that "can therefore be experienced as free-floating (mood) or can be attributed to some cause (and thereby begin an emotional episode)" ([Russell 2003](https://pubmed.ncbi.nlm.nih.gov/12529060/)). Mood and emotion are then the *same variable*, differing in whether it has been attributed to an object. Watson & Tellegen's Positive Affect and Negative Affect are the same plane rotated 45 degrees ([Watson & Tellegen 1985](https://pubmed.ncbi.nlm.nih.gov/3901060/), no abstract online; the rotation claim is the standard reading and is what the 12-point circumplex was built to integrate: [Yik, Russell & Steiger 2011](https://pubmed.ncbi.nlm.nih.gov/21707162/), four samples, N = 535, 190, 234, 395). PA/NA is the better basis for *drives* (approach energy and threat energy can both be high at once, which is BIS conflict); valence/arousal is the better basis for *expression*.

*(image retired: `research/personality/images/cogsci/russell_circumplex_posner2005_pmc_fig1.jpg`, in git history at 139f75a)*

Mehrabian adds a third axis, dominance, and names the octants: Exuberant-Bored (+P+A+D vs -P-A-D), Dependent-Disdainful (+P+A-D vs -P-A+D), Relaxed-Anxious (+P-A+D vs -P+A-D), Docile-Hostile (+P-A-D vs -P+A+D) ([Mehrabian 1996, *Australian J. Psychology*](https://cs.uky.edu/~sgware/reading/papers/mehrabian1996analysis.pdf)). The same paper gives the regressions every PAD agent since has borrowed to seed a default mood from Big Five scores (averaged across his two samples, N = 72 and 138):

```
P =  0.59 Agree + 0.19 Stab + 0.21 Extra
A = -0.57 Stab  + 0.30 Agree + 0.15 Soph
D =  0.60 Extra - 0.32 Agree + 0.25 Soph + 0.17 Consc
```

Treat these as a seeding heuristic from two small student samples, not a law. Dominance earns its place for Loopy: anger and fear share negative valence and high arousal and differ only in dominance, and Snoopy's signature register (disdain, indignation, grandiosity) lives at +D. Without D, "offended" and "scared" collapse into one posture.

*(image retired: `research/personality/images/cogsci/mehrabian_pad_space_wikimedia.png`, in git history at 139f75a)*

### 2.2 Appraisal theories: what turns an event into an impulse

- **OCC** (Ortony, Clore & Collins 1988) classifies 22 emotion types as valenced reactions to three things: consequences of events, actions of agents, and aspects of objects, with intensity variables such as desirability and likelihood. It is popular with engineers because it reads like a rule table, but it "contains a number of ambiguities that stand in the way of a truthful formalization" ([Steunebrink, Dastani & Meyer 2009, "The OCC model revisited"](https://people.idsia.ch/~steunebrink/Publications/KI09_OCC_revisited.pdf)).
- **Scherer's component process model** orders appraisal as four sequential checks: relevance (novelty, intrinsic pleasantness, goal relevance), implications (cause, outcome probability, conduciveness, urgency), coping potential (control, power) and normative significance ([PSU open textbook summary of Scherer 2001](https://psu.pb.unizin.org/psych425/chapter/component-process-model-cpm/)). The sequence is the useful part: **novelty is checked first and produces an orienting response before valence is known.** A robot should therefore orient first (ears up, head toward the source) and colour the reaction a few hundred milliseconds later.
- **Lazarus** splits appraisal into primary (is this relevant to my goals?) and secondary (can I cope?) and summarises each emotion by a "core relational theme"; his worked examples are anger, anxiety, sadness and pride ([Lazarus 1991, *American Psychologist*](https://doi.org/10.1037//0003-066x.46.8.819)).

*(image retired: `research/personality/images/cogsci/scherer_component_process_model_psu_textbook.png`, in git history at 139f75a)*

All three agree on the variables an appraiser must output: relevance, goal congruence (valence), novelty or expectedness (arousal), agency/blame, and coping potential (dominance). That five-slot frame is small enough for an LLM tool call and maps cleanly onto PAD.

### 2.3 Basic emotions versus construction: the controversy, fairly

The basic-emotions position: a small set of emotions (anger, disgust, fear, happiness, sadness, surprise, sometimes contempt) are evolved, discrete, and have universal signals, anchored in cross-cultural recognition studies starting with [Ekman & Friesen 1971](https://pubmed.ncbi.nlm.nih.gov/5542557/). Ekman's 2016 survey of nearly 250 emotion researchers reported "high agreement about the evidence regarding the nature of emotion" while acknowledging topics "where disagreements remain" ([Ekman 2016](https://pubmed.ncbi.nlm.nih.gov/26817724/)).

The constructionist position: emotion categories are concepts people apply to core affect in context; there are no dedicated fingerprints. The strongest empirical statement is the five-author review by [Barrett, Adolphs, Marsella, Martinez & Pollak 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6640856/): people "do sometimes smile when happy, frown when sad, scowl when angry ... more than what would be expected by chance", yet there is "substantial variation" across cultures and situations, and "similar configurations of facial movements variably express instances of more than one emotion category". Jack et al. reconstructed mental models of the six expressions in 30 Western and East Asian observers and concluded "we refute this assumed universality" ([Jack et al. 2012, *PNAS*](https://pubmed.ncbi.nlm.nih.gov/22509011/)).

A middle position exists. Cowen & Keltner found 2,185 videos elicit "27 distinct varieties of reported emotional experience" with boundaries that are "fuzzy rather than discrete", bridged by gradients ([Cowen & Keltner 2017, *PNAS*](https://pubmed.ncbi.nlm.nih.gov/28874542/)); they also report that category labels captured the reports better than valence and arousal did, which is a point *against* a purely two-dimensional model.

What is settled enough to build on: (1) expression-to-emotion mappings are probabilistic and context-dependent, not a lookup; (2) valence and arousal are recovered by nearly every method; (3) observers lean heavily on context (section 4). What is not settled: whether discrete categories are biological kinds. **Loopy does not need to take a side.** Context-dependence is an asset for a faceless robot: the same ear-droop reads as sad, tired or sulking depending on what just happened, so a small pose vocabulary goes a long way if the situation is legible.

### 2.4 Timescales: emotion, mood, temperament

Gross's summary of the consensus: mood is the "pervasive and sustained 'emotional climate'" and emotions are "fluctuating changes in emotional 'weather'"; emotions have specific objects and bias action, while moods are diffuse and "bias cognition more than they bias action" ([Gross 1998, *Review of General Psychology*](https://emotion.wisc.edu/wp-content/uploads/sites/1353/2021/11/Gross-1998-The-Emerging-Field-of-Emotion-Regulation-An-Integrative-Review.pdf)). In a content analysis of 65 academic sources the most cited distinguishing criterion was duration (62% of authors), then intentionality (41%) and cause (31%) ([Beedie, Terry & Lane 2005](https://www.tandfonline.com/doi/abs/10.1080/02699930541000057)).

Measured durations are longer and more variable than engineers assume. In recalled episodes across 27 emotions "sadness lasted the longest, whereas shame, surprise, fear, disgust, boredom, being touched, irritation, and relief were the shortest", and event importance plus rumination explained almost half the variance ([Verduyn & Lavrijsen 2015](https://link.springer.com/article/10.1007/s11031-014-9445-y)). The expressive burst is seconds; the felt episode is minutes to hours when the person keeps re-appraising. A robot has no rumination unless we build it, so duration is a free design parameter: **re-triggering from memory is how an emotion is made to last, not a slow decay constant.**

### 2.5 Inertia: how sticky should affect be?

Kuppens, Allen & Sheeber define emotional inertia as "the degree to which emotional states are resistant to change", measured as the lag-1 autocorrelation of momentary ratings. In 79 students beeped 10 times a day for 14 days, the average autoregressive slopes were 0.27 to 0.33 for positive emotions and 0.20 to 0.27 for negative ones (unverified — exact ranges; Table 1 values did not render on re-check); higher inertia went with low self-esteem, and in a second study (second-by-second coding of family interactions) with adolescent depression ([Kuppens, Allen & Sheeber 2010](https://ppw.kuleuven.be/okp/_pdf/Kuppens2010EIAPM.pdf)). Our back-of-envelope conversion: with beeps roughly 1.5 h apart, a slope of 0.3 implies an exponential time constant of about `-1.5 h / ln 0.3`, roughly 75 minutes, for healthy adults' momentary affect. A caution against over-engineering: across 15 studies (n = 1,777), dynamic measures "have little added value over mean levels of positive and negative affect (and variance in these affective states)" for predicting well-being ([Dejonckheere et al. 2019, *Nature Human Behaviour*](https://pubmed.ncbi.nlm.nih.gov/30988484/)).

Reading for Loopy: mean and variance carry most of the character; inertia is a seasoning. High inertia reads as depressed or sulky, very low inertia reads as shallow. A mood time constant on the order of tens of minutes, with positive affect slightly stickier than negative, is the human-plausible range, and a companion should sit at the resilient end of it.

### 2.6 Regulation (Gross)

Gross distinguishes "five sets of emotion regulatory processes: situation selection, situation modification, attention deployment, cognitive change, and response modulation", the first four antecedent-focused and the last response-focused ([Gross 1998](https://emotion.wisc.edu/wp-content/uploads/sites/1353/2021/11/Gross-1998-The-Emerging-Field-of-Emotion-Regulation-An-Integrative-Review.pdf)). Habitual reappraisers "experience and express greater positive emotion and lesser negative emotion", while suppressors "experience and express lesser positive emotion, yet experience greater negative emotion" and have worse interpersonal functioning ([Gross & John 2003](https://pubmed.ncbi.nlm.nih.gov/12916575/)).

Each family has a robot analogue, and they are a ready-made list of *visible coping behaviours*: look away from an over-stimulating person (attention deployment), turn the body away or go to sleep (situation selection), reframe aloud with a joke (cognitive change), and hold a composed pose while the antennas betray the feeling (response modulation, deliberately leaky). Suppression that leaks is the core of Snoopy's dignity comedy; see `craft-story-and-comedy.md`.

## 3. Computational affect architectures

Verdict first: **copy ALMA's layering, WASABI's dynamics, Kismet's drives and Vector's config discipline; skip the symbolic appraisers and let the LLM do appraisal.** A systematic survey of computational models of emotion (67 models (unverified — count); Geneva Smith 2023, McMaster PhD thesis, [arXiv 2307.10031](https://arxiv.org/abs/2307.10031)) found that each model tended to serve its own particular purpose (marked paraphrase — exact wording not re-checked against the thesis full text); the ones below are those with published update rules or shipped configs.

| System | State | Update rule | Time constants (as published) | Known failure modes |
|---|---|---|---|---|
| **ALMA** ([Gebhard 2005, AAMAS](https://web.archive.org/web/2010/http://www.dfki.de/~gebhard/papers/aamas05.pdf)) | 24 OCC emotions with intensity; mood = point in PAD, each axis in [-1, 1]; Big Five sets default mood | Active emotions are mapped to PAD (Table 2); their intensity-weighted "virtual emotion center" *pulls* mood toward it, and once mood is at or beyond the centre *pushes* it further into the same octant; mood drifts back to default | Emotion decay e.g. 1 minute (example config: 20 s linear, 500 ms tick); "usual mood change time is 10 minutes" octant to octant; return to default 20 minutes for the longest distance (sqrt 3) | Push phase is positive feedback and saturates at octant corners; averaging the emotion centre cancels mixed feelings; appraisal tags are hand-authored; the default-mood formula adds "+0.19 Neuroticism" to pleasure where Mehrabian's term is emotional *stability* |
| **WASABI** ([Becker-Asano & Wachsmuth 2010](https://doi.org/10.1007/s10458-009-9094-9); [author's blueprint chapter](https://www.becker-asano.de/Becker-Asano_WASABI_Blueprint_draft.pdf)) | x = emotional valence, y = mood, z = boredom; mapped to PAD with dominance supplied by cognition | x acts as a gradient on y ("the more positive the value on the x-axis, the faster the y-value increases"); two independent spring-mass systems pull x and y to zero, with the x spring stiffer; z rises linearly when nothing happens; primary emotions are points in PAD that become "aware" by distance | "updated 25 times per second"; primary-emotion activation threshold 0.64, saturation 0.2, and secondary-emotion default lifetime 10 with linear decay (unverified — not in the blueprint draft re-checked; presumably from the 2010 journal paper) | Only valence impulses go in, so arousal is derived not sensed; boredom grows in any quiet room; by design it is "susceptible to misattribution" |
| **Kismet** ([Breazeal, MIT project pages](http://www.ai.mit.edu/projects/sociable/emotions.html)) | Three drives (social, stimulation, fatigue); releasers tagged with [arousal, valence, stance]; emotion processes | Drives drift with time and are satiated by consummatory behaviour; releasers are appraised to A/V/S tags, emotion processes "compete for activation in a winner-take-all scheme"; the winner sets expression, posture and vocal quality by interpolating nine basis postures over A/V/S space | Not published as constants | Winner-take-all shows one emotion at a time "(by our choice)"; tuned by hand for a single lab setting |
| **EMA** ([Marsella & Gratch 2009](https://doi.org/10.1016/j.cogsys.2008.03.005); [author PDF](https://cs.uky.edu/~sgware/reading/papers/marsella2009ema.pdf)) | One appraisal frame per proposition in a causal plan representation: relevance, perspective, desirability, likelihood, expectedness, causal attribution, controllability, changeability; mood = aggregate of frames by label in [0..1] | Appraisal is "fast, parallel and automatic"; what is slow is the inference that changes the representation being appraised; coping strategies edit beliefs and plans, which triggers re-appraisal | None: dynamics come from the world model changing | Needs a symbolic causal model (built on SOAR); labels are "primarily a convenience" |
| **FAtiMA** ([Toolkit source, GAIPS/INESC-ID](https://github.com/GAIPS-INESC-ID/FAtiMA-Toolkit/blob/master/Assets/EmotionalAppraisal/EmotionalAppraisalConfiguration.cs)) | OCC emotions with intensity; scalar mood in [-10, 10] | Exponential decay of both; each new emotion moves mood by 0.3 x intensity x valence; mood adds 0.3 x mood to the potential of new emotions, but only when abs(mood) >= 0.5 | Defaults: emotion half-life 15 ticks, mood half-life 60 ticks (a 1:4 ratio) | Scalar mood loses arousal and dominance; authoring burden of appraisal rules ([Guimaraes et al. 2022](https://arxiv.org/abs/2206.03360)) |
| **GAMYGDALA** ([Broekens, Hudlicka & Bidarra 2016](https://ii.tudelft.nl/~joostb/files/Broekens%20Hudlicka%20Bidarra%202016.pdf); [Popescu, Broekens & van Someren, *IEEE Trans. Affective Computing*](https://doi.org/10.1109/T-AFFC.2013.24)) | Per-agent goals with utility in [-1, 1]; beliefs with likelihood; like/dislike relations; OCC emotions plus a PAD summary | Developer annotates each event with its effect on goals; engine derives emotions, decays them, updates relations | Decay configurable | Deliberately "does not implement any reasoning, memory or attentional processing"; conflicting goals must be managed by the developer |
| **Cozmo / Vector** (Anki) | Cozmo: "Mood Manager ... actively tracking 9 points of emotion" ([Anki sound designer Ben Gabaldon, 2016](https://designingsound.org/2016/11/15/sound-for-robots-an-interview-with-sr-sound-designer-ben-gabaldon/)); the screenshot lists Happy, Calm, Brave, Confident, Charged, Excited, Social, Winning, WantToPlay. Vector: five dimensions, Happy, Confident, Social, Stimulated, Trust ([mood_config.json in a public mirror of the Vector source](https://github.com/kercre123/victor/blob/master/resources/config/engine/mood_config.json)) | Named events add fixed deltas to several dimensions at once (e.g. `InteractWithNamedFace`: Social +0.8, Happy +0.5, Stimulated +0.4; `FistBumpLeftHanging`: Happy -0.8) (unverified — event names exist in the Anki codebase but the delta values were not re-checked against a source file); each event has a *repetition penalty* curve; decay is a piecewise-linear graph per dimension | Default: hold 10 s, 0.9 at 30 s, 0.6 at 75 s, zero at 150 s. Social: zero at 100 s. Confident: hold 30 s, zero at 70 s. Stimulated decays by a value-dependent amount per minute (0.12/min mid-range). Trust does not decay. Default repetition penalty ramps from 0 to full effect over 0.5 to 10 s; face sighting takes 300 s to recover full effect (unverified — penalty windows; no `face_events.json` found in the mirror's engine config dir on re-check) | No mood layer: every dimension returns to zero in minutes, so there is no "bad day"; event table is hand-tuned and product-specific. Licence of the mirrored source is unclear: reference-only |

*(image retired: `research/personality/images/cogsci-affect-motivation/alma_pull_push_mood_function_gebhard2005_fig2.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/cogsci-affect-motivation/kismet_affect_space_arousal_valence_stance_mit.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/cogsci-affect-motivation/kismet_drive_homeostatic_regimes_mit.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/cogsci-affect-motivation/cozmo_mood_manager_nine_dimensions_crop.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/cogsci-affect-motivation/alma_occ_to_pad_mapping_gebhard2005_table2.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/cogsci-affect-motivation/wasabi_pad_space_primary_secondary_emotions_becker-asano2010_fig1.png`, in git history at 139f75a)*

Three lessons that transfer.

1. **Drive state should colour affect directly.** On Kismet, a drive in the homeostatic regime feeds "positive valence and balanced arousal" ("contented"); under-stimulated feeds negative valence and low arousal ("bored", building to "sorrow"); overwhelmed feeds negative valence and high arousal ("distress") ([MIT homeostatic regulation page](http://www.ai.mit.edu/projects/sociable/homeostatic-regulation.html)). The human then regulates the robot by reading its face. That loop is the whole product.
2. **Express from the continuous space, not the label.** Kismet's emotions page gives the reasons (marked paraphrase — page re-checked but body text rendered poorly): expression reflects the nuance of the underlying assessment rather than a category, and smooth trajectories through affect space give the observer immediate feedback on how their behaviour is influencing the robot's internal state.
3. **Shipped robots use seconds-to-minutes constants and explicit habituation.** Vector's emotions are gone in 70 to 150 s, and the repetition penalty is what stops a user farming the same reaction. ALMA's 10 to 20 minute mood constants are the only published values for the slow layer; FAtiMA's 1:4 emotion-to-mood ratio is the only published ratio. The two bands are visible at a glance below; Loopy's proposed curves sit inside both.

*(image retired: `research/personality/images/cogsci-affect-motivation/affect_decay_curves_vector_alma_sentipolis_vs_loopy.png`, in git history at 139f75a)*

### 3.1 LLM agents with persistent affect (2023-2026)

- **Chain-of-Emotion** has the model appraise the situation in text before it replies; it outperformed control LLM architectures "on a range of user experience and content analysis metrics" in a game setting ([Croissant et al. 2024, *PLoS ONE*](https://doi.org/10.1371/journal.pone.0301033)). Appraisal as an explicit intermediate step is cheap and it works.
- **Sentipolis** names the failure we must avoid, "emotional amnesia", and fixes it with a PAD state outside the model, "dual-speed emotion dynamics" (fast per-turn updates, slow updates at reflection time, explicitly borrowing EMA's fast/slow split), exponential decay `s(t+dt) = s(t) * 2^(-dt/T_half)` with "a half-life of 120 minutes", and emotion-tagged memory retrieval. Gains were model-dependent: believability rose for stronger models and "can drop for smaller ones", and emotion-awareness "can mildly reduce adherence to social norms" ([Fu et al. 2026, arXiv 2601.18027](https://arxiv.org/abs/2601.18027)).
- **LLMs carry their own emotion representations.** Interpretability work on Claude Sonnet 4.5 found internal emotion-concept representations that "causally influence the LLM's outputs", including sycophancy and reward hacking; the authors call these "functional emotions" and stress they "do not imply that LLMs have any subjective experience" ([Sofroniew et al. 2026, arXiv 2604.07729](https://arxiv.org/abs/2604.07729)). Consequence: a mood line in the prompt is not decoration, it steers behaviour broadly, so negative moods must be bounded and phrased as *expression style*, never as a reason to be unhelpful.

Common failure modes across these systems: state kept only in the context window (lost on reconnect or truncation); the LLM asked to *be* the dynamics (it drifts, and mirrors the user's affect instead of having its own); labels without intensity; mood that never returns to baseline; and affect that leaks into task competence.

## 4. How humans read emotion into minimal cues

Verdict first: **observers supply most of the emotion themselves, from context and kinematics; Loopy's job is to give them a legible situation, the right speed, and then hold still.** Animacy, the intentional stance and Heider-Simmel are owned by `cogsci-humor-perception-ethics.md`; this section covers only what bears on the affect layer.

### 4.1 The Kuleshov effect: real, smaller than the legend, and it moves valence more than labels

The film legend (a neutral face reads as hungry, grieving or tender depending on the intercut shot) has a mixed record. The first controlled replication, Prince & Hensley 1992, found most viewers saw no emotion in the neutral face; later work found the effect under better-controlled conditions (history as reviewed in [Cao et al. 2024, *PLoS ONE*](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0308295)). The modern evidence:

- With photographic stills, context shifted *labels*: "more faces labeled as 'happy' after viewing pleasant context and more faces labeled 'sad' or 'fearful' after viewing unpleasant context", even with context held in memory for 10 s; valence and arousal ratings were "mixed" ([Mullennix et al. 2019, *PLoS ONE*](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224623)).
- With purpose-shot film and a face-scene-face structure, fearful or happy scenes "significantly influence the interpretation of emotion on neutral faces" (59 viewers; replicated in 31 more under fMRI) ([Cao et al. 2024](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0308295)).
- The brain does not get fooled at the perceptual stage: despite a behavioural context effect, "the electrophysiological indexes still indicate that the face is evaluated as neutral" ([Calbi et al. 2019, *Scientific Reports*](https://pmc.ncbi.nlm.nih.gov/articles/PMC6376122/)). The attribution is an inference layered on top.
- When cinematic continuity is removed, context biased valence ratings but "multinomial regression revealed no effect of context on emotional categorization" (32 participants (unverified — sample size and quote; DOI page would not render on re-check; title, authors Szaszko & Loebus, journal *i-Perception*, March 2026 confirmed via Crossref); [Szaszko & Loebus 2026, *i-Perception*](https://doi.org/10.1177/20416695251410119)).

*(image retired: `research/personality/images/cogsci-affect-motivation/kuleshov_face_scene_face_paradigm_cao2024_plosone_fig1.png`, in git history at 139f75a)*

Reading for Loopy: context reliably colours the *valence* an observer assigns to an ambiguous pose; it produces a specific emotion label only when the observer perceives a causal link (the character is *looking at* that thing, or *just heard* that sentence). So the robot should mark the link: orient to the cause first, then go still or make a small ambiguous move. A near-neutral head after a user's bad news will be read as sympathy, provided the head visibly turned to the user when they spoke. Bodies dominate faces anyway: at peak intensity, positive and negative situations "were successfully discriminated from isolated bodies but not faces", and viewers then hallucinated the matching valence into the faces ([Aviezer, Trope & Todorov 2012, *Science*](https://europepmc.org/article/MED/23197536)). Having no face costs less than it seems.

### 4.2 Kinematics carry arousal; structure carries valence

- Point-light arm movements (drinking, knocking) performed with ten affects yield a two-dimensional perceptual space "similar to a circumplex", whose activation axis "was highly correlated to the kinematics of the movement" and survived phase-scrambling and inversion, while pleasantness "appears to be carried in the phase relations between the different limb segments" ([Pollick et al. 2001, *Cognition*](https://europepmc.org/article/MED/11716834)).
- On robots the same split appears. Varying only acceleration and curvature of a moving robot, "the level of acceleration can be used to predict perceived arousal", "valence information is at least partly encoded in an interaction between acceleration and curvature", and "the type of embodiment had no effect" ([Saerbeck & Bartneck 2010, HRI](https://www.bartneck.de/publications/2010/perceptionAffectElicitedRobotMotion/saerbeckBartneckHRI2010.pdf)).
- A single rigid shape looks alive when speed and heading change together, more so with larger changes and when its long axis aligns with its motion ([Tremoulet & Feldman 2000, *Perception*](https://europepmc.org/article/MED/11145086)).

*(image retired: `research/personality/images/cogsci/heider_simmel_1944_stills_vr_replication_scirep2024_fig1.png`, in git history at 139f75a)*

Reading for Loopy: **arousal is nearly free and embodiment-independent**: scale speed, acceleration and amplitude. **Valence is the hard channel**: it lives in shape and coordination (smooth arcs versus jerky reversals; antennas moving together versus in opposition; head up versus down), and it is what context fills in when the motion is ambiguous. Dominance maps onto vertical posture and gaze: head high and steady versus low and averted. This gives the expression mapping in the model below.

## Implications for Loopy

Each rule cites the section that supports it.

1. Temperament is a fixed vector of system gains (approach, threat, conflict, play, seeking, care, control), not adjectives; write it once and never let the LLM edit it (1.1, 1.2, 1.4).
2. Split negative affect in two: high frustration/indignation gain, low fear gain. One "neuroticism" dial cannot make Snoopy (1.1, Evans & Rothbart's six-factor split).
3. Give BIS conflict its own behaviour: approach-retreat, split antennas, peek and withdraw. It is the most legible inner state a faceless robot has (1.2, Corr).
4. Make SEEKING visible as anticipation: the robot is most animated *before* the payoff, not after it (1.2 BAS "anticipatory pleasure", 1.4).
5. PLAY needs a solicitation signal and a "not serious" marker before any mock-rude or teasing act; author the missing play-bow first (1.4; inventory gaps).
6. Curiosity input follows an inverted U: react most to half-identified stimuli, ignore both the fully predictable and pure noise (1.5, Kang; Kidd et al.).
7. Drives are two-sided homeostats: too much interaction produces withdrawal just as too little produces seeking. Overwhelm is a first-class state (1.7, Kismet).
8. Never rank drives in a ladder; run them in parallel and let the most out-of-band one win by a convex urgency score (1.6 Tay & Diener; 1.7 Zubek).
9. Pick idle behaviours by weighted-random among the top three scored candidates, with per-behaviour repetition penalties, so Loopy is neither deterministic nor farmable (1.7 Zubek; 3 Vector).
10. Do not make Loopy needy. The human's autonomy and competence needs outrank the robot's social drive; solicitation must be cheap to ignore (1.6, SDT).
11. Hold state in PAD, not labels. Dominance is required to separate indignant from scared and smug from merely happy (2.1, Mehrabian; 3, ALMA Table 2).
12. Mood and emotion are one variable at two speeds; an emotion is core affect attributed to a cause, so every emotion impulse must carry its cause string (2.1, Russell 2003).
13. Appraise in five slots (relevance, congruence, novelty, agency, coping), orient to novelty first, colour the reaction second (2.2, Scherer; OCC; Lazarus).
14. Treat emotion labels as conveniences for choosing a recorded move and wording a prompt, never as the state itself (2.3, Barrett et al.; 3, EMA "primarily a convenience").
15. Emotions last seconds to a couple of minutes, mood 10 to 20 minutes, with explicit habituation; make an emotion persist by re-triggering it from memory, not by slowing its decay (2.4 Verduyn; 3 Vector, ALMA, FAtiMA).
16. Keep inertia low and recovery from negative mood faster than from positive: sticky negative affect reads as depression (2.5, Kuppens et al.).
17. Regulation is visible behaviour: look away, turn away, nap, joke; and suppression should leak through the antennas (2.6, Gross; Gross & John).
18. Affect state lives outside the LLM, survives reconnects and restarts with elapsed-time decay, and is pushed to the voice model as a short rate-limited line; the LLM appraises but never integrates (3.1, Sentipolis; failure-mode list).
19. Bound what the voice model is told: negative mood is an expression style (sulky, theatrical, terse), never a licence to be unhelpful, because emotion framing causally shifts LLM behaviour (3.1, Sofroniew et al.).
20. Arousal goes into speed, acceleration and amplitude; valence into shape, symmetry and posture; then orient to the cause and hold still so context can finish the job (4.1 Kuleshov studies; 4.2 Pollick, Saerbeck & Bartneck).

## Recommended layered affect model for Loopy

Shape: ALMA's layering (temperament sets a home mood, emotions pull mood), WASABI-style continuous dynamics, Kismet's two-sided drives, Vector's event table with repetition penalties, and an LLM as the slow appraiser. One pure module, `affect.py`, stepped inside the existing 50 Hz loop; it does no I/O and returns an immutable `AffectFrame`. The existing `Mood` envelope in `reachy_expression.py` (label plus strength, attack 0.8 s, release 2.5 s) stays as the last display stage and is fed by this model rather than set by hand.

```
temperament (fixed) --> drives (minutes) --> mood m (tens of minutes) <-- pull -- emotion e (seconds)
                                   \______________ AffectFrame = clamp(m + e) ______________/
                                          |                                  |
                       50 Hz expression modulators + move requests    voice-model affect line
```

### Layer 0. Temperament (constants, versioned in the repo)

| Name | Value | Meaning | Source |
|---|---|---|---|
| `bas`, `fffs`, `bis` | 0.8, 0.25, 0.5 | gain on appetitive impulses, on threat impulses, on conflict behaviour | 1.2 |
| `seeking`, `play`, `care`, `panic`, `rage`, `fear` | 0.9, 0.85, 0.7, 0.4, 0.35, 0.2 | per-system impulse gains; `rage` is indignation, `panic` is separation protest | 1.4 |
| `control` | 0.45 | effortful control: fraction of an emotion that suppression can hide from the head (antennas always get the full signal) | 1.1, 2.6 |
| `m0` | P +0.40, A -0.09, D +0.41 | home mood, "relaxed" octant (+P -A +D): content, unhurried, self-assured | Mehrabian's averaged regressions (2.1) with placeholder traits E 0.6, A 0.3, C -0.2, Stab 0.5, Soph 0.7; final trait values belong to `cogsci-traits-and-dynamics.md` |

### Layer 1. Drives (two-sided homeostats, d in [-1, 1]; 0 = satisfied, + = deprived, - = overwhelmed)

| Drive | Panksepp system | Rises when | Satiated by | Overwhelmed by | Rise time 0 to 1 |
|---|---|---|---|---|---|
| `social` | CARE, PANIC | no face and no speech addressed to it | face contact, being spoken to, antenna touch | crowding, sustained loud speech, rapid interruptions | 10 min |
| `play` | PLAY | idle or long serious stretches | banter, games, detected laughter, user play signals | its own sustained high arousal (needs a settle) | 15 min |
| `curiosity` | SEEKING | nothing novel | sounds from new directions, new topics, tool results, half-identified stimuli (inverted-U gain) | input it cannot parse: overlapping talkers, repeated ASR failure | 5 min |
| `rest` | (homeostatic) | awake time, motion duty, motor temperature, late hour | dozing posture, quiet | n/a | 90 min |
| `ritual` | SEEKING as anticipation | a scheduled event approaches (the user's usual return, "suppertime") | performing the ritual | n/a | event-driven ramp over the final 10 min |

Rise times are starting values to tune, bracketed by the evidence available: Pollen's own move descriptions trigger boredom after 2 minutes of silence (inventory), Vector's Stimulated dimension drains its mid-range in about 8 minutes (0.12 per minute, section 3), ALMA moves mood in 10 to 20 minutes. The homeostatic band is |d| < 0.3. Drive-to-affect mapping is Kismet's (section 3): in band adds (+P, 0); deprived adds (-P, -A), bored then sorrowful; overwhelmed adds (-P, +A), distress.

### Layer 2. Mood (slow PAD) and Layer 3. Emotion (fast PAD displacement)

```python
# every tick, dt = 0.02 s
for d in drives:                                  # Layer 1
    d.value = clamp(d.value + d.rate * dt - d.satiation_this_tick + d.overload_this_tick_neg, -1, 1)

m_target = m0 + sum(w[d] * drive_affect(d.value) for d in drives)       # Kismet regimes
tau_m = 18*60 if m_target.P >= m.P else 15*60     # positive slightly stickier (Kuppens ratio ~1.2)
m += (m_target - m) * (1 - exp(-dt / tau_m))      # ALMA-scale: 10-20 min

for ev in reflex_events + llm_appraisals:         # Layer 3 inputs
    c = ev.pad                                    # from event table, or from the 5-slot frame
    I = ev.intensity * gain[ev.system]            # temperament
    I *= ramp(now - last_seen[ev.key], ev.t_rep)  # Vector repetition penalty, default 10 s, greetings 300 s
    I *= 1 + 0.3 * congruence(m, c) if abs(m.P) > 0.25 else 1   # FAtiMA mood->emotion factor and dead zone
    e.add(impulse=c * I, cause=ev.cause, label=nearest_label(c), hold=ev.hold, tau=ev.tau)
    m += 0.15 * I * (c - m)                       # pull only, never push: bounded, cannot run away

e.step(dt)                                        # per impulse: attack 0.3 s, hold, exponential release
conflict = min(e.approach_energy, e.avoid_energy) * bis          # BIS
shown = m + e.total * (1 - suppress * control)    # head; antennas use m + e.total unsuppressed
return AffectFrame(pad=clamp(shown), antennas_pad=clamp(m + e.total), label, intensity, cause, conflict, drives)
```

Appraisal has two paths, after EMA and Sentipolis. The **reflex path** is a JSON table like Vector's (`face_appeared`: P +0.5, A +0.4, D 0; `loud_bang`: P -0.3, A +0.8, D -0.4; `user_laughed`, `barge_in`, `asr_fail`, `tool_ok`, `tool_fail`, `antenna_pressed`, `name_spoken`, `long_silence`) and runs in the loop. Every reflex event first emits an arousal-only orienting impulse; the valenced impulse follows on the next ticks (Scherer's novelty-first ordering). The **cognitive path** is a tool the Responses backend (or the live model) calls, `feel(relevance, congruence, novelty, agency, coping, cause)`, each in [-1, 1] or [0, 1]; the module maps it to PAD as `P = congruence * relevance`, `A = relevance * max(novelty, abs(congruence))`, `D = coping * 2 - 1`, shifted up by 0.3 when blame falls on someone else and congruence is negative (indignation rather than worry). The LLM appraises; it never integrates or stores the state.

| Constant | Value | Justification |
|---|---|---|
| Emotion attack | 0.3 s | must land inside a conversational beat; design choice |
| Emotion hold then release tau | default 5 s hold, 20 s tau; startle, surprise, relief 0 s and 3 s; indignation 8 s and 40 s; sulk or sadness 10 s and 90 s (untested proposal values) | Vector: hold 10 s, gone by 70 to 150 s; ALMA example config 20 s linear decay, 1-minute example in text; Verduyn & Lavrijsen: sadness longest; surprise, fear, irritation, relief shortest |
| Emotion to mood pull | 0.15 x intensity | FAtiMA's 0.3 factor on its 20-point mood scale; pull-only avoids ALMA's push-phase saturation |
| Mood tau | 18 min up, 15 min down | ALMA 10 min octant-to-octant, 20 min return; human momentary-affect tau about 75 min (2.5) is too sticky for short sessions; FAtiMA ratio 1:4 is the lower bound |
| Repetition window | 10 s default, 300 s for greetings (untested proposal values; Vector penalty windows unverified — see §3 table) | Vector `mood_config.json` (decay graphs confirmed from the public mirror; penalty curves not located) |
| Persistence | write `m`, drives, timestamp to disk every 30 s; on start apply elapsed-time decay | Sentipolis "emotional amnesia"; Vector's non-decaying Trust shows some state should outlive sessions |
| Negative clamp | P >= -0.6 internally, >= -0.4 in anything sent to the LLM | 2.5 (sticky negative affect reads as depression); 3.1 (functional emotions steer LLM behaviour) |

### Layer 4a. Expression in the 50 Hz loop

Continuous modulators computed from `AffectFrame` every tick and applied as SECONDARY additive offsets and gains (section 4.2 for the mapping logic). All ranges below are untested proposal values, but each sits inside the limits in `reachy-expressive-inventory.md` (head pitch/roll ±40°, yaw ±180°, body yaw ±160° with head-minus-body delta ≤65°, antennas to ±180° in recorded moves, z translation to ~20 mm):

| Signal | Drives | Range |
|---|---|---|
| Arousal | amplitude gain, slew and acceleration gain, breathing rate, idle sway, ear-flick rate | gain 0.6 to 1.4; breath 0.15 to 0.35 Hz |
| Pleasure | antenna rest angle (up and forward to drooped and back), head pitch bias, interpolation flavour (`cartoon` overshoot when P > 0.3 and A > 0.2, `minjerk` when calm, abrupt reversals when P < -0.3 and A > 0.3), antenna symmetry | antennas +25 to -35 degrees about rest; pitch -4 to +6 degrees |
| Dominance | head height (z) and chin, gaze hold time before aversion, squareness of body yaw to the person | z +3 to -4 mm; gaze hold 1 to 4 s |
| `conflict` | approach-retreat oscillation on x and pitch, antennas split, speed gain x 0.7 | up to 1 Hz, decays with the conflict |

Discrete PRIMARY requests: when an emotion's intensity crosses 0.5 and the intent queue is free, request the matching recorded move (for example `displeased1`, `enthusiastic2`, `inquiring1`) through the same one-writer queue, never while the user is mid-sentence unless intensity exceeds 0.8, with per-move repetition penalties. Kuleshov rule: on any caused emotion, orient to the cause first, then hold near-neutral for 0.8 to 1.5 s before any labelled gesture. Idle behaviour is chosen Sims-style: each candidate advertises drive deltas and preconditions (`look_around`: curiosity -0.2; `play_bow`: play -0.3, needs a face and a quiet user; `settle_and_sigh`: rest -0.1; `nap`: rest -0.6, needs 5 min without a face; `greet`: social -0.5, needs a face after 10 min without), is scored by `sum(A(d_now) - A(d_after))` with `A(x) = 1 / (1.05 - x)`, and one of the top three is sampled.

### Layer 4b. Voice model instructions

- **Static** (session start): persona plus temperament in words. Owned by `llm-voice-persona-engineering.md`.
- **Dynamic**: one line through `session.instructions.append`, sent when the mood octant changes, when mood moves more than 0.25, or when an emotion above 0.5 fires; coalesced to at most one every 20 s. Template: `[affect] mood: relaxed and pleased with yourself. just now: mildly indignant (the user laughed at your joke). drives: play high, social fine, rest fine. Show this only through tone, pacing and word choice. Do not mention this note. Stay fully helpful.` Words, not numbers: the model reads adjectives more reliably than coordinates, and ALMA's "slightly / moderate / fully" plus octant names give a ready vocabulary.
- **Prosody hints** ride the same line: arousal to pace and energy, pleasure to warmth, dominance to assertiveness.
- **Feedback**: the live model's transcript is scanned by the reflex path (laughter, praise, scolding, name) and the backend may call `feel(...)`; both only ever add impulses.
- **Guards**: suppress is forced to 1 during delegated tool work and whenever the user sounds distressed; negative affect reaching the LLM is clamped and phrased as style; the affect line is dropped entirely if the user asks Loopy to be serious.

### What to build first

1. `affect.py` with drives, mood, emotion and the reflex table; log `AffectFrame` at 1 Hz and tune constants against real sessions before wiring any motion.
2. The modulators (arousal to gains, pleasure to antenna rest and pitch, dominance to height), because they are continuous and cannot misfire.
3. The affect line to the voice model, then `feel(...)`.
4. PRIMARY move requests and Sims-style idle selection last, once habituation is proven.

## Verification log (2026-09-19)

Adversarial re-check of the note's load-bearing claims. Each cited source was re-opened (Jina reader, raw file, or API record). Status: confirmed (source says it), corrected (fixed inline), unverified (could not confirm; marked inline).

| # | Claim | Status | Source used |
|---|---|---|---|
| 1 | Rothbart temperament = reactivity + regulation; Evans & Rothbart 2007 five factors (n=258) / six factors (n=700), aggressive vs non-aggressive negative affect split | confirmed | Bowdoin ATQ2007 PDF (abstract + method) |
| 2 | Revised RST: FFFS/BAS/BIS roles; Corr tag lines ("Get me out of here!", "Let's go for it!", "Watch out, be very careful!"); "anticipatory pleasure"; BIS = goal-conflict detector | confirmed | Corr handbook chapter PDF; McNaughton & Corr 2004 PubMed 15225972 |
| 3 | Three-factor (BIS/BAS/FFFS) structure recoverable; Reuter et al. 2015 CFA (RMSEA .069/.060, CFI .92/.93) | confirmed | Reuter et al. 2015 Frontiers full text |
| 4 | Cloninger 1993: 4 temperaments + 3 characters, "independently heritable", n=300 | confirmed | PubMed 8250684 abstract |
| 5 | Farmer & Goldberg 2008: n=727, facet CFA/EFA "did not support the organization", HA/NS/SD "not well differentiated"; Cloninger comment + reply exchange | confirmed | PMC2810834; reply PMC2538625 |
| 6 | Panksepp 7 systems; decorticate rats play; 16 grad students picked intact pup; parafascicular lesions −73% pinning | confirmed | Davis & Montag 2019 Frontiers full text |
| 7 | Juvenile rat 50 kHz chirps in play/tickling | confirmed | PubMed 12954448 abstract |
| 8 | ANPS meta-analysis: 21 samples, N=9,939, PLAY–Extraversion .55, SEEKING–Openness .47, SEEKING–Extraversion .34 | confirmed | PMC8018956 full text + Table 2 |
| 9 | LeDoux: survival circuits "not causally related to emotional feelings"; Panksepp 2011 self-stimulation reply | confirmed | PMC3625946 abstract; PLoS ONE 10.1371/journal.pone.0021236 record |
| 10 | Loewenstein information-gap quote, priming dose, satiation; Kang U-shape ("no clue"/"extremely confident", paid for answers); Kidd 2012 Goldilocks look-away (7–8 mo, greatest at very low/very high complexity) | confirmed | Kidd & Hayden 2015 Neuron (PMC4635443) full text |
| 11 | SDT three needs quote; Reiss 16 desires ("largely unrelated", "different evolutionary histories") | confirmed | PubMed 11392867 abstract; Reiss 2004 record + abstract text |
| 12 | Wahba & Bridwell: 10 factor-analytic + 3 ranking studies, "only partial support", "no clear evidence" for deprivation/domination; Tay & Diener 123 countries, needs "largely independent"; Maslow never drew the pyramid; Kenrick renovation | confirmed | Wahba abstract text; PubMed 21688922 abstract; Wikipedia (citing Bridgman et al. 2019); Kenrick DOI record |
| 13 | Kismet 1998: 4 drives (social/stimulation/security/fatigue), under-/over-whelmed + homeostatic regimes, lonely/asocial, bored/confused, predictable→bored, sleep threshold | confirmed | AAAI-98 PDF full text |
| 14 | Later Kismet 3 drives (social/stimulation/fatigue); drive→affect mapping (contented/bored→sorrow/overwhelmed→distress); releasers tagged [arousal, valence, stance]; winner-take-all | confirmed | MIT homeostatic-regulation + emotions pages |
| 15 | Sims decaying needs list; objects advertise need deltas | confirmed | Forbus & Wright PDF ("energy, comfort, hunger, hygiene, bladder, room, social, fun, mood") |
| 16 | Zubek attenuated need-delta score, A(x)=10/x, weighted-random top 3, "unpleasantly deterministic", false-advertisement loops | confirmed | Zubek Needs-based-AI draft PDF |
| 17 | Russell core-affect quotes; Posner restatement; Yik 12-PAC (Ns 535/190/234/395); Watson & Tellegen 1985 exists, no abstract online | confirmed | PubMed 12529060, 21707162, 3901060 abstracts; PMC2367156 record |
| 18 | Mehrabian PAD octant names; N=72 sample; P/A/D-from-traits seeding equations | confirmed with caveat | Mehrabian 1996 PDF (octants, N=72, averaging across two studies); equations already hedged as heuristic with placeholder traits |
| 19 | OCC 22 types; Steunebrink "ambiguities ... truthful formalization"; Scherer 4 checks, novelty-first orienting; Lazarus core relational themes (1991 Am. Psychologist) | confirmed | Steunebrink PDF; PSU textbook page; Lazarus DOI record |
| 20 | Basic-emotions vs construction: Ekman & Friesen 1971; Ekman 2016 "nearly 250", "high agreement ... disagreements remain"; Barrett quotes; Jack (30 observers, "refute this assumed universality"); Cowen & Keltner (2,185 videos, 27 varieties, fuzzy boundaries, labels beat dimensions) | confirmed | PubMed 5542557, 26817724, 22509011, 28874542 abstracts; PMC6640856 abstract |
| 21 | Gross mood/emotion weather-climate; five regulation families; Gross & John reappraisal/suppression findings | confirmed | Crossref record + independent corroborating sources (1998 PDF failed to render); PubMed 12916575 abstract verbatim |
| 22 | Beedie (65 sources; duration 62%, intentionality 41%, cause 31%); Verduyn (27 emotions, sadness longest, rumination ≈ half variance); Dejonckheere (15 studies, n=1,777, "little added value") | confirmed | TandF, Springer, PubMed 30988484 abstracts |
| 23 | Kuppens inertia design/existence (79 students, 10×14 days, self-esteem/depression links); exact slope ranges 0.27–0.33 / 0.20–0.27 | confirmed / unverified (ranges) | KUL PDF (methods + results prose; Table 1 numbers did not render) |
| 24 | ALMA: 24 OCC→PAD Table 2 values, pull/push, 20 s linear decay @500 ms tick, 10-min mood change, 20-min return over √3, +0.19 Neuroticism default-mood term | confirmed | alma.dfki.de AAMAS05 PDF |
| 25 | WASABI: 25 Hz updates, x-gradient on y, stiffer x spring, linear boredom rise, misattribution susceptibility; threshold 0.64 / saturation 0.2 / secondary lifetime 10 | confirmed / unverified (numbers) | Becker-Asano blueprint draft PDF |
| 26 | EMA "fast, parallel and automatic", SOAR base, labels "primarily a convenience"; FAtiMA 15/60-tick half-lives, 0.3 factors, 0.5 dead zone, mood in [−10, 10]; GAMYGDALA records | confirmed | Marsella & Gratch PDF; FAtiMA-Toolkit source files; Crossref records |
| 27 | Cozmo 9-point Mood Manager; Vector decay graphs (default 10/30/75/150 s, Social 0@100 s, Confident hold-30/0@70 s, Stimulated 0.12/min, Trust no decay); Vector event deltas + repetition-penalty windows + face 300 s | confirmed / unverified (event/penalty specifics) | Designing Sound interview; raw mood_config.json from victor mirror |
| 28 | Chain-of-Emotion outperformance quote; Sentipolis (emotional amnesia, PAD, dual-speed, 120-min half-life, decay formula, model-dependent gains, social-norms tension); functional emotions (Sonnet 4.5, causal, sycophancy/reward hacking, no subjective experience) | confirmed | PLoS ONE 10.1371/journal.pone.0301033 abstract; arXiv 2601.18027 full text; arXiv 2604.07729 abstract |
| 29 | Kuleshov: Prince & Hensley 1992; Mullennix labels quote + 10 s + mixed V/A; Cao 59 + 31 fMRI; Calbi electrophysiology-neutral; Szaszko n=32 + quote | confirmed / unverified (Szaszko n + quote) | Crossref records; PLoS ONE abstracts; PMC6376122 |
| 30 | Aviezer bodies-over-faces quote; Pollick kinematics/phase split; Saerbeck acceleration/curvature/embodiment quotes; Tremoulet speed+heading/axis-alignment | confirmed | PubMed 23197536, 11716834, 11145086 abstracts; Saerbeck & Bartneck PDF |
| 31 | Smith 2023 survey (67 models; purpose quote); Kismet expression-reason quotes; Breazeal 2003 record; Guimaraes 2022 authoring-burden | corrected (de-quoted/marked) / confirmed (records) | arXiv 2307.10031 record (Geneva Smith thesis); MIT emotions page (rendered poorly) |
| 32 | Robot motion numbers vs inventory; image paths and INDEX files | confirmed | All 16 embedded paths exist on disk; `file` confirms real PNG/JPEG, no zero-byte files; cogsci INDEX counts 16 images, cogsci-affect-motivation INDEX 17 images — both match; Heider–Simmel 2024 VR replication confirmed (Sci. Rep. 14:17103) |

Overall reliability: usable-with-caveats — the literature grounding is substantially real (nearly all papers exist with matching authors/years/venues and most numbers and quotes verified verbatim), but a handful of second-order specifics (Kuppens slope ranges, WASABI thresholds, Vector event/penalty numbers, Szaszko n=32, Smith count/quote, Kismet expression wording) are marked (unverified) inline and should not be cited onward without opening those sources.

