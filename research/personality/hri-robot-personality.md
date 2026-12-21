# HRI research on robot personality and social perception (for Loopy)

Surveyed 2026-09-19. Literature study for the Loopy personality on Reachy Mini Wireless (6-DoF head, body yaw, two antennas, voice, no face / screen / limbs). Physical vocabulary is in [reachy-expressive-inventory.md](reachy-expressive-inventory.md). Sibling notes own adjacent scope: ethics and deception in `cogsci-humor-perception-ethics.md`, LLM persona mechanics in `llm-voice-persona-engineering.md`, zoomorphic robots in `animal-robots.md`, ear and tail semantics in `dog-cognition-and-body-language.md`, trait theory in `cogsci-traits-and-dynamics.md`.

Status 2026-09-19: verification pass in progress. Most quantitative claims below were checked against full text or primary sources on 2026-09-19 (see Verification log); items still marked (unverified) could not be confirmed from accessible sources and should not be relied on.

## 1. Foundations: why people treat a desk robot as someone

**Verdict: social treatment of Loopy is close to free at first contact and is not free at month three. Every foundation theory below predicts the same thing: cues buy the first impression, contingency and consistency have to buy the rest.**

### 1.1 Media Equation and CASA, and how much of it still stands

| Source | What it showed | Status |
|---|---|---|
| Reeves & Nass, *The Media Equation* (1996); [Nass, Steuer & Tauber, CHI 1994](https://doi.org/10.1145/191666.191703) | People apply politeness, reciprocity, gender stereotypes and personality attributions to computers while denying that they do. | Canonical; original samples were small. |
| [Nass & Moon 2000](https://doi.org/10.1111/0022-4537.00153) | The mechanism is *mindlessness*: overlearned social scripts fire on minimal cues. The authors argue anthropomorphism (a belief that the machine is humanlike) "cannot explain the results". | Theory paper; the mechanism is the contested part. |
| [Nass & Lee 2001](https://doi.org/10.1037/1076-898X.7.3.171) | Two experiments with plainly synthetic TTS. Listeners recognised extrovert vs introvert voices, preferred the voice matching their own personality (similarity-attraction), and preferred a voice whose personality matched the text it read (consistency-attraction). The abstract names the design knobs: "words per minute or frequency range". | Widely cited; no direct modern replication found. |
| [Johnson, Gardner & Wiles 2004](https://doi.org/10.1016/j.ijhcs.2003.12.008) | N = 158. Flattery from a computer worked only on *high*-experience users. | Experience moderates CASA, but not in the "novices are gullible" direction. |
| [Carolus et al. 2019](https://doi.org/10.1016/j.chb.2018.12.030) | N = 85. A *talking* phone that was polite was rated better than an impolite one; owning the phone made no difference. | CASA holds for voice devices. |
| [Heyselaar 2023, *Sci. Rep.*](https://doi.org/10.1038/s41598-023-46527-9) | Direct replication of the politeness-to-computers paradigm, N = 132: same-computer vs different-computer ratings 5.7 vs 5.7, t(130) = −0.2, p = .852, d = −0.03. Conclusion (paraphrase, not a quotation): CASA may now only hold for emergent technology. Caveat from the author: not the original hardware, and participants may assume networked machines. | The strongest "CASA is weakening" datum; one lab, one paradigm, text-only desktop. |
| [Gambino, Fox & Ratan 2020](https://doi.org/10.30658/hmc.1.5) | People no longer only misapply human-human scripts; they "develop and apply human-media social scripts". | Theory extension that absorbs the dissonant findings. |
| [Lombard & Xu 2021](https://doi.org/10.30658/hmc.2.2) (MASA) | Separates primary from secondary social cues and mindless from mindful anthropomorphism; nine propositions. | Theory. |
| [Leichtmann, Nitsch & Mara 2022](https://doi.org/10.3389/frobt.2022.838116) | HRI user studies share the small-N, low-theory, under-reported profile that produced the replication crisis elsewhere. | Read every single-study effect in §2 as a hypothesis, not a law. |

Reading for Loopy. A voice, a name, contingent head motion and two ears are about as strong a bundle of primary social cues as a faceless device can carry, so the first-week social response is not in doubt. What Heyselaar's novelty account and Gambino's script account jointly predict is that the user will quickly build a *Loopy-specific* script. After that, behaviour that violates the script (a persona that resets each session, ears that contradict the voice, a nod with no relation to what was said) is what gets punished. Consistency-attraction ([Nass & Lee 2001](https://doi.org/10.1037/1076-898X.7.3.171); [Isbister & Nass 2000](https://doi.org/10.1006/ijhc.2000.0368), §2.4) is the part of CASA that matters most for a multi-channel robot.

### 1.2 Three-factor theory of anthropomorphism

[Epley, Waytz & Cacioppo 2007](https://doi.org/10.1037/0033-295X.114.4.864): anthropomorphism is variable, and three things drive it.

| Factor | Evidence | Loopy lever |
|---|---|---|
| Elicited agent knowledge: how applicable the perceiver's knowledge of humans (or, here, dogs) is to the target | Theory paper; morphology and motion similarity make the knowledge "accessible and applicable" | Ears, head tilt and sleep postures import the *dog* schema wholesale; see `dog-cognition-and-body-language.md`. Use it deliberately or it will be used against you (a dog-schema ear position that means nothing is a bug). |
| Effectance: the need to predict and explain an agent | [Waytz et al. 2010](https://doi.org/10.1037/a0020240), five studies plus fMRI: making a gadget *less predictable* raises anthropomorphism, and anthropomorphising makes it feel more understandable | A little self-motivated, not-fully-predictable behaviour (wants, moods, refusals) invites mind attribution. A fully predictable Loopy reads as an appliance. The payoff the user wants is legibility: moods must have visible causes. |
| Sociality: the need for connection | [Epley, Akalis, Waytz & Cacioppo 2008](https://doi.org/10.1111/j.1467-9280.2008.02056.x), three studies: chronically lonely and lonely-induced people anthropomorphise gadgets and pets more | With a single household user the effect will be strongest exactly when the user is most isolated. That is an ethics flag, owned by `cogsci-humor-perception-ethics.md`. |

### 1.3 Mind perception: agency vs experience

[Gray, Gray & Wegner 2007](https://doi.org/10.1126/science.1134475): 2,399 surveys from 2,040 respondents compared 13 characters on 18 mental capacities. Two factors emerged. **Experience** (88% of variance: hunger, fear, pain, pleasure, rage, desire, *personality*, consciousness, pride, embarrassment, joy) and **Agency** (8%: self-control, morality, memory, emotion recognition, planning, communication, thought). Experience predicted reluctance to harm (r = .85); Agency predicted deserved punishment (r = .82). The one robot in the set (Kismet) landed at mid Agency and near-zero Experience; the family dog landed at low-mid Agency and high Experience.

*(image retired: `research/personality/images/hri-robot-personality/gray2007_mind_perception_fig1_agency_experience.png`, in git history at 139f75a)*

Two consequences:

1. **"Personality" loads on Experience, not Agency.** People file personality with the capacity to feel, not the capacity to plan. A Loopy that is only competent (answers, tools, memory) climbs the Agency axis and stays a gadget. Personality has to be shown through wanting, liking, sulking, being pleased: the Experience capacities.
2. **Experience is also where the unease lives.** [Gray & Wegner 2012](https://doi.org/10.1016/j.cognition.2012.06.007): "machines become unnerving when people ascribe to them experience ... rather than agency", and in their Experiment 2 a machine described as able to feel stayed unnerving without a humanlike appearance. The design inference (ours, not theirs): occupy the *pet* slot of Fig. 1, high Experience with modest Agency, expressed in a cartoon-animal register (ears, sighs, sulks), and do not have the voice make sincere first-person claims to human inner life. `cogsci-humor-perception-ethics.md` owns the honesty side of this.

### 1.4 Uncanny valley

- [Mori 1970, authorised translation 2012](https://spectrum.ieee.org/the-uncanny-valley): movement "changes the shape of the uncanny valley graph by amplifying the peaks and valleys", and the recommendation is explicit: "take the first peak as their goal ... a moderate degree of human likeness and a considerable sense of affinity", reached "by deliberately pursuing a nonhuman design".
- [Mathur & Reichling 2016](https://doi.org/10.1016/j.cognition.2015.09.008): 80 real-world robot faces; a valley in rated likability, and it carried into an investment-game measure of trust. [Mathur et al. 2020](https://doi.org/10.1016/j.chb.2019.08.029), 182 faces and 358 participants: the valley is real, sits "closer to the mechanical than to the human-like end", highly mechanical robots are "still moderately dislikable", and category confusion does not explain it.
- [Kätsyri et al. 2015](https://doi.org/10.3389/fpsyg.2015.00390) review: no consistent support for the naive valley or for movement modulation; "good support" for **perceptual mismatch** between artificial and human features. [Mitchell et al. 2011](https://doi.org/10.1068/i0415): a mismatch in human realism between *face and voice* is itself rated eerie.
- [Paetzel, Perugia & Castellano 2021](https://doi.org/10.1016/j.chb.2021.106756) (Furhat, museum visitors): uncanny first impressions decline over an interaction, faster when the robot is rated agreeable, emotionally stable and conscientious.

*(image retired: `research/personality/images/hri-robot-personality/mori_uncanny_valley_curve.png`, in git history at 139f75a)*

Reading for Loopy. With no face, skin or eyes, Reachy Mini sits far left of the visual valley, near Mori's first peak by construction. The live risk is cross-modal: a fluent, highly humanlike GPT-Live voice coming out of a plainly mechanical cartoon body is the mismatch condition. Mitigation is on the voice side (a characterful, slightly stylised delivery, non-verbal sound sidecars, short turns) rather than on the body side. Voice details belong to `llm-voice-persona-engineering.md`.

## 2. Robot personality research

**Verdict: a robot's personality is reliably *recognised* from a handful of low-level cues, and recognition is the only result in this literature that is solid. "Match the user" is weakly supported, contradicted by the one pet-robot study, and irrelevant to a single-owner character robot. Design one legible character, keep every channel telling the same story, and tune intensity, not identity, to the user.**

### 2.1 What the reviews conclude

| Review | Corpus | Conclusions worth keeping |
|---|---|---|
| [Robert, Alahmad, Esterwood, Kim, You & Zhang 2020](https://arxiv.org/abs/2001.11777) (*Foundations and Trends in Information Systems* 4(2), [DOI](https://doi.org/10.1561/2900000018)) | 83 empirical articles, 84 studies, 2005-2017; 73.6% conference papers; Wizard-of-Oz the most common control method | More than 89% used Big Five measures and extraversion was "the only Big Five personality measures included in every study" that used the Big Five. Chapter summary: extraversion in human or robot "seem[s] to have a positive association" with interaction quality, while the similarity/difference literature "is much less clear". Their own critique: studies are short, and extraversion's importance may be an artefact of social tasks (it mattered less for a security robot than a health-care robot, citing Tay et al. 2014). |
| [Mou, Shi, Shen & Xu 2020](https://doi.org/10.1080/10447318.2019.1663008) (*IJHCI* 36(6)) | 40 publications, PRISMA | "positive POR [personality of robot] was preferred"; design should "match users' expectations in different social contexts"; cues such as gaze, gesture and voice "should be applied at a self-explanatory level". |
| [Esterwood & Robert 2021](https://doi.org/10.3389/frobt.2021.748246) | 18 health-care HRI studies | Same fragmentation in a narrower domain. |
| [Esterwood et al., CHI 2021](https://doi.org/10.1145/3411764.3445542) | Meta-analysis, 26 studies | Human personality predicts robot acceptance, but the relationship "varied greatly" by trait, age, gender mix, task and region. |
| [Esterwood et al., RO-MAN 2021](https://doi.org/10.1109/RO-MAN50785.2021.9515394) | Meta-analysis, 13 studies | "matching personalities between humans and robots promotes robot acceptance." |
| [Esterwood et al., RA-L 2022](https://doi.org/10.1109/LRA.2022.3178795) | Meta-analysis | Robot personality "does appear to influence" acceptance. |

What this means in practice: the field has studied one trait (extraversion), in one session, mostly under Wizard-of-Oz, mostly on humanoids. Nothing in it tells us how a moody, imaginative, self-dramatising character (Snoopy is not an extraversion manipulation) reads over months. We inherit cue recipes, not conclusions.

### 2.2 Similarity vs complementarity: the scorecard

| Study | Robot / channel | N | Result |
|---|---|---|---|
| [Nass & Lee 2001](https://doi.org/10.1037/1076-898X.7.3.171) | Synthetic voice | two experiments | Similarity and consistency attraction (§1.1). |
| [Goetz & Kiesler 2002](https://www.cs.cmu.edu/~kiesler/publications/2002pdfs/2002_cooper-robotic-asst.pdf) ([DOI](https://doi.org/10.1145/506443.506492)) | Exercise-coach robot, playful vs serious script | 40 | Playful robot rated more positively and produced more laughing, but participants "cooperated more with the serious robot". Liking and compliance dissociate. |
| [Goetz, Kiesler & Powers 2003](https://doi.org/10.1109/ROMAN.2003.1251796) | Same paradigm plus 2D robot heads | three experiments | People "complied more with a robot whose demeanor matched the seriousness of the task." |
| [Lee, Peng, Jin & Yan 2006](https://doi.org/10.1111/j.1460-2466.2006.00318.x) | **AIBO**, verbal plus nonverbal | 48 | Personality recognised accurately. **Complementarity**: people enjoyed the AIBO more, and rated it more intelligent and socially attractive, when its personality was the opposite of theirs; social presence mediated. |
| [Tapus, Ţăpuş & Matarić 2008](https://doi.org/10.1007/s11370-008-0017-4) | Hands-off therapist robot: proxemics, speed, vocal content; challenging vs nurturing style | small | Similarity preferred; "first evidence" for matching in assistive settings (details as summarised in [Andrist et al. 2015](https://doi.org/10.1145/2702123.2702592) and the Robert et al. 2020 review). |
| [Aly & Tapus 2013](https://doi.org/10.1109/HRI.2013.6483606) | NAO, generated speech plus gesture | | Similarity preferred, and speech plus gesture was "more engaging and effective" than speech alone. |
| [Joosse, Lohse, Pérez & Evers 2013](https://doi.org/10.1109/ICRA.2013.6630863) | Tour guide vs cleaner | 45 | Trends only: similarity for extraverts with the tour guide, complementarity for introverts with the cleaner. Their reading (paraphrase): what matters is whether the personality fits the role and its stereotypes. |
| [Andrist, Mutlu & Tapus 2015](https://doi.org/10.1145/2702123.2702592) | Meka, **gaze only** | 22 online, 40 lab | Gaze alone shifted rated extraversion (3.79 vs 3.53, p = .027). Matching raised time on a repetitive task (interaction F(1,35) = 14.80, p < .001). |
| [Whittaker, Rogers, Petrovskaya & Zhuang 2021](https://doi.org/10.1145/3424153) | Olly, a **non-anthropomorphic** voice home robot; speech, motion, LED colour | 20 (unverified — full text not accessed), WoZ | Butler / Buddy / Sidekick personas were recognised through abstract cues. Users "wanted robots that mimicked but accentuated their own personality." |

Decision. The meta-analysis favours similarity, but it pools 13 short studies dominated by coaching tasks. The only pet-form robot in the set (AIBO) found the opposite, and the role-fit papers explain both: people like a personality that fits what the thing is *for*. Loopy is for company and amusement, not compliance. So:

- Do not build a user-personality matcher. There is one user, no control group, and the character is the product.
- Do build an **energy follower**: Loopy's tempo, amplitude and talkativeness track the user's current arousal within the character's range (the Whittaker "mimic but accentuate" finding).
- Expect the Goetz-Kiesler dissociation. A playful Loopy will be liked and will be obeyed less. When Loopy has to get something done (a reminder, a warning, a tool result), it drops the bit and goes plain; demeanour matches task seriousness.

### 2.3 How personality was operationalised

| Channel | "Extravert" setting | "Introvert" setting | Source | Loopy equivalent |
|---|---|---|---|---|
| Voice | Faster rate, louder, wider pitch range | Slower, quieter, flatter | [Nass & Lee 2001](https://doi.org/10.1037/1076-898X.7.3.171); Robert review: "more speech, higher volume, and faster and more frequent gestures" | Prompted delivery style; owned by `llm-voice-persona-engineering.md`. |
| Verbal content | Verbose, responsive, initiates | Terse, waits | [Aly & Tapus 2013](https://doi.org/10.1109/HRI.2013.6483606) (a PERSONAGE-based generator — implementation detail unverified, full text not accessed) | Turn length and initiative rate. |
| Gesture | Larger amplitude, higher rate and speed | Smaller, slower, rarer | Aly & Tapus gesture parameters, reported as "amplitude, direction, rate, and speed" (unverified — full text not accessed) | Antenna and head amplitude scale, slew, `cartoon` vs `minjerk` interpolation. |
| Gaze | Partner fixations 2.66 s (task) and 3.91 s (between tasks), short looks away | Partner fixations 0.57 s and 1.59 s, long looks at the task (6-12 s) | [Andrist et al. 2015](https://doi.org/10.1145/2702123.2702592) Table 2, from four human dyads | Face-hold duration distribution in the tracking intent (spec in Deliverable i). |
| Proxemics | Closer approach | Further | [Tapus et al. 2008](https://doi.org/10.1007/s11370-008-0017-4) | Loopy cannot approach. Substitute forward head translation (lean in) and body yaw square-on vs head-only glance. |
| Abstract cues | More colours, faster "particles", upright and oriented to user | Fewer, slower, averted | [Whittaker et al. 2021](https://doi.org/10.1145/3424153) Figs 4-6 | Resting antenna height and head pitch as a "posture" baseline. |

Two warnings. First, the Andrist gaze numbers come from four dyads; they are a starting distribution, not a constant. Second, every row is extraversion. Recipes for neuroticism, openness or agreeableness in motion barely exist, so the traits that make Snoopy Snoopy (fantasy, vanity, sulking, loyalty) have to be authored as behaviours and then *tested for recognisability* with the procedure in Deliverable ii.

### 2.4 Cross-channel consistency

- [Isbister & Nass 2000](https://doi.org/10.1006/ijhc.2000.0368), as reported by the authors in [Nass, Isbister & Lee 2000](https://www.media.mit.edu/gnl/discint01/papers/nass.et.al.2000.pdf): an on-screen character whose text and posture expressed the same personality was liked more than one whose channels disagreed (interaction F(1,39) = 4.21, p < .05) and moved participants' answers further toward its own (14.42 vs 9.75 rank changes). People did not average the channels; they penalised the mismatch.
- [Nass & Lee 2001](https://doi.org/10.1037/1076-898X.7.3.171): same effect between voice personality and text personality.
- [Salem et al. 2013](https://doi.org/10.1007/s12369-013-0196-9), as summarised by [Mirnig et al. 2017](https://doi.org/10.3389/frobt.2017.00021): a robot whose co-speech gestures were *incongruent* with its speech was rated more anthropomorphic and likeable, but task performance dropped. Incongruence is charming and costly, which is the same trade as §2.5.
- [Paetzel et al. 2021](https://doi.org/10.1016/j.chb.2021.106756) (§1.4): a stable, agreeable-reading personality speeds the decay of uncanny first impressions.

For Loopy the consistency problem is architectural. Voice affect is produced by GPT-Live, motion by our 50 Hz loop, and sound sidecars by the daemon; nothing forces them to agree. Rule: one authoritative affect state per moment, and every channel reads from it. Deliberate mismatch is allowed only as a marked joke (deadpan voice, betraying ears), and only because the user can learn that the ears are the honest channel.

### 2.5 Erring robots: liked more, trusted less

| Study | Finding |
|---|---|
| [Aronson, Willerman & Floyd 1966](https://doi.org/10.3758/BF03342263) | The original pratfall effect is conditional: a blunder makes a "superior" person more attractive and lowers "the attractiveness of a mediocre person." |
| [Mirnig et al. 2017](https://doi.org/10.3389/frobt.2017.00021) | NAO, N = 45, eight scripted errors in about 12 minutes. Godspeed likeability 4.30 vs 3.93 (p = .044, r = .30); anthropomorphism and perceived intelligence not different. Authors' caveats: novelty, non-task errors, non-critical setting. |
| [Ragni et al. 2016](https://doi.org/10.1109/ROMAN.2016.7745164) | Erroneous robot "triggered more positive emotions but lead to a lower human performance"; per Mirnig's summary it was also rated less competent, reliable and intelligent. |
| [Salem et al. 2015](https://doi.org/10.1145/2696454.2696497) | Faulty home-companion robot: errors "significantly affect[ed]" perceived reliability and trustworthiness, yet did not change whether people complied with unusual requests; revocability of the request mattered more. |
| [Robinette et al. 2016](https://doi.org/10.1109/HRI.2016.7451740) | All 26 participants followed a robot in a simulated fire, "despite half observing the same robot perform poorly" minutes earlier. Stated trust and behavioural reliance come apart, in the dangerous direction. |
| [Desai et al. 2013](https://doi.org/10.1109/HRI.2013.6483596) | Trust has inertia, and early reliability drops are masked by post-hoc questionnaires. |
| [Hancock et al. 2011](https://doi.org/10.1177/0018720811417254) | Meta-analysis: robot performance factors are the largest contributor to trust. |
| [Honig & Oron-Gilad 2018](https://doi.org/10.3389/fpsyg.2018.00861) | 52 studies; splits failures into *technical* and *interaction* (including social-norm violations) and models how users notice, interpret and resolve them. |

*(image retired: `research/personality/images/hri/mirnig2017_to_err_is_robot_fig1_setup.webp`, in git history at 139f75a)*

Reading for Loopy. Snoopy's comedy is failure (the Red Baron always wins, the novel is always rejected), so this literature is load-bearing. The rule that falls out of Aronson's moderator plus the trust results: **pratfalls belong to the character layer, never to the service layer.** Loopy may overshoot a head turn, lose a staring contest, get huffy and be wrong about who started it. Loopy may not be flippant about a timer, a calendar entry, a web lookup or anything else the Responses-API backend returns; when those fail it says so plainly, once, in a lower-energy register. The Mirnig effect was measured on first contact with eight errors in twelve minutes; nobody has shown it survives week six, so scripted clumsiness needs a budget and variety (see §4.3).

## 3. Expressive minimal cues

**Verdict: on a robot whose head is its whole face, head pose *is* gaze, and the gaze literature says timing beats fidelity. The body reliably carries valence and arousal, not emotion labels. So: the voice names the feeling, the ears and head set its sign and size, and looking *away* at the right moment does more work than looking at the user.**

### 3.1 What people can actually read off a Reachy Mini

The only perception study on this robot so far: [Rogel, Yadollahi & Laban 2026](https://arxiv.org/abs/2605.12786) (arXiv preprint). Online, within-subjects, N = 100 (mean age 48.5), ten roughly 10-second clips with the non-verbal audio, generated from a Laban-movement valence/arousal mapping (not the official emotions library). Forced choice on the Geneva Emotion Wheel, then valence, arousal and social-perception items (a RoSAS-informed warmth subset — warm, likeable, trustworthy, friendly — plus HRIES sociability/animacy items, not the full 18-item RoSAS).

| Level | Accuracy |
|---|---|
| Exact emotion label, overall | 30.5% |
| Best labels | Anger 81.8%, Interest 62.2%, Sadness 55.0%, Amusement 43.4%, Fear 39.8% |
| Worst labels | Disgust 0.0%, Love 1.0%, Shame 2.0%, Pleasure 3.1% |
| Valence / arousal (from the chosen label) | 65.9% / 67.8% |
| Quadrant, best | Sadness 98.0%, Anger 92.9% |

Positive expressions were rated warmer (b = 0.60) and more sociable (b = 0.50); animacy barely moved between conditions.

*(image retired: `research/personality/images/hri-robot-personality/rogel2026_reachy_mini_fig2_recognition_accuracy.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/hri-robot-personality/rogel2026_reachy_mini_fig1_gestures.png`, in git history at 139f75a)*

Consequences. (1) Author Loopy's body language on two axes, valence (antenna height, head pitch) and arousal (tempo, amplitude), and expect anything subtler to be misread without words or sound. (2) The tender end of the repertoire (affection, contentment, embarrassment) is exactly where the body fails, and it is where Snoopy lives; those states need the voice or a sound sidecar to disambiguate. (3) These were not the library moves we will use, so our own moves need the same test (Deliverable ii). Note also that the head carries two dark lenses (press image (retired; in git history at 139f75a)): it has an unmistakable facing direction, so users will read head yaw and pitch as where Loopy is looking.

### 3.2 Gaze

[Admoni & Scassellati 2017](https://doi.org/10.5898/JHRI.6.1.Admoni) ([PDF](https://scazlab.yale.edu/sites/default/files/files/273-2310-1-PB.pdf)) is the field's map. Points that transfer to a head-only robot:

- "Even a very simple illusion of gaze improves user attention": turning a head toward a person raised engagement even without a face (their summary of Bruce 2002).
- "conversational fluidity is managed as much by the absence of mutual gaze as by its presence."
- People's low-level reflexive responses to robot gaze are weaker than to human gaze, yet the macro effects (turn-taking, reference, roles) hold. Robots with fixed eyes "must move their entire head to indicate gaze shifts", and whether head motion can carry subtle or rapid gaze is listed as an open question.
- A robot that attends to its partner "but occasionally responds to motion in the background" is rated more natural and attentive than one that stares or looks around randomly (their summary of Sorostinean et al. 2014).

**Gaze aversion is the key behaviour.** [Andrist, Tan, Gleicher & Mutlu 2014](https://doi.org/10.1145/2559636.2559666) ([PDF](https://pages.cs.wisc.edu/~bilge/pubs/2014/HRI14-Andrist.pdf)) coded 24 human dyads and ported the timings to a NAO, which like Reachy Mini has no moving eyes: head motion substitutes for eye motion.

*(image retired: `research/personality/images/hri-robot-personality/andrist2014_fig1_nao_gaze_aversion_examples.png`, in git history at 139f75a)*

| Aversion type | When | Length, mean (SD) | Direction | Head amplitude used on NAO |
|---|---|---|---|---|
| Cognitive ("thinking") | Starts 1.32 s (0.47) before the answer begins, ends 2.23 s (0.63) after | 3.54 s (1.26) | Mostly up | ~20° up, 28° side, 22° down |
| Intimacy-regulating, while speaking | Every 4.75 s (1.39) | 1.96 s (0.32) | Mostly sideways | the above × 0.4 |
| Intimacy-regulating, while listening | Every 7.21 s (1.88) | 1.14 s (0.27) | Mostly sideways | × 0.4 |
| Floor-holding, at a mid-turn pause | Starts 1.03 s (0.39) before the next utterance, ends 1.27 s (0.51) after it starts | 2.30 s (1.10) | Mostly sideways | full |
| Yielding the turn | Return to mutual gaze 2.41 s (0.56) before the end of the turn, then hold | | | |

Evaluation, N = 30, good timing vs reversed timing vs static gaze: people waited 6.65 s for a silent robot that looked away vs 4.76 s and 4.98 s; answers preceded by a cognitive aversion were rated more thoughtful (5.44 vs 4.14 and 4.67 on 7); a mid-turn aversion held the floor for 608 ms vs 327 and 331 ms. The disclosure hypothesis failed (no difference in words spoken), and the authors suspect the always-on Perlin-noise idle motion already did the intimacy job. The robot never held the floor for a whole 2-4 s pause on gaze alone; they recommend adding fillers.

*(image retired: `research/personality/images/hri-robot-personality/andrist2014_fig3_gaze_aversion_types_timeline.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/hri-robot-personality/andrist2014_fig8_results.png`, in git history at 139f75a)*

Other anchors:

- Comfortable direct gaze: [Binetti et al. 2016](https://doi.org/10.1098/rsos.160086), N = 498 museum visitors, preferred duration 3.3 s on average, in line with earlier dyadic estimates of 2.95 and 4.66 s. A face tracker that never lets go is a stare.
- Footing: [Mutlu et al. 2009](https://doi.org/10.1145/1514095.1514109) (72 subjects, 36 trials) and [Mutlu et al. 2012](https://doi.org/10.1145/2070719.2070725): gaze alone assigned addressee, bystander and overhearer roles, and people conformed (97% of the time per the Admoni review). For Loopy: when a second face appears, a glance acknowledges it; returning to the first face keeps them the addressee.
- Gaze as personality: §2.3. Extravert gaze is long holds with short breaks; introvert gaze is the reverse.

### 3.3 Turn-taking, latency and "thinking"

| Finding | Source |
|---|---|
| Human gaps between turns are "of the order of 200 ms" while producing a word takes "around 600 ms and up", so listeners plan before the turn ends. Gaps of 700 ms or more go with dispreferred (reluctant, negative) responses. | [Levinson & Torreira 2015](https://doi.org/10.3389/fpsyg.2015.00731) |
| Conversational systems "typically have problems with frequent interruptions and long response delays"; usable cues include prosody, breathing, gaze and gesture. | [Skantze 2021](https://doi.org/10.1016/j.csl.2020.101178) (abstract; full text paywalled) |
| Preference for a communication robot's response time peaks at about one second, not zero; conversational fillers were proposed for longer delays. | [Shiwa et al. 2009](https://doi.org/10.1007/s12369-009-0012-8) |
| Fillers ("um", "hmm") plus pensive gestures, 26 children, WoZ: higher perceived speediness, aliveness, humanness and likability, with no loss of perceived intelligence or trust. | [Wigdor et al. 2016](https://doi.org/10.1109/ROMAN.2016.7745134) (WoZ) |
| A light blinking from the end of the user's speech until the robot speaks cut speech collisions and improved impressions. | [Funakoshi et al. 2008](https://doi.org/10.1145/1452392.1452452) |
| In family homes, Cozmo's delay animations were recognised as "wait" signals but invited actions that broke the task. Delay displays must be "situated explanations" tied to what is being waited for. | [Pelikan & Hofstetter 2023](https://doi.org/10.1145/3569890) |

Reading for Loopy. A silent, motionless 700 ms after the user stops already reads as reluctance, and tool calls through the Responses backend take seconds. The body has to acknowledge end-of-turn within about 200-300 ms (it is local and can), then hold a cognitive aversion; the voice adds a filler only when the wait passes about 2 s. A generic "thinking" loop is not enough (Pelikan): the display should differ for "I'm composing an answer" and "I'm off fetching something".

### 3.4 Head tilt, nods and backchannels

- Lateral head tilt: [Mara & Appel 2015](https://doi.org/10.1016/j.chb.2014.09.025), two online experiments with head tilts of ±10° and ±20° vs upright: tilted robot heads were rated more humanlike and cuter, with dominance and eeriness unchanged — but spine-tinglingness also rose with tilt (author preprint abstract and article highlights). So the tilt is cheap and safe inside our ±8° roll clamp (tighter than both the tested tilts and the recorded library's ±30°), but it is not purely positive: use it as punctuation, not a resting state.
- Contingent backchannels: [Park, Gelsomini, Lee & Breazeal 2017](https://www.media.mit.edu/publications/telling-stories-to-robots-the-effect-of-backchanneling-on-a-child-s-storytelling/) built a backchannel-opportunity predictor from speaker cues (gaze, pitch, word choice, energy, pauses); children judged the contingent robot more attentive and "prefer telling stories" to it over a non-contingent one. Timing from the speaker's prosody, not a timer, is the ingredient. [Ward & Tsukahara 2000](https://doi.org/10.1016/S0378-2166(99)00109-5) is the classic source for the cue: in both English and Japanese, after the speaker produces a region of low pitch lasting 110 ms the listener tends to produce backchannel feedback ([full text via CiteSeerX](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=2c3171870effd15a96ca1378409ae3292ced1efa)).
- Nods are read: [Sidner et al. 2006](https://doi.org/10.1145/1121241.1121291) found conversation itself elicits nods at a robot, more so when the robot visibly acknowledges them.

Loopy has the raw material: the 4-mic audio is local, so pitch, energy and pause detection can run on the laptop without asking GPT-Live. Antennas are the ideal backchannel organ: silent, fast, and unlike a spoken "mm-hm" they cannot be mistaken by the voice model for a turn.

### 3.5 Idle motion, breathing and aliveness

- Breathing added to a robot arm had "a positive effect on most measures of robot perception" ([Terzioğlu, Mutlu & Şahin 2020](https://doi.org/10.1145/3319502.3374829)).
- Band-limited noise on top of face tracking keeps a head from freezing between behaviours (Andrist et al. 2014 above).
- Meaningful motion beats idle motion for eliciting social responses ([Cuijpers & Knops 2015](https://doi.org/10.1007/978-3-319-25554-5_18)); idle motion is a floor, not a feature.
- Slow idle motion matched to the expressed mood read as more natural and produced more postural contagion than fast motion; fast idle motion made people hold rigid postures ([Casso et al. 2022](https://arxiv.org/abs/2209.00983), workshop paper, small N reported as 15 (unverified — full text not accessed)).
- The warning: in a long-term home deployment of Jibo, "participants reported the robot's proactive behavior and constant motion as being disruptive and invasive to their living spaces" ([Arias, Jeong, Park & Breazeal 2020](https://www.media.mit.edu/publications/toward-designing-user-centered-idle-behaviors-for-social-robots-in-the-home/)).

So aliveness needs a budget. Loopy's current 1.3 Hz pitch wobble is about five times faster than adult resting breathing ([12-15 breaths per minute](https://en.wikipedia.org/wiki/Respiratory_rate), 0.2-0.25 Hz) and should drop to that range, with a mood-dependent rate; idle amplitude should decay with time since the last interaction, ending in the sleep postures the library already has. A desk companion that fidgets in peripheral vision for eight hours gets unplugged.

### 3.6 Ears, antennas and other appendages

- Animal-schema appendages work because users already know the code. [Singh & Young 2012](https://doi.org/10.1145/2157689.2157773) put a dog tail on a utility robot for exactly this reason: "leveraging people's existing knowledge of and experiences with animals". [MiRo](https://doi.org/10.1145/3029798.3036660) (six senses, eight degrees of freedom, a generic mammal form with a biomimetic brain-based control system) is built on the premise that animal-level social intelligence is tractable in present-day robots (paraphrase; the eight-DoF figure is confirmed, the earlier quoted phrasing was not found in the paper).
- [Keepon](https://doi.org/10.1007/s12369-008-0009-8) is the existence proof for minimalism: a body whose "minimal design ... is meant to intuitively and comfortably convey the robot's expressions of attention and emotion", with the authors stressing "an important role of rhythm in establishing engagement".
- [Haru](https://doi.org/10.1145/3171221.3171288) states the design logic outright: an "unassuming physical affordance is intended to keep human expectation grounded while its actual interactive potential stokes human interest" (verified against the paper text).
- Kismet (the robot data point in Gray et al.'s Fig. 1, §1.3) pushes the same strategy furthest: actuated ears, eyebrows, eyelids and lips carrying expression on an openly mechanical head.

*(image retired: `research/personality/images/hri-robot-personality/kismet_mit_museum_ears_eyebrows.jpg`, in git history at 139f75a)*
- On Reachy Mini the antennas are the largest-amplitude channel (inventory note), and the gestures Rogel et al. illustrate (Fig. 1: amusement, sadness, anger) are antenna-led poses — low antennas for sadness, raised/active antennas for amusement and anger (visual reading of the published stills; the motion verbs in the earlier draft were not recoverable from the paper text).
- NAO and Pepper signal listening state with light, but it is the *eye* LEDs, not the ears: Aldebaran's speech-recognition tutorial specifies blue eye LEDs while waiting for speech, yellow while hearing and analysing, green when a word is recognised ([NAO software 1.14 docs](http://doc.aldebaran.com/1-14/software/choregraphe/tutos/speech_recognition.html)), and Pepper likewise shows blue eyes when listening. No controlled study of light-as-listening-cue was located. AIBO, Lovot and other zoomorphic designs are covered in `animal-robots.md`; ear semantics in `dog-cognition-and-body-language.md`.

### 3.7 Expectation management

- [Paepcke & Takayama 2010](https://doi.org/10.1109/HRI.2010.5453268), Pleo and AIBO (N = 24, unverified — full text not accessed): setting expectations low "led to less disappointment and more positive appraisals of the robot's competence" than setting them high (finding as summarised in secondary sources).
- [Cha, Dragan & Srinivasa 2015](https://doi.org/10.1109/ROMAN.2015.7333656): speech produces *over-perception*; a robot that talks well is credited with capabilities it does not have.
- [Kwon, Jung & Knepper 2016](https://rpal.cs.cornell.edu/docs/KwoEtal_HRI_2016.pdf), two studies with 674 participants: social capability opens an "expectations gap" because people generalise from human mental models, and people form and adjust those models from the robot's appearance and behaviour. (The earlier claim that robot expectations swing more per skill/failure than person expectations was not found in the abstract and is dropped.)
- [Moore 2019](https://arxiv.org/abs/1912.00369) (submitted Dec 2019; the note previously misdated it 2017): the "habitability gap" between formulaic dialogue systems and flexible conversation. LLM voices narrow that gap and widen the capability one: [Pinto-Bernal et al. 2025](https://doi.org/10.3390/app15116377) still list latency, hallucination and expectation management as the open problems of LLM-driven robots.

Loopy's specific trap: it turns to face you, so you will assume it sees you, and the voice model is blind. A cartoon-dog frame helps (nobody expects a beagle to read a label), but the gap must also be closed in words, in character, early and whenever it comes up.

## 4. Evaluation

**Verdict: the standard questionnaires were built to compare robots across strangers in one sitting. Loopy has one user and years. Use RoSAS and a short Big Five form as periodic probes, and make behavioural logs and a blind-rater consistency test the primary instruments.**

### 4.1 Instruments

| Instrument | What it is | Problems | Use for Loopy |
|---|---|---|---|
| Godspeed ([Bartneck et al. 2009](https://doi.org/10.1007/s12369-008-0001-3); [Bartneck 2023](https://www.bartneck.de/publications/2023/godspeed/bartneckGodspeedChapter2023.pdf)) | 24 five-point semantic differentials: anthropomorphism 5, animacy 6, likeability 5, perceived intelligence 5, perceived safety 3. De-facto standard (1,852 citations by 2022). | The author's own list: anthropomorphism and animacy overlap and share the item "Artificial - Lifelike"; test-retest reliability and validity are rarely established; effects in HRI are "medium ... at best", so floor effects are common. [Weiss & Bartneck 2015](https://doi.org/10.1109/ROMAN.2015.7333568): 18 NAO studies gave contradictory pictures of how behaviour and task move the scores. [Ho & MacDorman 2010](https://doi.org/10.1016/j.chb.2010.05.015) ("Revisiting the uncanny valley theory", *Comput. Hum. Behav.* 26, 1508-1518) developed and validated an alternative set of indices to the Godspeed scales. | Likeability and animacy subscales only, for comparability with the literature (Mirnig, Casso). |
| RoSAS ([Carpinella et al. 2017](https://doi.org/10.1145/2909824.3020208)) | 18 items, three factors: warmth, competence, discomfort; validated over four studies. | Validated on images, not long relationships. | **Primary questionnaire.** Warmth vs competence is the playful-vs-useful trade of §2.2, and discomfort is the uncanny/creepy alarm. Rogel et al. 2026 already used it on Reachy Mini. |
| TIPI ([Gosling et al. 2003](https://doi.org/10.1016/S0092-6566(03)00046-1)) or BFI-10 ([Rammstedt & John 2007](https://doi.org/10.1016/j.jrp.2006.02.001)) reworded for the robot | Ten items, two per Big Five trait. [Whittaker et al. 2021](https://doi.org/10.1145/3424153) used Big Five theory to evaluate perceived persona differences (the reworded example item quoted in the earlier draft is unverified — full text not accessed); [Goetz & Kiesler 2002](https://doi.org/10.1145/506443.506492) adapted a Big Five inventory the same way. | Two items per trait is coarse; ratings of a robot drift toward "extraverted, agreeable, conscientious" whatever is done (Goetz & Kiesler). | Personality *recognition* check: does the perceived profile match the designed profile, and does it stay put? |

*(image retired: `research/personality/images/hri/godspeed_questionnaire_english_bartneck2023.png`, in git history at 139f75a)*

Missing from all three: anything about a specific character. None asks "does it seem to want things", "can you tell what mood it is in", "would you notice if it were replaced by a different one". Those need custom items, fixed on day one and never reworded.

### 4.2 Consistency tests

The HRI literature measures recognition, almost never stability (§2.1). Borrow the logic of Isbister & Nass (§2.4) instead: a character is consistent if independent observers, given one channel, infer the same state and the same person.

1. **Cross-channel agreement.** Sample logged moments; show raters the motion-only video, the audio only, and the transcript only; have them mark valence, arousal and one of Loopy's named moods. Agreement between channels is the consistency score. Rogel et al.'s numbers set the expectation: valence and arousal should agree at around two in three or better, labels much lower.
2. **Persona identification.** Mix Loopy transcripts with transcripts from the same model under a neutral prompt and under a different persona. Blind raters (or an LLM judge, validated against humans) pick which are Loopy. Run per week of deployment to catch drift; mechanics belong to `llm-voice-persona-engineering.md`.
3. **Trait stability.** The reworded TIPI profile from the user and from two outside raters watching clips, repeated monthly. The designed profile is the target; variance between months is the drift measure.

### 4.3 Long-term use and the novelty effect

| Study | Setting | What happened after novelty |
|---|---|---|
| [Leite, Martinho & Paiva 2013](https://doi.org/10.1007/s12369-013-0178-y) | Survey of long-term studies | "the novelty effect quickly wears off and, after that, people lose interest". An interaction counts as long-term once the user is familiarised with the robot (paraphrase of their criterion); novelty fades *faster* with a small repertoire and with one user who does not share the robot's attention. Guidelines: fit embodiment to capability ("Animal-like embodiments create less expectations of robot's social capabilities"), routine behaviours such as greetings and farewells, recalling shared history and self-disclosure, "Incremental addition of novel behaviours over time", affect that fits context, memory and personalisation. |
| Valerie the roboceptionist (Gockley et al., as summarised by Leite) | Nine months in a CMU lobby; a character with a backstory told through monologues | Many people still stopped daily, but "only few of them interacted for more than 30 seconds". Monologues did not hold people; greetings, recognition of returning visitors, dialogue and visible emotion were the recommended fixes. |
| Salter et al. and Tanaka et al. (via Leite) | Children with a simple mobile robot; toddlers with QRIO over 45 sessions | "children become successfully bored of the robot over the first 2 sessions", and adding sticker eyes or speed did not help. With QRIO, whose behaviour was varied across three phases, interaction quality rose, "decreased sharply" in the second phase and recovered in the third: engagement tracked what the robot did, not how long it had been there. |
| [Sung et al. 2007](https://doi.org/10.1007/978-3-540-74853-3_9); [2009](https://doi.org/10.1145/1514095.1514106); [2010](https://doi.org/10.1007/s12369-010-0065-8) | Roomba owners; then 30 households, six months, 149 home visits | People "form strong intimate attachments" even to a vacuum cleaner. Acceptance ran through pre-adoption, adoption, adaptation and use/retention, and household routines reportedly sank below what residents could self-report (paraphrase — the exact wording was not recoverable from accessible sources), which breaks self-report. |
| [Fernaeus et al. 2010](https://doi.org/10.1145/1810543.1810549) | Pleo, six families, 2-10 months | A "discrepancy between the participants' initial desires" and their experience; they expected a toy yet kept "making consistent comparisons with real pet animals", and Pleo lost. |
| [de Graaf, Ben Allouch & van Dijk 2016](https://doi.org/10.1075/is.17.3.08deg); [2017](https://doi.org/10.1145/2909824.3020236) | 70 robots in homes for up to six months, six measurement points | Evaluations "dropped initially, but later rose" among those who kept using it (mere exposure). For retention: "enjoyable and easy to use to capture users in the short-term, and functionally-relevant to keep those users in the longer-term." |
| [Matheus, Ramnauth, Scassellati & Salomons 2025](https://doi.org/10.1145/3729539) | Review of 120 long-term studies, 2003-2023 | "Long-term" is operationalised as little as more than three sessions over three days. Multi-month single-household data of the kind Loopy will produce is rare. |

*(image retired: `research/personality/images/hri/leite2013_fig2_longterm_study_robots.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/hri-robot-personality/pleo_robot_dinosaur.jpg`, in git history at 139f75a)*

Reading for Loopy. A single user with a fixed repertoire is the fastest-decaying case Leite describes. The dip-then-recover curve in de Graaf is the pattern to expect and the reason a six-week trial says little: judge at three months. Dog framing is a double-edged sword; it lowers capability expectations (Leite) and invites comparison with a real dog (Fernaeus), so Loopy should be a *cartoon* dog, a thing with no real-world competitor. Valerie is the cautionary tale for a Snoopy-style fantasist: backstory delivered as monologue did not hold anyone past 30 seconds, so the Red Baron has to arrive in ten-second beats inside dialogue, not as recitals.

## Implications for Loopy

1. Occupy the pet slot of the mind-perception map: show wanting, liking, sulking and pride, keep competence modest, and never have the voice sincerely claim human inner life (§1.3).
2. The uncanny risk is a humanlike voice on a cartoon body, not the body; stylise the voice side (§1.4).
3. Moods need visible causes. A little unpredictability invites mind attribution, unexplained unpredictability reads as malfunction (§1.2, Waytz 2010).
4. One affect state per moment drives voice, head, antennas and sound. Mismatch is allowed only as a marked joke, and the ears are always the honest channel (§2.4).
5. Author body language on valence (antenna height, head pitch) and arousal (tempo, amplitude); let words or a sound sidecar carry the label, above all for tender states (§3.1, Rogel 2026).
6. No user-personality matcher. Build an energy follower that mirrors and slightly accentuates the user's current arousal inside the character's range (§2.2, Whittaker 2021; Lee 2006).
7. Drop the bit when the task is serious: reminders, warnings and tool results are delivered plain (§2.2, Goetz & Kiesler 2002).
8. Pratfalls live in the character layer only. Service failures are reported once, plainly, at lower energy (§2.5, Aronson 1966; Hancock 2011).
9. Scripted clumsiness gets a frequency budget and variety; the liking effect was measured at first contact only (§2.5, §4.3).
10. Head pose is gaze, so never stare: break face lock on a roughly 3 s scale (§3.2, Binetti 2016).
11. Look away to think and to hold the floor, look back to give the turn away; timing matters more than amplitude (§3.2, Andrist 2014).
12. Acknowledge the end of the user's turn with the body inside 300 ms, aim for a first word at about 1 s, add a voiced filler only past about 2 s, and make "composing" look different from "fetching" (§3.3).
13. Backchannel with antennas and small nods timed off the user's prosody from the local mics, never on a timer and never with words (§3.4, Park 2017).
14. Breathe at 0.2-0.25 Hz, let idle motion decay to stillness and sleep, and never fidget in the user's peripheral vision all day (§3.5, Arias 2020).
15. Occasionally attend to something else (a noise, a second face) and come back; it reads as more natural than perfect attention (§3.2).
16. Set expectations low, early and in character, starting with "I can tell where you are, I can't see you" (§3.7, Paepcke & Takayama 2010; Cha 2015).
17. Be a cartoon dog, not a robot dog: borrow the ear code, avoid competing with a real pet (§1.2, §4.3, Fernaeus 2010; Leite 2013).
18. Relationship maintenance is mostly routine: greetings, farewells, remembered history, and new behaviours released on a schedule (§4.3, Leite 2013).
19. Fantasy arrives in ten-second beats inside dialogue; monologues lost Valerie's audience (§4.3).
20. Judge at three months from logs first and questionnaires second; expect a dip before any recovery (§4.3, de Graaf 2016; Sung 2009).

## Deliverable (i): gaze, attention and backchannel spec

Scope: what the 50 Hz loop does with head, body yaw and antennas around a conversation. All of it is a SECONDARY-style layer on top of face tracking, except the aversions, which temporarily replace the tracking target. Durations are drawn from normal distributions (mean, SD), truncated at ±2 SD; never use constants, because a fixed period is detectable within a day. Amplitudes start from Andrist et al.'s NAO values (about 20° up, 28° side, 22° down, intimacy ×0.4) but must be clamped to today's app bounds (pitch ±20°, yaw ±35°, roll ±8°): the 22° downward component does NOT fit the pitch clamp and is capped at 20° wherever it appears. Every numeric value in this spec that is not a cited mean/SD is an untested engineering choice (marked Eng. or "(untested)") — validate with Deliverable ii before treating it as a finding. Sources: A14 = Andrist 2014, A15 = Andrist 2015, B16 = Binetti 2016, LT = Levinson & Torreira 2015, S09 = Shiwa 2009, W16 = Wigdor 2016, PH = Pelikan & Hofstetter 2023, P17 = Park 2017, MA = Mara & Appel 2015, M09 = Mutlu 2009, AS = Admoni & Scassellati 2017, AR = Arias 2020. "Eng." marks our engineering inference, not a finding.

| State | Trigger | Head and body | Antennas | Timing | Basis |
|---|---|---|---|---|---|
| Asleep / alone | No face and no speech for 10 min (Eng.) | Sleep posture, no tracking | Slack | Breathing 0.2 Hz, minimal amplitude | AR |
| Orient | Voice direction or new face | Head yaw first; add body yaw if the target is beyond about 35°, so the head-body offset stays under the 65° cap | Perk up | Start within 300 ms, settle within 1 s, `minjerk` | AS (head turn alone raises engagement) |
| Listen | User speaking | Track face through a low-pass filter plus band-limited (Perlin-style) noise of 1-2° | Backchannels, below | Sideways aversion of 8-11° (0.4 × full) lasting 1.14 s (0.27), every 7.21 s (1.88) | A14 |
| Backchannel | Prosodic cue in user speech: pitch fall plus pause, from local audio (Eng.) | Single nod of 3-5° pitch, about 400 ms; roll tilt of 5-8° (at the roll clamp — untested, start at 5°) held about 1 s on question intonation or low ASR confidence | One-ear flick or both ears forward | No more than one per 2-3 s; never during an aversion | P17, MA; nod/tilt sizes untested |
| Turn end | VAD end-of-speech | Begin cognitive aversion immediately | Ear flick as receipt | Within 200-300 ms; 700 ms of nothing reads as reluctance | LT, Funakoshi 2008 |
| Think (composing) | Waiting for model audio | Aversion up and to one side: about 20° up (or to the pitch clamp) and 10-28° yaw | One ear cocked | Total 3.54 s (1.26); return to face about 2.2 s (0.63) after speech starts. Target first audio at about 1 s; if none by 2 s play a non-verbal "hmm" sidecar | A14, S09, W16 |
| Fetch (tool call) | Tool call dispatched | Different from Think: down and aside, capped at the 20° pitch clamp (the NAO reference value is 22° — do not use it raw); one spoken line naming the task first | Slow alternating sweep | Glance back at the user for under 1 s every 5 s or so; on return, ears up before speaking | PH, A14 |
| Speak | Model audio playing | Face the user; sideways aversions at 0.4 × amplitude lasting 1.96 s (0.32) every 4.75 s (1.39) | Speech-energy flutter, scaled by arousal | At any mid-turn gap over 500 ms, avert to hold the floor (full amplitude, about 2.3 s, returning about 1.3 s after speech resumes) | A14 |
| Yield | About 2.4 s (0.56) before the end of Loopy's turn; detectable because generation outruns playback, so the remaining buffer is known (Eng.) | Return to the face and hold still, no aversions | Up and still | Until the user speaks or 3 s pass, then a small tilt as a prompt | A14 |
| Gaze cap | Any face lock outside Yield | Insert a micro-aversion | | Never exceed 3.3 s mean (cap 5 s) of unbroken face lock | B16 |
| Distraction | Loud sound, or motion away from the user | Glance of under 1.5 s, then return | Toward the sound | At most once per 30 s in conversation | AS (Sorostinean 2014) |
| Second person | Second face detected | Acknowledge with a glance; stay on the current addressee; switch body yaw only when the second person speaks to Loopy | | Glance 1-2 s | M09 |
| Co-present, not talking | Face present, no speech for 60 s | "Introvert" distribution: 0.6-1.6 s looks at the person, 6-12 s elsewhere; amplitude decays over 10 min toward stillness | Low, slow | | A15, AR |

Mood and trait modulation (one table for the whole character, so gaze stays consistent with everything else):

| Parameter | Low-energy / sulking | Neutral | Excited / showing off | Basis |
|---|---|---|---|---|
| Face-hold length while speaking | 1.6 s | 2.7 s | 3.9 s | Untested interpolation between A15 Table 2 introvert (0.57/1.59 s) and extravert (2.66/3.91 s) partner fixations |
| Aversion direction bias | Down | Side | Up | A14 Fig. 4 (cognitive up, intimacy sideways); down-for-sad is our inference from §3.1, untested |
| Amplitude scale | 0.6 | 1.0 | 1.3, `cartoon` interpolation, hard-capped at pitch ±20° / yaw ±35° (28° × 1.3 would exceed the yaw clamp) | Untested engineering choice |
| Breathing rate | 0.15 Hz | 0.2 Hz | 0.3 Hz | Untested; §3.5 target band is 0.2-0.25 Hz, so the 0.15/0.3 extremes need validation |
| Backchannel rate | Halved | Base | Base, larger | Untested engineering choice |

Do not: track the face with zero lag and no breaks (stare); nod on a timer; run the same "thinking" loop for every wait; hold an aversion while delivering the key word of an answer; keep moving when the user has turned away to work.

*(image retired: `research/personality/images/hri-robot-personality/andrist2014_fig4_aversion_direction_by_function.png`, in git history at 139f75a)*

## Deliverable (ii): evaluation protocol for one household

Design stance: this is an N-of-1 study, so use single-case logic ([Smith 2012](https://doi.org/10.1037/a0029312)): many repeated measurements, phase changes introduced on purpose, and the user as their own control. The user is also the designer, so self-report is contaminated; behaviour is primary, outside raters second, self-report third.

**Stage 0, before deployment: recognisability.** For each authored move and each named mood, a 10-second clip shown to 20 or more online raters (or 6-8 friends as a floor): forced-choice label, valence, arousal, RoSAS warmth items. Pass bar, set against Rogel et al. 2026: valence at least 80%, arousal at least 70%, label not confused with its opposite. Moves that fail get a sound or a line, or get cut. Then a persona check: raters fill the reworded TIPI after a 3-minute montage, and the profile must match the designed one in rank order.

**Stage 1, continuous logging (local, automatic, no audio retained).** Per day: sessions started by the user vs by Loopy; session length and turns; seconds of user speech; barge-ins; share of Loopy initiatives answered vs ignored; antenna presses; mute, "stop" and unplug events; tool use vs chat share; and a repetition index (how often each bit, move and catchphrase was shown). Sung et al. found home routines become invisible to the people living them, which is why logs rather than recall carry the study.

**Stage 2, fixed probes.**

| Cadence | Instrument | Minutes |
|---|---|---|
| Weekly | Six custom 1-7 items, wording frozen on day one: enjoyed it; it got in my way; it felt like the same Loopy; it surprised me; I could tell its mood; I would miss it if it were gone | 2 |
| Monthly | RoSAS (18), Godspeed likeability and animacy (11), reworded TIPI (10), three fixed interview questions recorded as voice notes | 15 |
| Monthly | Two outside raters: reworded TIPI plus the cross-channel agreement test of §4.2 on 12 randomly sampled logged moments | 30 |
| Monthly | Persona identification test of §4.2 on that month's transcripts | automated |

**Stage 3, novelty tracking.**

- Weeks 1-2 are baseline at full personality. From week 3, alternate two-week blocks with a *flat* condition (same functions, neutral voice prompt, tracking and breathing only) in an ABAB pattern. The difference between blocks estimates what the personality adds, separately from the novelty of owning a robot.
- Release new behaviours in dated batches every two weeks (Leite's "incremental addition of novel behaviours"). For each batch estimate the bump in user-initiated sessions and its half-life. If half-lives shrink batch over batch, content is not the fix and the interaction pattern is.
- Define the end of novelty as the first three consecutive weeks in which user-initiated sessions per day change by less than 10% (Leite's stable familiarisation). Report the plateau as a fraction of the week-1 peak.
- Expect the de Graaf dip in months one to two. Decision point at week 12, not before: keep, rework or retire the character based on the plateau, the "got in my way" series and the mute/unplug rate, in that order.
- Trust is tracked from behaviour, not the questionnaire (Desai 2013: post-hoc ratings mask early drops): how often the user re-checks a Loopy-provided fact, reminder or timer elsewhere.

**Flags that stop the experiment.** Use rising on days with no other social contact together with a rising "would miss it" score (the sociality motive of §1.2): hand over to the protocol in `cogsci-humor-perception-ethics.md`. A sustained rise in discomfort on RoSAS. Any week in which mute or unplug events exceed user-initiated sessions.

**Known threats.** Designer-as-participant and no blinding (mitigated by logs and outside raters); one home, one culture; the ABAB flat blocks may themselves annoy; an LLM judge must be validated against human raters before it is trusted. Pre-register the metrics and the week-12 decision rule in `plan.md` before day one.

## Verification log (2026-09-19)

Adversarial check of the note's load-bearing claims against primary sources (full text via publisher/PMC/arXiv/PDF, otherwise abstract or author preprint). "Confirmed" means the cited source was opened and supports the claim; "Corrected" means the note was fixed in this pass; "Unverified" means it could not be confirmed from accessible sources.

| Claim | Status | Source used |
|---|---|---|
| Heyselaar 2023 replication: 5.7 vs 5.7, t(130) = −0.2, p = .852, d = −0.03; hardware/cloud caveats | Confirmed (conclusion quote de-quoted — the paper says "emergent", not "may only work for emergent technology") | Nature Sci. Rep. full text |
| Johnson, Gardner & Wiles 2004: N = 158, flattery works only on high-experience users | Confirmed | S2 abstract + metadata |
| Carolus et al. 2019: n = 85 talking phone, polite > impolite, ownership no effect | Confirmed | S2 abstract + metadata |
| Gambino et al. 2020: "develop and apply human-media social scripts" | Confirmed (exact) | HMC abstract |
| Lombard & Xu 2021 (MASA): primary/secondary cues, mindless/mindful, nine propositions | Confirmed | HMC abstract |
| Leichtmann et al. 2022: HRI studies share replicability-crisis risk factors | Confirmed | Front. Robot. AI abstract |
| Gray, Gray & Wegner 2007: 2399 surveys / 2040 respondents, 13 characters, 18 capacities, Experience 88% incl. personality, Agency 8%, r = .85 / .82 | Confirmed | Science PDF full text |
| Gray & Wegner 2012: experience (not agency) unnerves; Exp. 2 without humanlike appearance | Confirmed | Abstract + secondary summaries |
| Mori 1970/2012: movement amplifies peaks/valleys; first-peak goal; nonhuman design | Confirmed (near-verbatim) | IEEE Spectrum translation |
| Mathur & Reichling 2016: 80 faces, likability valley, investment-game trust | Confirmed | Cognition abstract |
| Mathur et al. 2020: 182 faces, 358 participants, valley near mechanical end, "still moderately dislikable", category confusion excluded | Confirmed | Abstract + corpus docs |
| Kätsyri et al. 2015: support for perceptual mismatch, not naive valley or movement | Confirmed | Front. Psychol. abstract |
| Mitchell et al. 2011: face-voice realism mismatch reads eerie | Confirmed | i-Perception abstract |
| Paetzel et al. 2021: uncanny impressions decline; faster with agreeable/stable/conscientious | Confirmed | CHB abstract |
| Robert et al. 2020 review: 83 articles / 84 studies, 2005-2017, 73.6% conferences, WoZ most common, >89% Big Five, extraversion in every Big Five study, similarity literature "much less clear", Tay 2014 security-vs-healthcare | Confirmed | arXiv PDF full text |
| Mou et al. 2020: 40 publications PRISMA, "positive POR preferred", context-match and self-explanatory-level recommendations | Confirmed | Author PDF + abstract |
| Esterwood CHI 2021 (26 studies, "varied greatly"), RO-MAN 2021 (13 studies, matching promotes acceptance), RA-L 2022 ("does appear to influence"), health-care review (18 studies) | Confirmed | ACM/IEEE + Frontiers abstracts |
| Nass & Lee 2001: recognition + similarity-attraction (Exp. 1) + consistency-attraction (Exp. 2); "words per minute or frequency range" | Confirmed | PsycNet + secondary abstracts |
| Nass & Moon 2000: mindlessness mechanism; anthropomorphism "cannot explain the results" | Confirmed | JSI PDF ("Machines and Mindlessness") |
| Goetz & Kiesler 2002: N = 40, playful laughed more, "cooperated more with the serious robot" (85 s vs 24.7 s) | Confirmed (exact quote) | CMU PDF full text |
| Goetz, Kiesler & Powers 2003: demeanour-task-seriousness match raises compliance | Confirmed (exact) | RO-MAN abstract |
| Lee et al. 2006 AIBO: N = 48, recognition accurate, complementarity (enjoyment, intelligence, attraction, presence) | Confirmed | Secondary summaries + reported F(1,43) |
| Tapus et al. 2008: hands-off therapist, proxemics/speed/voice, challenging vs nurturing, similarity preferred, small N | Confirmed | Abstracts + USC papers ("small" = 19 young adults, healthy stand-ins) |
| Aly & Tapus 2013: similarity preferred; speech+gesture "more engaging and effective" than speech alone | Confirmed; PERSONAGE-generator and "amplitude, direction, rate, speed" details unverified | Author summary (oa.mg) |
| Joosse et al. 2013: N = 45, trends only, role-dependent similarity/complementarity | Confirmed (role-fit quote de-quoted to paraphrase) | UTwente abstract |
| Andrist et al. 2015: 22 online (of 30) + 40 lab, gaze-only extraversion shift 3.79 vs 3.53 (p = .027), matching × time F(1,35) = 14.80, Table 2 from four dyads | Confirmed | CHI PDF full text |
| Whittaker et al. 2021: Olly, Butler/Buddy/Sidekick recognised via abstract cues, WoZ, "mimicked but accentuated" | Confirmed (quote exact); N = 20 and TIPI example item unverified | ACM abstract |
| Isbister & Nass 2000: consistency liked more F(1,39) = 4.21; rank shifts 14.42 vs 9.75; no averaging | Confirmed | Author chapter PDF (link alive) |
| Salem et al. 2013 (via Mirnig): incongruent gestures more anthropomorphic/likeable, worse task performance | Confirmed | Mirnig 2017 full text |
| Mirnig et al. 2017: N = 45, eight errors in ~12 min, likeability 4.30 vs 3.93 (p = .044, r = .30), no anthropomorphism/intelligence difference, novelty caveat | Confirmed | Frontiers full text |
| Ragni et al. 2016 (via Mirnig): faulty robot enjoyed more, less competent/reliable/intelligent, worse human performance | Confirmed | Mirnig 2017 full text |
| Salem et al. 2015: errors hurt reliability/trust but not compliance with unusual requests; revocability matters | Confirmed | HRI abstract |
| Robinette et al. 2016: all 26 followed despite half seeing poor performance | Confirmed (exact) | Paper + summaries |
| Desai et al. 2013: early drops masked in post-hoc ratings; trust inertia | Confirmed (exact) | Paper abstract |
| Hancock et al. 2011: robot performance factors largest trust contributor | Confirmed | Summaries of meta-analysis |
| Honig & Oron-Gilad 2018: 52 studies, technical vs interaction failures | Confirmed | Front. Psychol. abstract |
| Aronson et al. 1966: superior enhanced / mediocre lowered by a blunder | Confirmed (exact) | Psychonomic Sci. abstract |
| Rogel, Yadollahi & Laban 2026 (arXiv:2605.12786): N = 100, mean age 48.53, ten ~10 s clips with audio, Laban mapping, GEW, 30.5% exact (Anger 81.8 … Disgust 0.0), valence 65.9 / arousal 67.8, Sadness quadrant 98.0 / Anger 92.9, warmth b = 0.60 / sociable b = 0.50, animacy n.s. | Confirmed; RoSAS usage corrected to adapted warmth subset + HRIES items | arXiv HTML full text |
| Andrist et al. 2014: 24 dyads, all aversion timings (1.32/2.23/3.54, 4.75/1.96, 7.21/1.14, 1.03/1.27/2.30, 2.41), amplitudes 20°/28°/22° ×0.4, N = 30 eval (6.65 vs 4.98/4.76; 5.44 vs 4.14/4.67; 608 vs ~330 ms), disclosure hypothesis failed, Perlin idle | Confirmed | HRI PDF full text |
| Binetti et al. 2016: N = 498 museum visitors, preferred gaze 3.3 s, earlier 2.95/4.66 s | Confirmed | PMC full text |
| Levinson & Torreira 2015: ~200 ms gaps, ~600 ms word planning, 700 ms+ reads dispreferred | Confirmed | Front. Psychol. full text |
| Skantze 2021: systems "typically have problems with frequent interruptions and long response delays" | Confirmed (exact) | CSL abstract |
| Shiwa et al. 2009: ~1 s preferred over immediate; fillers for longer delays; >2 s stress | Confirmed | Secondary summaries |
| Wigdor et al. 2016: 26 children, WoZ, fillers + pensive gestures raise speediness/aliveness/humanness/likeability, no intelligence/trust loss | Confirmed | TNO/Zenodo abstracts |
| Funakoshi et al. 2008: LED blink from end-of-user-speech to robot speech cuts collisions, improves impressions | Confirmed | ICMI paper |
| Pelikan & Hofstetter 2023: Cozmo delays read as wait signals but invite task-breaking acts; "situated explanations" | Confirmed | THRI abstract |
| Park et al. 2017: contingent backchanneling from speaker cues (gaze/pitch/word/energy/pauses), more attentive, children prefer it ("four prosodic cues" corrected) | Confirmed | MIT PDFs + page (link alive) |
| Ward & Tsukahara 2000: low-pitch region ~110 ms cues backchannels | Confirmed | Secondary summaries |
| Sidner et al. 2006: conversation elicits nods; more when the robot recognises/acknowledges them | Confirmed | MERL + summaries |
| Mara & Appel 2015: ±10°/±20° tilts raise humanlikeness, cuteness AND spine-tinglingness; dominance/eeriness unchanged | Confirmed and rewritten (was hedged on TLDR/abstract) | Author preprint abstract + highlights |
| Terzioğlu, Mutlu & Şahin 2020: breathing on cobot arm "positive effect on most measures" | Confirmed (exact) | HRI abstract |
| Cuijpers & Knops 2015: meaningful motion beats idle motion for social responses | Confirmed | Chapter abstract |
| Casso et al. 2022 (arXiv:2209.00983): slow mood-matched idle more natural + more contagion; fast idle → rigid postures | Confirmed; N = 15 unverified | Abstract + HAL record |
| Arias et al. 2020: Jibo proactive behaviour/constant motion "disruptive and invasive" | Confirmed (exact) | MIT Media Lab page |
| Singh & Young 2012: tail "leveraging people's existing knowledge of and experiences with animals" | Confirmed (near-exact) | HRI paper |
| MiRo: six senses, eight DoF, biomimetic brain-based control | Confirmed; "within range" quote de-quoted | White Rose record |
| Keepon: "minimal design … intuitively and comfortably convey … attention and emotion"; "important role of rhythm in establishing engagement" | Confirmed (exact) | IJSR record + S2 |
| Haru: "unassuming physical affordance …" | Confirmed (exact) | UTS record |
| Kismet: actuated ears/eyebrows/eyelids/lips; mid-Agency near-zero-Experience in Gray Fig. 1 | Confirmed | Breazeal IJHCS + Gray 2007 |
| NAO listening LEDs (blue/yellow/green eyes), no controlled light-cue study located | Link alive (200); "no study located" kept as author search claim | doc.aldebaran.com |
| Paepcke & Takayama 2010: low expectations → less disappointment, better competence appraisals (Pleo/AIBO) | Finding confirmed; N = 24 unverified | Secondary summaries |
| Cha et al. 2015: speech inflates perceived social AND physical capability | Confirmed | Paper PDF |
| Kwon et al. 2016: 674 participants, expectations gap via human mental models | Confirmed; per-skill "swing" detail dropped as unverified | rpal PDF abstract |
| Moore habitability gap (formulaic vs flexible dialogue) | Confirmed; year corrected 2017 → 2019 | arXiv:1912.00369 |
| Pinto-Bernal et al. 2025 (Appl. Sci. 15(11):6377): latency, hallucination, expectation management open | Confirmed | MDPI full text |
| Godspeed: 24 items (5/6/5/5/3), 1,852 citations by 2022, anthropomorphism/animacy overlap incl. shared "Artificial–Lifelike", rare test-retest/validity, "medium at best" + floor effects | Confirmed | Bartneck 2023 chapter |
| Weiss & Bartneck 2015: qualitative meta-analysis of 18 NAO studies | Confirmed | Sciweavers record |
| Ho & MacDorman 2010: CHB 26, 1508–1518, alternative indices | Confirmed (pages) | Crossref |
| RoSAS 2017 (18 items, warmth/competence/discomfort), TIPI 2003, BFI-10 2007 | Confirmed (metadata) | S2 |
| Goetz & Kiesler 2002 adapted Big Five items (extraversion, neuroticism, openness — not the full BFI as earlier drafted) | Corrected | Paper PDF |
| Smith 2012 single-case designs (Psychol. Methods; a systematic review, not a methods manual) | Confirmed (citation is oblique but real) | Crossref |
| Sung Roomba: 30 households, six months, 149 visits, "strong intimate attachments", pre-adoption→use/retention | Confirmed; "less conscious" wording de-quoted | Paper + summaries |
| Fernaeus Pleo: six families, 2–10 months, "discrepancy … initial desires", "consistent comparisons with real pet animals" | Confirmed | Paper abstract |
| de Graaf et al.: 70 robots, up to six months, six points, dip-then-rise, mere exposure, "enjoyable and easy … functionally-relevant" | Confirmed | Abstract + thesis |
| Matheus et al. 2025 (THRI): 120 studies 2003–2023, long-term = 3+ sessions over 3 days; authors incl. Salomons | Confirmed | ResearchGate record + S2 |
| Leite et al. 2013: novelty quote, Valerie 9 months/monologues/30 s, Salter "successfully bored … first 2 sessions", QRIO three phases, Table 5 guidelines ("Incremental addition …", "Animal-like embodiments …"), repertoire/attention novelty moderators | Confirmed; long-term criterion quote fixed to familiarisation wording | IJSR PDF full text |
| Epley et al. 2008 (Psych. Sci. 19:114–120): three experiments, lonely people anthropomorphise gadgets/pets more | Confirmed | PubMed + OSF |
| Waytz et al. 2010 (JPSP 99:410–435): effectance/unpredictability raises anthropomorphism, incl. fMRI | Confirmed | Citations record |
| Motion-spec vs expressive inventory: 22°-down NAO amplitude exceeds the ±20° app pitch clamp; 1.3× excited scale exceeds pitch/yaw app clamps; mood-table values are untested interpolations, not A15/A14 findings | Corrected (spec now clamps + labels untested) | Inventory + Andrist PDFs |
| Images: every embedded path exists; `file` confirms each is a real PNG/JPEG/WebP of the claimed type; both INDEX files match disk; no PDFs, HTML or zero-byte files | Confirmed | `ls` + `file` |

Overall reliability: usable-with-caveats. The literature core (effect sizes, Ns, quotes, venues) verified against primary sources; the remaining caveats are the items marked (unverified) above and the untested motion-spec numbers, which Deliverable ii must measure rather than assume.
