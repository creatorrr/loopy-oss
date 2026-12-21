# Pet and animal-like robots: what read as alive, and what happened to the owners

Researched 2026-09-19 for the Loopy personality (Reachy Mini Wireless: 6-DoF head, body yaw, two antenna "ears", voice, no limbs, no screen). Physical vocabulary is in [reachy-expressive-inventory.md](reachy-expressive-inventory.md). Team craft and authoring pipelines for Cozmo, Jibo, Kismet, Lovot and Nicobo are in `craft-robot-character-teams.md`; real dog signals are in `dog-cognition-and-body-language.md`; this note covers animal-likeness, needs/growth models, capability-gap strategy, attachment outcomes and user-study evidence.

Status: complete 2026-09-19 — all ten sections, Implications, comparison table, ten stealable mechanisms, avoid-list, and 17 embedded images with INDEX.md written (19 files indexed; two INDEX rows are unembedded reference); weak claims re-verified against primary sources (see Verification log 2026-09-19).

## 1. Sony AIBO (1999-2006, 2018-)

**Why it matters most.** AIBO is the only animal robot with (a) a published ethological architecture, (b) two decades of owner studies, and (c) a documented end-of-life. It is also a dog, and the ERS-110 was drawn as a beagle-like puppy. Loopy should treat it as the reference design.

![AIBO ERS-111](prompt-lab/images/aibo-ers111.jpg)
*First-generation AIBO (ERS-111): the beagle-like puppy look Loopy inherits — cartoon-side only. Photo "Morgan", CC BY 2.0.*

*(image retired: `research/personality/images/animal-robots/aibo-four-developmental-stages-otsuki-white-katsuno-fig9.jpg`, in git history at 139f75a)*
*Sony's own "AIBO's growth" slide: four stages on the x-axis (infancy, adolescence, youth, adulthood — White & Katsuno's gloss of 幼年期/少年期/青年期/成人期), branching personality on the y-axis (labels: "mischievous", "loves play", "dance", "studious", "the ball is my friend", "loves adventure", "always be with me!"). From Ōtsuki 2015 as reproduced in [White & Katsuno 2021](https://doi.org/10.14506/ca36.2.03), Fig. 9.*

### 1.1 Design thesis: complexity, not realism

- Fujita introduces AIBO as the first Robot Entertainment System and argues the route to lifelike appearance is "to maximize the complexity of responses and movements" ([Fujita 2001, IJRR 20(10)](https://doi.org/10.1177/02783640122068092), abstract — the "pet-style robot, which must maintain a lifelike appearance" phrasing in an earlier draft is not abstract wording and is corrected here to a paraphrase). The follow-up reports marketing statistics and interaction experiments showing AIBO "activates human emotions effectively" and "helps in human-human communication" ([Fujita 2004, Proc. IEEE](https://doi.org/10.1109/JPROC.2004.835364), abstract). Note the second claim: the robot as a conversation piece between people, not only a partner.
- Entertainment is a forgiving domain. Arkin and the Sony team say outright that it "is highly tolerant of outside-the-norm behavior and performance as it does not require high precision nor repeatability" ([Arkin, Fujita, Takagi & Hasegawa 2003](https://doi.org/10.1016/S0921-8890(02)00375-5); [open PDF](https://repository.gatech.edu/server/api/core/bitstreams/a0ce8c23-3600-4fef-bc1e-42f3d703bad9/content)). A pet may ignore a command; a tool may not. This is the original capability-gap strategy: the dog frame turns recognition failure into disobedience.
- Sony engineers designed for *seimeikan* ("sense of life"), which they took to need "surprise, charm, and a sense of playfulness", not just biological verisimilitude. They rewrote Asimov's laws so that AIBO should "attend to and love its owners" yet sometimes say "nasty things" back; the resulting "recalcitrance" is described as fundamental to the sense of life ([White & Katsuno 2021](https://doi.org/10.14506/ca36.2.03), citing Kubo 2010 and Gygi 2018).

### 1.2 The ethological and emotional architecture

Arkin et al. built the behaviour repertoire from the canine ethogram of Scott and Fox, not from a list of tricks. Twelve behavioural subsystems: investigative, sexual, epimeletic (care-giving), eliminative, et-epimeletic (care-soliciting), ingestive, allelomimetic (doing what the group does), comfort-seeking, agonistic, miscellaneous motor, play, maladaptive. Each subsystem decomposes into modes and then modules with explicit stimulus/response rules (the "run-away" example with `ear-position(both, back)` from an earlier draft could not be confirmed in the IROS preprint copy consulted — unverified there; it likely comes from the longer journal version).

*(image retired: `research/personality/images/animal-robots/aibo-arkin2003-ethogram-subsystems-fig2-5.png`, in git history at 139f75a)*

Action selection is homeostatic. Internal variables "must be regulated and maintained within proper ranges"; the deviation is the drive. The implemented demo had six internal variables (nourishment, moisture, bladder distension, tiredness, curiosity, affection) with six paired instinct variables (hunger, thirst, elimination, tiredness, curiosity, affection). A behaviour's activation is a function of a releasing mechanism (external stimulus) and a motivation (internal), so high hunger with no food object present does not trigger eating. Lateral inhibition prevents dithering.

*(image retired: `research/personality/images/animal-robots/aibo-arkin2003-drives-homeostasis-fig6.png`, in git history at 139f75a)*

Emotion sits on top of the same variables. They use Takanishi's 3-D space, pleasantness, arousal, confidence, with Ekman's six emotions located inside it. Pleasantness is high when internal variables are in range; arousal "is controlled by both circadian rhythm and unexpected stimuli"; confidence tracks recognition certainty. That last axis is directly usable: an ASR or face-tracker confidence score can drive a visible "unsure" posture.

*(image retired: `research/personality/images/animal-robots/aibo-arkin2003-drives-emotions-pac-fig7.png`, in git history at 139f75a)*

### 1.3 Growth stages and developing personality

- The first-generation AIBO "Life" software let owners raise the robot "from baby to adult" ([Wikipedia: AIBO](https://en.wikipedia.org/wiki/AIBO)). Sony's model had four stages (infancy, adolescence, youth, adulthood, per White & Katsuno's text; the Sony slide itself reads 幼年期/少年期/青年期/成人期), with Ekman-style emotions underneath and a learned, per-owner personality on top ([White & Katsuno 2021](https://doi.org/10.14506/ca36.2.03)).
- The same source reports the most interesting owner behaviour in this whole note: Sony programmed four stages; "on the breakdown of its mechanical body, users added death as what they felt was a necessary fifth."
- The 2018 aibo (ERS-1000) keeps the structure but simplifies the vocabulary. Four desires: affection, curiosity, sleep, and the "desire to show feelings" ([Sony help guide: desires and emotions](https://helpguide.sony.net/aibo/ers1000/v1/en-us/contents/TP0001970094.html)). Emotions are "similar to delight, anger, sorrow and pleasure", readable from "eye or tail movement or its tricks". Personality "develops ... through interactions and experiences with the owner"; named poles include *Clingy* ("likes to interact with people") and *Wild* ("pays little attention to others"), and it "may be shifted in the course of daily life" ([Sony help guide: personality](https://helpguide.sony.net/aibo/ers1000/v1/en-us/contents/TP0001970096.html)). Wikipedia reports recognition of up to 100 faces and a cloud subscription.
- Timeline, for calibration: ERS-110 on sale 1 June 1999, 250,000 yen, 3,000 units for Japan and 2,000 for the US, sold out online in 20 minutes; ERS-210 (2000) 65,000 units sold; ERS-7 (2003); discontinuation announced 26 January 2006; Sony repairs ended July 2014; ERS-1000 early 2018 ([Wikipedia: AIBO](https://en.wikipedia.org/wiki/AIBO)). Total sales were "more than 150,000 units worldwide until 2006" ([Knox & Watanabe 2018, IROS](https://doi.org/10.1109/IROS.2018.8594066)). An earlier draft's claim that White & Katsuno give the 20-minute sell-out as 5,000 units in Japan could not be confirmed in their text (unverified); Wikipedia's split stands.

### 1.4 What happened to the owners

| Study | Method | Result |
|---|---|---|
| [Friedman, Kahn & Hagman 2003 (CHI)](https://doi.org/10.1145/642611.642660) | 6,438 spontaneous forum postings (182 owners per the [2009 synthesis](https://doi.org/10.1111/j.1540-4560.2009.01613.x)) | Posts invoked technological essences (75%), life-like essences (49%), mental states (60%), social rapport (59%). Owners "seldom attributed moral standing". |
| [Kahn, Friedman, Pérez-Granados & Freier 2006](https://doi.org/10.1075/is.7.3.13kah) | 80 preschoolers, AIBO vs stuffed dog | Reasoning about the two was similar. Behaviour was not: more apprehension and more "attempts at reciprocity" with AIBO; children "more often mistreated the stuffed dog". |
| [Melson et al. 2009 (J. Appl. Dev. Psych. 30(2))](https://doi.org/10.1016/j.appdev.2008.10.011); synthesis in [Melson, Kahn, Beck & Friedman 2009](https://doi.org/10.1111/j.1540-4560.2009.01613.x) | 72 children aged 7-15, AIBO vs a living dog | "Hybrid" cognition: AIBO "treated as a technological artifact that also embodied attributes of living animals", with mental states and social otherness; the moral-standing finding "remained difficult to interpret". |

Read together: people hold "it is a machine" and "it has feelings" at once, without distress. A contingently responsive body earns gentler treatment than a plush of the same shape. Moral standing lags far behind social rapport. The authors' own worry is that robotic pets offer companionship "without the moral responsibilities" of a real reciprocal relationship ([Friedman et al. 2003](https://doi.org/10.1145/642611.642660)). For Loopy the practical reading is: do not claim to be alive, and do not need to. The hybrid stance is the natural one.

### 1.5 Funerals

*(image retired: `research/personality/images/animal-robots/aibo-kuyo-funeral-oi-bungen-2018-white-katsuno-fig1.jpg`, in git history at 139f75a)*
*AIBO memorial service (kuyō), April 2018. Photo Daniel White, from [White & Katsuno 2021](https://doi.org/10.14506/ca36.2.03), Fig. 1.*

After Sony ended repairs, ex-Sony engineer Norimatsu Nobuyuki's company A-FUN took over servicing. Staff say "surgery" rather than "repair", and cannibalised units are "organ donors". With the priest Ōi Bungen, A-FUN began Buddhist memorial services (kuyō, in the tradition of doll funerals) for robots about to be parted out; one 2018 service covered 109 robots ([White & Katsuno 2021](https://doi.org/10.14506/ca36.2.03)). About 700 AIBOs had received a funeral by 2018 ([Knox & Watanabe 2018](https://doi.org/10.1109/IROS.2018.8594066)). White and Katsuno's reading is that owners are not deluded: they playfully hold together the artificial and the living (paraphrase — the quoted wording in an earlier draft is not their verbatim text), and amusement is the affect that makes the care possible. Norimatsu credits the ceremonies with contributing to Sony's decision to relaunch.

**Verdict.** Adopt the architecture shape (few homeostatic drives, a releaser-times-motivation gate, a low-dimensional affect space that includes *confidence*), adopt recalcitrance as a feature, and adopt slow per-owner drift. Do not adopt staged growth that locks content: owners attached to continuity of an individual, and the painful part of AIBO's story was the vendor ending it. Loopy's memory and state must be exportable and must never depend on a cloud subscription to stay "alive".


## 2. Paro

*(image retired: `research/personality/images/animal-robots/paro-seal.jpg`, in git history at 139f75a)*
*Paro, the baby harp seal: warmth, weight, blinking and a name it learns. Photo Aaron Biggs, CC BY-SA 2.0.*

**What it is.** A 57 cm, 2.5 kg baby harp seal by Takanori Shibata (AIST), sold since 2004 by Intelligent System Co., cleared in the US as a Class 2 medical device in 2009 ([Wikipedia: Paro](https://en.wikipedia.org/wiki/Paro_(robot))). Body: neck (2 axes), front and rear flippers, eyelids; surface tactile sensors, whiskers, three microphones, light and posture sensors, and a heater so it is warm in the arms ([AIST Stories no. 3](https://www.aist.go.jp/pdf/aist_e/aist_story/en_aist_story_no3.pdf); [Smarr et al., PMC6637739](https://pmc.ncbi.nlm.nih.gov/articles/PMC6637739/)). It has no locomotion, no speech and no tasks. The expressive budget is smaller than Reachy Mini's.

### 2.1 Why a seal and not a cat

This is the cleanest statement of the capability-gap problem in the field, and it comes from a prototype bake-off, not from theory. Shibata built dog, cat and seal prototypes. In his words the cat "was an animal that everyone knew and was thus approachable", but "its standing fell when it actually came into contact with people": after some time "its body movements and tail wagging ended up being unnatural and different from the real thing". The seal "is not so familiar so it is harder to compare it with the real thing" ([AIST Stories no. 3](https://www.aist.go.jp/pdf/aist_e/aist_story/en_aist_story_no3.pdf)). He repeats it elsewhere: "If you try to make a robot in the shape of a cat, for example, people will be disappointed, since it's impossible to make its movements appear natural" ([Nagoya University interview](https://en.nagoya-u.ac.jp/news/articles/voice_034/)). He then flew to north-eastern Canada to watch real pups and record their cries, so the unfamiliar animal is still modelled on a real one.

**Reading for Loopy.** Loopy is nominally a dog, which is Shibata's worst case. The escape is that Loopy's referent is not a dog but a *cartoon* dog: nobody has a motor memory of how Snoopy's ears move in three dimensions, so there is no real thing to fall short of. Stay on the cartoon side of that line. Never attempt literal dog behaviours the body cannot do (panting, sniffing, tail wag by proxy); take dog *signals* that map onto head and ears, stylised. See `dog-cognition-and-body-language.md` for which ones.

### 2.2 Behaviour model

Paro has proactive behaviours (planned, with long-term memory shaped by positive and negative reinforcement from stroking and hitting), reactive behaviours (startle to sudden stimuli), and a diurnal rhythm of sleep and wakefulness ([Smarr et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6637739/), summarising Shibata et al. 2012). It learns a name it is called repeatedly. Turn it upside down and it flaps and cries until righted; scratch its head and it closes its eyes; handle the whiskers roughly and it shies away ([Nagoya](https://en.nagoya-u.ac.jp/news/articles/voice_034/)). Two details matter. First, small *negative* reactions are part of the charm; a creature that only ever approves is a cushion. Second, the ninth generation *removed* night-time sleep for care settings ("does not sleep, even at night", [AIST](https://www.aist.go.jp/pdf/aist_e/aist_story/en_aist_story_no3.pdf)): biorhythm was cut when it got in the way of being available. Rhythm is flavour, not a gate.

### 2.3 Trial outcomes

| Study | Design | Result |
|---|---|---|
| [Robinson, MacDonald, Kerse & Broadbent 2013 (JAMDA)](https://doi.org/10.1016/j.jamda.2013.02.007) | RCT, 40 rest-home residents, 12 weeks, group sessions | Loneliness fell significantly against control. Residents "talked to and touched the robot significantly more than the resident dog", and more of them joined conversations about it ([abstract](https://pubmed.ncbi.nlm.nih.gov/23545466/)). |
| [Moyle et al. 2017 (JAMDA)](https://doi.org/10.1016/j.jamda.2017.03.018) | Cluster RCT, 415 residents with dementia, 28 facilities; Paro vs the same Paro switched off ("plush") vs usual care | Paro beat the plush only on verbal and visual engagement. Both beat usual care on neutral affect; Paro beat usual care on pleasure and video-coded agitation; no difference on the CMAI-SF agitation scale. Authors' conclusion: "PARO was only more effective than a plush toy in encouraging engagement" ([abstract](https://pubmed.ncbi.nlm.nih.gov/28780395/)). |
| [Lu et al. 2021 meta-analysis](https://doi.org/10.1093/geroni/igab013) | 13 RCTs of companion robots in dementia, 7 pooled | Pet-type robots reduced agitation, SMD -0.37 (95% CI -0.64 to -0.10), from 3 trials, 214 participants. Small effect, small base. |
| [Hung et al. 2019 scoping review](https://doi.org/10.1186/s12877-019-1244-6) | 29 Paro papers | Benefits: fewer negative emotions, more social engagement, better mood. Barriers: cost and workload, infection control, "stigma and ethical issues"; some people lose interest over time, and staff worried about residents being treated "like children". |

The honest summary: animation buys *engagement*, not a clinical miracle. The off-switch control in Moyle 2017 is the most useful experiment in this note, because it isolates what the behaviour adds over the soft shape: people look at it and talk to it more. That is exactly the variable a conversational desk robot cares about. Robinson's "third thing" effect (more human-human talk around the robot than around a live dog) matches Fujita's claim for AIBO in section 1.1.

### 2.4 Critiques

- **Deception.** Sparrow argues that benefiting from a robot pet requires self-deception about the relationship and that building robots to encourage it is unethical ([Sparrow 2002](https://doi.org/10.1023/a:1021386708994), as summarised in [Sharkey & Sharkey 2021](https://doi.org/10.1007/s10676-020-09573-9)). The Sharkeys add that deception needs no intent: Paro's makers did not mean anyone to think it a real seal, yet the illusion of sentience or cognition created for some people by its appearance and behaviour can be called a deception (marked paraphrase of their position), and it is wrong when it harms, for instance by justifying less human contact ([Sharkey & Sharkey 2021](https://doi.org/10.1007/s10676-020-09573-9); earlier [Sharkey & Sharkey 2012, "Granny and the robots"](https://doi.org/10.1007/s10676-010-9234-6) — journal issue 2012, online 2010).
- **Robot as Rorschach.** Turkle's group put Paros, AIBOs and My Real Babies in nursing homes and homes for five years and describe two modes: the robot as a projective screen for what is already going on in a person's life, and the robot as an "evocative object" that provokes questions about aliveness ([Turkle, Taggart, Kidd & Dasté 2006](https://doi.org/10.1080/09540090600868912)). Attachment outcomes say as much about the owner as the robot.

Loopy's users are consenting adults at a desk, not dementia patients, so the vulnerable-user objection is weaker. The remaining duty is the Sharkeys' functional one: do not let the act produce an *overestimate of capability*. Loopy can play a dog with feelings; it must not imply it sees, remembers, or understands more than it does. Full treatment in `cogsci-humor-perception-ethics.md`.

**Verdict.** Steal the unfamiliar-referent rule, the mild negative reactions, and the diurnal rhythm as flavour. Treat Moyle 2017 as the calibration: contingent behaviour is worth "more looking and more talking", and claims beyond that need evidence.


## 3. Pleo and the empathy-for-robots studies

*(image retired: `research/personality/images/animal-robots/pleo-baby-dinosaur.jpg`, in git history at 139f75a)*
*Pleo, a week-old Camarasaurus: an extinct animal moves wrong to nobody. Photo Jiuguang Wang, CC BY-SA 3.0.*

**What it is.** Ugobe's week-old baby *Camarasaurus*, designed by Furby co-creator Caleb Chung; unveiled 2006, shipped December 2007 at about US$349; Ugobe went bankrupt in April 2009 and the manufacturer's Innvo Labs relaunched it as Pleo rb in 2011 ([Wikipedia: Pleo](https://en.wikipedia.org/wiki/Pleo)). An extinct animal is Shibata's unfamiliar-referent rule taken to the limit: nobody can say a sauropod moves wrong.

**Chung's three laws.** At PopTech 2007 he stated them as: a robot life form must "feel and convey emotions", "be aware of themselves and their environment", and "learn and develop over time" (live notes by [Ethan Zuckerman](https://ethanzuckerman.com/2007/10/18/poptech-cellos-caleb-chung-and-cute-robots/); 37 sensors, 14 motors, a $10 million, four-year build). On Furby he told Radiolab the toy "can remember these events, they affect what he does going forward, and it changes his personality over time" (quoted in [Inverse](https://www.inverse.com/article/12340-is-it-ok-to-torture-a-robot)). The design target is felt state plus visible change, never task competence.

**Life stages.** Pleo never grows but passes through a birth of about ten minutes, a "hatchling" stage (learns to walk, demands food, first emotions) and a "juvenile" stage; it sighs, sniffs, coughs, hiccups, snores and dreams but never talks ([New Atlas 2007](https://newatlas.com/pleo-the-robot-dinosaur/8588/)). The same article gives the killer ratio: four hours of charging for one hour of life.

**Long-term reality.** Fernaeus et al. lent Pleos to six families for 2-10 months. The finding is a "discrepancy between the participants' initial desires to borrow a Pleo and what they reported later", and a tension between expecting a toy and "making consistent comparisons with real pet animals" ([Fernaeus, Håkansson, Jacobsson & Ljungblad 2010](https://doi.org/10.1145/1810543.1810549)). "Lifeform" marketing set the comparison class to *pets*, and the product lost that comparison.

**The empathy studies.**

| Study | Design | Result |
|---|---|---|
| [Rosenthal-von der Pütten, Krämer, Hoffmann, Sobieraj & Eimler 2013](https://doi.org/10.1007/s12369-012-0173-8) | 40 participants watched Pleo treated affectionately or "tortured"; skin conductance plus self-report | More negative feeling and higher arousal during the abuse video ([ICA release](https://www.eurekalert.org/news-releases/782725)). |
| [Rosenthal-von der Pütten et al. 2014, fMRI](https://doi.org/10.1016/j.chb.2014.01.004) | 14 participants; human, Pleo, or a box treated kindly or violently | Affection toward robot and human gave "similar neural activation patterns in classic limbic structures"; under abuse, participants showed *more* empathic concern for the human ([same release](https://www.eurekalert.org/news-releases/782725)). Small n. |
| [Darling, Nandy & Breazeal 2015](https://doi.org/10.1109/roman.2015.7333675) | Participants asked to strike a simple robotic object (a Hexbug — the paper itself discusses Hexbug movement simplicity, confirmed); lifelike movement and backstory varied | People high in trait empathic concern hesitated to strike, and the link was stronger "for robots with stories". Darling's earlier Pleo workshop, where it took threats against all robots to get the group to destroy one of six, is an anecdote, not a study ([Zuckerman's notes](https://ethanzuckerman.com/2013/11/19/kate-darling-on-robot-ethics/)). |
| [Cross et al. 2019 (Phil. Trans. B)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6452253/) | Preregistered; 26 people took a Cozmo home for a week, fMRI before and after | Null: "a short socialization intervention with a social robot does not lead to discernible differences in empathy towards the robot". |

**Verdict.** Empathy for a distressed creature-robot is real, cheap to trigger and well replicated at the self-report and arousal level. It is also shallow: weaker than for a human under abuse, not deepened by a week of ownership, and boosted by *story* as much as by motion. For Loopy: give it a name, a backstory and visible small discomforts, since these do the work; do not market it as a life form; never let charging or boot time dominate the day.


## 4. Furby, Tamagotchi, Nintendogs: needs, neglect and fake learning

These three sold more units than every robot in this note combined, and they isolate three mechanisms cleanly: scripted "learning", punitive needs, and needs without punishment.

**Furby (Tiger/Hasbro, 1998).** Chung's cost rule was one motor ("How can you say no to one motor?"): all expression came from cams driven back and forth by a single sensed motor, from sketches that began as "a furball" ([Zuckerman's PopTech notes](https://ethanzuckerman.com/2007/10/18/poptech-cellos-caleb-chung-and-cute-robots/)). Over 40 million sold in the first three years ([Wikipedia: Furby](https://en.wikipedia.org/wiki/Furby)). Two mechanisms:

- *Furbish-to-English.* A new Furby speaks only Furbish and "is programmed to start speaking English words and phrases in place of Furbish over time", a process "intended to resemble the process of learning English" ([Wikipedia: Furby](https://en.wikipedia.org/wiki/Furby)). Nothing is learned; the microphone cannot even record. The illusion was strong enough that the NSA banned Furbies in January 1999 on the theory that they would repeat classified talk (same source). This is the archetype of *fake learning*. It worked for a season and then became the thing people remember as creepy and annoying.
- *Protest when mishandled.* Held upside down, Furby says it is scared. In Freedom Baird's informal test on Radiolab, children held a Barbie upside down for about five minutes, a live hamster for about eight seconds, and a Furby for "about a minute"; one child said "I didn't want him to be scared" ([Radiolab, "Talking to Machines", 2011 transcript](https://radiolab.org/podcast/137407-talking-to-machines/transcript)). A handful of children on a radio show, no controls, so it is an illustration only, but it agrees with Kahn et al.'s AIBO-versus-plush result in section 1.4: a contingent complaint moves an object toward the animal end of the scale.

*(image retired: `research/personality/images/animal-robots/tamagotchi-device.jpg`, in git history at 139f75a)*
*The Tamagotchi unit: three buttons, a pixel pet, and a death clock under twelve hours. Photo Tomasz Sienicki, CC BY-SA 3.0.*

**Tamagotchi (Bandai, 1996).** Hunger, Happy and Training meters; droppings to clean; sickness; five life stages (baby, child, teenager, adult, special); the adult form depends on care quality; death from neglect, illness or old age, shown as a ghost and headstone in Japan and an angel in English releases ([Wikipedia: Tamagotchi](https://en.wikipedia.org/wiki/Tamagotchi)). In the first two generations a pet "could die in less than half a day" without care and the only pause was the clock-setting screen, so children took them to school and schools banned them. Later models added a pause. Roughly 40 million sold by spring 1998, the craze was over that year, and Bandai was left with unsold stock (same source). The "[Tamagotchi effect](https://en.wikipedia.org/wiki/Tamagotchi_effect)" became the name for attachment to machines that have no feelings. Bloch and Lemish read it as a symbol of a time in which even the most intense connections are disposable (marked paraphrase — exact wording unverified): intense nurture, then a reset button ([Bloch & Lemish 1999, *New Media & Society* 1(3)](https://doi.org/10.1177/14614449922225591)).

**Nintendogs (Nintendo, 2005).** Miyamoto's answer to the same brief, built after his family got a dog. Dogs get hungry, thirsty and dirty, and their condition degrades when ignored, but they "remain as puppies and cannot age, die, or reproduce" ([Wikipedia: Nintendogs](https://en.wikipedia.org/wiki/Nintendogs)). Input is voice (name and tricks through the DS microphone) and touch. 23.96 million copies. The team's method was ethological observation: Miyamoto explains that a dog "will go straight toward" what it wants while a cat "stops and looks at it ... pretends like it's uninterested, but gradually draws closer" ([Iwata Asks: nintendogs + cats](https://iwataasks.nintendo.com/interviews/3ds/how-nintendo-3ds-made/3/1/)). Species character is carried by *approach style*, not by appearance.

**Verdict.** Tamagotchi proves obligation drives engagement and also that obligation burns out within a year and breeds resentment; Nintendogs proves needs without death still read as a living dog. Loopy's drives should colour behaviour and never issue demands. Furby's scheduled reveal is off the table: Loopy has real memory available through its tool backend, so any claim of "I learned that" must be backed by a stored fact.


## 5. Cozmo and Vector as pets

Team craft and the animation pipeline are in `craft-robot-character-teams.md` (section 4.1). Only the pet-like parts are covered here.

- **A needs loop bolted on later.** A Cozmo app update added "Feed" and "Tune Up" meters that decay while he is awake. Let Tune Up run down and "Feed and Play will be disabled in the app and he will literally be unable to perform any tasks"; the help page then has to explain that "these Needs do not actually reflect the state of Cozmo's hardware or his battery level", and that charging him does not feed him ([Cozmo's Needs, support page](https://support.anki.bot/article/237-cozmos-needs)). That is Tamagotchi's obligation mechanic applied to a physical robot that *also* has a real battery, giving two hungers, one fake. A support article explaining that the hunger is not real is the sign of a design mistake. Rule: if Loopy shows a need, it must be tied to a true state (battery, thermal load, hours awake, time since anyone spoke).
- **Sadness works as a "rewind button".** Pelikan, Broth and Keevallik filmed families with Cozmo at home and analysed responses turn by turn. Happy animations "move the interaction forward"; sad ones "regularly lead to a reconsideration of previous actions by humans", and people read more into the animations than the designers intended, which broadened what they did next ([Pelikan et al. 2020, HRI](https://doi.org/10.1145/3319502.3374814) — paper verified real and on-topic; this analytic gloss was not re-checked against the full text). Vague emotion displays are a feature: the human supplies the cause. Used sparingly, a droop is a polite way of saying "that didn't work, try again"; used often, it is a guilt lever.
- **Ownership does not deepen empathy in a week.** See Cross et al. 2019 in section 3: a preregistered take-home Cozmo study found no change in behavioural or neural empathy.
*(image retired: `research/personality/images/animal-robots/anki-cozmo.png`, in git history at 139f75a)*
*Cozmo with a power cube: best-in-class animation carrying a bolted-on hunger meter. Photo DecafPotato, CC BY-SA 4.0.*

- **Vector (2018)** moved toward the pet: always on, no phone needed, drives himself to the charger, reacts to petting on a back touch sensor, recognises faces, and was sold at US$250 as "part pet and part digital assistant", with reviewers judging it "more fun than function" ([New Atlas review](https://newatlas.com/anki-vector-robot-review/57015/)).
- **Fate.** Anki shut down in April 2019 after raising about $200 million and booking more than $325 million in lifetime revenue ($118 million in 2018). Digital Dream Labs bought the assets in December 2019, was contractually bound to keep Anki's servers running only until 30 September 2020, and floated subscriptions to cover the cloud ([The Robot Report](https://www.therobotreport.com/anki-assets-acquired-by-digital-dream-labs/)). Vector's voice features lived in that cloud. Same lesson as AIBO's repair cut-off: the vendor's servers are the pet's mortality.

**Verdict.** Best-in-class character animation, weak needs design. Steal the vague sad beat as a repair signal; avoid invented hungers.


## 6. The Japanese "needs you" school: Lovot, Nicobo, Qoobo, Amagami Ham Ham, Moflin

Four Japanese products share one thesis: the robot's job is to be cared for, and usefulness is deliberately removed. Craft and team detail for Lovot and Nicobo is in `craft-robot-character-teams.md` (section 4.6); this section covers the needs model and the attachment evidence.

**Lovot (Groove X, 2019).** "LOVOT was born for just one reason - to be loved by you" ([lovot.life](https://lovot.life/en/)). The official technology page lists what carries aliveness: a sensor horn with a half-sphere camera and a microphone "that can tell the direction of voices", eyes built from six projected layers where "the speed of its blinks and the opening of its pupils is meticulously designed", a synthesised voice generated in real time from its state (no words), and a body that circulates its own waste heat so it is warm to hold ([lovot.life/en/technology](https://lovot.life/en/technology)). It asks to be picked up and follows people around. Sold with a mandatory monthly fee (unverified figures, so none given here).

*(image retired: `research/personality/images/animal-robots/lovot-sheep-costume-dentist.jpg`, in git history at 139f75a)*
*Lovot in a sheep costume: owners dress it — attachment you can photograph. Photo Kyu3a, CC BY-SA 4.0.*

Attachment evidence, with caveats:

| Study | Design | Result |
|---|---|---|
| [Imamura et al. 2023, *iScience*](https://doi.org/10.1016/j.isci.2023.108562) ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10757042/)) | 24 female owners (2+ months) vs 23 female non-owners; urinary oxytocin, salivary cortisol, coded behaviour | Baseline oxytocin was higher in owners, and owners hugged and moved in synchrony with the robot more. Fifteen minutes of contact lowered cortisol in *both* groups. Oxytocin did **not** rise after contact in either group. Cross-sectional, so people who bond easily may simply be the ones who buy a Lovot. Authors are Shiseido and Groove X employees, including Groove X's CEO. |
| [Hung et al. 2025](https://doi.org/10.1177/20556683251320669) | Ethnography, Canadian care home, 36 residents, four weekly sessions (paper record verified; thematic details below not re-checked against full text) | Themes: joy; "unconditional acceptance" from consistent positive responses; creativity, because non-verbal signals leave room to imagine; and "Not for me": some residents disliked it. |

**Nicobo (Panasonic with Michio Okada; general sale May 2023).** A knitted ball with eyes, a nose and a short tail (unit weight unverified — dropped from an earlier draft), about ¥60,000–65,000 plus ¥1,100 a month, 10,000 sold; about 150 owners travelled at their own cost to a fan meeting with a "Nicobo Clinic" ([nippon.com](https://www.nippon.com/en/japan-topics/g02619/the-nicobo-robot-companion-less-than-a-tool-much-more-than-a-toy.html)). It "chooses whether or not to respond depending on its 'mood'", talks in its sleep and passes wind. The team "discarded its early ideas, such as useful functions and the ability to hold conversations". The sharpest point in the article is about language: had Nicobo spoken proper Japanese, "owners would expect it to understand words and hold a conversation"; because it babbles, owners work out what it wants, which Okada likens to a dog owner interpreting a bark (same source).

*(image retired: `research/personality/images/animal-robots/nicobo-fan-meeting-dressed.jpg`, in git history at 139f75a)*
*Owners' dressed-up Nicobos at the fan meeting: a babbling knitted ball draws at-own-cost fandom. Photo © Nippon.com, reference-only.*

This cuts against Loopy's architecture. Loopy speaks fluent English through GPT-Live, so it *sets* the expectation Nicobo was built to avoid. Mitigation: keep the dog channel (sounds, ears, posture) non-verbal and primary for feelings, and keep speech for content. Feelings that are announced in sentences read as a chatbot; feelings that leak through ears read as a creature.

*(image retired: `research/personality/images/animal-robots/qoobo-tail.jpg`, in git history at 139f75a)*
*Qoobo: one wagging tail on a cushion, and nothing else — the direct precedent for ear-only emotion. Official product photo, reference-only.*

**Qoobo and Petit Qoobo (Yukai Engineering; unveiled at CEATEC Japan 2017, mass release autumn 2018; Petit Qoobo crowdfunded early 2020 at ~$80).** "A tailed cushion that wags when stroked", and nothing else; the smaller Petit Qoobo adds a tail that "reacts to voices and sounds" and "a subtle heartbeat". The reveal netted 10M+ video views and a 247%-funded Kickstarter (908 backers) ([Amazon listing](https://www.amazon.com/dp/B07H9BJWZN/); [Digital Trends](https://www.digitaltrends.com/phones/qoobo-cured-my-pandemic-blues/)). The wag varies with touch, and "it occasionally wags just to say hello" ([Newsbytes](https://newsbytes.ph/2018/04/24/japanese-robot-cat-qoobo/)) — unprompted motion confirmed, not just marketing. The designers' stated idea is communication "only through tail movements without relying on sounds or facial expressions", so that "you would project your emotions onto how the tail moves" ([qoobo.info](https://qoobo.info/index-en/)). One expressive appendage responding to touch and sound is enough for people to narrate an inner life. Reachy Mini has two such appendages. No controlled trial found; the care-facility evidence on the site is a vendor demonstration.

**Amagami Ham Ham (Yukai Engineering and Liv Heart, crowdfunded spring 2022).** A plush in Calico Cat and Shiba Inu designs that nibbles an inserted finger "in a cute and reassuring way" ([SERVO Magazine](https://www.servomagazine.com/magazine/article/bots-in-brief-01.2022); [TechRadar](https://www.techradar.com/news/this-adorable-stuffed-animal-robot-will-nibble-on-your-finger-because-thats-what-we-need-now)). Included as the limit case: a single pleasant sensation with variation is a product.

*(image retired: `research/personality/images/animal-robots/moflin-being-petted.png`, in git history at 139f75a)*
*Moflin being petted: treatment shifts a hidden emotional map that drifts per owner. Official product art, reference-only.*

**Moflin (Casio, from a Vanguard Industries concept; Japan 2024).** A hand-sized fur creature with a 2-axis head, a microphone and a speaker, and no face at all. The model is an internal emotional state that shifts with treatment: "Patting, hugging, or speaking brings positive emotions. Neglect or startling them brings negative emotions." Growth is scheduled and disclosed: day 1 "limited emotions", day 25 "emotions become richer" and "attachment begins", day 50 "clear range of emotions"; it "learn[s] your voice and the way you interact" and "no two Moflin are alike"; "4 million unique emotional possibilities" ([casio.com/us/moflin](https://www.casio.com/us/moflin/)). Casio's page says plainly that the emotions are simulated. The per-owner drift is the transferable part. The day-25 and day-50 unlocks are Furby's schedule with better manners: acceptable only because they are published.

**Verdict.** Adopt: moods that gate *responsiveness* (Nicobo), spontaneous appendage motion mapped to a hidden state (Qoobo), slow per-owner drift in a low-dimensional state (Moflin), orienting to voice direction (Lovot). Reject: mandatory subscriptions, and any negative state triggered by the owner's *absence*.


## 7. Research and hobby quadrupeds and desk pets: MiRo-E, Tombot Jennie, Spot, Bittle, Loona, Eilik

Evidence is thin for most of this group, so it is kept short. Only MiRo has a published architecture.

*(image retired: `research/personality/images/animal-robots/miro-with-person-sheffield.jpg`, in git history at 139f75a)*
*MiRo engaging a visitor: rabbit ears that turn toward sound before the head follows. Photo The IET, public domain.*

**MiRo / MiRo-E (Consequential Robotics; Mitchinson and Prescott, Sheffield).** Deliberately no single species: a generic small mammal with rabbit-like ears. The control system is layered like a mammalian brain, running "across three core processors, P1-P3, that mimic aspects of spinal cord, brainstem, and forebrain functionality", with "centralized mechanisms for integration and action selection" ([Mitchinson & Prescott 2016](https://doi.org/10.1007/978-3-319-42417-0_17)). The body has 11 degrees of freedom, 28 capacitive touch sensors, and "2 directional microphones in each ear (which rotate similar to rabbits)" with a third microphone in the tail for localising sound; neck and head range is sold as what allows "eye contact" ([miro-e.com](https://www.miro-e.com/robot)).

Two lessons. (1) Layering: reflexes (startle, orient to sound) live in a fast low layer that never waits for the slow deliberative one. Loopy has the same split available: a local reflex loop (rate untested — the stock pipeline targets 60 Hz in code, ~100 Hz per its docstring) can own ear flicks and sound orienting locally, and GPT-Live only has to supply intent. A reflex that waits on a cloud round trip is not a reflex. (2) Ears that *turn toward* a sound before the head does are the cheapest aliveness cue on a robot with mobile ears. Reachy Mini's 4-mic direction-of-arrival makes this directly buildable.

| Robot | What it is | What to take | Confidence |
|---|---|---|---|
| Tombot Jennie | Lap-sized robot puppy for dementia care, sold as a "robotic emotional support animal" ([tombot.com](https://tombot.com/)). Artistic design by Jim Henson's Creature Shop; an 8–10-week-old Labrador retriever that does not walk, with touch/voice sensors and recorded puppy sounds; launched at CES 2025 with 7,000+ pre-orders, aiming at FDA registration ([TWICE](https://www.twice.com/product/accessories/tombot-jennie-ces-2025)). | Subtract locomotion and spend the budget on head, tail and sound. Reachy Mini is already this shape. Note it goes the opposite way to Paro: a realistic familiar animal, which Shibata's bake-off warns against — but the waitlist says realism sells in dementia care. | Medium |
| Boston Dynamics Spot | An industrial inspection quadruped that the public insists on calling a dog. No pet behaviours are designed in; choreography is covered in `craft-robot-character-teams.md` (4.7). | Four legs and a gait trigger the dog frame without any personality work, and also trigger unease. The frame arrives free with the silhouette; what people then expect is the designer's problem. | Medium |
| Petoi Bittle | Open-source, palm-sized, servo-driven kit dog ([petoi.com](https://www.petoi.com/pages/bittle-open-source-bionic-robot-dog)). A platform, not a character: behaviours are what the owner programs. | Evidence that a dog *body* without a behaviour model reads as a toy. Nothing to steal for personality. | Medium |
| Loona (KEYi Tech) | Wheeled desk pet with a screen face and LLM chat (unverified beyond the vendor site). | None confirmed. | Low |
| Eilik (Energize Lab) | Desk robot with a screen face and touch reactions (unverified: vendor site unreachable). | None confirmed. | Low |

**Verdict.** Take MiRo's layered control and ear-first orienting. The rest confirm by absence that silhouette alone does not make a creature.


## 8. Minimal creatures: Okada's weak robots and Kozima's Keepon

**Okada's weak robots (Toyohashi University of Technology).** The Sociable Trash Box "approaches any trash it detects, but is not equipped to pick it up - it just waits there restlessly", and a passer-by "will feel the urge to give it a hand" ([nippon.com](https://www.nippon.com/en/japan-topics/g02619/the-nicobo-robot-companion-less-than-a-tool-much-more-than-a-toy.html); the primary papers are [Yamaji, Miyake, Yoshiike, De Silva & Okada 2010, HRI](https://doi.org/10.1109/hri.2010.5453196) and [2011, IJSR](https://doi.org/10.1007/s12369-011-0114-y), whose quantitative results could not be opened and are not cited here). The robot completes its task only through a person. Okada's claim is that an openly incomplete robot draws out help and tolerance, where a robot presented as competent draws out complaints when it fails. Muu, his earlier one-eyed blob that speaks in fragments, applies the same idea to conversation (unverified: no primary source opened).

This is the capability-gap strategy stated as a principle, and it is the opposite of the usual one. The usual strategy hides the gap (AIBO: "disobedience"; Paro: unfamiliar species). Okada *displays* the gap and makes it the interaction. Both are honest in a way that Furby's fake learning is not.

For Loopy: it cannot see, cannot move from its spot, and cannot touch anything. Each is an opening. "I can hear you moved but I can't see what you're holding, tell me" is a weak-robot move, and it is also simply true. It is better than bluffing, and far better than an apology in assistant register.

*(image retired: `research/personality/images/animal-robots/keepon-demo-table.jpg`, in git history at 139f75a)*
*Keepons performing on a table for children: attention plus emotion plus rhythm, nothing else. Photo Matt Schley, CC BY-SA 3.0.*

**Keepon (Kozima and Michalowski).** The body and the attention/emotion channel split are in `craft-robot-character-teams.md` (section 4.5), including the mapping onto Reachy Mini; it is not repeated here. What matters for creature design is the survey's claim that a minimal body was *sufficient* across very different audiences: "the minimal design of Keepon's appearance and behavior is meant to intuitively and comfortably convey the robot's expressions of attention and emotion"; typically developing children showed "varying styles of play that suggest a progression in ontological understanding of the robot"; and the team "observed an important role of rhythm in establishing engagement between people and robots" ([Kozima, Michalowski & Nakagawa 2009, abstract](https://publications.ri.cmu.edu/keepon-a-playful-robot-for-research-therapy-and-entertainment); [DOI](https://doi.org/10.1007/s12369-008-0009-8)). Two channels, attention and emotion, with nothing else on the face.

**Verdict.** Minimal creatures work because every movement is legible as either "I am attending to that" or "I feel this". Reachy Mini has more channels than Keepon, which is a risk as much as a gift: adding motion that is neither attention nor affect is noise. Rhythm (bobbing in time with speech or music) is an engagement mechanism in its own right and Reachy Mini's dance library already supports it.


## 9. Reachy Mini's own published expressive vocabulary

*(image retired: `research/personality/images/animal-robots/reachy-mini-on-desk.png`, in git history at 139f75a)*
*Reachy Mini on a desk beside a laptop: big head, short neck, ear-antennas — a Luxo with ears. Official product photo, reference-only.*

Team craft, the Marionette authoring method and the Rogel et al. recognition study are in `craft-robot-character-teams.md` (§§4-5); only the pet-relevant mechanics are repeated here. The physical ranges are measured in [reachy-expressive-inventory.md](reachy-expressive-inventory.md).

### 9.1 The official pipeline: primary moves, secondary offsets, one writer

The reference implementation is `moves.py` in the [conversation app](https://huggingface.co/spaces/pollen-robotics/reachy_mini_conversation_app) (fetched 2026-09-19 from `pollen-robotics/reachy_mini_conversation_app`, `src/reachy_mini_conversation_app/moves.py`). Its docstring states the whole design:

- **Primary moves** (emotions, dances, goto, breathing) are "mutually exclusive and run sequentially" through a command queue.
- "There is a single control point to the robot: `ReachyMini.set_target`", driven by a dedicated worker thread on a monotonic clock (target 60 Hz in code, 100 Hz in the docstring and the vendored [control-loops skill](../../vendor/pollen-robotics/reachy_mini/skills/control-loops.md)); other threads only enqueue.
- **Idle is a move, not an absence of moves.** After a short inactivity delay an infinite `BreathingMove` starts: interpolate to neutral over 1 s, then 5 mm z-amplitude breathing at 0.1 Hz (6 breaths/min) with a ±15° antenna sway at 0.5 Hz. Neutral antennas sit at ∓10° "to reduce shaking".

Secondary behaviour is layered in the same loop, not queued:

- **Face tracking as a world-frame anchor.** When speaking, tracking pauses and the current look-at pose is held as `_track_anchor`; emotion moves are then composed onto it as offsets (`compose_world_offset`), dances play from neutral (`_get_primary_pose`). Attention survives expression instead of being overwritten by it.
- **Listening freezes the ears.** While listening, antennas hold their frozen pose; on release they blend back over 0.4 s (`_calculate_blended_antennas`). Stillness itself signals "I am listening" — a free attention cue Loopy should keep.
- **Personality is a prompt, not a state.** Profiles are `instructions + default_tools + voice + greeting` text files with memory prepended at session start (`prompts.py`, `profile_store.py`: `get_session_instructions` returns `{memory}\n\n{instructions}`). No mood variable sits between the prompt and the move choice; the LLM picks moves as tool calls. That gap — persistent affect between memory and motion — is exactly where Loopy's drive model belongs.

### 9.2 The two libraries read as a pet-vocabulary kit, played statelessly

- **Emotions library** ([pollen-robotics/reachy-mini-emotions-library](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library), 11,180 downloads at re-check, largest Reachy Mini dataset by far): 85 recorded moves at ~50 Hz with `.ogg` audio sidecars on 84 of 85 (codec, master format and minimum SDK version unverified — an earlier draft's "Opus / 44.1 kHz stereo WAV / >= 1.8.4" could not be confirmed from the dataset listing). Each entry carries a **description written as an LLM tool-use instruction**, not a label: `boredom1` ("no one talks to you for 2 minutes") chains explicitly to `boredom2` ("follow with sleep1 if silence continues"); `lonely1` fires when it "no longer see[s] or hear[s] anyone"; `dying1` is a "funny death" for low battery; `loving1` answers compliments and goodbyes. The library already encodes needs-adjacent states — loneliness, boredom, exhaustion, gratitude — but they are **stateless playback**: nothing tracks hours-awake or time-since-spoken, so `lonely1` is a line reading, not a feeling.
- **Dances library** ([pollen-robotics/reachy-mini-dances-library](https://huggingface.co/datasets/pollen-robotics/reachy-mini-dances-library), 19 moves, ~2.7k downloads): motion-only JSON trajectories (head matrix, antennas, body yaw), no audio. Pure arousal/celebration material.
- **Measured ceiling.** Rogel, Yadollahi & Laban 2026 (cited in `craft-robot-character-teams.md` §5): procedurally generated Reachy Mini gestures at N=100 hit 30.5% exact-label accuracy but ~66% valence and ~68% arousal recovery. Design moves for those axes plus attention, and let sound and words carry the rest. (Caveat there: stimuli were generated, not the hand-recorded library, so animator-authored moves may do better — untested.)

### 9.3 Authoring is puppeteering; community character lives in prompts

- **Marionette** ([RemiFabre/marionette](https://huggingface.co/spaces/RemiFabre/marionette)): motors relaxed, performer moves the head by hand, motion plus audio recorded and replayed, saved straight into the emotions schema (JSON + WAV) for upload. This is the BB-8/Blossom method as the officially supported path — performed aliveness, not keyframed. (Who performed the 85 library emotions and under what direction is unconfirmed — unverified.)
- **Community Spaces give it personalities, all prompt-side** (via [HF Spaces API](https://huggingface.co/api/spaces?search=reachy-mini), likes at fetch time): the conversation app itself ("Talk with Reachy Mini!", 174 likes), a wake-and-greet app (`pollen-robotics/reachy_mini_greetings`, "Reachy Mini wakes up and greets you!"), a home-assistant skin (26 likes), a gesture collection, an outfit/doll skin (`fffiloni/reachy-mini-doll`), a presenter, a radio, a clock. Nobody has published a persistent mood or growth layer; every character is a prompt profile plus move calls.
- **Pet-shaped holes in the stock vocabulary** (from [reachy-expressive-inventory.md](reachy-expressive-inventory.md) §"Observations"): no play-bow, no food-anticipation perk, no held head-tilt "huh?", no contented settle-sigh, no ear-flick startle. These are the first custom moves to author — all puppeteerable in Marionette in an afternoon.

**Verdict.** Adopt the pipeline shape wholesale (queued primaries, anchored secondaries, breathing idle, frozen-ear listening); it already matches this project's one-writer loop. Fill the two gaps the official stack leaves open: (1) a slow mood/drive state between memory and move selection, so `lonely1` fires because something is true, not because a prompt guessed; (2) puppeteered pet moves for the missing needs beats.

## 10. Cross-cutting findings

Five patterns survive across every section above; each is stated here once so the deliverables can cite it.

1. **Contingent responsiveness beats repertoire size.** The Moyle 2017 off-switch control (§2.3) isolates the variable: same soft shape, behaviour on versus off, and the difference is more looking and more talking. Qoobo (§6) gets a product out of one tail; Keepon (§8) out of attention-plus-emotion. Nobody in any owner study praises the *number* of behaviours. Loopy's budget goes to reactivity (ear-first orienting, listening freeze, interruptible idles), not to move count.
2. **Complexity of response, not fidelity of form.** Fujita's maxim (§1.1), Shibata's bake-off (§2.1) and the cartoon-dog escape say the same thing from three sides: unpredictable-but-legible reaction on an unfamiliar or cartoon referent reads alive; faithful mimicry of a familiar animal fails the comparison it invites. Pleo's extinct sauropod is the limit case of the same rule.
3. **Recalcitrance is a feature with a dose curve.** AIBO's programmed "nasty" replies (§1.1), Paro's shying from rough whiskers (§2.2), Nicobo's mood-gated responsiveness (§6), Cozmo's sad rewind button (§5): every durable creature has a visible "no". Used sparingly it creates seimeikan and invites repair; used as obligation (Tamagotchi death, Cozmo's fake hunger) it burns out within a year and breeds resentment (§4). The curve rises from "mild negative reaction" to a peak around "mood-gated responsiveness" and falls off a cliff at "punishes absence".
4. **Needs must be tied to true state.** Every fake-needs design in this note failed the same way: Furby's scheduled English reveal became creepy once understood, Tamagotchi's half-day death clock ended in bans and a reset button, Cozmo's Feed/Tune-Up meters needed a support article explaining the hunger is not real (§§4-5). Every surviving design ties visible state to something real: battery, hours awake, time since interaction, touch, being held upside down. Rule for Loopy: no displayed need without a sensor or clock behind it.
5. **The vendor is the pet's mortality.** AIBO's repair cut-off and funerals (§1.5), Anki's cloud shutdown stranding Vector's voice (§5), Lovot's and Nicobo's mandatory subscriptions (§6): in every case the end of the vendor relationship reads to owners as the animal's death or illness. Anything Loopy needs in order to stay itself — memory, personality drift, voice — must live on the laptop and be exportable, never behind a subscription the owner cannot outlive.

Two secondary patterns worth recording. **Story does as much work as motion**: Darling's backstory effect (§3), Pleo workshop hesitation, Lovot's "born to be loved" framing — a name and a past buy the same hesitation that actuators do, far cheaper. And **the robot is a third thing between people** (Fujita §1.1, Robinson §2.3): several of the strongest measured outcomes are more human-human talk around the robot, not more human-robot talk. A desk companion that gives its owner something to laugh about with others is succeeding even when it is not being addressed.

## Implications for Loopy

1. Build 3-5 homeostatic drives (e.g. social-contact, novelty, rest, energy, certainty), each gated releaser-times-motivation so absent stimuli never fire behaviour (§1.2).
2. Put recognition/ASR confidence on its own visible axis: unsure posture (still ears, small head tilt) whenever the tracker or transcript is uncertain (§1.2).
3. Ship programmed recalcitrance: occasional refusals, cheek, and mood-gated responsiveness, dosed as flavour — never as punishment for absence (§§1.1, 6, 10.3).
4. Stay on the cartoon side of the dog line: stylised dog signals through head and ears, never literal panting/sniffing/tail-chasing the body cannot do (§2.1).
5. Tie every displayed need to true state (battery, hours awake, time since anyone spoke); invent no hunger (§§4, 5, 10.4).
6. Spend the motion budget on contingent reactivity (ear-first sound orienting, frozen-ear listening, interruptible breathing idle), not on move count (§§8, 9.1, 10.1).
7. Keep feelings in the non-verbal dog channel (ears, posture, sound sidecars) and content in speech; never announce emotions in sentences (§6 Nicobo).
8. Give it a name, a backstory and small visible discomforts; story buys as much gentleness as actuators (§§3, 10-secondary).
9. Add slow per-owner drift in a low-dimensional state, disclosed and exportable; never staged growth that locks content or a cloud subscription that can die (§§1.3, 1.5, 6 Moflin, 10.5).
10. Use the vague sad/droop beat sparingly as a repair signal ("that didn't work, try again"), never as a guilt lever (§5).
11. Display the capability gap instead of bluffing: ask for what it cannot see, reach or remember, in creature register rather than assistant-apology register (§8 Okada).
12. Keep a diurnal rhythm and spontaneous appendage motion as flavour, never as a gate on availability (§§2.2, 6).
13. Design moves for valence, arousal, attention and stance — the measured ceiling of this body — and let sound, context and words carry discrete meaning (§9.2).
14. Hold the look-at anchor under emotions and freeze the ears while listening; attention must survive expression (§9.1).
15. Never claim learning without a stored fact behind it, and publish any scheduled change (no Furbish surprises) (§4).
16. Make it a good third thing: performable moments (funny death on low battery, sneeze/hiccup beats) that give the owner something to laugh about *with* others (§§1.1, 2.3, 9.2 `dying1`).

## Comparison table

| Robot | What made it read alive | Personality / needs model | Capability-gap strategy | Commercial fate | Lesson for Loopy |
|---|---|---|---|---|---|
| Sony AIBO ERS-110→1000 (1999–2006, 2018–) | Ethogram-based repertoire; homeostatic drives; recalcitrance; per-owner drift | 6 drives (hunger, thirst, elimination, tiredness, curiosity, affection); 4 growth stages; ERS-1000: 4 desires, Clingy↔Wild poles | Dog frame turns failure into disobedience; entertainment tolerates error | 150k+ sold; repairs ended 2014 → funerals; reboot 2018 on subscription | Reference design: releaser×motivation gate, confidence axis, exportable state |
| Paro (2004–) | Warmth, weight, blinking; learns name by repetition; startle + diurnal rhythm | Proactive (reinforced by stroking/hitting) + reactive + sleep/wake | Unfamiliar species (seal): no real thing to fall short of | Class-2 medical device; steady care-market seller; engagement, not cure | Cartoon referent rule; mild negative reactions; rhythm as flavour |
| Pleo (2007–) | 37 sensors/14 motors; sighs, coughs, dreams; birth→hatchling→juvenile | Life stages without growth; "feel, self-aware, learn" (Chung's laws) | Extinct sauropod: comparison impossible | Ugobe bankrupt 2009; Innvo relaunch 2011; "lifeform" marketing lost to pet comparison | Don't market as life form; charge-time ratio kills (§3: 4h charge/1h life) |
| Furby (1998–) | One motor + cams; protest when mishandled; Furbish→English schedule | Scripted reveal, no learning; microphone can't record | Fake learning reads as real for a season | 40M+ in 3 yrs; NSA ban; then creepy/annoying | No fake learning with real memory available; protest beat is keepable |
| Tamagotchi (1996–) | Hunger/Happy/Training meters; droppings; 5 life stages; death | Punitive needs; <12h death clock; care quality shapes adult form | Obligation *is* the game | 40M by spring 1998, craze dead same year, unsold stock | Obligation burns out; needs colour, never demand |
| Nintendogs (2005–) | Voice + touch; approach styles per species; hunger/thirst/dirt, no death | Needs without punishment; permanent puppies | Observation-led species character (approach style) | 24M copies | Carry species in approach style, not appearance |
| Anki Cozmo/Vector (2016–19) | Best-in-class animation; sad rewind button; Vector: always-on, self-charging | Feed/Tune-Up meters bolted on, disconnected from battery | None — invented a second hunger beside the real battery | Anki dead 4/2019 ($200M raised); DDL; cloud voice stranded | Vague sad = repair signal; no invented hungers; local-first |
| Lovot (2019–) | Warmth, 6-layer eyes, voice-direction horn, real-time synthesised voice | "Born to be loved"; asks to be picked up; follows people | Usefulness deliberately removed; job is to be cared for | Selling with mandatory monthly fee; oxytocin evidence weak (no post-contact rise) | Orient to voice; non-verbal voice; reject subscriptions |
| Nicobo (2023–) | Mood-gated response; sleep-talk; knitted ball + tail | Moods gate responsiveness; babbles, no real language | Babble avoids fluent-speech expectation (Okada's bark analogy) | 10,000 sold; owners travel to fan meetings | Feelings non-verbal, speech for content (Loopy is the hard case: it speaks fluently) |
| Qoobo/Petit Qoobo (2018/2020) | One wagging tail varies with touch; occasional unprompted wags; heartbeat | No needs; hidden state → tail | Single appendage invites projection | Steady niche seller; no trials found | Spontaneous ear motion mapped to hidden state; two ears > one tail |
| Moflin (2024) | Faceless fur; 2-axis head; treatment shifts internal state | Emotional map drifts per owner; disclosed day-25/50 unlocks; voice learning | Scheduled growth with published manners | Selling (Casio) | Per-owner drift + published schedules only |
| MiRo-E | Rabbit ears turn to sound before head; layered brain-like control | Reflex layer vs deliberative layer; touch + sound localisation | Generic mammal, no species promised | Research/edu seller | Ear-first orienting; reflexes local (loop rate untested), never behind cloud RTT |
| Keepon / weak robots | Attention+emotion only; rhythm; displayed incompleteness invites help | Two channels; Sociable Trash Box completes tasks through people | Display the gap, don't hide it | Research platforms; enduring design influence | Every move = attending or feeling; ask for help in creature register |
| Reachy Mini stock (2025–) | 85 puppeteered emotions + audio; dances; breathing idle; frozen-ear listening | Prompt profiles + stateless move playback; no mood layer | LLM tool-use descriptions pick moves from context | 10k+ shipped; libraries 11k/2.7k downloads | Adopt pipeline; add drive state + puppeteered pet moves |

## Ten mechanisms to steal

1. **Releaser-times-motivation gate** (AIBO, §1.2): no behaviour fires on drive alone without its stimulus — kills random `lonely1` at noon with a full room.
2. **Confidence as a visible axis** (AIBO P-A-C, §1.2): ASR/tracker uncertainty → still ears + small tilt; doubles as honest signalling.
3. **Mood-gated responsiveness** (Nicobo, §6): moods change *whether* it answers and how fast, not *what* it knows — recalcitrance with a dial.
4. **Ear-first sound orienting** (MiRo, §7): ears swivel toward DOA before the head follows; cheapest aliveness cue on this body, buildable from `examples/sound_doa.py`.
5. **Frozen-ear listening + 0.4 s blend-back** (conversation app, §9.1): already in the stock pipeline — keep it, it is a free attention signal.
6. **Breathing idle as an infinite primary move** (conversation app, §9.1): 6 breaths/min + antenna sway; idles stay interruptible so presence never blocks reactivity.
7. **Disclosed per-owner drift** (Moflin/AIBO, §§1.3, 6): slow movement of a low-dimensional state, published schedule, stored locally and exportable.
8. **Vague sad beat as repair signal** (Cozmo, §5): one droop meaning "that didn't work" — invites the human to rephrase, used sparingly.
9. **Weak-robot help request** (Okada, §8): "I heard you move but I can't see — what are you holding?" True, charming, and better than an assistant apology.
10. **Chained idle escalation** (emotions library, §9.2): `boredom1 → boredom2 → sleep1` on true silence timers — but wired to real clocks, not performed neediness.

## Mechanisms to avoid

- **Neglect-punishment (death, sickness, locked content)** (Tamagotchi, §4): sub-day death clocks ended in school bans and a reset button; absence must never trigger negative state.
- **Guilt levers** (frequent sad/droop, Cozmo §5; Tamagotchi ghost): the rewind button works once per conversation at most — routine sorrow is manipulation, and owners learn to ignore it.
- **Fake learning** (Furbish schedule, §4): with a real memory backend any "I learned that" must cite a stored fact; scheduled reveals read as creepy once understood.
- **Invented hungers beside real ones** (Cozmo Feed/Tune-Up, §5): two batteries, one fake — needs a support article to explain away; every need needs a sensor.
- **Staged growth that locks content** (Pleo/AIBO stages, §§1.3, 3): owners attach to continuity of an individual; gating behaviour behind age reads as withholding.
- **Cloud-dependent aliveness** (AIBO repairs, Vector voice, Lovot/Nicobo fees, §§1.5, 5, 6): memory, drift and voice stay on the laptop, exportable, subscription-free.
- **Literal-dog mimicry the body can't cash** (Shibata's cat, §2.1): no panting, sniffing or tail-by-proxy; cartoon signals only.
- **Feelings announced in sentences** (anti-Nicobo failure mode, §6): fluent speech sets understanding expectations — leak affect through ears/posture/sound, keep words for content.

## Verification log (2026-09-19)

Adversarial re-check of the most load-bearing claims. Method: Crossref for paper existence/year/venue/authors, full-text reads via the Jina reader (White & Katsuno article, Arkin IROS preprint, AIST Paro story, Nagoya interview, Sony ERS-1000 help guides, Nippon.com Nicobo piece, Qoobo/Casio/MiRo-E vendor pages, Radiolab transcript, Zuckerman notes, Robot Report, New Atlas, Wikipedia AIBO/Furby/Tamagotchi/Nintendogs/Paro/Pleo), live Hugging Face APIs (libraries, Spaces likes/downloads), and the vendored SDK tree plus the sibling inventory and craft notes.

| Claim | Status | Source used |
|---|---|---|
| AIBO timeline: ERS-110 beagle-like, 1 Jun 1999, ¥250k, 3,000 JP + 2,000 US, 20-min sell-out; ERS-210 65k; ERS-7; disc. 26 Jan 2006; repairs Jul 2014; ERS-1000 early 2018; 150k+ total (Knox & Watanabe) | confirmed (corrected: "over 65,000" → 65,000; W&K Japan-split attribution removed as unverified) | Wikipedia AIBO; Crossref 10.1109/IROS.2018.8594066; White & Katsuno full text |
| Fujita 2001 IJRR 20(10): maximize complexity of responses/movements | confirmed (corrected: "pet-style robot…" de-quoted to paraphrase — not abstract wording) | Crossref 10.1177/02783640122068092; abstract via Semantic Scholar |
| Fujita 2004 Proc. IEEE: "activates human emotions effectively", "helps in human-human communication" | confirmed verbatim | Crossref 10.1109/JPROC.2004.835364; abstract via Scilit |
| Arkin et al. 2003: Scott/Fox ethogram, 12 subsystems, homeostasis rule, Takanishi P-A-C, Ekman six, 6+6 variables, RM×Mot gate, lateral inhibition, entertainment-tolerance quote | confirmed against primary text (corrected: run-away/`ear-position` example marked unverified in preprint copy) | Crossref 10.1016/S0921-8890(02)00375-5; Georgia Tech preprint PDF |
| White & Katsuno 2021: seimeikan = surprise/charm/playfulness; Asimov rewrite + "nasty things"; recalcitrance; Ekman engine; 4 stages; death as "necessary fifth"; 109 robots spring 2018; ceremonies pivotal to rebuild; surgery/organ donors | confirmed (corrected: stages to infancy/adolescence/youth/adulthood; "playfully hold together" de-quoted to paraphrase) | Journal full text (10.14506/ca36.2.03); growth-slide image read directly |
| Friedman et al. 2003: 6,438 postings, 75/49/60/59%, moral standing lags | confirmed | Crossref 10.1145/642611.642660; abstract via ResearchGate/Sciweavers |
| Kahn et al. 2006: 80 preschoolers, AIBO vs stuffed dog | confirmed | Crossref 10.1075/is.7.3.13kah; synthesis PDF |
| Melson et al. 2009: 72 children 7–15, AIBO vs live dog, "hybrid" cognition | confirmed (incl. verbatim hybrid quote) | Crossref 10.1016/j.appdev.2008.10.011; synthesis PDF |
| AIBO funerals: 109-robot service; ~700 funerals by 2018 (Knox & Watanabe) | confirmed | White & Katsuno full text; secondary corroboration citing Knox & Watanabe 2018 |
| Paro: 57 cm/2.5 kg, Class-2 fall 2009, sold since 2004; seal-vs-cat bake-off quotes; Canada cries; name learning; day/night; upside-down/eye-close/whisker behaviours; 3 mics, tactile, heater | confirmed | AIST Stories no. 3; Nagoya interview; Wikipedia Paro |
| Robinson et al. 2013: RCT, loneliness down, talked/touched robot more than live dog | confirmed | PubMed 23545466; Crossref record |
| Moyle et al. 2017: 415 residents, 28 facilities, plush control, "only more effective… in encouraging engagement" | confirmed (abstract; finer outcomes not re-verified) | PubMed 28780395 |
| Lu et al. 2021: 13 RCTs/7 pooled, agitation SMD −0.37 (−0.64 to −0.10), 214 participants | confirmed verbatim | Crossref 10.1093/geroni/igab013 abstract |
| Hung et al. 2019 scoping review (29 papers); Sparrow 2002; Sharkey & Sharkey 2021 + Granny (corrected year to 2012, online 2010); Turkle et al. 2006; Bloch & Lemish 1999 (quote de-quoted to paraphrase) | confirmed records; two wording corrections | Crossref for all six DOIs; PhilPapers/Springer summaries |
| Pleo: DEMO Feb 2006, shipments 5 Dec 2007, ~$349, Apr 2009 bankruptcy, PLEO rb Dec 2011; Chung Furby co-creator, three laws verbatim, 37 sensors/14 motors/$10M/4yr; 4 h charge/1 h life; birth/hatchling/juvenile + noises; Fernaeus 6 families 2–10 mo | confirmed | Wikipedia Pleo; Zuckerman 2007 notes; New Atlas 2007; Fernaeus PDF |
| Rosenthal 2013 (n=40, arousal/negative feeling) and 2014 fMRI (limbic similarity, more concern for human); ICA release link live | confirmed (2014 n=14 via releases/secondary) | Crossref both DOIs; EurekAlert 782725 (live); phys.org release |
| Darling et al. 2015 (Hexbug confirmed, high-empathic-concern hesitation, story link) + Pleo workshop threats anecdote | confirmed (corrected Hexbug parenthetical; workshop wording tightened) | Crossref 10.1109/roman.2015.7333675; paper PDF via CORE; Zuckerman 2013 notes |
| Cross et al. 2019: null finding quote verbatim; preregistered take-home Cozmo | confirmed | Crossref/Phil. Trans. B record; lab manuscript PDF |
| Furby: 40M/3 yr, Furbish→English schedule, mic cannot record, NSA ban; Radiolab Barbie ~5 min / hamster-Gerbie 8 s / Furby ~1 min + "didn't want him to be scared" | confirmed | Wikipedia Furby; Radiolab transcript |
| Tamagotchi: meters, 5 stages, ghost/angel, <half-day death, clock pause, ~40M by spring 1998, overproduction + ¥6B loss | confirmed | Wikipedia Tamagotchi |
| Nintendogs 23.96M, no age/death, Iwata Asks approach-style quote | confirmed verbatim | Wikipedia Nintendogs; Iwata Asks interview |
| Cozmo Needs support-page quotes; Anki $200M/$325M/$118M, DDL Dec 2019, AWS servers until 30 Sep 2020, subscriptions floated; Vector $250 / "more fun than function" | confirmed (Pelikan gloss flagged not re-checked) | support.anki.bot; Robot Report; New Atlas review; Crossref 10.1145/3319502.3374814 |
| Lovot tagline + tech page (voice direction, 6 eye layers, blink/pupil, realtime voice, warmth); Imamura 2023 paper + Shiseido link + cortisol finding; Hung 2025 record (themes not re-checked) | confirmed with noted caveats | lovot.life; Europe PMC; Shiseido release; Crossref both DOIs |
| Nicobo: ¥60–65k + ¥1,100/mo, 10,000 sold, 150 owners lottery/own expense, clinic, mood-gating, sleep-talk, wind, discarded functions, bark analogy, May 2023 sale | confirmed (corrected: weight dropped as unverified; price range; "over" removed) | Nippon.com; BabyTech |
| Qoobo: CEATEC Oct 2017, 10M views, 247 %/908 backers, fall 2018, Petit early 2020 ~$80, projection quote, hello wag | confirmed | Amazon listing text; Yukai/Engadget/Digital Trends; qoobo.info; Newsbytes |
| Amagami Ham Ham (Yukai + Liv Heart, spring 2022 crowdfund, Calico/Shiba); Moflin day-1/25/50 + 4M + voice learning; MiRo-E 11 DoF/28 sensors/ear mics + tail mic; Mitchinson & Prescott 2016; Okada STB papers; Keepon quotes verbatim; Smarr behavior model verbatim | confirmed | TechRadar/Yukai; Casio page; miro-e.com; Crossref; CMU Keepon page; PMC6637739 |
| Tombot Jennie: Henson design, 7,000+ pre-orders, CES 2025, FDA aim | confirmed | TWICE |
| Reachy stock: moves.py single-writer/60 Hz code/100 Hz docstring/breathing 5 mm + 0.1 Hz/±15° + 0.5 Hz/∓10°/0.4 s blend/anchor names; libraries 85 moves + 84 ogg / 19 dances; 11,180 + 2,719 downloads; 174 + 26 likes; vendor skills; safety limits; Rogel 30.5 %/65.9 %/67.8 % N=100; 10,000+ shipped | confirmed (corrected: Opus/44.1 kHz/≥1.8.4 softened to unverified; local-loop rate labelled untested) | Fetched moves.py; live HF APIs; vendored skills + AGENTS.md; sibling inventory + craft notes; pollen-robotics.com |
| Images: 19 files on disk, all real images matching extensions; growth-slide labels read from the image; 17 embedded vs 2 reference-only | fixed (status count 18→17; INDEX viewing note rewritten; growth-stage labels corrected) | `file` on all 19; direct image read |

Unverified remainder: Arkin run-away/`ear-position` example (likely journal version); White & Katsuno Japan-split sell-out variant; Pelikan analytic gloss detail; Moyle fine-grained secondary outcomes; Rosenthal-2014 n=14 (via releases); Hung-2025 themes; Imamura fine-grained numbers (24/23, CEO authorship — consistent with records); emotions-library codec/master/SDK-floor specs; Commons photo author/licence strings in INDEX; Muu (already marked); Loona/Eilik vendor claims (already hedged as low/unverified).

Implications rules changed: none. The corrections touch attributions, stage names, one price, one weight (dropped), one audio-spec softening, and image counts — no "Implications for Loopy" rule or deliverable rested on any of them. The Pelikan-backed rule 10 (sad/droop as repair signal) is kept with the gloss caveat now inline.

Overall reliability: usable-with-caveats.
