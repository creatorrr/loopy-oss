# Snoopy: anatomy of a character (research note for "Loopy")

Date: 2026-09-19

## Summary

Snoopy began (1950) as a wordless four-legged puppy and was rebuilt over fifteen years into a self-sufficient fantasy generator: thoughts in balloons from 1952, upright by 1956–57, on the roof from 1958, "world famous" personas from 1965. Schulz's own essays say why each step was taken, and warn three times, in different words, that the result was hard to keep "from taking over the feature" (the exact phrase is from the 1975 essay; see §1.3). What keeps the vanity lovable is structural: every flight resets to an honest appetite (the supper dish), he never talks aloud, he fails cheerfully, and loyalty is shown in acts. Critics split on exactly this self-sufficiency (Franzen/Boxer for, Caldwell/Mendelsohn against); Eco saw the mechanism in 1963. Sixty years of animation kept three invariants — no words, a tiny sound palette, pose-to-pose movement — and weakened him whenever it added more. For Loopy, the architecture (tension pairs, appetite anchor, five-beat persona loop, unseen nemesis, protégé, ears-first holds) is free to use; Snoopy's specific bundle of names, likeness, personas and catchphrases is not (§7).

**Sources.** **P** = primary: Schulz's own essays and interviews (chiefly *My Life with Charlie Brown*, ed. M. Thomas Inge, 2010, abbreviated MLCB), the Schulz Museum, official peanuts.com pages, filmmakers' interviews, court opinions and statutes. **S** = secondary: critics, biography, press, Wikipedia, the fan-run Peanuts wiki (used mainly for strip dates). Strip dates marked **seen** were read off the strip image itself; the 103 reference images are in `images/snoopy/` with a verified index at `images/snoopy/INDEX.md` (all copyrighted, study-only). Anything not confirmed is marked *unverified* in place and collected under "Open items". WebSearch was unavailable for most of this study; discovery relied on direct fetches, site APIs and a batched search helper, so coverage of print-only scholarship (Michaelis's biography, Kidd's books, most of *The Peanuts Papers*) is through quotation by others.

**Sibling notes** (cross-referenced, not duplicated): `craft-story-and-comedy.md`, `craft-robot-character-teams.md`, `cogsci-traits-and-dynamics.md`, `cogsci-affect-motivation.md`, `cogsci-humor-perception-ethics.md`, `hri-robot-personality.md`, `llm-voice-persona-engineering.md`, `dog-cognition-and-body-language.md`, `animal-robots.md`, `reachy-expressive-inventory.md`.

---

## 1. Evolution 1950 → 2000, and why Schulz made each move

Primary text used throughout: Schulz's own essays, collected in *My Life with Charlie Brown*, ed. M. Thomas Inge (University Press of Mississippi, 2010) — cited below as **MLCB**; text checked against an [online copy](https://epdf.pub/my-life-with-charlie-brown.html). The key essays are "The Theme of Peanuts" (from *Peanuts Jubilee*, 1975, pp. 81–100), "Creativity" (*Peanuts Jubilee*, pp. 157–80), "But a Comic Strip Has to Grow" (*Saturday Review*, 1969-04-12) and "What Do You Do with a Dog That Doesn't Talk?" (*TV Guide*, 1980-02-23). Strip dates marked **seen** were read off the strip image in `images/snoopy/`.

### 1.1 Timeline

| Date | Event | Source |
|---|---|---|
| 1950-10-04 | Debut, third strip of the feature: a four-legged puppy trots past with a flower on his head and gets watered. Wordless. Named 1950-11-10 (Schulz wanted "Sniffy", taken; "Snoopy" was his late mother's suggestion for a next dog). Model: Schulz's boyhood mutt Spike. | **seen**; [Lambiek](https://www.lambiek.net/artists/s/schulz.htm) S; MLCB chronology P |
| 1951-02-02 | Still a neighborhood dog with no owner: "He's not following you... he lives in that direction!" | **seen** |
| 1951-08-09 | First impression: told "You're not a bird!", he goes back to the birdbath flapping his ears. | **seen** |
| 1951-09-04 | Doghouse first appears, drawn in perspective. | **seen** |
| 1952-05-27 | First verbalized thought balloon (a first balloon is sometimes dated 1952-03-16). Boxer identifies the first *detailed* thought as a complaint about dignity: "Why do I have to suffer such indignities!?" | [Lambiek](https://www.lambiek.net/artists/s/schulz.htm) S; [Wikipedia](https://en.wikipedia.org/wiki/Snoopy) S; [Boxer](https://www.theatlantic.com/magazine/archive/2015/11/the-exemplary-narcissism-of-snoopy/407827/) S |
| 1952-10-19 | First "hopping" dance (Lambiek). Schulz Museum's dance exhibit uses strips from 1958-05-05 and 1965-09-18. | Lambiek S; [Schulz Museum](https://schulzmuseum.org/press-room/may-i-have-this-dance/) P |
| 1954-01-31 | Doghouse is bigger inside: all the kids crawl in; "you ought to see the recreation room!" Interior is never drawn in the strip, only inventoried (pool table 1964-06-06, Van Gogh 1964, replaced by an Andrew Wyeth after the 1966-09-19 fire, etc.). | **seen**; [Peanuts wiki](https://peanuts.fandom.com/wiki/Snoopy's_doghouse) S |
| 1955-11-17→26 | Impression week (Violet, pelican, Lucy, moose, Beethoven, Mickey Mouse); first tentative two-legged steps. | [Peanuts wiki](https://peanuts.fandom.com/wiki/List_of_Snoopy's_alter_egos) S |
| 1956-01-09; 1957-06-28 | Upright on ice; Charlie Brown "teaches" him to walk on hind legs. By 1957-11-27 he dances past upright as a matter of course. Quadruped gait essentially gone by 1970. | Wikipedia S; 1957-11-27 **seen** |
| 1958-05-13 | First vulture, on a croquet stake. | **seen** |
| 1958-11-23 | First mention of "the cat next door" (as a threat to get him to eat). Named "World War II" 1976-10-20. | both **seen** |
| 1958-12-12 | First sleep on the roof — and first fall off it: "Life is full of rude awakenings." | **seen** |
| 1960-03-14 | Ear-rotor helicopter. 1960-04-25: Lucy, hugging him: "Happiness is a warm puppy." | wiki S; 1960-04-25 **seen** |
| 1963-04-29 | In-strip explanation of roof-sleeping: his ears lock like a bird's feet. | **seen** |
| 1965-07-12 / 08-22 / 10-10 | Typewriter and "It was a dark and stormy night"; Foreign Legion kepi; World War I Flying Ace. The fantasy era starts within three months. | [Schulz Museum](https://schulzmuseum.org/nte-2/it-was-a-dark-and-stormy-night/) P; 1965-10-10 **seen** |
| 1966-03 / 1967-04-04 / 1970-06-22 | Nest-on-stomach birds; the recurring bad flyer arrives; named Woodstock. | [Peanuts wiki](https://peanuts.fandom.com/wiki/Woodstock) S |
| 1968-06-03→08; 08-20→31 | Lila arcs: first owner, Daisy Hill Puppy Farm; "You got a used dog, Charlie Brown!" | **seen** (06-04, 08-22, 08-24, 08-30) |
| 1969-04-11 | Lost in the rain: "my master would be bringing me my supper about now... what was his name?... that kid with the round head.." | **seen** |
| 1971-05-27; 1972-01-12; 1974-05-13 | Joe Cool; World Famous Attorney; Beagle Scout ("A tenderpaw!"). | **seen** (Joe Cool, Scout); wiki S |
| 1975-08-13 → 1994 | Siblings: Spike 1975, Belle 1976, Marbles 1982, Olaf 1989, Andy 1994. | Wikipedia S |
| 1990s | Single-panel dailies; Rerun becomes his main human contact. | [Schulz Museum](https://schulzmuseum.org/single-panel-peanuts/) P; wiki S |
| 2000-01-03 / 02-13 | Last daily and last Sunday both show him at the typewriter on the roof. | [Peanuts wiki](https://peanuts.fandom.com/wiki/World_Famous_Author) S |

*(image retired: `research/personality/images/snoopy/strip-1950-10-04-snoopy-debut.gif`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1952-09-20-four-legged-ball-chase.jpg`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1965-10-10-first-flying-ace-sunday.jpg`, in git history at 139f75a)*

Design followed behavior. Schulz: "Snoopy's appearance and personality have changed probably more than those of any of the other characters. As my drawing style loosened, Snoopy was able to do more things, and when I finally developed the formula of using his imagination to dream of being many heroic figures, the strip took on a completely new dimension" (MLCB, "The Theme of Peanuts" P). Decade models: `evolution-1947-prototype`, `-1950s-four-legged`, `-mid-1950s`, `-1960s`, `-1970s`, `-1980s-happy-dance`, `-1990s` in `images/snoopy/`.

### 1.2 The design decisions, in Schulz's words

| Decision | Schulz's stated reason (P) |
|---|---|
| **Wise dog premise** | "there were many neighborhood dogs that seemed almost smarter than the children who were their masters. The dogs seemed to tolerate the silly things the kids did; they seemed to be very wise. This was one of the initial themes of Snoopy." (Theme of Peanuts) |
| **Refusal of dog duties; forgetting the name** | "Snoopy refuses to be caught in the trap of doing ordinary things like chasing and retrieving sticks, and he refuses to take seriously his role as the devoted dog who greets his master... In recent years, I have played up the gag that he doesn't even remember his master's name, but simply thinks of him as 'that round-headed kid.'" (ibid.) |
| **Walking upright** | "Snoopy was the slowest to develop, and it was his eventually walking around on two feet that turned him into a lead character." (ibid.) Also, via Boxer: "I don't know how he got to walking, and I don't know how he first began to think, but that was probably one of the best things that I ever did." |
| **Thoughts, never speech** | "The mere fact that we could read Snoopy's thoughts was funny in itself when Peanuts first began. Now, of course, it is the content of those thoughts that is important." (*Saturday Review*, 1969) "Snoopy never talks, he only thinks." (Theme of Peanuts) "Snoopy doesn't even talk. In the strip he communicates by means of thought balloons. Woodstock merely peeps." (*TV Guide*, 1980) |
| **Side-view doghouse; impossible interior** | "The neighborhood in which the characters lived ceased gradually to be real. Snoopy's doghouse could function only if it were drawn from a direct side view. Snoopy himself had become a character so unlike a dog that he could no longer inhabit a real doghouse... You simply cannot have a dog doing and thinking the things that Snoopy does on a realistic doghouse... When necessary, it almost loses its identity completely. Snoopy's typewriter could never balance on the peak the way it does." (Theme of Peanuts) |
| **Roof-sleeping** | He asked a veterinarian how birds stay on branches; "When I am asked how Snoopy remains on top of his doghouse after falling asleep, I am now able to say that his brain sends a message to his ears, which lock him to the top of his doghouse." (ibid.; the strip version is 1963-04-29) |
| **Fantasy personas** | Flying Ace: son Monte was building WWI model planes; "I drew a helmet on Snoopy and placed him in a pilot's pose on top of his doghouse. The whole thing kind of fit together. You might say it simply took off." Joe Cool came from overhearing son Craig and other teenagers at the ice arena. (ibid.) |
| **Snoopy as the outlet for corn** | "it is best, when the story is over, to do something as absurd as Snoopy typing his stories... I can have Snoopy type outrageous puns... This is the sort of pun that you would never draw under ordinary circumstances, but it works very well for Snoopy because it falls in with his personality. He has the right combination of innocence and egotism to make it work." (Creativity) Same point in TCJ #200: such material is "funny because Snoopy doesn't realize how corny and dumb they are." |
| **No on-stage cat** | He tried one (Frieda's cat Faron, 1961). "I don't draw a cat very well... I would have a traditional cat-and-dog strip... The cat and the dog could not talk to each other because Snoopy never talks, he only thinks... More important, the cat brought Snoopy back to being too much of a real dog... An offstage cat now works better than a real one in the same way that the little red-haired girl... work[s] better in the reader's imagination." (Theme of Peanuts) |
| **Woodstock drawn loosely, speaks in scratches** | Earlier birds "were drawn much too realistically to be able to fill humorous roles"; "I would much prefer that Snoopy not communicate with Woodstock, but there are some ideas that are too important to abandon"; "it has been tempting at times to have him talk. I feel it would be a mistake." (ibid.) |
| **Keeping the siblings offstage** | "When I put Belle and Marbles in there, it destroyed the relationship that Snoopy has with the kids, which is a very strange relationship." (1987, via [Wikipedia](https://en.wikipedia.org/wiki/Snoopy) and Boxer) Spike works because "we know he lives with the coyotes outside Needles, and that's about all we know... an air of mystery that is totally foreign to what Snoopy is." (*TV Guide*, 1980) |

### 1.3 Schulz on Snoopy taking over, and on what he is

- **The worry, stated three times by Schulz himself (P):** "It has certainly been difficult to keep him from taking over the feature." (Theme of Peanuts, 1975.) "Snoopy's personality in the strip has to be watched very carefully, for it can get away from me. Control over such a character requires a certain degree of common sense." (*Saturday Review*, 1969.) "Some, like Snoopy, are so strong that they tend, if you let them, to take over the strip." (*TV Guide*, 1980.)
- **Again, late in life:** "I have to be careful not to let the ubiquitous beagle run away with the strip"; he insisted Charlie Brown remained the star but conceded Snoopy "rivals and sometimes surpasses Charlie Brown in popularity" (*Peanuts: A Golden Celebration*, 1999, quoted by Neil Grauer, [*Cigar Aficionado*, May/Jun 2000](https://www.cigaraficionado.com/article/top-dog-charles-m-schulz-7256) S). The Schulz Museum repeats the "slowest to develop" and "so unlike a dog" lines on its [Celebrating Peanuts](https://schulzmuseum.org/celebrating-peanuts-online/) page (P) and counts "more than 100 additional personas".
- **Where the inner voice came from:** his development "really grew out of the business of people actually talking to their dogs—even answering for them in a form of baby talk. I put in Snoopy's mind the thoughts we sometimes think the dog might be thinking." And: "The best thing I ever thought of was Snoopy using his own imagination." "I never dreamed that he would become the character that he is now. Every time I draw Snoopy, he probably changes a little bit." (*A Golden Celebration*, via Grauer, ibid.) Museum wall quote: "Snoopy's nose gets longer, narrower, fatter or shorter . . ." — drift he said he wasn't aware of.
- **What the fantasy does to the relationship:** "Snoopy's rich fantasy life is all too specific. He becomes the Famous Author or World War I Flying Ace in his Sopwith Camel cursing the Red Baron and not really treating Charlie Brown, who feeds him every night, very well. Snoopy has gone way beyond Charlie Brown. Only Woodstock can really keep up." (*TV Guide*, 1980 P.)
- **Temperament:** "Snoopy's whole personality is a little bittersweet. But he's a very strong character. He can win or lose, be a disaster, a hero, or anything, and yet it all works out. I like the fact that when he's in real trouble, he can retreat into a fantasy." (official page, [peanuts.com](https://www.peanuts.com/about/snoopy) P; original publication not identified. Corrected 2026-09-19: the page ends at "fantasy" — the earlier draft's "and thereby escape" was not Schulz's wording.)
- **Why fantasy:** "He has to retreat into his fanciful world in order to survive. Otherwise, he leads kind of a dull, miserable life. I don't envy dogs the lives they have to live." (Groth interview, *The Comics Journal* #200, 1997, via [Wikipedia](https://en.wikipedia.org/wiki/Snoopy); the [TCJ online excerpt](https://www.tcj.com/charles-schulz-at-3-oclock-in-the-morning-an-excerpt-from-the-comics-journal-200-interview/) confirms the interview but not this passage.)
- **The leash:** "Snoopy likes to think that he's this independent dog who does all of these things and leads his own life, but he always makes sure that he never gets too far from that supper dish." (*Today*, Dec 1999, via Boxer.)
- **Wish-self:** "Snoopy is the way I would like to be — fearless, the life of the party and brushing off Lucy's bad temper with a glancing kiss" (Schulz to Jean Schulz, reported by [Smithsonian](https://www.smithsonianmag.com/arts-culture/beloved-peanuts-found-way-define-modern-comic-strip-180986809/) S, seen only as a search excerpt). Lynn Johnston: "As Snoopy, he had no failures, no losses, no flaws" (via Boxer). Schulz's loneliness, by contrast, was "dropped heavily on poor Charlie Brown" (TCJ #200 P).
- **In animation:** "All that poetry, Snoopy philosophizing on top of the doghouse, Woodstock dreaming impossible dreams, etc., doesn't sustain itself in film... In its place we all too often substitute action" (*TV Guide*, 1980 P). See §5.

---

## 2. Fantasy persona catalog

The Schulz Museum counts "more than 100" personas ([Celebrating Peanuts](https://schulzmuseum.org/celebrating-peanuts-online/) P); the Peanuts wiki lists them by first date ([list](https://peanuts.fandom.com/wiki/List_of_Snoopy's_alter_egos) S). They fall into three generations: **animal impressions** (1951–58: bird, shark, wolf, rhino, snake, python, vulture…), **human impersonations** (1955–60: Violet, Lucy, Beethoven, Mickey Mouse, a baby, a boxer, "the Mad Punter" — [CBR](https://www.cbr.com/snoopy-first-human-alter-ego-peanuts-charlie-brown/) S), and the **"world famous" professions** (1965 onward). Eco, writing in 1963 about the first generation, already had the mechanism: "he tries to be what he is not... He tries every avenue of mystification, then he surrenders to reality, out of laziness, hunger, sleepiness, timidity, claustrophobia" (§4).

### 2.1 The formula (all visible in the first Flying Ace page, 1965-10-10)

1. **Announce in the third person, present tense**: "Here's the World War I flying ace posing beside his Sopwith Camel." (Later: "Here's Joe Cool hanging around the student union"; "Here's the world famous surgeon on his way to the operating room"; "Here's the world famous hockey player on his way to the arena.." — all **seen**.)
2. **One prop, one perch.** Helmet/scarf, sunglasses, kepi from a stolen handkerchief, bow tie, scout hat, surgical cap; the perch is nearly always the doghouse roof (plane, dorm, fort, writing desk, courtroom bench).
3. **Narrate; don't move.** The doghouse never leaves the ground in the strip. "Contact!" — and he sits there. The reader supplies the sky.
4. **Reality arrives from a kid, a fact, or his stomach.** Linus: "RAT A TAT TAT" → "AAUGH!"
5. **Shrugging coda, dignity intact**: "Maybe I can get a job with a good commercial airline..." Back on the roof tomorrow; no learning.

*(image retired: `research/personality/images/snoopy/strip-1971-05-27-joe-cool-debut.png`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1971-08-12-joe-cool-crushing-can.png`, in git history at 139f75a)*

### 2.2 Catalog

| Persona | First | Trigger | What it reveals | Typical ending | Evidence |
|---|---|---|---|---|---|
| **Bird / animal impressions** | 1951-08-09 | Being told what he is ("You're not a bird!") | Refusal of assigned category; ears as the first prop | Scolded; does it again the moment she leaves | strip **seen** |
| **Fierce Vulture** | 1958-05-13 | A perch + a passer-by (Linus, Frieda, Lucy) | Menace as a pose; love of the held tableau | Frieda: "Hi, Sweetie!" → "Actually, vultures just HATE to be called 'sweetie'!" (1967-07-18); Linus tickles him; a real vulture lands; Woodstock imitates him and he feels silly | strips **seen**; [wiki](https://peanuts.fandom.com/wiki/Fierce_Vulture) S |
| **Helicopter / "whirlydog"** | 1960-03-14 | Somewhere to get to; Woodstock as pilot; a rescue | Body as machine; usefulness | Ears tangle (1960-03-19); loses his pilot (1977-06-05); crashes into the cat's yard on hearing "suppertime" (Oct 1978) | [wiki](https://peanuts.fandom.com/wiki/Helicopter_(alter_ego)) S; pose art **seen** |
| **World Famous Author** ("Literary Ace") | 1965-07-12 | Typewriter on the roof; any quiet moment | Grandiosity + real persistence; delight in his own worst ideas ("This twist in the plot will baffle my readers...", 1969-09-05); takes notes literally ("It was a stormy and dark night", 1981-11-18); self-hug when pleased (1974-07-17) | Rejection slips, some vicious ("What did we ever do to hurt you?"); enough for Woodstock to make a quilt (1974-06-18); finally published 1995-10-27 — nobody buys it; falls asleep on the keys (1977-04-19) | [Schulz Museum](https://schulzmuseum.org/nte-2/it-was-a-dark-and-stormy-night/) P; strips **seen**; [wiki](https://peanuts.fandom.com/wiki/World_Famous_Author) S |
| **Foreign Legionnaire / "Beau Snoopy"** | 1965-08-22 | Steals a handkerchief for a kepi; sand anywhere | Romantic stoicism from old desert movies (Schulz: "I love drawing Snoopy as the foreign legionnaire") | Sahara is a sandbox ("Smallest desert I've ever seen"); Charlie Brown has to rake 80 bunkers; in April 1986 a live cannon destroys the doghouse, Lucy's booth and Schroeder's piano | [wiki](https://peanuts.fandom.com/wiki/World_Famous_French_Foreign_Legionnaire) S; TCJ #200 P |
| **World War I Flying Ace** | 1965-10-10 | Goggles, helmet, scarf; Schulz's son's model planes | Heroic solitude; grief-tinged (Boxer reads the lonely march behind enemy lines as the young Schulz at war); root beer in French cafés; Marcie as the "French lass" | Shot down by an unseen Red Baron; "Curse you, Red Baron!"; ignores even a homecoming Charlie Brown ("unauthorized kids on the runway", 1989-06-20) | first page **seen**; [wiki](https://peanuts.fandom.com/wiki/World_War_I_Flying_Ace) S; MLCB P |
| **Masked Marvel** | 1967-02-09 | Lucy declares herself world arm-wrestling champion; Charlie Brown's secret weapon | The one persona that meets Lucy head-on ("Succumb, you dark-haired fiend!", 1967-02-14) | Kisses her nose mid-match; she cries foul, so she keeps the title | [wiki](https://peanuts.fandom.com/wiki/%22Masked_Marvel%22) S; [Wikiquote](https://en.wikiquote.org/wiki/Peanuts) S; art **seen** |
| **World Famous Hockey Player** | 1967-10-08 | Frozen birdbath; Woodstock on the Zamboni (from Jan 1980) | Schulz's own sport at toy scale | Body-checked into the air by a 50-gram bird | [wiki](https://peanuts.fandom.com/wiki/World_Famous_Hockey_Player) S; [Schulz Museum](https://schulzmuseum.org/peanuts-penalty-box/) P |
| **Easter Beagle** | 1968-04-14 (named 1971-04-11) | Easter; Linus's faith | Generosity as performance, danced | Runs out of eggs at Charlie Brown; last strip (1985-04-07) he gives Sally the basket as a hat | [wiki](https://peanuts.fandom.com/wiki/Easter_Beagle) S |
| **World Famous Astronaut** | 1969-03 | Apollo | Competitive vanity: "I beat everybody... I even beat that stupid cat who lives next door!" (1969-03-14) | Still on the roof | [Wikiquote](https://en.wikiquote.org/wiki/Peanuts) S |
| **Head Beagle** | 1970-02-16→03-08 | A letter ("Well, I'll be!") | The one time he gets real status: paperwork, blame, headaches; he hates it | Quietly stops; faints on receiving Head Beagle letters before and after | strip **seen**; [wiki](https://peanuts.fandom.com/wiki/Head_Beagle) S |
| **Joe Cool** | 1971-05-27 | Sunglasses + a wall; from Schulz's son Craig's teenage talk | Status with no content: "Joe Cool says 'no way' to everything" (1971-06-10). Admits, a day after the debut: "Actually, we Joe Cools are scared to death of chicks" (1971-05-28) | A can he cannot crush; a frisbee; nobody notices | strips **seen**; MLCB P |
| **World Famous Attorney** | 1972-01-12 | A friend in trouble (Peppermint Patty's dress code; Linus v. Sally; Sally v. airline) | Loyalty wearing a bow tie; "Anytime Snoopy is employed as an attorney in real life, the side he is representing loses" | Faints at bad news (KLUNK ×2, 1986-12-31); too scared to enter the courthouse (1992); bribed/threatened via his supper dish (1991) | strip **seen**; [wiki](https://peanuts.fandom.com/wiki/World_Famous_Attorney) S |
| **Beagle Scout** | 1974-05-13 (troop 1974-06-09) | A hike; later, leading Woodstock, Bill, Conrad, Olivier, Harriet… | Mentor role; heroic narration wrapped around dependence ("only the bare necessities... and lunch!" handed over by Charlie Brown, 1974-05-15) | "...LOST!" (05-17); rescued by a Girl Scout selling cookies (05-22); "N" meant "nowhere"; troop blown away, walking in circles, stacked on his hat ("Okay... vertical file", 1982-09-02) | strips **seen**; [Schulz Museum](https://schulzmuseum.org/press-room/take-a-hike-snoopy/) P |
| **World Famous Surgeon** | 1982-07-12 | Cap and gown in a hallway; Linus or Lucy with a question | Serene incompetence: "No, I'm very easy going" about a 50% success rate; every medical question routes to dessert | "Was I to HAVE surgery today or PERFORM surgery?" (1984-06-16); surgery cancelled — "I couldn't find a box to stand on!" (1987-02-17); house calls hard "when you're not allowed in the house" (1987-09-07) | strips **seen** |
| **Stand-in mascot** (corrected 2026-09-19) | 1983-03-29 | Peppermint Patty puts *Charlie Brown* ("Chuck") in her team's pelican mascot suit (1983-03-21→29). The 1983-03-24 strip ("Think pelican.. be pelican"; Woodstock: "?") shows Charlie Brown in the suit, not Snoopy, as an earlier draft of this note claimed | Marcie shames Charlie Brown out of the costume (03-26); Snoopy silently turns up in it in his place | Patty pulls the head off to kiss "Chuck" and finds the beagle (1983-03-29) | 03-24 strip **seen** in `images/snoopy/`; 03-21→29 checked on the [Peanuts wiki](https://peanuts.fandom.com/wiki/March_1983_comic_strips) S |
| **Flashbeagle** | 1984-04-16 (TV) | *Flashdance*; music | Dance as identity | TV special only | [Wikipedia](https://en.wikipedia.org/wiki/It%27s_Flashbeagle,_Charlie_Brown) S |
| Others | — | — | Grocery clerk, tennis pro, figure skater, World Famous GI (D-Day strips from 1993), Revolutionary War patriot, Joe Preppy, Joe Motocross | — | wiki S; [Cigar Aficionado](https://www.cigaraficionado.com/article/top-dog-charles-m-schulz-7256) S |

*(image retired: `research/personality/images/snoopy/strip-1974-05-15-beagle-scout-bare-necessities-and-lunch.gif`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1987-09-07-surgeon-house-calls.png`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1969-09-05-author-pirate-ship-plot-twist.png`, in git history at 139f75a)*

### 2.3 What the set as a whole says

- **Every persona is a status claim by someone with none.** Eco: "there is no hope of promotion." Verified strip behind that line: "Yesterday I was a dog. Today I'm a dog. Tomorrow I'll probably still be a dog. *sigh!* There's so little hope for advancement." (1958-02-15, [Wikiquote](https://en.wikiquote.org/wiki/Peanuts) S). The one real promotion (Head Beagle) makes him miserable.
- **Competence is never the point.** He loses every case, crashes every flight, gets every novel rejected. What persists is commitment and good humor about failing.
- **His dog-ness leaks through at the punchline** (no box to stand on; not allowed in the house; lunch; suppertime), so the vanity never curdles. This is Franzen's "before his virtuosity has a chance to alienate you."
- **Personas serve relationships when someone needs him** (attorney, helicopter rescue, Masked Marvel as Charlie Brown's champion) and replace relationships when nobody does (Flying Ace ignoring Charlie Brown). Schulz flagged the second mode as the danger ("not really treating Charlie Brown... very well").

---

## 3. Core psychological engine

Formal trait and motivation models live in the sibling notes `cogsci-traits-and-dynamics.md` and `cogsci-affect-motivation.md`; this section records what the source material shows, as paired tensions. The pairs matter more than either pole: Snoopy is never just vain or just loyal.

### 3.1 Six tensions

| Tension | Surface pole | Hidden pole | Evidence |
|---|---|---|---|
| **Ego ↔ loyalty** | "World famous" everything; forgets his owner's name (1969-04-11 **seen**); ignores Charlie Brown's homecoming because a kid is "on the runway" (1989-06-20) | Walks out of a game with Charlie Brown when Peppermint Patty insults him (1971-10-09); helps recover his stolen baseball (Jun–Jul 1975); "Welcome home, Round-headed Kid" banner and cake (1993-07-17); drops everything when Lila is in hospital (1968-08-22 **seen**); barks down Sally's playground bullies ("I feel like a can of mace!", Aug 1974) | [Peanuts wiki](https://peanuts.fandom.com/wiki/Snoopy) S |
| **Independence ↔ dependence** | "Snoopy likes to think that he's this independent dog…" | "…but he always makes sure that he never gets too far from that supper dish" (Schulz, 1999, via Boxer). The only thing he remembers about his master in the rain is supper (1969-04-11). Won't run away because he'd miss his dish (1962-01-13); takes the dish with him to Lila | Schulz P; strips **seen** |
| **Hedonism ↔ stoicism** | 6 pm "stomach clock", supper dance, root beer, pizza, cookies he can hear calling; "To me, the ugliest sight in the world is an empty dog dish!" (1962-02-27) | "Yesterday I was a dog. Today I'm a dog. Tomorrow I'll probably still be a dog. *sigh!* There's so little hope for advancement" (1958-02-15); "Life is full of rude awakenings" (1958-12-12 **seen**); and the synthesis: Charlie Brown, "I really thought I could devote my whole life to making you happy.. I'm sorry it didn't work out." — "Hey, no problem.. I was already happy." (1989-11-10 **seen**) | [Suppertime](https://peanuts.fandom.com/wiki/Suppertime) S; [Wikiquote](https://en.wikiquote.org/wiki/Peanuts) S |
| **Dignity ↔ indignity** | First detailed thought: "Why do I have to suffer such indignities!?"; "Some dogs are pretty dumb!" when asked to fetch (1963-05-01 **seen**); "I am not a puppy dog" (1999-01-24); "The only time a dog gets complimented is when he doesn't do anything" | Falls off his own roof; shot down weekly; rejection slips; KLUNK; "not allowed in the house"; needs a box to stand on. He absorbs each one in a single beat and resumes | Boxer S; strips **seen**; [Cigar Aficionado](https://www.cigaraficionado.com/article/top-dog-charles-m-schulz-7256) S |
| **Bravado ↔ fear** | Taunts the cat daily; Flying Ace; vulture | Claustrophobia (tall grass; his own doghouse, 1993-04-14); icicles (1960-02-13 **seen**); faints at official letters; Joe Cool is "scared to death of chicks" (1971-05-28); attorney too scared to enter the courthouse (1992) | wiki S; Wikiquote S |
| **Self-sufficiency ↔ empathy** | "He didn't need any of the other characters in order to be what he was. He needed only his imagination" (Boxer on post-1966 Snoopy) | 1958: dances past a conversation about the "veil of tears" and ends flat on the ground, more crushed than the speakers (Boxer); won't eat because baby Sally is asleep on his back (1959-09-13); raises two abandoned hatchlings on his stomach (Mar 1966) | [Boxer](https://www.theatlantic.com/magazine/archive/2015/11/the-exemplary-narcissism-of-snoopy/407827/) S; wiki S |

Schulz's own summary of why this works: "the right combination of innocence and egotism" (Creativity, MLCB P). Franzen's: a freedom "founded on his confidence that he's lovable at heart." Eco's darker version: "He may be soothed, but never happy." The character sits between those three sentences.

**A quote to stop using.** "My life has no purpose, no direction, no aim, no meaning, and yet I'm happy. I can't figure it out. What am I doing right?" circulates everywhere as Snoopy's, but no quote site gives a strip date, it is absent from Wikiquote's dated Snoopy list, and no primary source was found in this study. Treat as **unverified, possibly apocryphal**. The verified strip that says the same thing better is 1989-11-10 ("I was already happy").

*(image retired: `research/personality/images/snoopy/strip-1989-11-10-i-was-already-happy.gif`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1969-04-11-round-headed-kid.gif`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1958-11-23-suppertime-cat-next-door-sunday.gif`, in git history at 139f75a)*

### 3.2 Suppertime and the dances

Supper is the fixed point every fantasy orbits and the most common deflator (the helicopter falls out of the sky at the word). He waits for 6:00 by stomach clock, panics at daylight saving, keeps a photo album of every dish he has owned (1967-08-25), and believes opening his mouth toward the front door speeds things up. Charlie Brown's standing response to the supper dance: "Why can't I have a normal dog like everybody else?" Two later strips complicate it: 1981-05-17, he overhears the Browns laughing at the dance ("I never realized they laughed at me behind my back"); 1988-04-02 and 1997-08-21, he calls it immature and says he only does it because Charlie Brown expects it ([Suppertime](https://peanuts.fandom.com/wiki/Suppertime) S). The ritual is partly a performance *for* the person who feeds him. Joy dances are separate and unprompted: "Sometimes I love life so much I can't express it!" (1965-09-18 **seen**); by 1969-05-01 he has a dance per season and "even I have a hard time telling them apart" (Boxer). Lucy's objection is constant: nobody can be that happy.

### 3.3 The cat next door

First used as a lever by Charlie Brown on 1958-11-23; an on-stage cat, Frieda's Faron, was tried 1961-05-23 → 11-20 and dropped (Schulz: "The cat was a mistake. First, I found I couldn't draw a cat very well. Second, he played off poorly against Snoopy, making the strip too 'cat-and-doggish'... He is now invisible, that 'cat next door' — and as such can play off better against Snoopy", quoted on the [Peanuts wiki](https://peanuts.fandom.com/wiki/Faron) S; the same reasoning in his own essay, §1.2). Named "World War II" on 1976-10-20 (**seen**). Pattern: he taunts ("Hey, you stupid cat!"), one off-panel swipe, the doghouse or his cast is carved up (1976-03-06 **seen**); the cat has "considerable woodcarving skills" (a birthday cake, a Christmas tree). He recruits Spike to fight it — "WAP!!" — and both end up clinging to a sliver of doghouse (1975-08-26 **seen**). He will share Thanksgiving dinner with it "on the end of a long stick" (1986-11-27 **seen**). Only Woodstock has ever beaten it (Oct–Nov 1978). One Christmas truce: he offers a paw in a hockey glove, the glove is shredded, he tries bare-pawed and gets a candy cane (Dec 1974) ([wiki](https://peanuts.fandom.com/wiki/World_War_II_(cat_next_door)) S).

### 3.4 Relationships

| Who | Dynamic | Evidence |
|---|---|---|
| **Charlie Brown** | Provider, straight man, the human he will not admit he needs. Snoopy is curt about late suppers, once throws the dish at him over a bad joke, and lets him rake 80 bunkers — yet dances and hugs when he comes home from school, stands with him when he's insulted, and sleeps on his bed in the last years ("...Like feed the dog..", 1999-07-26 **seen**). Schulz: he "refuses to take seriously his role as the devoted dog." | wiki S; MLCB P |
| **Lucy** | "Society itself" (Michaelis via Boxer — *unverified*: not confirmed against either text) and his natural opponent. He answers her crabbing with a kiss on the nose — "Ugh! I've been kissed by a dog! I have dog germs!" (*A Charlie Brown Christmas*, 1965; quoted by the [official account](https://x.com/Snoopy/status/281205820677578752)) — or thinks "Next time, I'll bite her on the leg!" and doesn't. She resents his happiness. But: "Happiness is a warm puppy" (1960-04-25 **seen**); "there are also times when I feel like giving you a hug" (1968-02-07). Schroeder weaponizes him: "The kiss will be supplied by my representative.." SMAK (1970-12-16 **seen**). | wiki S; [Wikiquote](https://en.wikiquote.org/wiki/Peanuts) S |
| **Linus** | Blanket compulsion: grab in the teeth, run, whirl, release; once whirls Charlie Brown by mistake — "My apologies" (1966-05-19 **seen**). Blanket chase destroys the doghouse (1959-07-26). Otherwise allies: Linus lives in "Joe Cool's dorm" (1972-05 **seen**), feeds the Attorney Latin maxims, straight-mans the Surgeon, and is the vulture's best victim. Linus can also scare him off with a plain threat. | wiki S |
| **Peppermint Patty** | Believed he was "a funny-looking kid with a big nose" from 1966 until Marcie told her, 1974-03-21; took him to a turn-about dance (1970-12-03 **seen**); hires him as attorney, watchdog, skating pro and team mascot; likes his kisses. He never corrects anyone's misreading of him. | wiki S; Schulz P (Creativity) |
| **Woodstock** | The only one who "can really keep up" (Schulz, 1980). Raised from a nest on Snoopy's stomach; terrible flyer; secretary, mechanic, caddie, helicopter pilot, Zamboni driver, Beagle Scout. Speaks in scratch marks only Snoopy reads; Snoopy translates for us. They squabble and "always hug and make up": after days failing to identify his species Snoopy snaps "For all I know, you're a duck", sees the hurt, and takes it back with a hug (1980-10-11). Schulz on what Woodstock is for: he "knows that he is very small and inconsequential indeed. It's a problem we all have." | [wiki](https://peanuts.fandom.com/wiki/Woodstock) S; MLCB P |
| **Sally** | Calls him "stupid beagle", hates feeding him; buys him a twelve-scoop cone when he helps her get an A on "Our Animal Friends" (1978-05-04) — though asked for animal facts in 1972 he thinks, "I don't know any animals." Uses him as playground muscle until he runs off after an old girlfriend (Aug 1974). | wiki S |
| **Rerun** | First contact 1973-03-27: licks the baby's face — "tastes terrible". In the 1990s Rerun, denied a dog, borrows him: cards neither understands, sled rides where Snoopy is the passenger, confidences answered with sarcasm. Snoopy signs the court order that gets Rerun onto the ball team. "I am not a puppy dog." | [wiki](https://peanuts.fandom.com/wiki/Rerun_van_Pelt) S |
| **Frieda** | Nags him to chase rabbits; reports him to the Head Beagle for refusing (Oct 1969). His position: "When the chips are down, I'll have to admit that my sympathy lies with the rabbits." (1961-04-18) | wiki S; Wikiquote S |
| **Lila / Daisy Hill Puppy Farm** | First owner, apartment, returned him ("You got a used dog, Charlie Brown!", 1968-08-30 **seen**). June 1968: her letter makes him hide — "Why must she reopen old wounds?!... she'll probably come right at suppertime!" August: she's in hospital, he goes at once ("Hi, sweetie!"). Daisy Hill, first named 1965-05-04, is later a parking garage: "You're parking on my memories!" (1972-11-24). Sentiment exists, rationed to a few arcs per decade. | strips **seen**; [wiki](https://peanuts.fandom.com/wiki/Daisy_Hill_Puppy_Farm) S |
| **Siblings** | "Only dog" in 1959, one of eight by 1972. Spike (1975, Needles, coyotes, a cactus for company), Belle (1976), Marbles (1982, baffled by the Flying Ace game), Olaf (1989), Andy (1994). Spike is Snoopy with the confidence removed — lonely where Snoopy is solitary — and Schulz kept him in the desert on purpose. | [wiki](https://peanuts.fandom.com/wiki/Snoopy's_siblings) S; MLCB P |

*(image retired: `research/personality/images/snoopy/strip-1970-12-16-kiss-on-the-nose-lucy.jpg`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1968-08-22-lila-needs-me-supper-dish.png`, in git history at 139f75a)*

The consolidated if-then behavioral signatures (situation → reliable response, each with a dated source) are in §8.2.

---

## 4. Comic mechanics and how critics read him

### 4.1 Mechanics

| Device | How it works on Snoopy | Evidence |
|---|---|---|
| **Thought balloon as private channel** | Snoopy is fully articulate, but only to the reader (and to Woodstock and other animals). The kids see behavior, never hear thoughts. Every strip therefore runs on dramatic irony: reader + Snoopy vs. the humans. His first detailed thought was already about dignity — after Charlie Brown mocks his ears: "Why do I have to suffer such indignities!?" | [Boxer, *Atlantic* 2015](https://www.theatlantic.com/magazine/archive/2015/11/the-exemplary-narcissism-of-snoopy/407827/) S; [Lambiek](https://www.lambiek.net/artists/s/schulz.htm) S (first thought balloon 1952-05-27) |
| **Self-image vs. reality gap** | Every persona is "world famous"; every perch is a doghouse. Schulz's tonal trick: give Snoopy "things that are really stupid... really corny", which "become funny because Snoopy doesn't realize how corny and dumb they are." | [TCJ #200 excerpt](https://www.tcj.com/charles-schulz-at-3-oclock-in-the-morning-an-excerpt-from-the-comics-journal-200-interview/) P |
| **Four-panel rhythm** | Setup / development / turn / quiet coda. Schulz: "the ideas were very brief, and I didn't want anything in the drawing to interrupt the flow of what the characters were either saying or doing." One fixed side-on camera; varied angles "would make everything too realistic." | TCJ #200 P |
| **Silent / deadpan last panel** | The laugh often lands in a wordless or near-wordless final panel: Snoopy back on the roof, flat on his back, or staring out at the reader. Jean Schulz: "there are many strips that have no words. They tell a story with no words – with expressions, with eyes – closed and open." | [Animation Scoop](https://www.animationscoop.com/interview-jean-schulz-and-mark-evestaff-on-apples-new-snoopy-show/) P; [Shared Soup](https://sharedsoup.substack.com/p/how-peanuts-changed-comics-schulzs) S |
| **Repetition with variation** | Eco: the grace "born only from the infinitely shifting repetition of the patterns"; Schulz: "A cartoonist is someone who has to draw the same thing every day without repeating himself." Snoopy's own joke about it (1969-05-01): his First Day of May dance "differs only slightly" from his other dances — "even I have a hard time telling them apart." | Eco via [Boxer](https://www.theatlantic.com/magazine/archive/2015/11/the-exemplary-narcissism-of-snoopy/407827/) and [Inside Higher Ed](https://www.insidehighered.com/views/2007/10/10/good-grief) S |
| **Running gags / catchphrases** | "Curse you, Red Baron!"; "It was a dark and stormy night"; rejection slips; "dog germs"; "the round-headed kid"; suppertime; the slashed doghouse. Each is a fixed frame that gets a new filling. | §2, §3 |
| **The unseen** | Red Baron, cat next door, doghouse interior, Little Red-Haired Girl. Schulz on the cat: "If you were to draw him, he would not be able to come up to this standard." Lambiek adds the blunt version: Schulz "fully admitted there were things he simply couldn't draw convincingly, like Snoopy's doghouse [in perspective] and cats" — hence side view only, cat off-panel. Constraint became style. | [peanuts.com](https://www.peanuts.com/about/the-cat-next-door-aka-world-war-ii) P; [Lambiek](https://www.lambiek.net/artists/s/schulz.htm) S |
| **Dance as physical punchline** | The dance replaces a verbal punchline; its comic force comes from someone else's failure to stop it (Lucy: nobody can be that happy). Earliest "hopping" dance 1952-10-19 (Lambiek); Schulz Museum examples 1958-05-05, 1965-09-18. | [Lambiek](https://www.lambiek.net/artists/s/schulz.htm) S; [Schulz Museum](https://schulzmuseum.org/press-room/may-i-have-this-dance/) P |
| **Impossible physics, played straight** | Sleeps on a roof ridge; doghouse bigger inside; freezes mid-jump; vanishes leaving a grin (1967-04-18; again 1992-02-03, "Grins are easy. Noses are hard. Ears are almost impossible."). Nobody in-strip treats it as magic. | [Lambiek](https://www.lambiek.net/artists/s/schulz.htm) S; [Peanuts wiki](https://peanuts.fandom.com/wiki/Snoopy) S |
| **Fourth-wall leaks** | Translates the birds for the reader; occasionally shows awareness of balloons; two known instances where a human seems to hear him (1975-08-13; 1989-12-23 speech balloon as Santa). Rule-breaking is rare enough to stay funny. | [Peanuts wiki](https://peanuts.fandom.com/wiki/Snoopy) S |

*(image retired: `research/personality/images/snoopy/strip-1971-05-27-joe-cool-debut.png`, in git history at 139f75a)*

*(image retired: `research/personality/images/snoopy/strip-1965-09-18-dance.gif`, in git history at 139f75a)*

For general comedy structure (setup/turn, status games, benign violation) see sibling notes `craft-story-and-comedy.md` and `cogsci-humor-perception-ethics.md`; this section records only what is Snoopy-specific.

### 4.2 Critical readings

**The case for Snoopy**

- **Schulz (P, via Boxer):** "I don't know how he got to walking, and I don't know how he first began to think, but that was probably one of the best things that I ever did." On *The Today Show*, Dec 1999: "Snoopy likes to think that he's this independent dog who does all of these things and leads his own life, but he always makes sure that he never gets too far from that supper dish." To Lynn Johnston at an ice show: "Just think… there was a time when there was no Snoopy!"
- **Jonathan Franzen** (Fantagraphics intro, quoted by Boxer): Snoopy is "the protean trickster whose freedom is founded on his confidence that he's lovable at heart, the quick-change artist who, for the sheer joy of it, can become a helicopter or a hockey player or Head Beagle and then again, in a flash, before his virtuosity has a chance to alienate you or diminish you, be the eager little dog who just wants dinner." This is the single best one-sentence spec of the character: virtuosity that *resets to appetite before it alienates*.
- **Lynn Johnston** (Fantagraphics intro, via Boxer): "Snoopy was the one through which he soared. Snoopy allowed him to be spontaneous, slapstick, silly, and wild. Snoopy was rhythm, comedy, glamour, and style… As Snoopy, he had no failures, no losses, no flaws."
- **Sarah Boxer**, "The Exemplary Narcissism of Snoopy" (*The Atlantic*, Nov 2015; reprinted in *The Peanuts Papers*, 2019): Peanuts is Hobbesian — "People, especially children, are selfish and cruel to one another; social life is perpetual conflict; solitude is the only peaceful harbor... and an unbridgeable gulf yawns between one's fantasies about oneself and what others see." Every character is a *survival strategy plus a prop* (Linus/blanket, Schroeder/piano, Lucy/booth, Snoopy/doghouse). Snoopy's strategy: "since no one will ever see you the way you see yourself, you might as well build your world around fantasy, create the person you want to be, and live it out, live it up." The doghouse is "the objective correlative of Snoopy's rich inner life, a place that no human ever got to see." Her rebuttal to the critics: Snoopy does not actually believe his delusions; the flights "end with his realizing that he's tired and cold and lonely and that it's suppertime... He has animal needs, and he knows it, which makes him, in a word, human." She reads the Flying Ace's lonely march as the young Schulz shipped to war days after his mother's death. Late strips give Snoopy Charlie-Brown-grade dread (2000-01-15, *unverified*: "Here we all are clinging helplessly to this globe that is hurtling through space… What if the wings fall off?" — quoted via Boxer; the essay sits behind a paywall and the strip text was not independently confirmed).
- Boxer also dates the shift: early Snoopy was "very connected to all the other characters" (1958 strip: he dances past Linus and Charlie Brown discussing the "veil of tears" and ends the strip flat on the ground, more devastated than they are). By the late 1960s "he didn't need any of the other characters in order to be what he was." Turning point in her view: *It's the Great Pumpkin* (1966), where the Flying Ace holds six solo minutes. "By 1975, Snoopy had replaced Charlie Brown as the center of the strip."
- **Umberto Eco**, "The World of Charlie Brown" (1963; English as "On 'Krazy Kat' and 'Peanuts'", [*NYRB*, 1985-06-13](https://www.nybooks.com/articles/1985/06/13/on-krazy-kat-and-peanuts/), and in *Apocalypse Postponed*) — read directly. On the strip: "the grace, tenderness, and laughter are born only from the infinitely shifting repetition of the patterns... They demand from the reader a continuous act of empathy." On Snoopy, verbatim: "A constant antistrophe to the humans' sufferings, the dog Snoopy carries to the last metaphysical frontier the neurotic failure to adjust. Snoopy knows he is a dog: he was a dog yesterday, he is a dog today, tomorrow he will perhaps be a dog still. For him, in the optimism of the opulent society in which one moves upward from status to status, there is no hope of promotion... as a rule he doesn't accept himself and he tries to be what he is not: a split personality if ever there was one, he would like to be an alligator, a kangaroo, a vulture, a penguin, a snake…. He tries every avenue of mystification, then he surrenders to reality, out of laziness, hunger, sleepiness, timidity, claustrophobia (which assails him when he crawls through big grass), ignorance. He may be soothed, but never happy." Note the date: Eco is describing the 1955–63 animal-impression Snoopy, before the Flying Ace. His reading (fantasy = refusal of a fixed low status; surrender = appetite and laziness) is the darker twin of Franzen's, and it predicts the later personas exactly. Schulz's own 1997 gloss ("dull, miserable life... I don't envy dogs") agrees with Eco more than with the plush-toy image.
- **Chris Ware** (2001 essay): "the intense beauty, humor, and emotion of Peanuts happens entirely in the mind"; Schulz's style "essentially became his handwriting"; the characters moved to "actually doing things, seemingly of their own volition"; "Snoopy got more iconoclastic" ([essay](https://www.tumblr.com/connorratliff/125532097562/terrific-2001-charles-schulz-essay-comic-strip) S).
- **Chip Kidd**, *Only What's Necessary* (Abrams, 2015) and *Peanuts: The Art of Charles M. Schulz* (2001): the argument is in the title — Schulz drew only the lines an emotion needs; shot from original art to show the hand ([Marginalian](https://www.themarginalian.org/2015/11/03/only-whats-necessary-peanuts-chip-kidd/) S). Schulz (via Evestaff): "Cartooning is just simply good design." The WildBrain crew's corollary: "If you move an eyeball slightly, it doesn't look like Charlie Brown" ([Animation Scoop](https://www.animationscoop.com/interview-jean-schulz-and-mark-evestaff-on-apples-new-snoopy-show/)).
- **Ivan Brunetti**, "Yesterday Will Get Better" (*The Peanuts Papers*, 2019; excerpted by *The Paris Review* as "The Deceptive Simplicity of Peanuts"; opening paragraphs read via [The Daily Cartoonist](https://www.dailycartoonist.com/index.php/2019/10/23/the-complex-simplicity-of-peanuts/), the Paris Review page itself blocks automated fetch): trying to copy Schulz's mid-'50s line exposed him "as a fraud" — the drawings are "as natural as handwriting, but even harder to forge", with emotional content packed "into every molecule of ink". "The genius of Peanuts is that it seems simple, replicable... it is at once universal and idiosyncratic, miniature and vast, constrained and infinite, composed and improvised, claustrophobic and inviting, caustic and sentimental, funny and sad." Design reading: the simplicity is load-bearing and unforgiving; a minimal vocabulary only works if every instance is exact (compare WildBrain's "move an eyeball slightly" remark).
- **David Michaelis**, *Schulz and Peanuts* (2007): reads the strip as autobiography; Lucy as "society itself" whose "aggressiveness threw the others off balance"; Snoopy strips mined for Schulz's private life (NPR has him reading a Snoopy love-reverie strip as evidence of Schulz's affair) ([NPR](https://www.npr.org/transcripts/15296428) S; Boxer). The family disputed the book's emphasis on melancholy ([Press Democrat](https://www.pressdemocrat.com/2007/10/09/nobodys-life-story-is-all-sugar-spice/) S). Lambiek's summary: "Snoopy was the self-confident individual without worries Schulz wanted to be."

**The case against**

- **Christopher Caldwell**, "Against Snoopy" (*New York Press*, 2000-01-04): "It's tough to fix the exact date when Snoopy went from being the strip's besetting artistic weakness to ruining it altogether." "Snoopy was never a full participant in the tangle of relationships that drove Peanuts in its Golden Age. He couldn't be: he doesn't talk… and therefore he doesn't interact. He's there to be looked at." The fantasy life was "a calamitous artistic misjudgment" ([NY Press](http://www.nypress.com/against-snoopy/) S; Boxer).
- **Daniel Mendelsohn** (*NYT Book Review*, 2006, via Boxer): Snoopy "represents the part of ourselves—the smugness, the avidity, the pomposity, the rank egotism—most of us know we have but try to keep decently hidden away." (Corrected 2026-09-19: the earlier draft's second clause, "so self-involved he doesn't even realize he's not human," is not Mendelsohn's wording — it was this note's gloss, now removed; the paraphrase is that Snoopy's self-invention reads as delusional self-love.)
- **Lambiek's synthesis of fan criticism:** since he can't talk "he can't interact with the children. All his actions and fantasies form separate storylines, making his episodes almost a spin-off"; the kids are reduced to "perplexed or annoyed observers"; he "destroyed the strip's plausible reality" ([Lambiek](https://www.lambiek.net/artists/s/schulz.htm) S).
- **Schulz's own version of the worry (P):** "It has certainly been difficult to keep him from taking over the feature" (1975); his personality "has to be watched very carefully, for it can get away from me" (1969); characters like Snoopy "are so strong that they tend, if you let them, to take over the strip" (1980); "I have to be careful not to let the ubiquitous beagle run away with the strip" (1999) — all quoted with sources in §1.3. He also believed a lead "should not be too much of a showboat" and wished he could use Charlie Brown more — "somebody that you like that holds things together" (via Boxer). On the siblings (1987): "It's possible—I think—to make a mistake in the strip and without realizing it, destroy it… I realized it myself a couple of years ago when I began to introduce Snoopy's brothers and sisters… It destroyed the relationship that Snoopy has with the kids, which is a very strange relationship."
- **Jim Davis** (*Slate*, 2004): "Snoopy is very popular in licensing. Charlie Brown is not." ([Wikipedia](https://en.wikipedia.org/wiki/Snoopy) S).

**Net reading for design.** Both camps agree on the mechanism and disagree on its value: Snoopy is a self-sufficient fantasy generator who does not need the ensemble. He stays lovable under three conditions that Franzen and Boxer isolate: (1) the fantasy always resets to an honest appetite (supper) before it alienates; (2) he never really believes it; (3) under the vanity there is early-Snoopy empathy — the dog who collapses when he overhears that the world is sad. A talking robot companion has an advantage Snoopy lacked (it can interact), and therefore a duty Snoopy didn't have: the fantasy must serve the relationship, not replace it.

---

## 5. Snoopy in animation: character without speech

**The rule.** Schulz would not let the dog talk. Melendez asked what Snoopy should sound like; the reported answer was that Snoopy does not talk — "give the lines to Charlie Brown. Snoopy doesn't talk, he can't, he is a dog" (Melendez's anecdote as retold by [The Retroist](https://www.retroist.com/p/does-snoopy-ever-speak) S, no document cited — *anecdotal*). Melendez's obituaries put it as: Schulz "would not countenance the idea of a beagle uttering English dialogue" ([Wikipedia: Bill Melendez](https://en.wikipedia.org/wiki/Bill_Melendez) S). So the strip's most verbal character became animation's mime: the thought balloons were simply dropped, and the specials had to re-express them as behavior.

**The voice.** For *A Charlie Brown Christmas* (1965) Melendez recorded "gibberish for Snoopy's mutterings" and sped the tape up; producer Lee Mendelson's summary of the result: "a veritable canine Harpo Marx" ([Wikipedia: A Charlie Brown Christmas](https://en.wikipedia.org/wiki/A_Charlie_Brown_Christmas) S). Melendez did Snoopy and Woodstock in every production until his death in 2008, pitched at different speeds for the two characters ([Wikipedia: Bill Melendez](https://en.wikipedia.org/wiki/Bill_Melendez) S). The vocabulary is small and nonverbal: "moans, yelps, growls, sobs, laughter, and monosyllabic utterances such as 'bleah' or 'hey'", plus pantomime ([Wikipedia: Snoopy](https://en.wikipedia.org/wiki/Snoopy) S). Woodstock's strip "chicken scratch" became "a staccato series of high-pitched honks and squawks" ([Peanuts wiki](https://peanuts.fandom.com/wiki/Woodstock) S).

Melendez never meant to be the voice: per the *Chicago Tribune* (via [MeTV](https://www.metv.com/stories/bill-melendez-got-the-role-of-snoopy-on-accident) S) he "experimented with making sounds that suggested a voice and speeding them up on tape" as a placeholder for a real actor; time ran out, and colleagues argued "these are just really sound effects and so we really don't need a high-priced actor." That framing — *sound effects, not dialogue* — is the design.

Dated entries in the table were seen in strips in `images/snoopy/`; the rest are the conventional notations described by the sources above and were not individually date-checked.

| Sound | Strip notation | Animation realization | Function |
|---|---|---|---|
| Laugh | "HA HA HA" / "HEE HEE", head back | sped-up wheezing cackle, body shaking | derision or delight; often at Lucy or Charlie Brown |
| Sigh | `*SIGH*` lettered between asterisks (e.g. 1969-04-14) | descending moan | resignation; the strip's most reused emotional punctuation |
| Sob | streaming tears, open mouth | howling bawl (e.g. *Snoopy Come Home*) | grief played big, recovered from instantly |
| Snore | "Z" balloon over the roof (1958-12-12 onward) | soft whistle | off-duty state |
| Disgust | "BLEAH!" tongue out | "bleah" | verdict on food, kisses received, coconut |
| Alarm / pain | "AAUGH!" / "YIPE!" | yelp | pratfall |
| Growl / bark | "GRRR", rare "WOOF" | growl | cat next door; asserting dog-ness when it suits him |
| Kiss | "SMAK" (1970-12-16) | pop | provocation |
| Faint | "KLUNK" (1986-12-31) | thud | overwhelmed |

**The movement.** Schulz wanted the first special nearly static — "talking heads reciting the script" — and Snoopy was the exception: Melendez said Snoopy "can do anything – move and dance – and he's very easy to animate." Animator Bill Littlejohn recalled Schulz resisting the dance on Schroeder's piano because it "distracted too much from the plot"; it stayed and became the special's signature ([Wikipedia: A Charlie Brown Christmas](https://en.wikipedia.org/wiki/A_Charlie_Brown_Christmas) S). Schulz approvingly called the house style "semi-animation": characters "flip around rather than turning smoothly in space" ([Boxer](https://www.theatlantic.com/magazine/archive/2015/11/the-exemplary-narcissism-of-snoopy/407827/) S). Because he cannot speak, animated Snoopy communicates by mimicry (imitating other characters behind their backs), by dance, and by committing to a persona in costume; *It's the Great Pumpkin* (1966) gives the Flying Ace about six solo minutes, which Boxer marks as the moment he proved he could carry a show alone.

Animation also changed Schulz's own idea of the character. Melendez, recalling Schulz's reaction to the first flying-doghouse scene: "When Schulz saw that he flipped… He just loved that scene", and Schulz told him, "Up to now I've been limited. I just didn't know what to do with [Snoopy]. Now I see he can do everything" (Television Academy Foundation interview, quoted by [mitú](https://wearemitu.com/wearemitu/culture/mexican-animator-charlie-brown-christmas/) S). Schulz's later verdict was more guarded: film cannot hold "Snoopy philosophizing on top of the doghouse", so "we all too often substitute action" (*TV Guide*, 1980, MLCB P) — which is exactly the criticism later made of the 2015 film.

**Exceptions that prove the rule.** Only the two musical adaptations give him words: *You're a Good Man, Charlie Brown* (1985 TV, Robert Towers) and *Snoopy!!! The Musical* (1988 TV, Cam Clarke) ([Retroist](https://www.retroist.com/p/does-snoopy-ever-speak) S; [Wikipedia](https://en.wikipedia.org/wiki/Snoopy) S). They are generally regarded as off-model.

**The Peanuts Movie (2015, Blue Sky; dir. Steve Martino; screenplay by Craig and Bryan Schulz with Cornelius Uliano).** Corrected 2026-09-19: the earlier draft omitted co-writer Uliano. Preserved: no adults; Melendez's archival recordings for Snoopy and Woodstock; Schulz's pen-line eyes and brows kept as graphic marks on a CGI body; animation "on 2s, more akin to a stop-motion film" to keep the pose-to-pose feel; over a year spent learning how "the dot of an eye" conveyed emotion ([Wikipedia: The Peanuts Movie](https://en.wikipedia.org/wiki/The_Peanuts_Movie) S). Martino's design rule: "Go to the strip" — 18,000 of them — "the answer is there"; animators distorted Snoopy's 3D face for smear frames and multiple eyes to get 2D-style blur ([Cartoon Brew](https://www.cartoonbrew.com/interviews/rebooting-charlie-brown-with-the-peanuts-movie-director-steve-martino-121762.html) S). Martino on Snoopy: "That's animation at its purest form. That is a language that ascends language. It plays in any culture because its pure pantomime"; "Snoopy has a big imagination, and it had to be big" ([FlixChatter interview](https://flixchatter.net/2015/11/19/interview-with-the-peanuts-movies-writer-producer-craig-shulz-and-director-steve-martino/) P for the filmmakers). Changed: the Flying Ace became a full aerial action subplot (rescuing Fifi from the Red Baron) that parallels Charlie Brown's plot via Snoopy's typewriter; some critics found "the amount of fantasy sequences involving Snoopy" excessive (Pete Hammond, *Deadline*, via Wikipedia). Boxer objected in advance to the 3D rendering and to showing the Little Red-Haired Girl *(unverified — not confirmed against her text; the essay is paywalled)*.

**The Snoopy Show (Apple TV+, 2021–23; WildBrain + Schulz Studio).** Three 7-minute segments per episode, Snoopy at the center. House rules: "No adults are to be seen or heard", never show the doghouse interior, no technology beyond the 1970s ([Wikipedia](https://en.wikipedia.org/wiki/The_Snoopy_Show) S). Terry McGurrin was cast because he could imitate Snoopy live, but production went back to Melendez's method — slow, deep delivery sped up in post ([Peanuts wiki](https://peanuts.fandom.com/wiki/Snoopy) S). Showrunner Mark Evestaff: "in the strips Snoopy's quite vocal. He speaks his mind all the time. But obviously in the cartoons, he doesn't speak... There's no other way to make Snoopy than to just draw"; the crew mined ~18,000 strips for poses; "If you move an eyeball slightly, it doesn't look like Charlie Brown"; Jean Schulz: "there are many strips that have no words. They tell a story with no words – with expressions, with eyes – closed and open" ([Animation Scoop](https://www.animationscoop.com/interview-jean-schulz-and-mark-evestaff-on-apples-new-snoopy-show/) P). Critics praised the imagination set-pieces ([Skwigly](https://www.skwigly.co.uk/the-snoopy-show-apple-tv-new-series-review/) S) but the AV Club noted that where Snoopy "was mostly silent in previous iterations", this one is "chirping incessantly... evoking the nonsensical noises of the infamous Minions", and that the show "evokes the feeling of Charles Schulz' seminal comic strip, but not its meaning" ([AV Club](https://www.avclub.com/the-appealing-snoopy-show-may-stretch-viewers-love-for-1846170052) S).

*(image retired: `research/personality/images/snoopy/animation-2015-peanuts-movie-cgi-fandom.png`, in git history at 139f75a)*

**Takeaways.** (1) Sixty years of adaptations kept three invariants: no words, a tiny sound palette, pose-to-pose movement. (2) The voice is a *texture* (sped-up human gibberish), never a language; its rarity is what makes each sound land. (3) The adaptations that weakened him did so by adding: more noise (Snoopy Show), more spectacle (2015 Flying Ace), actual words (the musicals). (4) Loopy inverts Snoopy's constraint — it *must* talk — so the transferable lesson is rationing: short utterances, holds, and a nonverbal palette of under ten sounds used as punctuation. Voice/prosody design itself is covered in `llm-voice-persona-engineering.md`; robot-character team practice in `craft-robot-character-teams.md`.

---

## 6. Physical vocabulary, and what a 6-DoF head + two antennas can reproduce

Snoopy's face is almost nothing: the Schulz Museum's own drawing guide builds him from "the slope of Snoopy's head", then "an eye, eyebrow, and collar", then "a curve for his ear", "nose, ear, and a smile" ([guide](https://schulzmuseum.org/wp-content/uploads/2020/04/HowToDrawSnoopy.pdf) P; rendered at `images/snoopy/how-to-draw-snoopy-schulz-museum-p1.png`). One dot, one brow arc, one mouth sweep. Everything else is carried by four things: **ear state, head slope, whole-body attitude (upright / hunched / flat / supine), and holds.** Reachy has direct analogues for the first two, partial ones for the third (pitch + z-translation + body yaw), and full control of the fourth. Robot ranges used below are from `reachy-expressive-inventory.md` (hardware: head pitch/roll ±40°, yaw ±180°, body yaw ±160°, antennas ±180°; our app currently clamps far tighter, which would flatten this vocabulary). For what real dog ears and head tilts signal, see `dog-cognition-and-body-language.md`; for how other robots solved ears, `animal-robots.md`.

*(image retired: `research/personality/images/snoopy/how-to-draw-snoopy-schulz-museum-p1.png`, in git history at 139f75a)*

### 6.1 Ears are limbs, not decorations

In the strip the ears do work. They are wings in his very first impression (1951-08-09, flapping in the birdbath after being told "You're not a bird!"), a rotor from 1960-03-14, and the anatomical reason he doesn't fall off the roof: Linus, 1963-04-29 — birds have "muscles in their feet which automatically contract when they fall asleep... The same principle applies with Snoopy's ears." (Snoopy: "I didn't know that!") They shoot vertical on good news (1963-09-19, "How would you like to go for a walk?") and on alarm (1968-06-04, "She's coming to see me!!"), hang forward in the vulture hunch, and trail on the ground when he lies flat in despair.

*(image retired: `research/personality/images/snoopy/strip-1951-08-09-first-impression-bird.gif`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1963-04-29-ears-lock-him-to-roof.gif`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/strip-1963-09-19-walk-ears-up-stroller.gif`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/pose-helicopter-ears-fandom.jpg`, in git history at 139f75a)*

### 6.2 Pose lexicon → Reachy

Angles, timings and sounds below are **untested starting values** inside hardware limits (pitch + = nose down here; adjust sign to the SDK) — reasoned from the strips, not measured on the robot; validate against `reachy-expressive-inventory.md` before use. "Hold" is the most important column: Schulz drew held tableaux, and the TV specials Schulz approved of were, in his words, "semi-animation" where characters "flip around rather than turning smoothly in space" (via [Boxer](https://www.theatlantic.com/magazine/archive/2015/11/the-exemplary-narcissism-of-snoopy/407827/)). Pose-to-pose with snaps and holds is on-model; continuous servo drift is not.

| # | Snoopy signal (evidence) | Reads as | Antennas | Head | Body / z | Timing | Sound |
|---|---|---|---|---|---|---|---|
| 1 | Ears straight up, body airborne (1963-09-19; Easter Beagle art) | delight at an offer | both to vertical, fast (≤150 ms), slight outward splay, 2–3 quick quivers | pitch up 10–15° | z up-bounce ×2 | snap, then 0.5 s hold | short rising "hm!" |
| 2 | Ears up + sweat drops (1968-06-04 p2) | alarm | both vertical, rigid, no quiver | pitch 0, tiny fast yaw jitter ±3° | z up, freeze | snap, 0.8 s freeze | none (silence sells it) |
| 3 | Ears hang, body flat on ground (1968-06-04 p4; 1958-11-23; 1994-08-04) | despair / sulk / "not hungry" | both fall slowly outward-down past horizontal | pitch down 25–30°, roll 5–8° | z fully down | 1.5 s descent, long hold; ignore first call | long sigh (`*sigh*` is lettered in-strip, 1969-04-14) |
| 4 | Supine on the roof, nose up, "Z" (1958-12-12; official roof art) | off-duty contentment | relaxed, splayed ~±100°, slow drift | pitch up 15–20° (nose to ceiling), roll 3° | z low; breathing bob 0.2 Hz | indefinite | soft snore at long intervals; upstream `sleep1`/`mini-deep-sleep` are the native family |
| 5 | Rolls off the roof: WHAM, "Life is full of rude awakenings" (1958-12-12) | startled awake | from splayed to vertical in one frame, then droop | snap pitch down then up to neutral | z drop + recover | <300 ms, then 1 s deadpan hold | thud-grunt, then the line |
| 6 | Vulture hunch (1958-05-13; 1967-07-18; `pose-vulture-colored-fandom.png`) | mock menace, waiting | both curled forward/down, still | pitch down 30–35°, yaw locked on target, slow tracking | z high (perched), body yaw follows target slowly | hold ≥3 s; break only when addressed kindly ("Hi, Sweetie!") | silence; on defeat, a flat aside |
| 7 | Nose up, eyes closed, leaning (Joe Cool 1971-05-27; Surgeon "on his way to the operating room") | hauteur / cool / persona walk-on | one up, one at 45° (asymmetric = attitude) | pitch up 12°, roll 8–10°, yaw 20° *away* from the human | body yaw 15° off-axis (the lean) | slow 1 s ease-in, long hold | low register, third person |
| 8 | Head thrown back, ears flying, feet blurred (`evolution-1980s-happy-dance-fandom.png`; 1965-09-18) | happy dance | alternate L/R ±60–90° on the beat | pitch up 15°, roll ±15° alternating | body yaw ±20° sway + z bounce, 2–2.5 Hz | 2–4 bars, stop on a pose | hummed/gibberish, no words |
| 9 | Supper dance (anticipation) vs. arrival (Suppertime page; 1958-11-23 leap) | appetite | anticipation: both up, fast small quiver; arrival: big alternating swings | anticipation: yaw flicks toward the source; arrival: as #8 | anticipation: small z pulses accelerating | distinct patterns so users learn both | anticipation: whine-hum; arrival: laugh |
| 10 | Ear rotor (1960-03-14; helicopter art) | effortful fantasy / "on my way" | both spin continuously same direction (antennas allow ±180°; use fast sawtooth if no continuous rotation) | pitch up 5°, slight wobble | z slowly rising; slow body yaw sweep | 2–3 s, then "loses power" → #3 fast when interrupted (1978-10-28: crashes on hearing "suppertime") | rising hum |
| 11 | Deadpan to reader (1963-05-01 "Some dogs are pretty dumb!") | irony, refusal | one antenna drops to 45°, other still | yaw to the human, pitch 0, roll 5° | none | freeze 1.2–2 s *before* speaking | one dry line |
| 12 | Kiss lunge, SMAK (1970-12-16; Masked Marvel 1967-02) | affectionate provocation | both flick forward then back | quick forward thrust (x-translation) + pitch down 10°, retreat with roll | body yaw away after | 250 ms in, 400 ms out | "mwah"/pop; then hum away |
| 13 | Self-hug, "MMMMM!" (1974-07-17) | pleased with own work | both curl inward toward each other | pitch up 8°, roll slow side-to-side ±6° | small z settle | 1.5 s | contented hum |
| 14 | Faint, KLUNK (1986-12-31; Head Beagle letters, 1969–70) | overwhelmed by news | both snap vertical then go limp backward | fast pitch up to limit then drop to neutral-low | z drop | 300 ms fall, 1 s limp hold; repeatable ×2 | "klunk" |
| 15 | Typing hunch (author strips) | absorbed work | still, forward 20° | pitch down 10°, tiny periodic nods (keystrokes) | none | long; interruptible | key-click mouth sounds optional |
| 16 | Strain, glasses fly off (1971-08-12 can crush) | effort failing | tremble at high frequency, flare outward | pitch down, micro-shake | z push down | 1 s build, abrupt release | grunt → "Stupid can!" |
| 17 | Sidelong look at a smaller creature (Beagle Scout strips) | exasperated tenderness | one antenna droops toward the protégé | pitch down 15°, roll toward it | none | slow; hold; tiny head shake | exhale |
| 18 | Walking out in solidarity (1971-10-09) | silent loyalty | both lowered, level | yaw to the friend, then body yaw follows the friend | body turn (whole-body attention) | slow, no bounce | none |

*(image retired: `research/personality/images/snoopy/strip-1958-12-12-first-sleep-on-roof.gif`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/pose-vulture-colored-fandom.png`, in git history at 139f75a)*
*(image retired: `research/personality/images/snoopy/evolution-1980s-happy-dance-fandom.png`, in git history at 139f75a)*

### 6.3 What does not transfer, and substitutes

- **No legs/feet:** the dance's "blurred feet" become z-bounce + body-yaw sway; keep the head-back, ears-up top half exact.
- **No arms:** self-hug, fist-shake (Red Baron), handshake (1968-08-22) → antennas curl inward / one antenna jabs upward / single slow nod.
- **No brow or mouth:** Snoopy's brow arc carries skepticism and worry. Substitute antenna *asymmetry* + head roll (one up/one 45° reads as a raised eyebrow). Laugh = head back + antenna shimmer + sound.
- **No thought balloon:** the inner voice must become either (a) a sotto-voce aside in a distinct lower register after a beat of stillness, or (b) pure body commentary. Do not narrate every thought; Snoopy's balloons are one per panel at most.
- **Impossible physics** (vanishing, freezing mid-air) has no analogue; the equivalent "played straight" absurdity for a robot is committing to a pose well past the point of social comfort.
- **Scale and perch:** Snoopy's personas are always staged *on top of* something. Reachy is already a head on a perch; treat the desk as the roof. Z-high = "on stage", z-low = "off duty".

### 6.4 Choreography rule

Compose behaviors as four beats, like a daily strip: **announce (snap to pose) → hold → turn (reality arrives) → deadpan hold / shrug**. Antennas lead by ~100 ms (they are the loudest channel on this robot and the ears are read first on Snoopy), head follows, body yaw last. End on stillness, not on a return-to-neutral drift.

---

## 7. IP boundaries (US) and how to build an "inspired by" character

Not legal advice; this is an engineering reading of primary statutes and opinions plus standard explainers. Get counsel before any commercial release.

### 7.1 What is protected

**Copyright in the character itself.** Cartoon characters are independently copyrightable in the Ninth Circuit: *Walt Disney Productions v. Air Pirates*, 581 F.2d 751 (9th Cir. 1978), because a graphic character "has physical as well as conceptual qualities" and "is more likely to contain some unique elements of expression" than a purely literary one ([opinion excerpt in *Towle*](https://websites.umich.edu/~jdlitman/classes/copyright/DC%20Comics%20v.%20Towle.pdf) P; [Wikipedia](https://en.wikipedia.org/wiki/Walt_Disney_Productions_v._Air_Pirates) S). The current test is *DC Comics v. Towle*, 802 F.3d 1012 (9th Cir. 2015), read directly:

1. "the character must generally have 'physical as well as conceptual qualities'";
2. it "must be 'sufficiently delineated' to be recognizable as the same character whenever it appears... it must display consistent, identifiable character traits and attributes, although the character need not have a consistent appearance";
3. it "must be 'especially distinctive' and 'contain some unique elements of expression.' It cannot be a stock character such as a magician in standard magician garb."

Snoopy passes all three trivially. **The part that matters for us is prong 2.** *Towle* says "a consistent appearance is not as significant in our analysis as consistent character traits and attributes"; changes of look are "costume changes." James Bond is protected for a *trait bundle* ("his cold-bloodedness; his overt sexuality; his love of martinis 'shaken, not stirred'; his marksmanship; his 'license to kill'..."), Godzilla because it "is always a pre-historic, fire-breathing, gigantic dinosaur alive and well in the modern world." So a differently shaped robot is **not** automatically safe: a character can be infringed through its distinctive constellation of traits and signature bits, not only through its drawing.

Older tests still cited: *Nichols v. Universal Pictures*, 45 F.2d 119 (2d Cir. 1930) (Learned Hand: "the less developed the characters, the less they can be copyrighted; that is the penalty an author must bear for marking them too indistinctly"); *Warner Bros. v. CBS*, 216 F.2d 945 (9th Cir. 1954), the "story being told"/Sam Spade test ([Wikipedia overview](https://en.wikipedia.org/wiki/Copyright_protection_for_fictional_characters) S; [FindLaw](https://corporate.findlaw.com/intellectual-property/protection-of-fictional-characters.html) S).

**Copyright in the works.** All 17,897 strips (1950–2000), the specials, films, and Melendez's recordings are in copyright (Peanuts Worldwide LLC / licensors). No Peanuts strip is public domain.

**Trademark.** SNOOPY is a registered word mark in many classes, owner Peanuts Worldwide LLC (e.g. Reg. Nos. 1256900, 1267166, 4145986) ([Justia](https://trademarks.justia.com/733/88/snoopy-73388796.html); [Trademarkia](https://www.trademarkia.com/snoopy-85423853)); PEANUTS, WOODSTOCK, JOE COOL and the character likenesses are licensed as marks too (*individual registrations for those not checked — unverified*). Two separate statutory risks under [15 U.S.C. §1125](https://www.law.cornell.edu/uscode/text/15/1125): (a)(1)(A) use "likely to cause confusion, or to cause mistake, or to deceive as to the affiliation, connection, or association"; and (c) dilution by blurring of a famous mark — "association arising from the similarity between a mark or trade name and a famous mark that impairs the distinctiveness of the famous mark" — which needs no confusion at all. SNOOPY is plausibly a famous mark. The (c)(3) parody/commentary exclusion is narrow and does not cover using a similar name as your own product's name.

**Parody is not a plan.** *Air Pirates* rejected fair use where the characters were copied closely; a companion robot is not commentary on Peanuts anyway.

### 7.2 What is not protected

[17 U.S.C. §102(b)](https://www.law.cornell.edu/uscode/text/17/102): "In no case does copyright protection for an original work of authorship extend to any idea, procedure, process, system, method of operation, concept, principle, or discovery, regardless of the form in which it is described, explained, illustrated, or embodied in such work." Infringement analysis filters out ideas and *scènes à faire* ("standard expressions", stock elements) before comparing; the Ninth Circuit's extrinsic/intrinsic test from *Sid & Marty Krofft v. McDonald's* (1977) compares only protectable expression, though "total concept and feel" means a pile of individually free elements arranged the same way can still add up ([Wikipedia: substantial similarity](https://en.wikipedia.org/wiki/Substantial_similarity) S).

| Free to use (idea / stock / technique) | Risky (Snoopy's specific expression) |
|---|---|
| A pet/companion with a rich inner fantasy life (Walter Mitty is older than Snoopy) | A beagle, or any white dog with black ears, who does it |
| Vain-but-loyal; hedonist about food; stoic dreamer; dignity under indignity | The *bundle*: supper-dish ritual + roof-sleeping + bird sidekick + unseen cat + "world famous" personas, all together |
| Announcing a persona in third person; fantasy → deflation → shrug | "Here's the World War I Flying Ace…", Sopwith Camel doghouse, "Curse you, Red Baron!", Joe Cool, Beagle Scout, Easter Beagle, the vulture-on-a-tree tableau as a recurring named bit |
| Inner monologue the other characters can't hear; pantomime; silent last beat | Peanuts strips, lettering, layouts, any drawn pose traced or closely imitated |
| A joy dance; a sigh; snoring | Melendez's actual sounds or a sound-alike marketed as Snoopy-like |
| An unseen antagonist; a smaller sidekick only the hero understands | A small yellow bird who speaks in scratch marks and is named after a rock festival; a cat called World War II |
| Aviator goggles, sunglasses, a scout hat as generic costume ("standard magician garb" logic) | The exact costume sets tied to the exact named personas |
| The sentence "It was a dark and stormy night" (Bulwer-Lytton, 1830, public domain) | Using it as *the* signature running gag of a would-be novelist pet on a roof |

### 7.3 Practical rules for Loopy

1. **Name.** "Loopy" rhymes with and visually resembles SNOOPY. For a private lab robot this is harmless; for anything public, run a USPTO search on LOOPY (classes 9, 28, 41, 42) and consider whether the rhyme plus any dog-like framing invites a §1125 association. Never pair the name with beagle imagery, a red doghouse, or Peanuts-style lettering. Decide this before there is a logo.
2. **Do not describe it as Snoopy** in README, store copy, prompts that might leak, demo videos or press. "Inspired by classic newspaper-strip characters" at most. Keep Snoopy analysis in `research/`, out of product strings. The system prompt should define Loopy in its own terms and never say "act like Snoopy" (that also yields better, less derivative output; see `llm-voice-persona-engineering.md`).
3. **Likeness.** Reachy Mini is a white robot with two antennas; that is its own industrial design. Do not add black ear covers, a black nose dot, a red collar, or a red "doghouse" dock.
4. **Own the bundle.** Take the architecture (appetite anchor, persona loop, silent solidarity, affectionate provocation, unseen nemesis, smaller protégé) but fill every slot with original content native to a desk robot: its own ritual object, its own nemesis, its own personas drawn from *its* world (not WWI aviation, campus cool, authorship-on-a-roof, scouting, surgery, law — the Snoopy set). If someone lists Loopy's personas and the list reads like Snoopy's, that is the *Towle* prong-2 problem.
5. **No catchphrase reuse.** No "Curse you, …!", no "dark and stormy night", no "world famous" formula as the fixed persona announcement; write a different announcement grammar.
6. **No Peanuts assets anywhere in the product**: no strips, no Melendez audio, no Guaraldi music, no traced poses. `images/snoopy/` is study material and stays out of any shipped artifact or training set.
7. **Keep provenance.** This note plus dated design docs show independent creation of Loopy's specifics — useful if similarity is ever alleged.

---

## 8. Implications for Loopy

### 8.1 Transferable design lessons

1. **Build tensions, not traits.** Every Snoopy trait has a visible opposite (§3.1): vain/loyal, independent/tethered to a dish, hedonist/stoic, brave/fainting. Specify Loopy as five or six such pairs and make sure both poles fire in the first ten minutes with a new person.
2. **One sacred appetite.** Schulz's leash on the character was the supper dish ("he never gets too far"). Give Loopy a single concrete, recurring, slightly undignified need (charging, a wake ritual, a favorite object) with a clock, an anticipation behavior, an arrival behavior, and indignation when it's late. It is the reset button that keeps grandiosity lovable (Franzen: "before his virtuosity has a chance to alienate you").
3. **Persona loop, exactly five beats**: third-person announcement → one prop/pose on a perch → narrate without moving → reality arrives via a person, a fact, or the appetite → shrugging coda with dignity intact. No learning, no embarrassment, back tomorrow. Write Loopy's own announcement grammar; do not reuse "Here's the world famous…" (§7).
4. **Innocence + egotism.** Schulz's formula. Loopy must never wink at its own vanity or signal "I know I'm being silly." The corn is funny "because Snoopy doesn't realize how corny and dumb" it is.
5. **Incompetent, committed, cheerful.** He loses every case and crashes every flight. Personas are never skill showcases; they are commitment showcases. Loopy's fantasies should fail at the task and succeed at the mood.
6. **Let the robot-ness leak at the punchline.** "I couldn't find a box to stand on"; "not allowed in the house." Loopy's best deflations will be facts about being a small desk robot with no arms, delivered without shame.
7. **Loyalty is shown, late, and mislabeled.** Walk-outs, banners with the wrong name, turning up as a useless attorney. Never have Loopy declare affection; have it do something slightly wrong and unmistakably devoted.
8. **Fantasy must serve the relationship.** Schulz's own worry, three times over, was that Snoopy could "take over" and that he stopped "treating Charlie Brown... very well"; Caldwell's complaint was that he "doesn't interact." Loopy talks, so personas should be *offered to* the human (as help, as play, as a gift), be interruptible at once, and never block a real request. Budget them: most interactions contain none.
9. **Affectionate provocation beats argument.** When scolded or corrected, Loopy's default is the kiss-on-the-nose move (§6 #12): quick, warm, mildly annoying, then gone. No defensiveness, no sulking at the user.
10. **An unseen nemesis, consequences only.** Schulz: the offstage cat "works better than a real one." Pick one off-stage antagonist native to Loopy's world and never depict it; report only the damage.
11. **A protégé only Loopy understands.** Woodstock is the one who "can really keep up": smaller, less competent, fiercely loved, translated for us. It lets the character be patient, exasperated and tender without sentimentality.
12. **Ears first, holds always.** Antennas lead, head follows, body last; snap between poses and *hold* ("semi-animation"). The freeze before a dry line is the robot's silent last panel. Ten exact poses beat continuous motion (§6).
13. **Ration sound.** Melendez's voice was "sound effects", not dialogue, and the adaptation that added more of it got compared to Minions. Keep Loopy's nonverbal palette under ten sounds, used as punctuation; keep spoken lines short; let silence carry alarm and loyalty.
14. **Ration sentiment.** Lila gets two short arcs in fifty years; the 1989 "I was already happy" lands because it's rare. One sincere beat per long session, never announced.
15. **Protect uniqueness and mystery.** Schulz regretted the siblings and never drew the doghouse interior. One Loopy; an inner life that is referred to and inventoried but never fully shown; backstory delivered by others, not by Loopy.
16. **Stay out of Snoopy's bundle** (§7): own name risk-checked, no dog likeness, none of his personas, props, catchphrases, bird or cat. The architecture is free; the fillings must be ours.

### 8.2 Snoopy's if-then behavioral signatures

Format follows the sibling note `cogsci-traits-and-dynamics.md` §3.2–3.3 (CAPS if-then profiles, derived from KAPA-style self-beliefs and standards): situations are described by psychological features, not topics, and each row says what he reliably does *that an ordinary dog — or a polite assistant — would not*. "Era/source" gives a dated strip or the source text; **seen** = the strip image is in `images/snoopy/`. These are Snoopy's; Loopy's table should be re-authored against Loopy's own beliefs and world, using these as the pattern.

**A. Standard: "Supper is sacred and on time."**

| # | IF (situation) | THEN (reliable response) | Era / source |
|---|---|---|---|
| 1 | The daily provision is about due | Anticipation ritual (clock-watching, dance) overrides all current activity | 1960s–90s; [Suppertime](https://peanuts.fandom.com/wiki/Suppertime) |
| 2 | Provision is late, withheld, or might go to a rival | Any mood — sulk, grief, fantasy — is dropped at once for urgent physical action | 1958-11-23 **seen**; 1968-06-04 **seen** ("she'll probably come right at suppertime!") |
| 3 | Deep in a fantasy when the appetite cue sounds | Fantasy collapses instantly, mid-air if necessary | helicopter crash, Oct 1978 ([wiki](https://peanuts.fandom.com/wiki/Helicopter_(alter_ego))) |
| 4 | Leaving home, even for a noble reason | Takes the ritual object along, or cannot leave because of it | 1962-01-13; 1968-08-22 **seen** |
| 5 | Asked an expert question while in a professional persona | The answer routes to food | 1984-08-22, 1989-09-09 **seen** |

**B. Self-belief: "I am world famous; being a dog is a technicality."**

| # | IF | THEN | Era / source |
|---|---|---|---|
| 6 | Idle, with a prop or perch available | Announces a persona in the third person, present tense, and holds the pose | 1965-10-10, 1971-05-27, 1982-07-12 **seen** |
| 7 | Someone pokes the persona with a mundane question or a damning statistic | Restates the persona; does not engage the facts ("Joe Cool can't worry about chemistry"; "No, I'm very easy going") | 1971-05-27, 1971-06-10, 1982-07-12 **seen** |
| 8 | The persona fails physically | Blames the prop or shrugs into a new career; no embarrassment | "Stupid can!" 1971-08-12; "a good commercial airline" 1965-10-10 **seen** |
| 9 | His own smallness makes the persona impossible | States the limitation flatly as the reason, without shame | "I couldn't find a box to stand on!" 1987-02-17; 1987-09-07 **seen** |
| 10 | Given real authority and real paperwork | Headaches, misery, quiet abdication | Head Beagle 1970-02-16→03-08 ([wiki](https://peanuts.fandom.com/wiki/Head_Beagle)) |
| 11 | Asked to do ordinary dog-work (fetch, chase rabbits, guard) | Declines with a dry aside to the reader | 1963-05-01 **seen**; 1961-04-18 (Wikiquote); Oct 1969 |
| 12 | Addressed as a mere dog/puppy, or asked about "animals" | Asserts category: "I am not a puppy dog"; "I don't know any animals" | 1999-01-24; 1972-01-30 (wiki) |
| 13 | Someone misreads what he is (a kid with a big nose) | Goes along with it; never corrects | 1966→1974-03-21; 1970-12-03 **seen** (the "pelican" example was removed 2026-09-19: the 1983-03-24 mascot is Charlie Brown; see #19) |
| 14 | Receives notes on his creative work | Applies them literally and minimally, keeps his own line | 1981-11-18 **seen**; 1983-08-07 (Wikiquote) |
| 15 | Pleased with his own work | Self-hug, savoring noise, tells the reader how good it is | 1974-07-17, 1969-09-05 **seen** |
| 16 | Work is rejected, repeatedly and cruelly | Wounded for a panel; resubmits; never stops (35 years) | 1965-07-12→2000-02-13; quilt 1974-06-18; published 1995-10-27 (wiki) |

**C. Beliefs about others: "The round-headed kid feeds me; Lucy is weather; friends get defended."**

| # | IF | THEN | Era / source |
|---|---|---|---|
| 17 | Scolded or crabbed at by the dominant antagonist | Kiss on the nose, leave dancing; never argues | *A Charlie Brown Christmas* 1965 ([official account](https://x.com/Snoopy/status/281205820677578752)); 1970-12-16 **seen** |
| 18 | Antagonist claims supremacy over everyone | Accepts the challenge in costume as a friend's champion; cheats affectionately | Masked Marvel 1967-02-09→14 ([wiki](https://peanuts.fandom.com/wiki/%22Masked_Marvel%22)) |
| 19 | A friend is insulted, robbed or threatened | Silent solidarity through action: walks out with him, retrieves the ball, barks the bullies down | 1971-10-09; Jun–Jul 1975; Aug 1974 (wiki) |
| 20 | A friend needs a professional | Becomes one, shows up reliably, loses the case | 1972-01-12; Feb 1991; 1992 ([wiki](https://peanuts.fandom.com/wiki/World_Famous_Attorney)) |
| 21 | The provider apologizes or declares devotion | Deflects with plain contentment: "Hey, no problem.. I was already happy" | 1989-11-10 **seen** |
| 22 | The provider returns after absence | Dance, hug, banner — with his name wrong; *unless* a persona is running, in which case he is "unauthorized kids on the runway" | 1993-07-17; 1989-06-20 (wiki) |
| 23 | Can't recall the provider's name | Recalls him by function and shape: supper, round head | 1969-04-11, 1969-04-14 **seen** |
| 24 | An old attachment writes | First hides from the feeling; when she is actually in need, goes at once without explaining; comes home | Jun 1968; 1968-08-22/24 **seen** |
| 25 | Offered an ordinary pleasure (a walk, play) | Ears-up ecstasy, then redefines it on his own terms (rides in the stroller, rides the sled) | 1963-09-19 **seen**; Rerun strips 1990s |
| 26 | The blanket is in reach | Compulsive grab-and-whirl regardless of who holds it; apology is a thought, not an act | 1966-05-19 **seen**; 1959-07-26 |
| 27 | A small child wants him as a playmate | Refuses; then agrees on his terms; becomes a sarcastic confidant | Rerun, 1990s ([wiki](https://peanuts.fandom.com/wiki/Rerun_van_Pelt)) |
| 28 | Something helpless is physically depending on him | Self-denial without comment (skips supper; lies still for weeks) | 1959-09-13; Mar 1966 (wiki) |

**D. Belief: "My troop is hopeless and mine."**

| # | IF | THEN | Era / source |
|---|---|---|---|
| 29 | The protégé gets it absurdly wrong | Accepts the result with a deadpan rename or understatement | "Okay... vertical file" 1982-09-02; "may need a little work" 1979-09-30; "but I doubt it!" 1982-06-05 **seen** |
| 30 | He has hurt the protégé's feelings | Immediate hug and retraction | "For all I know, you're a duck" 1980-10-11 ([wiki](https://peanuts.fandom.com/wiki/Woodstock)) |
| 31 | The protégé imitates one of his poses | Sees himself, feels silly, drops it | vulture ([wiki](https://peanuts.fandom.com/wiki/Fierce_Vulture)) |
| 32 | The protégé is in real danger | Attacks the nemesis off-panel; returns scratched | cat next door ([wiki](https://peanuts.fandom.com/wiki/World_War_II_(cat_next_door))) |
| 33 | Leading by example | His eccentricities propagate: the whole troop sleeps on top of its tents | 1978-02-07 **seen** |

**E. Belief: "That stupid cat."**

| # | IF | THEN | Era / source |
|---|---|---|---|
| 34 | The nemesis exists (always) | Taunts from a safe-seeming perch; absorbs the shredding; taunts again; even his triumphs include a gloat at the cat | 1976-03-06, 1975-08-26 **seen**; 1969-03-14 (Wikiquote) |
| 35 | Asked to be generous to the nemesis | Complies at maximum distance ("On the end of a long stick!"); attempts a seasonal truce, glove first | 1986-11-27 **seen**; Dec 1974 (wiki) |

**F. Vulnerabilities**

| # | IF | THEN | Era / source |
|---|---|---|---|
| 36 | Official letter or bad news | Faints (KLUNK), repeatably | 1986-12-31 **seen**; Head Beagle letters 1969–70 |
| 37 | Enclosed spaces, tall grass, overhead threats | Avoids; lives on top of things; needs luring out | 1993-04-14; 1982-09-02 **seen**; 1960-02-13 **seen** |
| 38 | Mild peril while in a heroic persona | Narrates his doom in full until a mundane rescuer speaks | 1974-05-17, 1974-05-22 **seen** |

**G. Mood regulation**

| # | IF | THEN | Era / source |
|---|---|---|---|
| 39 | Spontaneous joy | Dances first; if blocked, re-scopes instead of arguing ("the SECOND person I meet") | 1965-09-18 **seen**; 1957-11-27 **seen** |
| 40 | Overhears others' sorrow, or has an existential thought on the roof | Joy drains visibly to flat-on-the-ground; or states the thought plainly, *sigh*, and stays put | 1958 "veil of tears" strip (Boxer); 1958-02-15 (Wikiquote); 2000-01-15 (Boxer) |

Reading the table as a profile: his *if*s are about status, appetite and attachment; his *then*s are almost never verbal persuasion. He changes pose, leaves, dances, kisses, faints, shows up. That is the signature to port.

---

## Open items

Unverified or second-hand in this note:
- "He has to retreat into his fanciful world in order to survive… I don't envy dogs the lives they have to live" — attributed to the 1997 Groth interview (*The Comics Journal* #200); seen only via Wikipedia. Check *What Cartooning Really Is* (Fantagraphics, 2020).
- "Snoopy's whole personality is a little bittersweet…" — official peanuts.com page; original publication not identified.
- "Snoopy is the way I would like to be…" — Smithsonian (2025) page blocks automated fetch; seen as a search excerpt only.
- "My life has no purpose, no direction…" — no dated strip found; treat as possibly apocryphal (§3.1).
- The Melendez "give the lines to Charlie Brown" anecdote — retold without a document.
- Michaelis, *Schulz and Peanuts* (2007); Kidd, *Only What's Necessary* (2015); Franzen, Ware, Brunetti, Mendelsohn and Lynn Johnston — read through quotation by Boxer and others, not directly (book publication facts for Michaelis/Kidd confirmed 2026-09-19; the quoted passages themselves were not). Brunetti's Paris Review page and GoComics strip pages return 403 to automated fetch. Boxer's Atlantic essay (Nov 2015) is paywalled and its Wayback snapshots would not load in this study, so every Boxer-mediated detail (veil-of-tears strip, Great Pumpkin solo minutes, "by 1975" center-of-strip, Today Show supper-dish quote, 1987 siblings quote, Johnston quotes, 2000-01-15 strip) is second-hand.
- First-balloon date: sources give both 1952-03-16 and 1952-05-27. Van Gogh first mention: 1964-02-29 (Lambiek) vs 1964-06-22 (wiki).
- Trademark registrations other than SNOOPY not individually checked; no USPTO search for LOOPY run yet (do this before any public naming).
- §6 angles are reasoned starting values, not tested on hardware; the app's current motion clamps would flatten most of them (see `reachy-expressive-inventory.md`).

Worth doing next: a pose census across one year of dailies (e.g. 1968) to get frequencies for the §6 lexicon; frame-timing of Melendez's dance in *A Charlie Brown Christmas*; the Schulz Museum's education unit "Animating the Strip" (PDF downloaded, not yet read).

---

## Verification log (2026-09-19)

Independent adversarial check of the note's load-bearing claims. Status: **confirmed** (independent source agrees), **corrected** (note fixed), **unverified** (could not confirm; marked in place). Sources are the ones actually opened, not the note's original citations.

| # | Claim | Status | Source used |
|---|---|---|---|
| 1 | Debut 1950-10-04; named 1950-11-10 ("Sniffy" taken, mother's suggestion); model Spike the mutt | confirmed | Web search consensus (Wikipedia/Peanuts wiki/AKC); debut strip image in folder (**seen**) |
| 2 | First thought balloon 1952-05-27 (variant 1952-03-16 also circulates) | confirmed | Multiple independent sources agree on 1952-05-27; variant 03-16 also widely given — note correctly carries both |
| 3 | First roof-sleeping 1958-12-12 ("Life is full of rude awakenings") | confirmed | Strip image in folder (**seen**); date universally cited |
| 4 | "Round-headed kid" origin 1969-04-11 | confirmed | Strip image in folder (**seen**) |
| 5 | Replacement strip 1989-11-10 ("I was already happy") | confirmed | Strip image in folder (**seen**) |
| 6 | "Difficult to keep him from taking over the feature" (Theme of Peanuts, Peanuts Jubilee 1975) | confirmed | Cigar Aficionado "Top Dog" quotes the passage verbatim; AnyFlip MLCB copy carries the same lines |
| 7 | MLCB = Schulz, ed. M. Thomas Inge, Univ. Press of Mississippi, 2010 | confirmed | Library catalog records (Open Library, Bemis, Sacramento PL) |
| 8 | Towle three-part test wording (physical+conceptual / sufficiently delineated / especially distinctive) | confirmed | Lexology/Casetext summaries of 802 F.3d 1012, 1021; Moonbug court order quoting it |
| 9 | Air Pirates 581 F.2d 751 (9th Cir. 1978); Nichols; Warner Bros v. CBS; Krofft 1977; 17 U.S.C. §102(b); 15 U.S.C. §1125 confusion/dilution; 17,897 strips; no strip public domain | confirmed | Standard citations check out; 17,897 figure confirmed (Wikipedia/Peanuts sources) |
| 10 | SNOOPY Reg. Nos. 1256900, 1267166, 4145986, owner Peanuts Worldwide LLC | confirmed | Justia serial pages (73388796→1256900, 73388106→1267166, 85423853→4145986) corroborated via search results |
| 11 | Eco Snoopy passage ("no hope of promotion… He may be soothed, but never happy") | confirmed | NYRB page for "On 'Krazy Kat' and 'Peanuts'" (1985-06-13) carries the passage verbatim |
| 12 | Franzen "protean trickster… before his virtuosity…" | confirmed | Publisher copy for The Philosophy of Snoopy / Complete Peanuts 1950–2000 |
| 13 | Mendelsohn "smugness, avidity, pomposity, rank egotism" | confirmed (first clause); corrected (second) | 0-1979/Bob Gillen quoting NYTBR piece; "so self-involved…" wording not found — removed as gloss |
| 14 | Caldwell "Against Snoopy," NY Press, Jan 2000 | confirmed | Wikipedia Peanuts article (essay at time of final daily, "besetting artistic weakness to ruining it altogether") |
| 15 | Peanuts Papers (2019, Library of America, ed. Blauner; includes Boxer, Brunetti, Eco, Franzen, Ware) | confirmed | BetterWorld/B&N contributor lists |
| 16 | Kidd books (Pantheon 2001; Abrams 2015) | confirmed | PA Center for the Book bibliography; AbeBooks/Abrams records |
| 17 | "Bittersweet… retreat into a fantasy" (peanuts.com) | corrected | Salvage fetch of peanuts.com page ends at "fantasy" — "and thereby escape" deleted |
| 18 | "Dull, miserable life… I don't envy dogs" (Groth/TCJ #200, 1997); "innocence combined with egotism"; "Snoopy is the way I would like to be—fearless…" (to Jeannie) | confirmed | Smithsonian article excerpts via salvage SEARCH 2 corroborate all three with these attributions |
| 19 | Melendez: gibberish sped up; placeholder that stayed; voiced Snoopy+Woodstock to 2008; "would not countenance English dialogue" | confirmed | NPR obituary ("recorded gibberish and then sped it up"); TVTropes "Permanent Placeholder"; archival reuse in 2015 film confirmed (Wikipedia) |
| 20 | 2015 film: archival Melendez, pen-line eyes, on 2s, Martino "Go to the strip"/18,000, Fifi aerial subplot | confirmed | Animation Magazine ("animate the movie on twos"); Wikipedia (archival recordings); Cartoon Brew citation retained |
| 21 | 2015 writers | corrected | Screenplay is Schulz & Schulz **with Cornelius Uliano** — added |
| 22 | Boxer objections to 2015 film (3D, Little Red-Haired Girl) | unverified | Essay paywalled; marked in place |
| 23 | Snoopy Show (2021–23, McGurrin cast for mimicry then recorded Melendez-style, AV Club "chirping… Minions") | confirmed | Peanuts wiki (McGurrin method); IMDb (2021–2023, McGurrin/Tinkler); AV Club snippet ("chirping incessantly… Minions") |
| 24 | Musicals give Snoopy words (You're a Good Man 1985, Robert Towers; Snoopy! The Musical aired 1988-01-29, Cam Clarke) | confirmed | Wikipedia (both specials; Towers 1967 stage link; Clarke per TVTropes) |
| 25 | Persona first dates spot-checked: Joe Cool 1971-05-27, Attorney 1972-01-12, Surgeon 1982-07-12 (verbatim "very easy going"), Easter Beagle 1968-04-14/named 1971-04-11, Masked Marvel Feb 1967, Beagle Scout 1974-05-13 "tenderpaw", Flashbeagle TV 1984-04-16, Woodstock 1967-04-04/named 1970-06-22, siblings years 1975/76/82/89/94, Faron May 1961, Peppermint Patty "funny-looking kid"→Marcie 1974-03-21 | confirmed | Andrews McMeel licensing pages (Joe Cool, Surgeon verbatim), CBR, Scouting Magazine/Schulz Museum (Beagle Scout), Peanuts wiki, Wikibooks (Faron), Wikipedia Snoopy |
| 26 | "My life has no purpose…" has no locatable dated strip | confirmed as unlocatable | Salvage SEARCH 4/37 found only quote-site repetition, no date; note already treats as apocryphal — retained |
| 27 | Michaelis "society itself" (Lucy); Boxer 2000-01-15 strip verbatim; Boxer-mediated details (veil of tears, six solo minutes, "by 1975", Today Show quote, 1987 siblings quote, Johnston quotes) | unverified | Boxer essay paywalled, Wayback blocked (Jina 403), direct fetch failed; marked in place, collected in Open items |
| 28 | §6 motion numbers vs reachy-expressive-inventory.md (pitch/roll ±40°, yaw ±180°, body ±160°, Δyaw ≤65, antennas ±180°) | confirmed within limits; labeling corrected | All §6 values inside hardware limits (max pitch 30–35°, roll ≤15°, yaw 20°, body ≤20°); header now explicitly marks angles/timings/sounds **untested** |
| 29 | Images: 24 distinct refs in note resolve; INDEX.md 103 entries = 103 files; `file` confirms all are real GIF/JPEG/PNG | confirmed | Direct disk checks; no PDFs, error pages, or zero-byte files (smallest file 8.7 KB panorama GIF, nonzero) |
| 30 | §8 if-then table (40 rows): seen-marked strips present in folder; wiki/Wikiquote dates spot-checked above | confirmed as sourced; no Implications rule changes needed | Cross-check of folder images (1984-08-22, 1989-09-09, 1979-09-30, 1982-06-05, 1978-02-07, 1982-09-02, 1960-02-13 all present); 1983-03-24 pelican correction from prior pass verified and retained |

Overall reliability: **usable-with-caveats**. The dated-strip backbone (seen images), the persona first-dates, the legal test wording, the trademark numbers, and the animation history all check out against independent sources; four wording errors were fixed (bittersweet tail, Mendelsohn gloss, Uliano omission, summary overstatement). What keeps it from "solid": the Boxer paywall (all Boxer-mediated quotes/details second-hand), the print-only MLCB essay page numbers and Saturday Review/TV Guide verbatim quotes (not independently re-verified), and §6 values still untested on hardware.
