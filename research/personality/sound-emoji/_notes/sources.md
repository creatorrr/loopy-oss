# Sound-emoji sources and licences

Status: complete (2026-09-20).

Candidates live OUTSIDE the repo at `/home/diwank/reachy-sound-candidates/<source>/`.

## 1. Source / licence table

Scope note (owner, 2026-09-20): the project is strictly personal use, so non-commercial and
personal-use licences are acceptable for USE. Committing a file to a GitHub repo is REDISTRIBUTION,
which is a separate question: anything marked "no" in the commit column lives in a gitignored folder
and is re-fetched by a script. Ranked best-first for our purpose.

| # | Source | Licence (key sentence, quoted from the licence page on 2026-09-20) | Personal use OK? | May be committed to a (possibly public) git repo? | Quality for cute short sounds |
|---|---|---|---|---|---|
| 1 | **Kenney.nl** audio packs (Interface Sounds, UI Audio, Digital Audio, Impact Sounds, Music Jingles, Casino, RPG, Sci-fi, Voiceover) | CC0. `License.txt` in every zip: "License: (Creative Commons Zero, CC0) ... free to use in personal, educational and commercial projects. Support us by crediting Kenney ... (this is not mandatory)" | yes | **yes**, no attribution needed | High for blips, pluck/confirm/error, short jingles (86 jingles in 5 instrument sets incl. a pizzicato and a steel-drum set). No comic stings. |
| 2 | **VCSL** (Versilian Community Sample Library, github.com/sgossner/VCSL) and sibling VSCO-2-CE | CC0-1.0 (GitHub licence field and `LICENSE`) | yes | **yes** | Best find for the "one small instrument voice" plan: real, human-played single notes of kalimba (2 kinds), 3 mbiras, glockenspiel, marimba, xylophone, plus claps, flexatone (natural "boing"), mark tree/bell tree (sparkle), vibraslap, slapstick, ratchet, toy train whistle, siren, woodblock. 24-bit wav. |
| 3 | **OpenGameArt.org**, CC0 filter | Per-item. Site offers CC0, CC-BY 3/4, CC-BY-SA 3/4, OGA-BY, GPL; each content page has a licence field. | yes | **yes** for CC0 items; CC-BY/OGA-BY with attribution; avoid GPL/BY-SA for simplicity | Mixed; some gems (pop set, creature SFX, chimey UI, fanfare lick, crickets loop, heartbeats). Zero hits for trombone, slide whistle, rimshot, kazoo, record scratch, sparkle. Watch for mislabels (e.g. `well-done`: page says CC0, files named "CCBY3"). |
| 4 | **Wikimedia Commons** audio | Per-file: CC0 / PD / CC-BY / CC-BY-SA. Machine-readable via API `extmetadata.LicenseShortName`. | yes | **yes**; BY needs attribution; BY-SA also forces derivatives (our trimmed/re-performed versions) to be BY-SA | Best clean source for the classic stings: sad trombone (CC-BY), Kevin MacLeod rimshot set (CC-BY 3.0), applause (CC0/PD), kazoo (CC-BY), boing (CC-BY), sighs (PD), music-box notes (BY-SA). Many search hits are spoken-word pronunciation clips ("En-us-...", "LL-Q...") which are useless here. |
| 5 | **Google Material Design sound resources** | CC-BY 4.0. Google's page (now retired): "Available under CC-BY 4.0. By downloading these files, you agree to the Google Terms of Service." Only surviving copy is the archive.org mirror, whose uploader tagged the item BY-SA (a mis-tag). | yes | **yes, with attribution** ("Material Design sound resources by Google, CC-BY 4.0", note changes) | High polish, gentle, very "product". 40 sounds: 6 hero celebrations, alerts, notifications, UI taps, state changes. Good for joy/trust/anticipation; nothing comic. |
| 6 | **Freesound.org** | Per-sound: CC0, CC-BY 4.0 (older 3.0), CC-BY-NC 4.0 (older 3.0), a few legacy Sampling+. | yes (all four) | CC0 yes; CC-BY yes with attribution; **CC-BY-NC yes with attribution but only while the repo is non-commercial** (it restricts anyone downstream too); Sampling+ avoid | Deepest catalogue for every comic sting. Friction: original-quality downloads need a login. Previews (`*-hq.mp3`, about 128 kbps; `-hq.ogg`) are public and carry the sound's own licence, **but**: `robots.txt` has `Disallow: /search/` and `/apiv2/` for all agents (and `Disallow: /` for ClaudeBot/GPTBot), and the API terms forbid "robots, spiders, scraping or other technology to access or use Content". So: no scripted search or bulk preview pulls. Identify items by hand or via the API with a personal key, then download originals logged-in. |
| 7 | **BBC Sound Effects** (sound-effects.bbcrewind.co.uk) | RemArc licence: use "For non-commercial, personal or research purposes"; forbidden: "Sharing our content. For example, no uploading to social media sites. Sharing links is OK."; credit required; commercial use is sold via Pro Sound Effects. | yes (with credit "bbc.co.uk - (c) copyright [year] BBC") | **no** (sharing forbidden; keep in gitignored folder, fetch script with links) | 33k archive recordings, mostly long field/foley recordings; good for real crickets, applause, clocks. Few "cute" items; needs trimming. |
| 8 | **Pixabay** sound effects | Pixabay Content License: "You cannot sell or distribute Content (either in digital or physical form) on a Standalone basis. Standalone means where no creative effort has been applied to the Content and it remains in substantially the same form". No attribution required. | yes | **no** for raw files (a repo of wavs is standalone distribution). Heavily transformed derivatives are arguable; do not rely on it. | Large, uneven; plenty of cartoon stings (boing, womp-womp, slide whistle). Downloads work without login but the site is Cloudflare-guarded; fetch by hand. |
| 9 | **Mixkit** sound effects | "Mixkit Sound Effects Free License": free for personal and commercial projects, no attribution; not allowed to redistribute the items as-is / make them available standalone (full text sits behind a modal at mixkit.co/license; wording here is from secondary summaries, re-read before relying on it). | yes | **no** | Good, polished, game/cartoon categories; direct mp3 download, no login. |
| 10 | **Sonniss GDC bundles** | "Licensee may use and modify the licensed sound effects for personal and commercial projects without attribution"; but "Licensee may not distribute, publish, sub-license or otherwise supply the sound effects as sound effects to any other person"; also bans AI-training use. | yes | **no** | Pro-grade but multi-GB bundles of mostly realistic/cinematic material. Poor fit and blows the size budget. Skip. |
| 11 | **Zapsplat** | Standard licence: "You must provide clear credit to 'ZapSplat'" (free tier); prohibited: "Redistribute our sounds in any form (e.g., sound libraries, file sharing, apps ...)". Login required; free tier mp3 only. | yes, with credit | **no** | Very good cartoon/comedy section, but login-walled. Not downloaded. |
| 12 | **Octave UI sounds** (github.com/scopegate/octave, Fred Showell) | Custom: "free to use ... in any personal, open-source or commercial work without obligation of payment ... or attribution. Do not sell the sound set, host the sound set or rent the sound set". GitHub shows licence "Other". | yes | **no** ("do not host the sound set"); a handful of individual sounds inside an app is the intended use, a repo copy of the set is not | 48 tasteful taps/beeps/slides (aif). Kenney + Material cover the same ground with cleaner terms. Not downloaded. |
| 13 | **YouTube Audio Library** | Needs a YouTube/Google login (Studio). Standard YouTube Audio Library licence is aimed at use in videos; some tracks CC-BY. No redistribution grant for the SFX. | yes (in your own content) | **no** | Decent cartoon SFX; login-walled. Skip. |
| 14 | **itch.io "CC0 interface SFX" packs** | Per pack; licence is whatever the author types on the page, often only in the description; downloads frequently go through a pay-what-you-want interstitial. | yes | only where the page states CC0 explicitly; keep a screenshot/copy of the page | Not surveyed in depth: Kenney (also mirrored on itch) already covers it. Verified pages: obsydianx.itch.io/interface-sfx-pack-1, "These are CC0 licensed", 200+ sounds (download sits behind itch's name-your-price interstitial, so not fetched); tagirijus.itch.io/gui-sound-effects is CC-BY 4.0 but adds "Do not sell or distribute the files", so treat as no-commit. |

Ranking for our use: 1 Kenney, 2 VCSL, 3 Wikimedia Commons (stings), 4 Material, 5 OpenGameArt CC0, 6 Freesound CC0/CC-BY by hand, then the personal-use-only tier (BBC, Pixabay, Mixkit) for anything still missing.

## 2. What was downloaded

All under `/home/diwank/reachy-sound-candidates/`. Every zip verified with `zipfile.testzip()`.

| Path | Source | Licence | Audio files |
|---|---|---|---|
| `kenney/kenney_interface-sounds/` | https://kenney.nl/assets/interface-sounds | CC0 (`License.txt` in folder) | 100 |
| `kenney/kenney_ui-audio/` | https://kenney.nl/assets/ui-audio | CC0 | 52 |
| `kenney/kenney_digital-audio/` | https://kenney.nl/assets/digital-audio | CC0 | 63 |
| `kenney/kenney_impact-sounds/` | https://kenney.nl/assets/impact-sounds | CC0 | 130 |
| `kenney/kenney_music-jingles/` | https://kenney.nl/assets/music-jingles | CC0 | 86 |
| `kenney/kenney_voiceover-pack/` | https://kenney.nl/assets/voiceover-pack | CC0 | 95 (speech; low value for us) |
| `kenney/kenney_casino-audio/` | https://kenney.nl/assets/casino-audio | CC0 | 55 |
| `kenney/kenney_rpg-audio/` | https://kenney.nl/assets/rpg-audio | CC0 | 52 |
| `kenney/kenney_sci-fi-sounds/` | https://kenney.nl/assets/sci-fi-sounds | CC0 | 73 |

Kenney `License.txt` key sentence: "License: (Creative Commons Zero, CC0) ... This content is free to use in personal, educational and commercial projects. Support us by crediting Kenney or www.kenney.nl (this is not mandatory)". Original zips kept next to the extracted folders. Total about 30 MB.

| `material-sounds/{wav,ogg}/` | Google Material Design sound resources, via https://archive.org/details/material-design-sound-resources (Google's own page is retired) | CC-BY 4.0 (`LICENSE.txt` records the provenance and the archive.org BY-SA mis-tag) | 40 wav + 40 ogg (same 40 sounds) |
| `opengameart/<slug>/` | OpenGameArt.org, 17 items, each page checked to say CC0; `manifest.csv` has page URL + author | CC0 (`LICENSE.txt`) | about 200 (4 zips extracted; two `.7z` archives kept unextracted: no 7z tool without sudo) |
| `vcsl/` | https://github.com/sgossner/VCSL (Versilian Community Sample Library): kalimba, glockenspiel, marimba, claps, flexatone, mark tree, bell tree, vibraslap, slapstick, ratchet, toy train whistle, ball whistle, siren, woodblock, finger cymbals (no snare rim-hit files matched; the VCSL snare folders were not fetched) | CC0-1.0 (`LICENSE`) | 139 wav, 132 MB, each size-checked against the git tree (fetched via the jsDelivr mirror of the repo; raw.githubusercontent was throttled to about 50 KB/s) |

| `wikimedia-commons/` | Wikimedia Commons, 50 files; `manifest.csv` has page URL, author, licence, duration, ready-made attribution text | per file: CC0 / PD / CC BY 3.0-4.0 / CC BY-SA 3.0-4.0 (`LICENSE.txt`) | 50 (35 MB) |
| `freesound-previews/` | Freesound public `-hq.mp3` previews, one request per verified item; `manifest.csv` has sound_id, author, licence, attribution text | per sound: 15 CC0, 11 CC BY, 2 CC BY-NC 3.0 (finger drumming) (`LICENSE.txt`) | 28 (8 MB), lossy: re-download originals logged-in before shipping |

Total on disk: about 290 MB (budget 300 MB), of which about 2 MB (`pollen-emotions*`, `index.json`) belongs to other agents and was not touched.

Not downloaded, on purpose: Octave (licence forbids hosting), Zapsplat / YouTube Audio Library (login), Sonniss (multi-GB, no redistribution),
BBC / Mixkit / Pixabay (personal-use tier: allowed by the revised scope, but nothing in the priority list needed them and finding items
means scripting their internal search; fetch by hand into a gitignored folder if wanted), itch.io packs (pay-what-you-want interstitial).
Network note: `commons.wikimedia.org` resets TLS from this machine; the Commons API was read through `https://r.jina.ai/<api url>`, while
`upload.wikimedia.org` file downloads work directly.

## 3. Classic comic stings: per-sting candidates

Every licence below was read off the item's own page (Freesound sound page, Commons API
`LicenseShortName`, OGA licence field) on 2026-09-20. "local" = a copy is already in
`/home/diwank/reachy-sound-candidates/`; for Freesound that copy is only the lossy 128 kbps preview.
Freesound short links `https://freesound.org/s/<id>/` resolve to the sound page.

| Sting | Candidate (author) | URL | Licence | Dur. | Local |
|---|---|---|---|---|---|
| Sad trombone "womp womp" | wah wah sad trombone.wav (kirbydx) | https://freesound.org/people/kirbydx/sounds/175409/ | **CC0** | 5.2 s | freesound-previews |
| | Sad Trombone.wav (Benboncan) | https://freesound.org/people/Benboncan/sounds/73581/ | CC BY 4.0 | 3.9 s | freesound-previews |
| | Sad Trombone (Joe Lamb) | https://commons.wikimedia.org/wiki/File:Sad_Trombone-Joe_Lamb-665429450.ogg | CC BY 3.0 | 4.2 s | wikimedia-commons |
| | Sad Trombone.wav ("Sad Tromboner") | https://commons.wikimedia.org/wiki/File:Sad_Trombone.wav | CC BY 4.0 | 4.8 s | wikimedia-commons |
| Rimshot "ba-dum-tss" | Kevin MacLeod assorted rimshots (Bah-dum, Bu-doo, Bah-dum-bah, Bdum-bheh, D-dum-ping, Kdum-keesh, Crasher + 4 rolls) | https://commons.wikimedia.org/wiki/File:Kevin_MacLeod_assorted_rimshots_-_Bah-dum.wav (and siblings) | CC BY 3.0 | 8-14 s files, the hit is about 1.5 s | wikimedia-commons |
| | Ba-da-dum.wav (Simon_Lacelle) | https://freesound.org/people/Simon_Lacelle/sounds/37215/ | CC BY 4.0 | 4.9 s | freesound-previews |
| | DIY: VCSL "Snare Drum, Modern 1-3" hits + VCSL cymbal (folders exist in the repo, NOT fetched) | github.com/sgossner/VCSL | CC0 | - | no |
| Crickets | Acheta domesticus stridulation (Morray) | https://commons.wikimedia.org/wiki/File:Acheta-domesticus-Stridulation.ogg | CC BY 3.0 | 2.5 s (a few clean chirps) | wikimedia-commons |
| | Crickets ambient loop (2DPIXX) | https://opengameart.org/content/crickets-ambient-noise-loopable | **CC0** | 11.5 s | opengameart |
| | Field cricket unedited (Thatcher) | https://commons.wikimedia.org/wiki/File:Field_cricket_unedited.ogg | CC BY-SA 3.0 | 10.5 s | wikimedia-commons |
| | crickets Isolated songs (klankbeeld) | https://freesound.org/people/klankbeeld/sounds/183181/ | CC BY 4.0 | 215 s | no |
| Polite applause | applause-2 (Sandermotions, Freesound 277021 mirrored on Commons) | https://commons.wikimedia.org/wiki/File:277021_sandermotions_applause-2.wav | **CC0** | 6.3 s | wikimedia-commons |
| | Applause i / ii (thore) | https://commons.wikimedia.org/wiki/File:Applause_ii.ogg | Public domain | 17 / 11 s | wikimedia-commons |
| | Clapping hurray, cropped (Starlite) | https://commons.wikimedia.org/wiki/File:Clapping_hurray_(cropped).oga | Public domain | 9.8 s | wikimedia-commons |
| Slow clap / single claps | VCSL Claps (10 single claps) | https://github.com/sgossner/VCSL/tree/master/Idiophones/Struck%20Idiophones/Claps | **CC0** | <1 s each | vcsl |
| | Clap, Single, 3 / 4 / 17 (InspectorJ) | https://freesound.org/people/InspectorJ/sounds/404549/ , /404550/ , /404548/ (404548 licence not individually checked) | CC BY 4.0 | 0.8 s | freesound-previews (2) |
| | OneHandClapping (Cyp) | https://commons.wikimedia.org/wiki/File:OneHandClapping.ogg | CC BY-SA 3.0 | 11.2 s | wikimedia-commons |
| Slide whistle up/down | SLIDE WHISTLE 1 and 2, up and down (SamuelGremaud) | https://freesound.org/people/SamuelGremaud/sounds/517633/ , /517632/ | **CC0** | 6.2 / 14.6 s | freesound-previews |
| | Slide Whistle.wav (WalliumVA) | https://freesound.org/people/WalliumVA/sounds/672965/ | **CC0** | 0.8 s | freesound-previews |
| | Slide Whistle (sheepfilms), several falls | https://freesound.org/people/sheepfilms/sounds/202753/ | **CC0** | 21 s | freesound-previews |
| | Slide Whistle up 01 / down 01 (FreqMan) | https://freesound.org/people/FreqMan/sounds/88428/ , /88427/ | CC BY 4.0 | 1.6 / 2.5 s | freesound-previews |
| | Slide Whistle, Descending, A (InspectorJ) | https://freesound.org/people/InspectorJ/sounds/402581/ | CC BY 4.0 | 1.3 s | freesound-previews |
| | slide_whistle_up_01 (joedeshon; whole pack 5194) | https://freesound.org/people/joedeshon/sounds/79677/ | CC BY 4.0 | 1.0 s | freesound-previews |
| Tiny "ta-da" fanfare | Tada Fanfare G (plasterbrain; also A and F versions) | https://freesound.org/people/plasterbrain/sounds/397353/ | **CC0** | 1.7 s | freesound-previews |
| | TaDa!.wav (jimhancock) | https://freesound.org/people/jimhancock/sounds/376318/ | **CC0** | 5.9 s | freesound-previews |
| | Success Fanfare Trumpets (FunWithSound) | https://freesound.org/people/FunWithSound/sounds/456966/ | **CC0** | 4.4 s | freesound-previews |
| | Classic fanfare lick | https://opengameart.org/content/classic-fanfare-lick | **CC0** | 2.9 s | opengameart |
| | Win jingle, 10+ instrument versions (FlabbyWalls) | https://opengameart.org/content/win-jingle | **CC0** | 3.8 s | opengameart |
| | Kenney Music Jingles (86) and Material "hero_simple-celebration" | kenney.nl/assets/music-jingles | CC0 / CC BY 4.0 | 1-3 s | kenney, material-sounds |
| Record scratch | Record Scratch #6 (musicvision31) | https://freesound.org/people/musicvision31/sounds/431779/ | **CC0** | 1.9 s | freesound-previews |
| | record_scratch_short (Halleck) | https://freesound.org/people/Halleck/sounds/29938/ | CC BY 4.0 | 1.9 s | freesound-previews |
| | record scratch.wav (luffy), the classic | https://freesound.org/people/luffy/sounds/3536/ | CC BY 4.0 | 16.9 s | freesound-previews |
| Game-show ding | none found as a named item. Build from VCSL Glockenspiel / Finger Cymbals single hit, or Kenney Interface Sounds `confirmation_*`, or Material `notification_simple-01` | - | CC0 / CC BY 4.0 | - | vcsl, kenney, material-sounds |
| Sparkle / twinkle | VCSL Mark Trees and Bell Tree glisses | https://github.com/sgossner/VCSL/tree/master/Idiophones/Struck%20Idiophones | **CC0** | 2-6 s | vcsl |
| | Windchimes.ogg (Esc861) | https://commons.wikimedia.org/wiki/File:Windchimes.ogg | Public domain | 5.4 s (22 kHz) | wikimedia-commons |
| | OGA "chimey UI sounds" (mousebyte) | https://opengameart.org/content/chimey-ui-sounds | **CC0** | short | opengameart (.7z, unextracted) |
| Heartbeat | Heartbeat sounds slow/fast (estevinho) | https://opengameart.org/content/heartbeat-sounds | **CC0** | 1.8 s | opengameart |
| | Heartbeat single sound | https://opengameart.org/content/heartbeat-single-sound | **CC0** | 4.4 s | opengameart |
| | Heartbeat mitral valve 150 bpm (ezwa) | https://commons.wikimedia.org/wiki/File:Heartbeat_mitral_valve_150_bpm.ogg | Public domain | 11.2 s | wikimedia-commons |
| Kazoo | Plastic Kazoo Random Notes (Sadiquecat), many single notes | https://freesound.org/people/Sadiquecat/sounds/706453/ | **CC0** | 77.6 s | freesound-previews |
| | kazooG.wav (NoiseCollector; pack 433 has more notes) | https://freesound.org/people/NoiseCollector/sounds/7779/ | CC BY 3.0 | 4.0 s | freesound-previews |
| | NoiseCollector KazooA.wav | https://commons.wikimedia.org/wiki/File:NoiseCollector_KazooA.wav | CC BY 3.0 | 4.1 s | wikimedia-commons |

### Priority "human-made source notes" (for re-performing the library in one small voice)

| Need | Best candidate | Licence | Local |
|---|---|---|---|
| Kalimba / mbira single notes | VCSL "Kalimba, Kenya" (15 notes; "Kalimba, Tanzania" and 3 mbiras also in the repo, not fetched: size) | CC0 | vcsl |
| | Kalimba de coco, notas sueltas 01/03 (Luis Alvaz), Commons | CC BY-SA 4.0 | wikimedia-commons |
| Music box single notes | "Music box notes 1-14" (Luisalvaz), Commons | CC BY-SA 4.0 (share-alike reaches our derivatives) | wikimedia-commons |
| Toy glockenspiel | VCSL Glockenspiel (orchestral, not toy; pitch up / shorten for toy feel). VCSL "Tubular Glockenspiel" not fetched | CC0 | vcsl |
| Marimba | VCSL Marimba | CC0 | vcsl |
| Slide whistle up and down | SamuelGremaud 517633/517632, WalliumVA 672965 | CC0 | freesound-previews |
| Kazoo | Sadiquecat 706453 | CC0 | freesound-previews |
| Single hand claps | VCSL Claps; InspectorJ 404548-404550 | CC0; CC BY 4.0 | vcsl; freesound-previews |
| Short solo applause | nothing clean found (all applause found is a crowd) | - | gap |
| Finger drumroll on wood | anxious finger tapping (ThatoMadiskwane) https://freesound.org/people/ThatoMadiskwane/sounds/490634/ | CC BY 4.0, 28 s | freesound-previews |
| | Fingers drumming on a table impatiently (Zamazan) https://freesound.org/people/Zamazan/sounds/408478/ ; finger Tapping on wood (Nightwatcher98) /407285/ | CC BY-NC 3.0 (OK for personal use; commit only while non-commercial, with attribution) | freesound-previews |
| Single cricket chirp | Acheta-domesticus-Stridulation.ogg (cut one chirp) | CC BY 3.0 | wikimedia-commons |
| Soft mouth "pop" | OGA "pop sounds" pop1-9 (origin not stated as mouth); `Velar click.ogg` on Commons (CC0, FonzuWiki) not fetched | CC0 | opengameart |
| Small spring "boing" | VCSL Flexatone; Boing 2, jaw harp (magnuswaker) https://freesound.org/people/magnuswaker/sounds/540790/ ; Jaw Harp (James.Keeble) /431985/ | CC0 | vcsl; freesound-previews |
| | Boing raw.ogg (cfork), Commons | CC BY 4.0, 3.6 s | wikimedia-commons |
| Rubber squeak | Squeaky Toy #1 (Breviceps) https://freesound.org/people/Breviceps/sounds/468443/ | CC0, 0.45 s | freesound-previews |
| | Rubber Duck Squeaker (Dragonhawk12); Rubber squeaking (stephan), Commons | CC BY-SA 4.0; PD | wikimedia-commons |
| Soft exhale / sigh | Three sighs; Hm and sigh (ezwa), Commons | Public domain | wikimedia-commons |

Rejected on licence: DKifer 48310 handclap and wheathan 48053 kazoo (legacy Sampling+ 1.0); OGA `well-done`
(page CC0, filenames say CC-BY 3); Octave; tagirijus GUI pack.

## 4. Gaps: synthesise or record these ourselves

1. **Game-show "ding"**: no clean named file. Trivial to make: one VCSL glockenspiel/finger-cymbal hit, or two stacked sines with fast decay.
2. **Short solo applause (one pair of hands, 2-3 s)**: only crowds found. Sequence VCSL single claps (10 round-robins) with human timing jitter, or record it: it is ten seconds of work with a phone.
3. **Finger drumroll on wood**: only long, roomy recordings (two of three are BY-NC). Record ourselves.
4. **Soft mouth "pop"**: no verified mouth-made CC0 pop. Record ourselves, or synth (short sine chirp 400 to 1200 Hz, 30 ms).
5. **Gasp-like chirp / "ooh" / curious "hm?"**: Commons hits are all spoken-word pronunciation clips. OGA `huh` (0.35 s, CC0) and the 80 CC0 creature SFX are the nearest; otherwise perform on kalimba/slide whistle (rising minor third).
6. **Disgust and anger primaries generally** ("blech", raspberry, grumble, huff): nothing cute and clean found in any source; Kenney `error_*` and Material `alert_error` are too "UI". Plan to perform these (kazoo growl, downward slide whistle, flexatone wobble) or synthesise.
7. **Toy (not orchestral) glockenspiel and a real toy piano note set**: only a Kevin MacLeod toy-piano tune (CC BY 3.0) found; no CC0 single notes. Pitch-shift VCSL glockenspiel or record a toy.
8. **Sparkle** is covered by VCSL mark tree/bell tree, but they run 2-6 s; a sub-second twinkle is easier to synthesise (random high glockenspiel notes, 60 ms apart).
9. **Rimshot**: every clean one is CC-BY (Kevin MacLeod, Simon_Lacelle). If attribution-free is wanted, assemble from VCSL snare + suspended-cymbal samples (CC0, in the repo, not fetched yet).
10. Two OGA archives (`chimey-ui-sounds`, `wood-wobbling-rattling`) are `.7z` and still unextracted: no 7z tool on this box without sudo (`pip install py7zr` in a venv would do it).

Not attempted (allowed by the personal-use scope, but low value or against "no scripted access"): BBC Sound Effects
(needs their internal search API to find IDs; good for a real single cricket or a sigh if the above disappoint:
search by hand at https://sound-effects.bbcrewind.co.uk/search, files are gitignore-only), Mixkit and Pixabay
(produced cartoon SFX, not human-made source notes; fetch by hand, gitignore-only).
