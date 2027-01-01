# System 1 v70 design

Three parts, each useful alone: continuous motion, causal judgment, and a musical repertoire. The production 50 Hz writer remains the only thing that moves motors. v62 stays the default checkpoint until the owner prefers v70 in ordinary Play.

`contract.py` owns types, vocabulary, clocks and splits. `ledger.py` owns spending. Import both. Do not redefine them.

## Measured facts to design around

| Fact | Value | Source |
|---|---|---|
| Real camera view | 73 x 45 degrees at 1280x720, focal length 862 by 868 pixels | `loopy.perception.fusion` |
| What friction hides | a 14° head shake shows as 5°, a 10° one as 2°; a 10° nod shows as 7-11° | `plant.py`, fitted servo |
| Command to picture received | 0.56-0.58 s | `LagEstimator` on three Play sessions, 21-22 December 2026 |
| Servo lag, within that | about 0.2 s, plus up to 7.7° of yaw play | `loopy.motion.servo` |
| Camera while awake | 15 fps, 1280x720 | same sessions |
| How late each sense is | see [Delays](#delays) | 51 sessions, December 2026 |
| Motion bursts in Play | median 0.22-0.58 s, 10-34% restart in the same direction within 0.4 s | commanded targets, 35 awake minutes |
| Gemma pass on the Mac | 276 ms median, 370-453 ms p95 with camera and HUD | pursuit-and-precision note |
| Sound direction | asked ten times a second, and most answers are the last one again. A new one comes 0.19 s after the sound: for 15 of 38 loud noises shorter than 0.2 s, 36 of 48 longer ones and 89 of 126 voices | three sessions of 25 December 2026, answers beside the recorded sound |
| What it says for no reason | 27° and 58° left, wherever the head is turned. Of four claps to one side it named the right side once | the same, with the film |
| What it says of a voice to one side | the right side six times in ten, "straight ahead" four times. Of a voice ahead, "ahead" 95 times in 100 | the same, and the calibration of 11 October |
| Where the microphones sit | in one line across the top of the head, and they turn with it. So an answer is an angle to that line, the same for front and behind | the head's parts in `vendor/`, the photographs and `media_advanced_controls.md` |
| What it says of music that plays on | the place, nine times in ten, 0.4 s behind the head as it is sent and a tenth to a fifth too small | a phone in a hand at six places on 25 December, checked by the film |
| What a turn of the head adds | in 1.5 s of music, 10° to 15° tell front from behind at four to one in 40% of the pieces, more than 20° in 62%, under 6° never | the same |
| The two recorded channels | the same signal twice, so they tell no side | the same three sessions |
| v62 gestures refused from recorded robot poses | 40-50%, none from neutral | review critic, 30 November session |
| Cause of those refusals | neck yaw relative to torso: 0.97 accepted at 0°, 0.63 at 16°, 0.16 at 30°. Aligning the torso raised recorded-pose acceptance from 0.55 to 0.95 | same |
| v62 multi-waypoint gestures that stop mid-sweep | 39% | same |
| Replacing a yaw move with a further one | speed drops from 46.9 to 3.8°/s in two ticks | same |
| Head travel within 2 s of an admitted learned plan | about 32% | same |
| Pictures in which the angles of a face are more than 12° off | 3% with Loopy's own head at rest, 18% at 20 to 45°/s, 33% above that | three sessions, 25 December 2026, read by the Linux engine |
| The camera stands still for 1 to 2 s | once a minute in one session, five to six times in two | same |
| Smoothing the same path | barely helps (jerk ratio 0.979) | sequence study |

## Delays

The gym's senses are as late, and as wrong, as the robot's. `contract.DELAYS` holds the times and is the only place to change them. `LOOPY_V70_DELAYS` picks a set.

| Set | Eyes | A sound, a bang | What a sound was | A word, after its end |
|---|---|---|---|---|
| `today`, the default | 0.43 s | 0.45 s | 0.97 s | 0.72 s, by the quick recogniser that is still being built |
| `cloud words` | 0.43 s | 0.45 s | 0.97 s | 1.5 s, by the conversation's transcript |
| `quick ears` | 0.43 s, still a guess | 0.24 s | 0.71 s | 0.23 s, measured on the robot on 25 December with the quick way for sound |

- Loopy's own words and what it is asked to do have no delay.
- `perceived` hears the room as it was that long ago. The arena hands on rows of sound and beats equally late. A beat says when it falls, so dancing stays on it.
- The age of a cue counts from when Loopy could know of it (`late_s` in `judgment/watch.py`). A bang is no less sudden for being heard late. `SOUND_LATE_S` in `judgment/mind.py` is the same number for Play, and a test holds the two together. `QUICK_SOUND_LATE_S` is that of `quick ears`, and counts while Play's ears really hear by the quick way.
- A reflex gets what Play has: the scene, every 80 ms, and no raw sound.
- `score` lets an answer come as much later as the sense is late, and counts nothing that begins before the first of the evidence could be known. `latency_s` still counts from the event, as a viewer sees it.
- The eyes read all of a tilt and four fifths of a nod, and the chin shakes most: .7 degrees from picture to picture at a metre, more with distance and by half as much again while Loopy turns, when a blurred picture now and then puts it 12 to 28 degrees too low. That is what a person on a display before the real robot came to (25 Dec). Nods and shakes are told by the rules of the live eyes, `nodding` and `gesture` in `perception/watching.py`: in a nod the chin and the height of the face go down together.
- The eyes also go wrong for a while: 5 to 19% of pictures show no face to read, and then there are no angles, not the last ones. A hidden face says nothing about where somebody looks. A chin goes down in every nod, so it has to stay down for 0.7 s to mean that they look at something else.
- Rare mistakes are part of it: a nod where somebody drinks (0.25 a minute), a wave where somebody rubs their face, a bang on the first word of a line (1 in 50), a bang that only its name gives away (1 in 5).
- The filmed people have the head angles that the live eyes read, in `turns-live.json` beside the sprites. `turns.json` holds the older, smaller ones and is no longer read.

## Data flow

```
situation.py  scene script with ground truth ──► stage.py      pictures, tracks (noisy, late)
                                             └─► soundscape.py room audio, own voice, 50 Hz features
                          perceivable prefix ──► rules.py      several acceptable Reactions
Reaction ──► motion_stream.py ──► production Writer ──► plant.py   measured pose
tracks ─────────────────────────────┐
50 Hz features ──► sense.Ear (CPU) ─┼─► watch.Watcher + feel.Feelings ──► rules.py ──► Reaction
words so far ──► sense reader ──────┘                                          └─► how much to mirror, carriage
heads + voice ──► mirror.py, inside the motion stream
trace + events ──► score.py ◄── compare.py runs every controller on the same scenes
```

## Motion stream (`src/loopy/motion/motion_stream.py`, runtime code, numpy only)

A layered animation engine evaluated at 50 Hz. Layers, in order: gaze target tracking, mood posture, skill clip from the motion bank, rhythm, small idle life. Each layer states the axes it owns.

- Changing a layer never resets the pose. The difference between old and new motion at the switch, including velocity, decays smoothly over a chosen time (inertialization). A repeated intent for the running skill continues it and never restarts its phase.
- `refresh(now, command, tracks, audio)` runs every 4 ticks and returns the next 50 ticks as a (50, 9) array. The first ticks, up to the measured admission delay, are the ones already committed.
- `stop` and `hold` take effect on the next tick, discard the editable future and settle with a bounded deceleration. Nothing admitted before a stop can play after it.
- Bring the torso round before or during an expressive clip whenever the neck offset would cost clearance. Shrinking the clip is the fallback. Score acceptance from recorded robot poses as well as from neutral.
- Limit head acceleration as well as speed. The production writer limits only head speed.
- Every horizon is checked with the production clearance, slew and kinematic checks, using real torso history. If it fails, shrink the expressive layers first, then gaze. If nothing passes, settle.
- A gesture made once is never played too small to survive the servo's friction (`READS`). A gesture somebody asked for is played plainly, once, to the side they named (`react(..., asked=)`).
- The gaze stops 7° short of the yaw limit. Parked at the limit, nothing was left for expression and every clip shrank to zero.
- Company (`src/loopy/motion/mirror.py`) is a layer of its own. The head follows the tilts, nods, shakes, sways and leans of one person about a second later and never exactly, and the ears carry the voice. A gesture takes over the axes it uses. A stop, a hold, a freeze or a request silences it. `mirror.strength`, `who` and `lead` switch it.
- Riding along (`src/loopy/motion/ride.py`, as `mirror.ride`) is for somebody who rolls about on an office chair. Head and torso swing after them as one, the head leans into the curve, both ears trail to one side, and it rocks back when they brake. The gaze goes by where they will be, because a picture is .43 s old. Whoever swings to and fro is expected back.
- A glide is somebody who moves smoothly and at one height. It moves the body at once, but it is told of only when they stop or turn back still sitting, so nobody who walks away is told of. A spin shows in the shoulders first, which get narrow (`Person.broad`), and then the face is gone and comes back on the other side.
- A ride begins after 19 cm of travel. A spin needs more evidence than a turn to one side, such as shoulders narrowing to 40% of their original width.
- The rules hear of a ride as the cue `ride`: a game after three turns, back in reach, going round, and dizzy after a whole turn. While somebody rolls, `leave`, `arrive`, `approach`, `look_away` and `tilt_head` about them are dropped. A dance is only broken into for a spin, and not again within 15 seconds. Otherwise it goes on and turns to where they will be, within its 18 degrees: before, a dancing torso was so late that it went against somebody who swung every three seconds. `riding.py` measures all this in scenes that `generate` never draws (`situation.chair_visit`).
- A daydream in a calm mood drifts off slowly, goes over to one side with its ears sunk unevenly, and stays there: its clip is played at a third of its size, or it would sway.
- Beside somebody who has other things to do company comes to rest (`mirror.Rest`), four seconds after their last word, nod or held tilt. A nod or a tilt is followed as before. A look down or aside is followed once, not for as long as it lasts, and soon not at all.
- Then the gaze rests until somebody has gone about 7° from there, and goes in one move. In lively company it goes along with less, because a face dips with every nod: without that nods given back in the visits were a quarter smaller. At rest a torso that made room for company stands for 3 s. In lively company it does not, since that made nods smaller. An ear twitches about twice a minute, and never soon after a gesture.
- Loopy's own motors pass for speech, so only a voice with a pitch moves the ears (`stream_body.VOICED_S`).
- `carriage` is the mood the body rests in. It changes over four seconds, too slowly to be read as a gesture.
- A pose that was drawn for one mood takes on 60% of another when it is lent to it.
- When no plan passes, the chin comes up five degrees as the body settles. Without that room the next plan would fail as well and the body stand there for good.
- An antenna stands at 10°, lies flat at 90° and hangs at 110°. Until 24 December every sad pose moved the ears the other way, so they stood tall.
- `reflex(now, kind, bearing=, size=)` adds a short jump on the next tick, over whatever is playing: `start`, `catch` or `wince`. It keeps every limit, ends nothing, and is refused during a hold and after a stop. `arena.Reflexes` decides when.
- A gesture ends in the pose it reached and lets go after 3.5 s, or 12 s when tender or sad. The scorer's `recovered` wants the old posture back within 3.5 s, so it reads low by design.
- A drawn clip is marked `stays`: the pose at its end is the point of it, and it brings its own mood. A side eye turns away from its target and stays there, so what follows has to bring the gaze back.
- Lowering the head uses up the room the chin needs. Nods, laughs and dances only add height.
- Music is `src/loopy/motion/dance.py`. `Dancer` counts the beats of a song from the first dance on, also while something else interrupts it. When the rules choose the dance again it goes on where the song is, at the size it had grown to. A song is forgotten after nine seconds of silence.
- A dance is a row of moves, each for sixteen beats of the song, four bars: a wide step from side to side, a twist of the torso, a quick shimmy, deep nods and a rolling head. A headbang has the same moves and the deep nods twice, so that no move fills more than half of a minute. `Dancer.figure` has a name for each, and that is what System 2 is told, in the receipt and as `dancing` in its view of the body. Both ears go out on the first beat of a phrase, and in every other phrase the head and torso turn 16 degrees aside. A song with less than 0.68 s from beat to beat is stepped at half time. The ears still take turns on every beat, and it dips on every beat that leaves 0.58 s for it. In a faster song one deep dip on every second beat shows, where a shallow one on each is swallowed by friction: at 125 beats a minute the fitted robot went 3 degrees and 3 mm down, and now 8 to 12 degrees and 6 to 8 mm.
- The moves are the largest that fit in the shell with the gaze 4 to 5 degrees up and that keep to the speed limits. What makes room: a chin that comes up between two dips does so only while the head is straight, and a head that leans to one side looks to that side. The pose of the mood gives up its chin for it.
- `Beat.bar` is there only when the tracker hears that a song counts to three. Then the dance goes from side to side with each bar and dips deepest on its first beat. A headbang to a waltz becomes another dance.
- During a dance the torso stays under the gaze, the pose of the mood gives up its height, the mirror is silent, and the human clip only colours the moves (15%).
- `Beat.sure` says how likely the beat is right. From 0.5 on it dances, and after two bars in any case, but smaller while it is unsure. A beat below 0.15 is hardly one, as under held notes, and takes three times as long. Until then it sways softly and shows neither dips nor ears. To music without any beat it keeps still. Once it dances no doubt makes it stop. A beat below 0.3 that goes elsewhere is not followed for four seconds: that is a break or a roll of the drums more often than another tempo.
- A beat that the tracker is not sure of is told only once music is certain. Talk has such beats too.
- She begins to dance once it is proven that this is a song, and from then on no doubt ends it (`LiveScene`, `proven`). There are two proofs: a beat that has been as sure as 0.5 for more than one look of the tracker, or ears that have been 0.97 certain of the music for a second. A steady machine can be music to them too (0.95, and not for long), with a beat that is never surer than 0.46. Begun a few seconds later the same sound can give single looks that are surer, and about one in four of such beginnings still makes her dance. The beat alone will not do: of 38 songs that nobody had tuned on she then never danced to four or five, nor to most of what one person sings or plays. What has a truly even beat, a loom or a clock, she still dances to.
- While music plays on and only its beat is lost, the ears carry the last one on for six seconds (`Room._carried`).
- Two ears listen in `ear.npz`, one that knows songs out of a small loudspeaker and the one before. Whichever hears music more plainly just now has the word on music and beat (`Hearing._heard`). The first alone took the 19 seconds in which Billie Jean begins for noise.
- A song first counted at half its pace seems slow, and Loopy sways to slow ones. When it proves to go at 80 or more another dance is chosen (`Watcher._settle_dance`).
- `PlainBeat` counts without a net how regularly the sound rises. It knows loud songs that the ear takes for noise, needs six seconds, and says 0.6 for how sure it is. It speaks up only when most of the spectrum has been full for some seconds, since a knock or a machine is silent in between or narrow. Where it and the tracker disagree the tracker has its way: on 71 songs that was right in 94 of 100 cases when it was sure, and as good as the plain beat when it was not.
- While `Beat.build` says that the song builds up it crouches with a third of its size and the ears laid out. After `Beat.drop` it goes as far as it can for four beats, and a phrase begins there. A drop is heard about half a second late, so it lets go on the next beat.
- Without music it keeps to the beat of somebody who dances (`beat_of`), or to one of its own if it was asked to dance.
- "Can you dance?" is an order like "stop" (`judgment/orders.py`). `StreamBody._dance` begins at the words: to the music until that ends, or to a beat of its own until somebody says stop. System 2 hears them too, seconds later, and has `freestyle` for the same thing.
- **Loopy hears itself dance.** On 25 December a song was cut and the body danced on for 24 s, until somebody said stop. Its motors are 15 to 20 dB below a song in the room, but the ear takes their whirr for music (0.67, a song 0.95), and `Music` forgot by 1 dB a second how loud the song had been. With the motors taken out of that recording the end is told after 0.8 s. Neither the beat, nor carrying it on, nor the order in time of the noise made a difference.
- So the ears are told what the body is sent (`RoomEars.moved`) and know how loud that should be (`sound/motors.py`). When nothing louder is heard for 0.3 s, or somewhat longer than the song's own gaps, they tell no beat, and the body stops to listen (`Room._listen`). Without its own noise the room is plain to hear: the dance goes on where the song is, or the song is over. Half a second of that looks like a break, and a tenth of a second like a stutter: the head stops in the middle of a swing. So a gap that the song has had is remembered for about a minute.
- While Loopy's own voice covers the room nobody can tell whether a song goes on, so it does. Until then every remark ended the dance after a second. A song that comes back within a minute is known after half a second, but it has to fill a fifth of the spectrum, which a ticking clock does not.
- The gym makes the same noise from the movement of the plant (`whirr.py`). `episodes.play` has it in every scene, and `hall.py` plays songs that are cut through the whole of Play. Without that noise the old ears passed there, with it they danced on for more than 5 s after 7 cuts of 10. While people talk after the cut it still takes longer.
- **A song that is strange to the ear.** Through a small loudspeaker many a song passes for noise (music 0.1) and singing for talk (0.6 to 0.9). Then only `PlainBeat` keeps it alive, and a roll of the drums or a sung line ended it while it was as loud as ever: 10 wrong ends in 15 minutes of recorded music, now 1, which is a fade just before the end. `room_worker.Same` learns how loud a song is in each band while it plays, and asks how many bands are still filled. That tells a song from talk in every recording it was not fitted to (area under the curve 0.99). A song that is known to be back begins with the tempo it had (`PlainBeat.back`), and the dance goes before a bow or the jolt of its first beat (`rules.plays_on`).
- "Dance while there is music and freeze when it stops" is a standing rule. Between two rounds the body keeps the pose it was cut in (`stream_body.STATUE`), and what ends one rule's performance may begin another's. While she plays at holding it her ears shiver now and then (`stream_body._shiver`, `MotionStream.shiver`). A stop or a pose that somebody wants held never does.
- "Go", "go on" and "again" mean the dance that somebody has stopped in the last two minutes, if there is still music or they had asked for it, and nothing at any other time, nor in a sentence that goes on (`orders._AGAIN`). They bring back the standing rules that the stop ended as well.
- The body stops where it is when the music stops, and holds that. When the beat is back and nothing else has begun it goes on, and one that was asked for goes on by itself after two. Under Loopy's own voice only the ears dance (`MotionStream.voiced`).
- Learned retiming and residuals plug in as an optional callable with bounded output. The engine works without them.

## Judgment

- **The working choice since 25 December: `rules.py` runs live and only the evidence is learned.** `sense.py` says what is happening, from sound and from the words of a line so far, each with its certainty. `Watcher` asks it through `meaning(begun, now, own)`. On 90 fresh dev scenes it answered 57% of the lines that ask for an answer with a fitting gesture, against 10% for a network trained to copy the same rules on 1,010 families, and 68% when the script tells. A changed rule needs no training. `mind.py` stays for comparison.
- Whatever Loopy sees is seen from the measured pose. Give perception `Trace.poses`, never the command.
- A System 2 request has the body until it is over, as in Play (`performing.py`). The judge's own reactions are refused meanwhile and those ticks carry no labels.
- Branches of one opening share their delays, so whole episodes are identical until they part. A test compares every array.
- The rules receive only `perceived(situation, t)`: what has been audible or visible by `t`, after delays, with uncertain labels. They never see `Event` records, future speech or hidden identities.
- Situations come in families that share an opening and then diverge. Labels before `diverge` must agree across siblings.
- Several reactions are acceptable, ignoring included. Score against the set.
- Repetition matters: the second and third identical noise deserve less.
- What people do all day without meaning Loopy (a lean, a tilt, a raised hand) is remembered for two minutes, and only the first gets more than an ear. Hands that move together clap only if there was a sound.
- A camera that stands still tells nothing of anybody. The judgment goes on for six seconds with what it knew, unless the face tracker gets newer pictures.
- A voice belongs to somebody in view, or seen in the last 6 s, unless two readings of its direction agree that it comes from elsewhere. In Play the diarizer tells voices apart, and once it is plain whose one is, that counts for more than a direction, which often says ahead of what comes from the side (`whom.Whose`). Lip motion is only a supporting cue.
- Loopy is with one person at a time (`whom.Whom`), and gaze, following, company and mirroring all go by that: whoever was chosen for it, or else whoever last greeted it, called it, waved at it or spoke to it. It turns to nobody because of an answer that somebody else gets, so it does not look to and fro between two who talk to each other. Whoever was chosen is waited for where they were last seen for 20 s of looking. Others who greet it meanwhile get a look and an answer.
- In Play a sound is where all the fresh answers of the microphone array put it together, each with the head as it was then (`judgment/whence.py`). It keeps the chance of every place round Loopy, in degrees of the room, with the array's faults in the model: "ahead" for what is to one side, 27° or 58° left for no reason and most of all of what is faint, and now and then anything. A noise adds to the last one like it, and a voice to an earlier one from out of view. Faces count for a voice, and so does a picture with nobody in it.
- Front and behind are one angle until the head turns. While both are open, `Heard.other` and `Voice.other` name the second place. When the sound goes on or comes again, Loopy cocks its head and turns it 20° once in twenty seconds (`rules.wonders`), and what it hears next decides. Then it turns there, as far as it can. Far to one side it looks at once, because that turn tells as well. It does not wonder about what somebody in front may have done, nor while it is held or was asked to stay with somebody. In front is five times as likely as behind to begin with, and an empty picture there leaves two to one.
- Without a place nobody knows where a noise was. Then Loopy pricks its ears, and after a fright it listens with its head to one side or looks round. Height is never told: a cocked head shows it only to whoever knows the direction already.
- What people say to each other is for them (`meant.Listener`). It gets an ear, or a look at whoever has begun, less often the longer they talk (`overheard`), and no answer. What they say about Loopy goes home once or twice and then no more (`about_me`): caught or shy after blame, proud or shy after praise. Shown to others, perhaps through a telephone, it puts its ears up and keeps its face still for two seconds. A sad line, a stop and a joke are answered as ever. As long as nobody can tell whom a line is for, everything is as before.
- Somebody who calls it from where it sees nobody, or says that they are behind it, gets a turn towards the voice and on to that side as far as it goes (`StreamBody.seek`). It ends as soon as a face comes into view there, and System 2 is told which way it turns.
- Something loud that has no name, a whistle or a single clap, is worth an ear, and a look if it comes from one side and from nobody in view. Every noise told of in the 15 s before it counts against it, whatever that was.
- The gym's array is kinder than the robot's: `perceived` always has a direction, and is wrong once in sixteen times. So the gym says nothing about how well Loopy finds a noise.
- While somebody gives sad or sharp news, and for 5 s after, only being called, stopped or told off turns Loopy away. A bang gets a wince.
- Bangs that go on she gets used to (`LiveScene._like`). One that is no louder than three others in the last quarter of an hour counts like the fourth of a row. A louder one is news. Bangs within 15 s of each other count once, or a single row of them would pass for a machine and the next bang would be no news.
- Loopy dances to nothing less than a plain beat. The ears tell of one only in what is likely music and fills enough of the spectrum (`Room.FILLED`), because a fan or its own motors can seem to have a beat, and `LiveScene.pulse` believes it once it has been sure for a quarter of a second. Until then Loopy pricks up its ears once and keeps still.
- Whatever it begins by itself again and again it leaves alone for a while, each time for longer (`watch.RESTS`): looks and a dance to a plain beat excepted. Each start is told to System 2 with its reason.
- Told to stop while it dances of its own accord, it stands still like after any other stop, and does not dance again to that song unless somebody asks for it.
- One song, one dance. The first one to a plain beat is settled for the song (`Context.dance`), whatever comes between. The next song gets another more often than not.
- Once Loopy dances to a beat the dance goes on until the song ends. Whoever waves, comes in, talks or does something small gets its eyes and nothing more. Only a bang, an alarm, its name, a stop, a sharp word or somebody in distress break in (`rules.breaks_in`), and afterwards it goes on. Sadness suppresses dancing.
- When the music stops it holds its pose for two seconds, since it may be only a break, and then takes a bow.
- After 1.7 s with a sound, a thing or an empty place, longer if the way there was long, and after 3.2 s with somebody else, the gaze goes back to whoever Loopy is with.
- What Loopy does for itself in a quiet moment gives way at once to anything it notices. An answer that has just begun is finished first.

### What it is up to when nobody needs it

`pastime.py` decides, `rules.quiet` plays it, and nothing about it is trained. It drifts between a daydream, a visit to something in the room, a walk round the room with its eyes, the light in the window, its own ears, a soft look at whoever is there and a nap.

- Between two of these nothing moves for about half a minute, 12 s at least and 150 at most, never the same and the longer the more it has moved in the last ten minutes. It makes at most four clear movements in a minute. Something new does not have to wait.
- A walk goes out to 58° on the side where it has not looked for longest, or alone all across the room, high, level and low, and stops where there is something. Its looks have a tempo below 0.1, at which the gaze takes its time (`motion_stream._aim`), and a place of its own choice, named with a `~`, may lie as far aside as head and torso get together.
- Whoever is there and has had neither eyes nor words for Loopy for a few seconds is busy (`watch._minded`, `rules.Context.busy`). They get no nod, tilt or lean, the body does not go along with them, their noises get an ear at most, and it rests with them in the corner of its eye and its face elsewhere. `Person.contact` says whether they look into its eyes. Without it a head turned by more than 10° looks past it, and one that comes round has to stay for half a second.
- To look at somebody and wait is to ask for something. It does that in one way only (`pastime._show`): it has found something new, looks from there up at them with both ears high, back and at them again, waits three seconds, and goes on alone. At most once in 15 minutes, only if they have had time for it before and since the last time in vain, a minute after the last word and 20 s after the last sound.
- It is curious about real things only. `perception/curios.py` lays every still picture onto a map of the room, a cell a degree, by where the head was as it was taken. A spot is what stands out there by colour or light, and news is what looks different from the last time the head was turned about that way, and like nothing within 3° of there, for three looks in a row. A thing at arm's length looks displaced by as much when the head leans. In the gym `idle.Eyes` draws the pictures it needs, and otherwise the things that the tracks know have to do.
- People are cut out before anything is kept, by where they are in the room and with room for their arms, for 25 s after they were last seen. The map is in memory only and gone when Loopy sleeps.
- A visit leaves a quarter of the interest and the rest comes back in about five minutes. What is new or was moved comes first. What pleased it is a favourite, and it returns there sooner. It never stares at a face.
- Somebody is there once they have been seen for 1.5 s, because the eyes take a cushion for a face now and then. Whoever is not to be seen for 3 s though it looks their way has gone.
- Nobody is stared at. After 35 to 60 s of looking into a silent face it looks at something else for a moment and comes back, whether they nod at it or not.
- Whoever is there stays in the corner of its eye. A daydream goes 20 to 31° past them, and after a look at anything farther away it comes back there, and not to their face. Before, the person beside it was out of its view in 28% of 32 quiet scenes, for up to a minute at a time, and 8 of 20 waves fell into that.
- A voice is company, whether anybody can be seen or not. No pastime begins within 20 s of the last word of anybody, Loopy and requests included, and the first word ends one: it turns to the voice, or straight ahead if nobody knows where that was.
- Somebody who has looked elsewhere for 4 s and then up at it for .6 s gets its eyes, whatever it was looking at, and has caught it if it was dreaming, once in 90 s at most.
- Whoever was there when it turned to something else is there still: what is said from their place within 40 s is theirs, and is weighed as if they were in view.
- System 2 gets no label for each look. It gets an account in words when the kind of pastime has changed, and not more often than every 150 s, and all of it again after a compaction (`providers/gpt_keepsake.py`). It is invited to say something small by itself only when somebody has just looked up for 1.5 s, nobody has spoken for 3 minutes, and not again within 8.
- A toy would be a `Thing` that it is fond of from the start and does not tire of.
- `python -m body_gym.v70.idle OUT [--beside] [--works FROM TO] [--contact]` plays whole minutes and counts what moved.

### Orders, and when each one ends

A stop means stop now. Holding still lasts only as long as somebody asked for it.

| How it begins | At once | When it ends |
|---|---|---|
| Somebody says "stop" or "hold still", or asks for a look and to stay like that | the body brakes, and all that was asked for or decided before is dropped | with a release, a new request or sleep, and after 20 s in any case (`facts.HOLD_S`, in Play the lease of the request). Talking to Loopy does not end it |
| The ear for stops (`sound.stops`, whose weights are not in the public repository) has heard "stop", "freeze", "hold still", "wait", "halt", "ruko" or "bas" while something goes on that somebody asked for, or a dance or a copy of its own | the body brakes and everything waits where it is. Nobody is told yet | once somebody has written the word down. If it was an order, half a second without a further word makes it the stop above. If it was none ("stop by the shop", "don't stop"), it goes on from there and nobody hears of it. Words that had been said before it, which come late, change nothing. The quick recogniser often has the word and gets a name or a pause before it wrong ("a cake Lukey stop" for "Okay, Loopy, stop"). So its line undoes a stop only if it says why (`orders.explained`), and otherwise the body waits for the conversation, which has the last word: it writes pauses down, so an order reads like one there. It has nineteen words of twenty 2.1 s after they were said. If it has nothing by then, a word that the ear was sure of, or that both have heard, was a stop. If it has one other word there, that was it, and no stop. If it has more, somebody was talking on, and of two people at once it writes down one: then an ear that was sure is believed. One that the ear was not sure of and nobody writes down was none after 1.5 s |
| The same while Loopy is at rest or only talks, and only if the ear was sure | the body holds | after 0.6 s, or 2.1 s if it was "freeze" or "hold still", unless words say by then that it was an order |
| A step that holds its pose: `freeze`, `hold`, `hold_s` | the pose stands | with its own time or its next cue, and always with the performance |
| Somebody talks Loopy down, or its turn is taken back | the body brakes, and all that was asked for or decided before is dropped | at once: it looks at whoever is there and goes on judging |
| Somebody asks for a look to one side, up or down and says no more | she looks there, keeps still for 1.6 s for the picture, and then goes on looking there alive (`look_around.Stay`) | after 8 to 12 s without a word, when somebody calls her or wants something else, and with the lease of the request in any case. She turns back to whoever she is with |
| A performance is cut off: cancelled by an event, out of time or lease, replaced, or the planner failed | the body brakes and lets go of every pose it held | at once |
| A performance has been carried out | its last pose stands, and a dance settles | after 2 s, sooner for a bang, an alarm or its name |
| Sleep | all of the above ends, and she lies down in one movement (`body.LOW`) | the next wake begins with a new motion stream and an empty scene |
| The stream fails three times in a minute | she stands still and does only what is asked for by name. Gemma is not loaded for the stream | when the stream is back, or she is put to bed |

A stop also counts for the 5 s after a performance, a dance or a copy has ended (`stream_body.SHOWN_S`): whoever watched it still sees an ear or a look move, and all of that stops too. `judgment/orders.py` knows the orders in English and Hindi, in either script, and takes none that is negated, quoted, for later or about something else. A word that it does not know makes a line something else, in whatever script it is.

The ear for stops needs no words, and so no recogniser and no model that takes its time (`StreamBody.doubt`, `BodyPolicy.in_doubt`, `Motion._wait`). A brake takes about 0.15 s and never leads through a change of direction: from the next tick on every axis only slows down.

While it holds still nothing moves the body: no reaction, reflex, mirroring or change of posture. Loopy goes on watching.
One answer says whether that is so: `StreamBody._held` in Play and `Performer.still_until` in the gym. The judgment gets it as `Perceived.held`. `Perceived.orders` only tells what was asked last, and nothing may conclude from it that the order still holds.

### Who is who

- `with_whom.Names` is the one rule. A new track is somebody known if they were lost before it began, about there (`watching.apart` under 14), and not gone. Gone means five seconds of looking where they were, or forty seconds of looking elsewhere. Two in one picture are never one. The next visitor there is new, and arrives.
- The eyes, the face tracker and `Names` measure and pair with the same two functions, `watching.apart` and `watching.one_to_one`. The mirror and the gaze take the names as they come.
- A line belongs to whoever stood there when it began. They may have moved since.
- A name in a request is a real name or a label from System 2's dashboard, or a side. If nobody goes by it, System 2 is told so and nothing moves.
- A picture tells nothing about the room while nobody knows where the head was when it was taken, or when it shows the same as the last one from another place.

## Where reactions come from

`rules.py` holds hand-written reactions based on Loopy’s personality profile. There is no language model generating target reactions.

An answer is made in this order:

1. `feel.py` keeps one causal state: valence, arousal, exploration, ease with each person, hurt, somebody's sadness, the last show and how it landed.
2. The rule for the strongest cue lists whole answers with weights. Target, feeling, size, speed, pause and hold belong together.
3. `manner` changes them, one line for each reason, for a family of gestures. There is no table of persona by event by mood.
4. `vetoes` removes what is out of the question, the running gesture included. Nothing brings it back.
5. One answer is drawn, once. A `second` beat may follow, if the moment still asks for it.

`mirroring(x)` says how much to go along with the person, and `carriage(x)` which mood the body rests in.

For `unsure` rules, the `picks` table adjusts weights using preferences from blind comparisons of rendered clips.

Phases mean:

| Phase | When | Skill |
|---|---|---|
| `wait` | nothing is playing and nothing should start | `still` |
| `start` | begin something, replacing what is playing | the new skill |
| `continue` | carry on | the one playing |
| `revise` | same skill, new target, size or tempo | the one playing |
| `finish` | end early and settle | the one playing |

## The bank

`bank_build.CUTS` and `DANCES` say by hand which seconds of which recording show which skill. A recording serves one skill. Gestures without a good human take are drawn, three takes each. Clips are fitted looking 8° up, where Loopy usually looks. A size only scales a gesture, it never chooses another recording.

## Standing goal

[EXPRESSIVITY.md](EXPRESSIVITY.md) explains how to check whether a change makes a gesture easier to read.

## Evenings that nobody had

`dream.py` makes up evenings of 20 minutes to two hours and plays them through the whole of Loopy on virtual time, about six times as fast as they last: the host, the writer, the policy, the stream, the judgment and the fitted motors are real, and in a fifth of them the ears. People come and go, tease, quarrel, cry and work for two hours without a word, a machine is slow, a link is lost, a hat is put on, and half of all requests are overtaken by another. `dream_checks.py` watches every tick for what must never happen, and `tests/test_v70_dream.py` plants each of those faults and asks whether it is found. An evening depends on its number alone, so whatever was found there can be looked at again. What it cannot tell: whether anything was fun, and how well she sees and hears, because eyes and words are made up.

An evening needs a book of lines, which `dream_book.py` makes. It starts from lines that models have written and labelled with `lines.py write` and `lines.py label`, and none of them are in the repository. Two more things aren't there either, and it says so and goes on without them. Without a trained line reader she takes every line for plain talk, so the rules for jokes and bad news are hardly tried. Without the recorded sounds and voices no evening has real ears, and they are told what there is to hear.

`dream_wild.py` takes only her judgment, without a body, through half hours that are wilder than any evening, at about fifty times real time on one core. An error there leaves her dull until the next wake. Run it after every change of her rules or pastimes: a hundred scenes take a few minutes. Each scene has its own mixture with some things missing altogether, because with everything at once it did not find in 60 hours a fault that needs an almost empty room, and so it takes 34.

## Splits

`split_of(name)` assigns every asset and template. People, voices, sound classes, songs, objects, one room and instruction templates are each split independently. A situation is `sealed` only if every asset in it is sealed or neutral, and `train` only if every asset is train. The sealed set is generated once, hashed, and scored once per release candidate. Use `dev` for all iteration.

## Rules

- Never use offline beat truth, future audio or event records as a model input. Tests must overwrite the future and show identical features.
- Sounds: only CC0 and CC-BY FSD50K clips, with attribution kept. Motions: only libraries with a stated licence.
- The scorer reads broad kinds of movement, so moving at the right moment toward the right thing earns most of `answer` even with the wrong gesture. The blind control reaches nearly the rules' own `answer`. Read `choice` beside it: was the movement Loopy reports one of the fine ones?
- `dance_sync` judges a dance bar by bar, on the axes that dance in it, and only while nothing else called for an answer, nobody spoke and nobody was sad. 0 is what other songs of a like tempo would have got from the same movement, and hits between the beats count for nothing.
- `understood` says that Loopy decided on a fitting gesture for a line. `answered` says that it also began, was meant for whoever spoke, and could be seen in time.
- `tilt followed` and `nod followed` compare Loopy with the one person it keeps company with, at one delay for both, and leave out what is too small to see. `size` beside them is how large it was, 1 being as large as theirs.
- Characters are never named after the two source characters in any product string.
- Paid calls go through `ledger.reserve` and `ledger.settle`.
- Play recordings are private. Never commit media, transcripts or anything derived that contains them.
- Large generated files live outside the checkout. Set the catalog and asset paths in the individual gym modules for your installation.
