# Architecture and source map

[Loopy in motion](v70.md) covers the optional streaming body, the comparisons and how to try it. Play defaults to `plans`.

![How Loopy works now](diagrams/how-loopy-works.preview.png)

The picture shows Play with `--body-motion stream` as it ran in the trials, and where its models come from.
The line reader, the quick words and the ear for “stop” are not supplied, telling speakers apart is off by default,
and [the list](v70.md#what-you-get-and-what-you-dont) says what a fresh checkout has. Its source is
[how-loopy-works.excalidraw](diagrams/how-loopy-works.excalidraw), which opens in excalidraw.com. The earlier design is preserved as a [preview](diagrams/lora-inference.preview.png) and
[lora-inference.excalidraw](diagrams/lora-inference.excalidraw).

Loopy runs from an editable checkout. Python owns devices, immediate admission,
lifecycle, and the sole 50 Hz motor writer. The Node coordinator owns durable
cognition, memory and bounded research workers. Its Pi extension is the operator UI.

| Python package | Responsibility |
| --- | --- |
| runtime | Composition, settings, host, manager and recovery |
| contracts | Immutable observations, activities, embodiment and situation |
| motion | Geometry, trajectories, expression and the sole motor writer |
| devices | SDK media, audio ingress/playback and health |
| perception | Tracking, identity, diarization and dashboard |
| behavior | Local interpretation and wake policy |
| judgment | Scene interpretation, addressee, reaction rules and idle activity |
| providers | GPT-Live, Gemini Live 1, Gemini Live, Duplex, Robotics ER and inference adapters |
| coordination | Python/Node process and protocol boundary |
| operator | Commands and private control socket |
| recording | Session capture and timestamp instrumentation |
| book | What she knows from before today: its files, her album and dreams, the night that writes them, and her store |
| history | The words and pictures of earlier talks, searchable on this computer |
| curious | What she reads and wonders about by herself |
| prompts, sound | Character text and audio expression |

Start with `runtime/app.py` for composition, `runtime/host.py` for ownership,
`motion/motion.py` for motor writes, and `providers/gpt_live.py` for Play.
The latter shares session and playback machinery with `providers/gemini_runtime.py`.
The coordinator groups protocol, memory, cognition and operator code under its source tree.

Only one app may have the robot. `devices/devices.py` names the two locks for that in `robot_locks`: the
checkout's `.reachy-app.lock`, which every worktree of a repository shares, and after it the robot's own in
`~/.local/share/loopy/locks`, named after its hardware ID, which every repository on the computer shares.
`robot_owner` holds both or neither. The app and the tools that need the robot to themselves take them there.
The simulator and a rehearsal have another robot and leave the robot's own lock alone. The Linux machine beside
a Mac doesn't see the Mac's locks, nor the Mac those in there. So in there `robot_owner` takes each of them on the
Mac too. `launch.sh` and `stage.py` go on on the Mac, where the app takes them, and hold only those in there. After
a stop the manager waits for the lock that the app has named as its first, since that one is given back last.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/after-you-still.webp">
    <img src="illustrations/small/after-you.webp" width="400" alt="Loopy and a butter-yellow bird take turns bowing to one another.">
  </picture></a>
</p>

`providers/gpt_tools.py` advertises the host's available functions to GPT-6.2
Astra through GPT-Live Responses delegation. `--helper-model` and `--helper-tier` choose
another model and speed, `--helper own` asks it with a short question instead of the whole
session, always with the name of whoever is speaking if she knows it, and `live_media.helper` in the status counts what that has cost. Only a completed function call
bound to the current speaker turn can authorize an action. The host checks
arguments, scope and duplicate calls before dispatch. Captions supply context
and timing. With the streaming body every call gets a result, because GPT-Live
passes nothing on any more while one is missing. A movement belongs to the turn
in which it was asked for, however late the voice passes it on. It is carried
out although a cough, small talk or somebody else's words followed. If those
words may take it back, or came long after it, the backend is told what they were
and decides. A call waits up to 0.8 s for words that were spoken and are not
written down yet. A second movement of the same request waits for the first. With
music in the room a turn can go on for minutes, so a new wish in it counts as one of its own. Whatever is not done comes
back with the reason, for the voice to say. A request that the voice hears and
neither answers nor passes on, or in which the backend finds nothing, is brought
up once more after four seconds. One thing does not wait for a call, besides a stop: `Loopy, go to bed`, or `go to bed`
after a good night with nobody else there (`judgment.orders.to_bed`). With the streaming body the app sends her to sleep by the words, 0.6 s after
the last of them. If she has not said her own good night yet, the host waits for it, 2.5 s for its beginning and 6 s in all, whether the words or the
helper sent her. A "stop" or "don't go" meanwhile keeps her up. `app.log` has a line with the time,
the outcome and the reason for each call.
`motion/dialogue.py` gives Gemma short conversational cues. The
writer records starts and outcomes in `motion/movement_events.py`. The host
passes these to the current provider outside the motor loop.

GPT-Live's instructions are put together in `prompts/play.py`: who Loopy is and how
she is with people, then what she can do (`prompts/play_functions.py`), with a
paragraph only for what is there. She knows no names of functions. Which one is
called, and with what, is the backend's business (`providers/gpt_tools.py`).

`providers/live1.py` is the second voice for Play, Gemini Live 1. It shares with GPT-Live
what belongs to the body and the room (`PlayProvider`), and differs in the talk itself. There is no
helper behind it: the model calls the functions of `gpt_tools.py` over its own
connection, and `providers/live1_turns.py` reads from the words what a line asked for, so
that a call made too late or for somebody else is refused. Notes about the room wait for a pause. A
look into her book holds back what the model has begun to say until the answer is there. Its
instructions are in `prompts/live1.py`. `book/trial.py` gives the whole app a private copy of what she remembers, and a
store that refuses every call but a question. At the end it checks that nothing of the original has changed.

With the streaming body the voice and the body ask one judgment whom a line
was meant for: Loopy, somebody else, somebody else although it is about Loopy,
or nobody can tell (`judgment/meant.py`). It adds up points from the words in
English and Hindi, who looks at whom, who spoke before, a telephone and whether
anybody else is there at all. Whatever somebody says after a pause of half a
second is weighed for itself, since a remark to one and a question to Loopy often
follow each other. When nobody can tell, she answers. Only while people talk with each
other, two voices in turn or with their eyes elsewhere, does a line need something in its
favour. Whoever has just been talking with her still is, until they turn to somebody else.
The voice keeps back a reply to what people say to each other before anybody hears it, and
tells the model which of its words that were, or it would wait for an answer to them. A
sentence that has begun aloud is finished, unless somebody speaks to her or says stop.
While she is shown to people (`Listener.shown`), voices out of a loudspeaker are company, and people who go back to talking with
each other, or a "shh", end it, and so does a minute in which nobody but one person has been seen or heard. The voice is told once that it begins and once
that it is over. A voice is learnt as somebody's only from their side, so
a call or a film beside the only one in view is not theirs. With one person there nothing waits. In company a reply waits for the last words, 1.2 s at the
most. A question that was plainly for Loopy and has had no answer for 3.5 s is put
to the voice once more. A request made by a line for somebody else is not carried
out, and nobody else's "no" takes one back. A look is not put off because people talk on,
and takes more than a "no" to be taken back (`gpt_tools.only_looks`). A detected stop takes
priority even if the speaker is unclear.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/between-us-still.webp">
    <img src="illustrations/small/between-us.webp" width="400" alt="Two friends lean across the table to look at Loopy. Loopy looks from one to the other, then sneaks in a second glance.">
  </picture></a>
</p>

GPT receives
silent context updates for meaningful motion, the current target, notebook
changes and memory receipts. Only the active session may act on a result.

With the default `plans` body and installed Gemma v62 checkpoint, Play uses the playful speech
setting. `motion/body_policy.py` keeps a spoken gesture interruptible
across punctuation in the same reply. `motion/speech_motion.py` gives
compatible nods, shakes, questions, pleased reactions and bows a clearer
shape. The controller checks the original first, then the variation. Each
gets independent servo history. Cached geometric lookups last one proposal.
If a selected expression lacks clearance, the controller trades some upward
pitch for roll and fits the constrained parts of the path. The antenna
targets stay intact. A starting pose close to the rim first releases a
lingering dip or lean during idle gaze.
When Gemma returns silence, two local cues can perform a change of speaker
or a self-correction from audible words. A quotation leaves Gemma's semantic
speech mark free. Every path still goes through the single motion writer.
The [interaction study](../research/body-gym/body_gym/interaction/sequence/README.md)
separates this small Play change from the experimental learned controllers.

In Playful, a direct request for an emotional reading binds to one audible
reply. The local controller can choose joy, sadness, surprise or a neutral
reading even when the words of the line stay identical. This works without
the optional learned director. A new speaker or a cut can still interrupt
the gesture. Incidental body plans wait while the beat is active.
Compare `body_controller.speech_decisions` with `movement_events.recent`
and the robot measurements to distinguish selection, output and motion.

[Stage C](../research/body-gym/body_gym/interaction/acting/README.md)
adds two independently selectable local models. The speech director uses
features from the existing Gemma speech pass to choose how to deliver a
line. After a quotation it can wait for Loopy's own stance in the next
audible clause. A result requested during the final word can arrive up to
120 ms after natural playback ends. A cut, newer turn, changed words, hold
or competing owner cancels it. The camera model scores recent face angles
and size changes on fresh exposures. The tracker still sets direction,
tilt, lean and return. Both feed the existing motion writer. Clearing both
file paths restores Playful and the usual tracking reflexes.

Play’s spoken character and capability descriptions live in `prompts/play.py`.
The Chord worker uses Astra for web research and memory consolidation.
The local notebook persists across sessions. `providers/memstore.py` is a
separate, explicit MCP connection in the Python app. Each conversation owns
its personal thread. A workspace check-in uses a separate service credential.
`providers/rollups.py` resolves spoken topics and builds single-use proposals.
The provider checks scope, the next utterance, expiry and delivery of the
proposal before a change. It re-reads the subscription before submitting it.
New speech withdraws an outstanding read. A write with an uncertain result
is never retried automatically.

The models run in processes of their own, each behind a pipe with the same questions and answers whoever runs it.
`runtime/backends.py` picks that program: PyTorch and MLX as on the Mac, or with `LOOPY_BACKEND` onnxruntime or
llama.cpp for converted files, which Linux and Windows can run too.

On the Mac, `perception/reading.py` runs Vision on request, off the motor
and audio loops, using the existing pre-WebRTC image. It opens no camera.
Only the current turn can receive the result. Retrieved notes, rollups and
camera text reach GPT-Live as evidence and cannot directly invoke actions.

With GPT-Live and the streaming body, `perception/voice_view.py` takes the
eyes' exposure estimate or a synchronized simulator pose at camera ingress.
One worker keeps only the latest waiting picture. It draws on a private copy
while the camera encodes the original, first the line and then names and
things. A second worker adds the optional MuJoCo figure, so that graphics that
hang cost nothing else. Names come from the keepsake, where people say them, and
from `perception/faces.py`, and each stays with the eyes' track that it was given
to until it is said again or the face is another. `CameraTrack`
takes a ready picture only for the same wake, source sequence, time and size,
and none from before something was forgotten. It never waits for marks. Reading,
recognition, ER, keepsake and the clean camera archive keep their original
pixels. The recorder saves a separate copy of what the track submitted
before H.264. Submission cannot tell us which frames the service sampled.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/firefly-still.webp">
    <img src="illustrations/small/firefly.webp" width="400" alt="A golden firefly circles over Loopy’s head. Loopy looks towards the light.">
  </picture></a>
</p>

In Play a `find_object` call assigns the head to Robotics ER. ER sees the
same camera image and aspect ratio as the local tracker. A proposed point
needs the original tagged frame. A missing frame, a conflicting label or
an incompatible color cannot start a track. Once the tracker has a live
point it follows through the same motion writer. Face pursuit and mirrored
tilts resume when the head is free. Explicit movement requests can preempt
a search or track.

With `--body-motion stream` Loopy is with one person at a time, and her
gaze, company and mirroring all go by that (`judgment/whom.py`). Whoever
greets her, calls her or talks to her is that person, and stays it for twelve seconds after their last word to her, also while she
looks elsewhere. What the other one says to them meanwhile, or what nobody can place while she is answering, gets a glance and no more. In a long sentence of
her own she glances at the other as well. `follow_person` lets
the voice choose somebody instead: whoever asked, the other one, a side, a
face the gallery knows, whoever is talking, or each in turn. The receipt
says whom she is with, or who is in view when nobody fits. A quiet local
update lists who is there from the left. The fixed plans do not offer it.

Who says a line is settled by three clues, once the gallery of voices knows whose
it is (`perception/voice.py`): the voice, lips that move, and where the microphones
put it. None of them outvotes the two others (`Watcher._vote`). A voice whose owner is
not in view belongs to somebody out of view, however long ago they were seen. If they
call her, by name or with "over here", she turns to that side, where they were last if
that is known, and looks on until she sees them. `follow_person` does the same for
whoever asked, the other one or a name. The voice is told in one quiet line who is
speaking, each time it is somebody else and more than one person is about. The votes on
the last six lines stand in the status under `body_controller.stream.mind.votes`, and what
the last turns scored under `diarization.voice_recognition.lately`. Without the gallery,
or for a voice that is not in it, lines are given out by direction and lips as before.

With the streaming body, `runtime/lookout.py` ties looking around together.
`motion/look_around.py` plans the stops. `StreamBody` plays them as it plays
a performance, so every stop, hold and lease ends them. A direction that
somebody only asks her to look in is such a plan as well (`Stay`). With `--keeps-looking`, which is
on by itself with this body, it is a `Watch` (`motion/keeps_looking.py`), which also takes over from the object track as long as
the thing stands still, and outlives that track. `perception/views.py`
takes the pictures. `Stills` waits until two pictures in a row show a still
head, dates the picture by its exposure and publishes it on the hub for
everybody. `Views` keeps one picture for each direction in memory, with the
words used meanwhile.

A `find_object` call is one `runtime/seek.py`. `Likely` holds how likely the
thing is to be in each direction, from its remembered place, what was said
and what has been looked at. The next view is the one that promises most for
the way there. The head turns on while Robotics ER still looks at the last
picture: each picture is a request of its own (`providers/er_glance.py`), and
one that shows the thing calls the head back. An older picture does not call
it back to where it has just been for nothing. A thing whose looks and place
are known needs no request at all, but only by the words that it is known by:
a red mug is not the blue one. For "the other one", the one that was found is
painted over in every picture before ER sees it. The streaming ER session
stays for the other modes. A track still needs a point in the live picture,
and passes the same gates.

Things and places are in one list, in memory only, `Thing` in
`perception/keepsake.py`: a name, a direction, a small picture, when it was
last seen there and how sure that is. What the voice picks is put right by
one ER request in the background. Whenever the head rests, the lookout
compares what should be in view with how it looked, without any service, and
forgets the place of what is plainly gone. The name stays. What moves or is
held has no place. Close things shift by a few degrees when the head turns,
because the camera swings with it. `Calibration.settle` allows for that.
`Keepsake.marks` gives the names of people and things and their places in a
picture, for whoever draws them.

`perception/faces.py` knows people by the face, on this computer alone and only
those in the gallery, who have said yes. The eyes find the heads, YuNet the
points of a face and SFace makes 128 numbers of it, in a thread of its own and at
most four times a second for each head. Three clear views that agree give the
eyes' track a name. The keepsake takes it over and tells the voice once in a quiet line.
What others say about that face changes nothing: it is kept as a claim, the voice hears of
it once, and the name stays. Only whoever it is can take it back, and then she asks once. A
face that the gallery does not know is called what people call it. The keepsake has no picture of anybody.

Every direction is measured from Loopy's foot. `perception/footing.py`
notices when somebody turns or lifts her. The motion sensor in the head only
raises a doubt, which hides every place. Then the points that a picture
shares with those from before say by how much Loopy was turned, and all
places turn with it. If nothing fits for a while, they are let go. With
`--held`, which is on by itself with a camera, `perception/held.py` tells from people's words, that sensor and its
gyroscope whether somebody has her in their hands. `StreamBody` then keeps her
torso still for them.

Whoever chooses `--decide on` with Gemini gets three more answers with every line:
whether somebody takes her in their hands, what her eyes are to stay on, and
whether a game on her chest is over (`ALSO` in `judgment/decide.py`).
`Quick.signs` hands them to `StreamBody`, and the fixed words go on beside them.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/empty-nest-still.webp">
    <img src="illustrations/small/empty-nest.webp" width="400" alt="A blue feather drifts down to an empty nest. Loopy lowers one antenna and a breeze carries the feather back up.">
  </picture></a>
</p>

`perception/room.py` keeps the pictures of the room and when a look last
recognised it. Without `--places` that is the only part of this that is written to the disk. A look works
on a copy of the points in another thread. Its result counts only if nobody has
raised a doubt or asked to forget the room meanwhile. A picture waits until the
live eyes have looked at one that was taken after it, so that it is known who
was there. `providers/gpt_keepsake.py` opens each connection with the card of
the room for half a second, in the second before the app asks for a greeting.
The portrait on it is `assets/portrait.jpg`, drawn once by `tools/dev/portrait.py`.

With `--places` `perception/home.py` does that over days: a few pictures of each
visit, with everybody painted over who is found in them, and the points of each
place at which she has stood. `providers/where.py` sends those of two or three
visits to a large model when somebody asks where something is or was, and never
for a wish of her own. [The guide](operation.md#what-she-knows-of-her-home) says what stays
where and how to delete it.

With `--body-sounds` `motion/aloud.py` gives some movements their noise. The
movement has the clock: `sound/body_sounds.py` finds in each clip where the head
rises and sinks, and lays the pieces of a noise there. It also knows when she may
make one unasked. The sounds are not supplied. Without them nothing of this runs, and
neither the voice nor its helper hears of it. `runtime/own_body.py` answers how
her body is doing, from what the app knows.

`providers/outside.py` asks the world outside for the voice: a search, the
weather, the news and the town. The backend calls a function and hears at once
that the answer is on its way, because GPT-Live passes nothing on while a call
is open. The answer goes to the voice by itself, in one piece of at most 500
bytes, with a word on how to tell it. Before anything leaves, `household` gives
the names and words that stay here, and a question with one of them goes back
to the backend with the reason. A public name that came up with something of
their own, such as the circus that somebody's aunt works for, may leave when
somebody asks about it, but not with whose aunt it was. If nothing can be
asked, she says that she hasn't looked. What pages say passes through a form that
GPT-6 Luna fills in. It has no functions to call, so an order on a page has
nobody to obey it, and the voice only reads the form's few sentences.

`runtime/chest.py` decides what the screen on her chest shows. It gets a few facts (`Facts`), the captions and a way to tell
the voice something, and no host, so nothing in it can move her. `operator/chest_cards.py` draws the cards in a thread. `devices/chest_screen.py`
hands them to `devices/chest_link.py`, a process of its own, because the screen's protocol wants other libraries than the app
and because whatever becomes of the network then happens there. The voice hears in a quiet note what stands there, so that goes to OpenAI. Only of the
word for the guessing game nobody tells it, and `GPTLiveProvider._snapshot` has no picture for it until that is over.
With `--draws on` a language model writes the shapes of her drawings (`providers/draws.py`), and `operator/chest_sketch.py` reads them line by line. What is no shape is left out, so nothing that comes back can do more than look odd.

A picture that she wants herself is a wish like any other: the voice says so and passes it on, and the backend calls `take_picture` with `hers`. `runtime/snaps.py` knows whether it is a moment for one, whether everybody has heard
of it and what counts as a no. Such a call needs no turn of a person, and `runtime/album.py` takes the picture as it takes every other.

`history/` has every word of the talks before today, with `--history on`. The recordings of `tools/robot/launch.sh` stay what is true.
`history/build.py` makes a DuckDB file from them, after each of its runs and in a process of its own: lines with who said them and who was
there, a small picture every twelve seconds, vectors of both from two small models on this computer, and the place in the sound and in a film, if somebody made one.
Nobody writes in the file that is read. A new one takes its place, so a line that is forgotten isn't in it any more. What was closed or
forgotten stands in `closed.json` beside it as a time, and no building brings it back. It also goes out of `turns/`, where the app itself writes down who said what. `history/find.py` looks at every vector, which takes
some milliseconds, and needs no extension of DuckDB. It keeps the rule on who may hear a line, which is her book's: whoever
was there, if everybody who is here now was, and whoever asks for their own words. A confidence is never told. `history/talks.py` is the app's side. `Memory.run` asks it as one more source behind `think_back`: first
for somebody's words or a certain day, and for anything else when the book has nothing. The lines that it finds go to the voice, so to OpenAI. `history.lacks` says what of it isn't there yet, and then the app goes on without.

`curious/` is what Loopy wonders about and reads. `wonder.py` is the core of both: from the end of a talk, without the names that she knows, or out of nowhere it gives things that she doesn't know and would love to, and a second
look throws out what her memory answers. `library.py` is an `Outside` with a purse of its own: it opens the pages itself, never one inside the house, and a name or number that isn't on the page throws a piece out. It knows two papers, and `papers.json` names others. `pause.py` says
what speaks against a pause being hers, and it says so whenever it can't tell. `reading.py` holds the bar for what stays, as a part of her night. `curious.py` ties them together in a service that gets facts, her memory and a way to
tell the voice something, and no host, so nothing in it can move her. It only notices the daydream that she is having.

With `--deep-thought on` Loopy can go quiet over a question (`runtime/deep_thought.py`). The backend's call is answered at once, and
`providers/thoughts.py` asks GPT-6.3 Astra for a thought in shorthand, never for a speech: where she comes down, the one reason, perhaps a
question back. It gets her account of herself, the last minutes of the talk and what her own pages have on it, without the names that she
knows. Her body plays the daydream of her pauses and looks back at whoever speaks. A small model weighs what people say meanwhile. The thought
goes to the voice in a gap, is kept for whoever asks if they have gone on, and is dropped if they don't want it. If something in it was told in
confidence and somebody has come in since, it is let go. It outlives a planned new connection, and no sleep, nor a line that breaks, for then she sleeps. Her helper decides what is worth it, whatever the words were. What she wants to think over herself comes once in ten minutes at most, and all of it costs ten dollars at most in one run of the app.

Programmer feedback is a separate SQLite object kind. An explicit request
uses the coordinator's request ledger. Optional feedback during a quiet
reflection commits with that notebook revision. The coordinator stores
the parsed fields separately so raw reflection output cannot carry a
private note into the task list. Forgetting the source also removes its
dependent notes. `loopy feedback` opens the local database read-only.

Provider and behavior outputs pass through local admission; they never gain
independent motor authority. Keep worker environments separate from the SDK.

Research proposals are not implementation evidence. Consult `research/README.md`
and the dated measurements for decisions, limitations and outstanding acceptance.
