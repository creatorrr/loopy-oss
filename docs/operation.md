# Loopy on Reachy Mini Wireless

> For a new installation, start with [Mac setup](start.md). This guide also preserves older experiments and workstation-specific examples. The public profile selects both Stage C models. Optional integrations require separate configuration.

Loopy is a tabletop robot with a tilting, turning and shifting head, a rotating
body, and two independent antennas. Her [character profile](../research/personality/hexaco/loopy-profile.md)
guides her dry, independent, caring personality. Play uses **GPT-Live 1.2
with Marin** for conversation and camera vision. GPT-6.2 Astra selects functions and the Mac runs them.
Chord runs background research and local MediaPipe handles continuous face following.

`loopy-app` is the integrated runtime. It starts ASLEEP, opens the cloud
session on wake, and keeps one camera reader and one 50 Hz motor writer.

Play uses the local Gemma v62 body controller, Chord memory and initiative,
Robotics ER and camera tracking. Deliberate gestures take priority over automatic
speech gestures. The earlier [Qwen controller](../research/behavior-controller.md)
remains available for experiments and is off in Play. The direct `loopy-app`
defaults and optional experiments below differ from the managed Mac profile.

With `--body-motion stream` and GPT-Live, `--voice-view rear-motion` writes on
the voice's own copy of each camera picture. The posture line has its place at
the bottom left and leaves it only for a face or a hand. A small rear view of
Loopy appears at the bottom right while she moves and for two seconds more,
unless there is something to read or see in that corner. People who were
introduced or are in the gallery have their name on the chest, filled for the
one Loopy follows. The filled tag is empty for somebody without a name. Up to
three people and things are marked beside that one, what the talk is about
first. A thing has its name in quotes, and out of view an arrow, how far to
turn and when it was seen. "Maybe" means that this was long ago or never sure.
Choose `front-motion` for the view across the desk, `rear` or `front` to keep
the figure up at rest, `line` for marks without the figure, or `off` for clean
video. The plans body ignores this setting. Check `voice_view` in status and
the GPT-Live camera lines in the log for actual submissions, clean fallbacks
and graphics faults. Compare `voice_frames.jsonl` and `voice_frames/` with
clean `cloud_frames/` in the session recording. Missing CAD parts and graphics
that fail or hang leave the other marks available. Use `--hud preview` for the
separate diagnostic dashboard.

## Play on the configured Mac

Switch the robot on, put it on a clear surface and run `loopy play`.
The launcher also works as `scripts/loopy play` in this checkout from OrbStack.
It verifies the daemon and folded antenna positions, starts the recorded host,
prepares motors and waits for an awake body and engaged conversation.
If Play reports a wrong fold, check which antenna it names from Loopy’s
perspective. With torque off, gently bring that antenna upright, stop if it
resists, and clear the head before trying again.
If an upright antenna reads outside one turn, leave it in place. The
[XL330 encoder](https://emanual.robotis.com/docs/en/dxl/x/xl330-m077/)
can count past a turn with torque off. With the head tucked and motors off,
[restart Reachy](https://huggingface.co/docs/reachy_mini/en/troubleshooting)
using its switch, waiting five seconds between off and on. Retry Play once
the daemon is ready. Never turn an antenna a full revolution to correct a reading.

Allow up to a few minutes for a cold Gemma load on a busy Mac. `loopy status` shows progress and features
needing attention. `loopy --json status` includes the full settings and live
diagnostics. Use `loopy tui` to attach Pi. `loopy doctor` checks the
installation and Reachy identity. It reports unused sockets as idle when
Play is stopped. A successful check does not enable or test the motors.

Try “give me two quick small nods”, “tilt to your right and stay there”,
“you can move again”, “do a dance”, “follow the red toy” and “find it again”.
The camera needs to see the object to confirm it. A new request can interrupt
the search. “Go to sleep” closes conversation and keeps local wake listening.
Say “Hey Loopy” after rearming, or use `loopy wake`.

Try “do a torso twist”, “do the Little Giant dance” or “do the Level Up dance”.
Each [routine](../assets/dances/README.md) lasts five seconds and uses the torso,
head and antennas. With GPT-Live, say “again” to repeat or “do another one”
to switch routines. Recorded moves must be enabled.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/on-the-one-still.webp">
    <img src="illustrations/small/on-the-one.webp" width="400" alt="Loopy nods twice to a round bass line beside a mint record player, then rolls into the next bar.">
  </picture></a>
</p>

Ordinary play can be quick and expressive. Use “give me a big yes” or
“shake your head like you mean it” to try a clear gesture. Leave room for
the head, antennas and turning base. There is no need to use small movements
to minimize wear. The controller still checks whether each pose fits.

For requests such as “nod your head three times, slowly”, Play starts planning
when the requested function reaches the host. Try “do that again but faster” or “nod twice
while saying yes”. Loopy fits the movement to her current position. A big
turn can move both the head and the torso. Deliberate actions and large
gestures give the conversation model silent start and outcome updates.
Small speech accents, following a face and swaying stay local. “Wave goodbye”
uses a single rehearsed head tilt and two antenna beats. Gemma chooses how
to respond to a visible hand wave.

“Turn to your left” uses Loopy’s left and stays there for up to 20 seconds
from the request. A new instruction can take over sooner. “Turn more” and
“all the way” continue a recent turn. Say “turn right and come back” for
a glance, or “turn right and stay there” to keep the hold across interruptions.
With `--body-motion stream` “all the way” takes the torso along, to about 66
degrees, and Loopy hears how far she got and whether that was the end of her
range. She breathes and looks about a little while she looks there, and turns
back by herself after eight to twelve seconds without a word, or as soon as
somebody calls her. With “stay there” she keeps quite still.
“Look at me” releases a turn or object search and brings face tracking
back. If your face is outside the image, Loopy can use a recent voice
direction or face position to look for it.

### Following a face and taking turns

Play follows your eyes between gestures. Face Loopy upright for a moment,
tilt your head to one side and hold it there. Loopy mirrors you once.
Straighten briefly to repeat a tilt on the same side. You can also tilt
the other way after Loopy answers. If Loopy is looking high up at you,
she can lower her gaze by up to 5° during the tilt, then look back up.
An antenna already doing a gesture can finish it. A requested action
takes priority over mirroring.

These settings are easy to confuse in `loopy --json status`.

| Setting | Role in Play |
| --- | --- |
| `body_face_follow`, `body_mirror_tilt`, `body_mirror_distance` | Follow a face, answer a head tilt and lean with a person moving closer or farther away. |
| `pointer` | Optional second locator. Perceptron finds a target named by Robotics ER. ER and local tracking work with it off. |
| `laptop_mic` | Extra Mac room recording for comparing audible speech with the playback log. Reachy microphones supply the conversation. The Mac test partner records independently. |
| `behavior` | Earlier controller for authored reactions, listening, gaze and occasional sounds. Play uses Gemma for body decisions and disables this controller. |
| `body_assist` | On in Play. Brings the torso under a sustained gaze and frees up neck travel. The torso comes back toward center when the gaze does. Yields to gestures and holds. |

### Gestures while Loopy talks

Play uses **playful** with the installed Gemma v62 checkpoint. Try “tell
me about a discovery, then realize you read it upside down” or ask Loopy
to tell a story in two voices. Watch for the first tilt, the pause and the
change of direction. The performance depends on what Loopy actually says
and the timing of the spoken words. A reaction can finish across a sentence
break. You can still interrupt it. Requested moves and holds keep priority.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/this-way-up-still.webp">
    <img src="illustrations/small/this-way-up.webp" width="400" alt="Loopy reads an upside-down map. One gust of wind turns the hills and trees the right way up.">
  </picture></a>
</p>

`loopy --json status` shows the running choice under
`runtime.body_controller.speech_gestures`. The nearby counters
`playful_admissions`, `speech_continuations` and `narration_beats` count
controller decisions. Physical travel is recorded separately. Use
`speech_gestures=checkpoint` for the previous behavior. To change it,
end Play, get the revision from `loopy config`, then use
`loopy apply --revision N --set speech_gestures=checkpoint`. To return
to the default, repeat with the latest revision and `speech_gestures=auto`.
Auto keeps other checkpoints on their original motions. The Python app
and simulator accept `--speech-gestures auto|playful|checkpoint`.

`--body-fixes`, off by default, repairs the planned body (`--body-motion plans`) in four places: pictures carry the head's pose at their exposure (`--body-camera-lag`), a lost Gemma worker is restarted while named movements go on, paths allow for a torso that is still turning, and a checkpoint may choose its own speech gestures. `--body-motion stream` always has them.

`--body-motion stream` requires `--body-controller gemma` (already selected by the Mac profile) and runs the new body instead of the planned one. Learned senses say what is happening, written rules choose the reaction, and one motion engine plays it, refreshed 12.5 times a second. Gemma itself is not loaded for it, only its checkpoint has to be there. Should the new body fail three times in a minute, Loopy stands still and does only what is asked for by name, until it is back or she is put to bed. See [the v70 trials](v70.md) for results on hardware. With it Loopy dances by herself to music in the room for as long as that lasts, and “can you dance?” or “dance until I say stop” begins at the words, to the music or to a beat of her own. Four local models are optional, and without one of them Loopy simply does not know what that model would have told it:

| Option | What it adds | Good to know |
|---|---|---|
| `--line-reader DIR` | What a line is for, such as a joke or bad news | Needs Python with torch and transformers, `--line-reader-python`, or [less for a converted one](#models-without-pytorch) |
| `--look-reader DIR` | What only pictures show, such as being petted, a thing held up or a pointing hand | On a Mac about 3 GB, `--look-reader-python` with mlx-vlm. On Linux and Windows a folder of GGUF files, [read by llama.cpp](#the-look-reader-on-linux-and-windows). It sometimes takes lifting a mug for reaching out to Loopy |
| `--decide shadow --decider own --decider-model DIR` | Whom each line is for, and which look or small movement it asks for | **Not supplied**, and neither is the code that taught ours. Without one she says what is missing, and the rules judge alone. Nothing leaves the computer for it. `shadow` only writes it down, `on` lets it judge. Needs the Python of `--line-reader-python`. `--decider gemini`, the default, [asks Google](#conversation-settings) instead |
| `--quick-words PYTHON` | What people say, about a second before the conversation has it | Python with mlx-audio, its model in `models` beside that environment, or [files for onnxruntime](#models-without-pytorch). Only the body uses these words |

Loopy can tell when somebody looks into her eyes. Her camera sits between them. Run `~/.local/share/loopy/simulator-venv/bin/python -m loopy.perception.contact fetch` once on the Mac (11 MB). Without it she goes by the way a head points, as before. It works up to about a metre and a half. A screen that stands just above her head can pass for her eyes.

To tell laughter, applause or an animal from other sounds she uses the encoder of Whisper, which `setup-body-policy e4b-speech` downloads. Without that, get it once: `~/.local/share/loopy/simulator-venv/bin/python -m loopy.sound.names fetch` (290 MB).

Loopy can know people by their face, if they have said yes. The matching happens on this computer alone and no picture leaves it for that. The two networks for it are [not in this repository](../NOTICE.md). Without them, or while nobody has been put in, she knows people by the names they say. Once they are there, Play also looks for a face in each picture of a thing and keeps those with one from the voice. Fetch them once on the Mac (39 MB), ask, and then put somebody in:

```bash
PY=~/.local/share/loopy/simulator-venv/bin/python
$PY -m loopy.perception.faces fetch
$PY tools/dev/faces.py enrol "Ada" --consent "she said yes after the regatta, 1 May 2026" ~/Pictures/ada
$PY tools/dev/faces.py enrol "Ada" --consent "..." SESSION/recordings/RUN@20-90   # seconds in which nobody else sits there
$PY tools/dev/faces.py list
$PY tools/dev/faces.py remove "Ada"   # for good, then start Play anew
```

Take five to fifteen sharp pictures from the front and a little from each side, better from two days. Put in nobody who has not said yes. The gallery is one file in `~/.local/share/loopy/faces` that only your user can read. It has numbers, the name and the consent, and no pictures. With `--body-motion stream` it is used as soon as it is there (`--identity-provider local`, the default). `celeris` with `--identity-gallery` asks that service as before. A name appears after three clear views that agree, usually two seconds after somebody comes into view and longer if they look aside, needs a face about 60 pixels wide, and stays while the eyes keep track of them, also when they turn away. It goes at once when the face is another. Whoever it is can put it right: "I'm Eve" replaces the name, and "that's not me", "I'm not Ada" or "I'm her twin" removes it until Loopy has slept or somebody says it again. What somebody else says about them ("meet Hugo, my tailor") changes nothing, and the voice is told so. "Forget me" does the same and more, for this visit. It takes nobody out of the gallery, which only `remove` does. A name lets nobody in anywhere, it is only a name. `loopy --json status` counts under `runtime.faces` and writes no names down.

She can know people by their voice as well, if they have said yes to that too, and then she hears who calls her from outside her view. Record a session, note the seconds in which only this person speaks, and run this with the Python of the voice worker ([setup](../research/voice-recognition.md#setup)):

```bash
.venv-voice/bin/python tools/dev/voices.py enrol "Ada" --consent "she said yes after the regatta, 1 May 2026" SESSION/recordings/RUN@12-20,31-34
.venv-voice/bin/python tools/dev/voices.py score SESSION/recordings/RUN@12-20   # how alike, from another day
.venv-voice/bin/python tools/dev/voices.py remove "Ada"   # for good, then start Play anew
```

Use the same name as in the gallery of faces. The file is `~/.local/share/loopy/voices/voices.json`, numbers and no sound, and comes before the `voice_gallery` of the settings. It has to come from her own microphones, since a profile that was recorded another way fits much less well. Loopy uses it as soon as it is there and speaker tracking is on (`--diarization on`, off by default). Without either of them voices have no names, and she goes by where a line comes from and whose lips move.

To find out why she looked somewhere, read `looks` in `loopy --json status` under `body_controller.stream`: her last twelve looks, with whom or what each was about, where it was, how long she had seen that person, and the rule or request behind it. `people` in `mind` beside it counts those she takes to be there, and `tracks` every sighting of the last twelve seconds.

While you show her to people, and for three minutes after, she also looks for small faces on a screen that you hold up. They get a glance when they turn up and when one of them speaks to her, and the voice is told how many there are. She never follows them. This needs Apple Vision and takes about 5 ms a picture.

A stop said in a dance waits here until the conversation, or the quick words, have written it down. The new body can have an ear of its own for "stop", "freeze", "hold still", "wait", "halt", "ruko" and "bas", which brakes at once during a dance, a game or a performance and lets it go on if the words turn out to have been no order. Its two files, `assets/sound/stop.npz` and `stop_look.npz`, are [not in this repository](../assets/sound/README.md). With them it also needs the encoder that names sounds. `loopy --json status` counts under `body.stream.stops` what it heard, what was obeyed and what was taken back.

A plain wish for stillness holds her also when nobody has asked her for anything and she only moves by herself: "stop", "halt for a while", "freeze", "don't move", "could you please not move". She keeps still for 20 seconds, or longer if you count ("for two minutes"), or until you say that she may move again. "Wait", "stop it", "stop, you're too silly for words" and a stop that is plainly for somebody else don't do that. Then she rests for a moment at most and goes on.

On the wireless robot the ears of the new body, the quick words, the names of sounds and the look reader's sound do not wait the 0.2 s for late packets that the conversation needs (`--quick-ears auto`, the default). What gets lost on that way they take from the conversation's sound, and all of it if the quick way breaks off. `loopy --json status` tells under `runtime.audio.body_sound` which way is heard, why, how late it is and when each sense knew. The conversation gets the same sound as before. `--quick-ears off` lets the body hear with the conversation. `--quick-pictures`, off by default, does the same for pictures, for everybody who looks at them. How late they then are has not been measured.

For a quick comparison, ask Loopy to perform a line with joy, then act
heartbroken using the same words. Try a calm reading too. Playful takes
these directions for one reply. Normal conversation resumes afterward.
The [desk trials](../research/measurements/stage-c-physical-2026-12-21.md)
describe what to look for.

#### The look reader on Linux and Windows

`--look-reader` also takes a folder with `model.gguf`, `mmproj.gguf`, `heads.npz` and `reader.json`. **None of these files is supplied**, as no look reader is. The Python for it needs numpy and Pillow and nothing else.

Unpack [llama.cpp's official release b13837](https://github.com/ggml-org/llama.cpp/releases/tag/b13837) into `llama.cpp` in that folder, or into `~/.local/share/loopy/llama.cpp`. Take the Vulkan one for any graphics card, or the CUDA one for NVIDIA with its `cudart` archive in the same place (CUDA 13.5 did not run with driver 580). It has to be this very release, because the worker calls its library directly. On Linux it needs `libgomp1`, and the Vulkan one `libvulkan1` too, which a small installation lacks.

The 8-bit files were as good as the full ones and took 1.7 GB of the card. Without a graphics card an answer takes about two seconds on eight cores. That is too late to be of use, so leave the look reader out then.

#### Models without PyTorch

`LOOPY_BACKEND` lets converted files answer for the line reader, her own quick decision and the quick words, on Linux, Windows and Macs. Without it nothing changes. **No converted file is supplied.** [`tools/dev/onnx`](../tools/dev/onnx/README.md) makes the ONNX ones from models that you have. Nothing here makes the GGUF ones.

| `LOOPY_BACKEND` | What it takes from the model's folder | What the Python needs |
|---|---|---|
| `onnx`, line reader and quick decision | `model.onnx`, beside the model's `tokenizer.json`, `config.json` and `reader.json` or `about.json` | onnxruntime, tokenizers and numpy, in `--line-reader-python`. The app's own lacks only tokenizers |
| `onnx`, quick words | `encoder.onnx`, `pieces.onnx` and `tokens.txt`, in the folder where the Mac's model lies: `models/animaslabs_nemotron-speech-streaming-en-0.6b-mlx-8bit` beside the environment of `--quick-words` | onnxruntime and numpy, in that environment |
| `gguf`, line reader and quick decision | `model.gguf` and `head.npz`, beside the same small files, and the llama.cpp above | tokenizers and numpy, for a graphics card of any maker |
| `auto` | Whatever is there, ONNX first. A Mac with Apple silicon stays as it is | As above |

Without a graphics card give `gguf` the 8-bit file under that name, since the 16-bit one takes several times as long. Where there is nothing converted, the log says so and the usual worker tries.

Set it in the environment that starts Loopy, because `.env` doesn't count for it. `loopy play` leaves a manager in the background, which keeps the environment of its first start, also after `loopy end`. So after a change put her away with `loopy end`, end the manager with `pkill -f 'loopy.operator.cli manager'`, and only then say `loopy play`.

`runtime/backends.py` is the one place that decides this. If the log says again and again that a reader stopped, start its worker yourself and read what is missing: `PYTHON -I -u src/loopy/judgment/onnx_worker.py FOLDER`.

#### Try the learned speech and mirroring models

The [Stage C simulator review](../research/body-gym/body_gym/interaction/acting/README.md)
covers two optional models for the configured Mac. For an isolated trial
before changing Play, see the [integration handoff](stage-c-handoff.md).
You can try either one on its own. Keep the v62 checkpoint, `speech_gestures=auto`, mirror tilt
and distance mirroring. The camera model follows the selected tilt
direction. To try both, end Play, read the current revision with
`loopy config` and replace `N` below with that number. Paths refer to
the Mac even when you run the command from OrbStack.

```bash
models="$HOME/.local/share/loopy/models/stage-c"
loopy apply --revision N --set "speech_director=$models/director.npz" \
  --set "body_mirror_policy=$models/mirror.npz"
```

`apply` saves the revision and starts the backend. Wait for
`loopy receipt ID` to report `completed` using the returned request ID,
then run `loopy play`. Ask for a tiny story in two voices, then for the
same story with a different ending. Between replies, tilt your head,
straighten, then lean closer. A held tilt should get one answer. The
learned model can mistake a small fidget for an invitation. For the
original reflex alone, clear `body_mirror_policy`.

To switch both off, end Play, read the new revision and run
`loopy apply --revision N --set speech_director=null --set body_mirror_policy=null`.
The direct app and simulator also accept `--speech-director` and
`--body-mirror-policy` with the same paths. The saved settings apply to
future starts.

### Memory and conversation

Loopy understands Hindi, also mixed with English, and replies in English even when
speakers switch languages. She can weave a remembered detail into conversation.
The local notebook handles ordinary memory. MemStore lookups, briefings
and rollups need a request. A passing mention of rollups does nothing.

Try “remember that my toy boat is called Blueberry” and wait for the save
to finish. “Correct my last saved memory to my toy boat is called Lime”
targets the latest confirmed save in this conversation for two minutes.
Correction replaces the live connection so it can drop the superseded
information. Ask “what do I call my toy boat?” after waking again.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/sea-legs-still.webp">
    <img src="illustrations/small/sea-legs.webp" width="400" alt="Loopy sails in a folded paper boat under a crescent moon. An orange fish jumps just ahead of the bow.">
  </picture></a>
</p>

Try “find and look at my laptop screen”, then “what does the screen say?”
If the first view misses, Loopy can turn to check nearby views. Large type
works best on the 720p feed. Chatting or saying Loopy’s name won't start
an object search. Try “stop following it” to release the tracker or
“look back at me” to bring Loopy's attention to you.

After a turn away from an object, try “find that same red ball again”.
An explicit search can start before the spoken answer. Loopy checks the last
bearing and nearby views for up to 16 seconds. It needs a new visual match
to start following again. The reference lasts up to two minutes and clears
on sleep.

With `--body-motion stream` Loopy can look around the room. Ask “look
around”, “what's in this room?” or “only look to your right”. Body and head
turn from one end of what she can see to the other and rest at each view for
one sharp picture, five of them in about twelve seconds. Each picture
reaches the voice with a strip that says where it was taken. In the end the
voice hears what was covered. Without the torso turning past 45 degrees
that is about 200 of the 360 degrees round Loopy, from 23 degrees up to 22
down. What is behind her stays unseen. If the radio link stands still
meanwhile, Loopy waits up to four seconds for a new picture and goes on
without one. After two views in a row without a picture she stops and says so.
“Turn ten degrees left” turns by ten degrees as measured, within one or two.

There Loopy also remembers, until she sleeps, where things are that were
named, shown, asked about or found. “Look at the drum again” turns to where
the drum was and compares it with its picture. If it is not there, Loopy
looks around that place and then wherever it may be, for up to 30 seconds,
and asks ER about each picture while she turns on. In drawn rooms a thing in
view took about a second and a half, a known one three, and one somewhere in
the room about eight, for half a cent. When only the like of it is there, the
receipt says so. A red mug is not taken for a blue one that she knows, and
“no, the other one” goes to another of the same kind. Talking does not end
this search. “Stop” does.

Somebody who picks Loopy up or turns her is noticed within a few looks. Then
the places turn with her, and the voice hears that her own memory of
directions is out of date.

To report a miss, say “Loopy, tell your programmers that the second tilt
didn't work.” Run `loopy feedback` or `loopy --json feedback --limit 5` to
read recent notes even after End. Notes marked `conversation` came from a
spoken request. During a quiet moment Loopy can also leave a short note
marked `loopy`. They live in the local Play SQLite database. The tool
sends no message and makes no MemStore entry.

Use `loopy end` to put Loopy away. The app checks the tucked pose before
disabling torque, checks the nine motor registers, then closes. The power
switch stays on. If shutdown is unconfirmed, inspect `loopy status` and
`loopy logs` before moving anything. An absent app cannot establish torque state.
`loopy stop` retains the older park and stop behavior.

### Conversation settings

Run `loopy --json config` to see the saved profile and its revision.
GPT-Live needs `OPENAI_API_KEY`. Keep `GEMINI_API_KEY` or `GOOGLE_API_KEY`
for visual grounding with Robotics ER. Play uses WebRTC, high speech eagerness
and a soft-limited 8 dB boost on GPT playback. The Mac and robot volume
settings stay unchanged.

During Play, GPT-Live handles conversation and uses [Responses delegation](https://developers.openai.com/api/docs/guides/live-delegation?delegation-mode=responses)
for actions. Your OpenAI project needs GPT-6.2 Astra with Ultrafast service.
The delegate uses medium reasoning effort. Check `live_media` for the negotiated
`tool_model`, `tool_reasoning` and `tool_service_tier`, then `last_tool` and
`last_tool_status`. Backend usage is billed separately, and it is most of what
she costs. A caption or a spoken promise alone cannot trigger movement, search or
a memory operation, nor sleep, but for the one order below.
If a spoken sleep request fails, `loopy sleep` still works locally. “Hey Loopy”
uses the local detector while the cloud session is closed.

`--helper-model gpt-6.2-sol` asks a smaller model for actions, at a quarter of the
price. `--helper-tier priority` or `default` asks it at a lower speed, for two thirds or a third.
In 2,000 made-up requests the call of `default` came a quarter of a second later.
Nobody gets either without choosing it: `gpt-6.2-astra` and `ultrafast` stay the
defaults. Those shares are from OpenAI's price list of December 30, 2026. From
March 1, 2027 Ultrafast costs twice as much. `live_media.helper` in the status counts
the requests, what they have read and written and what that has cost at the
prices of December, and `app.log` has the sum at the end of a session.

With the streaming body “Loopy, go to bed” works without the delegate. She goes by the
words alone, 0.6 s after the last of them. Without her name that takes a good night as
well, and nobody else there. Whatever is less plain still goes to the delegate. She says good
night before she sleeps, and “stop”, “not yet” or “don't go” meanwhile keeps her up.

Try “Search the web for the latest news about Mars exploration.” Chord runs
GPT-6.2 Astra at high reasoning effort and Ultrafast speed in the background.
It returns a sourced answer to GPT-Live. This needs Autonomous work, a
working model key, remaining research budget and a current rate card.
The [Astra card](../coordinator/config/research-pricing-gpt-6.2-astra-2026-12-21.json)
expires March 1, 2027 at 08:00 UTC. Check the worker status separately from
the conversation. Gemini's native search and sound tools stay with Gemini.

With `--body-motion stream` answers come within seconds instead, by another way: `--web auto` lets
Loopy look one thing up, tell the weather and the news and know her town (`providers/outside.py`),
and takes the place of the background research in the conversation. Ask “look up who won the chess
title”, “will it rain tomorrow?”, “any news?” or “where are we?”. News is a kind story unless
somebody asks for the serious news. The stories come from Global Voices and NASA, which let anybody
use them, and from the web once those are told. GPT-6 Luna reads the pages, for a little over a cent
a look. When an answer takes longer than six seconds, Loopy says a word meanwhile.
`--web search` is that without the weather and the news.
`--web-budget-usd` limits a day, 1 dollar by default, and the log tells what a day has come to.
What people say of the town (“we're in Lisbon now”) and the titles of the stories already told are
kept for this user alone in `~/.local/share/loopy/outside` until somebody says “forget everything”.
The next day Loopy names that town with its weather, and drops it if the clock of the computer is
another one than the town's. `--place Lisbon` sets it
at the start. With `--place auto` and no word from anybody, GeoJS is asked once per wake which
town the network's address belongs to, and only when something needs it, so Loopy says “I think”.
`--place off` never asks. Names of people Loopy knows are kept out of every question. What they
told her stays here as well, unless somebody asks about it in so many words. Then a name out of it may
go along, such as that of the circus where somebody's aunt works, also if they only point at it
right after (“is it far from here?”). A question that says whose aunt that is gets refused. The name
of somebody at whose place it was, and where somebody's doctor is, stay here. If nothing can be
asked, she's told to own up that she hasn't looked. All of this goes by certain words and can
miss some. The weather is Open-Meteo's, which is free for homes and not for businesses.

Try “Read the text on my screen.” High detail keeps up to 1920 pixels on
the long side of each frame. The [measured wireless stream](../research/measurements/play-feedback-2026-12-21.md#physical-checks-with-the-mac-partner)
supplies 1280 × 720 before any resizing on the Mac.
On the Mac, Vision reads a fresh camera frame before video compression and
passes the text to GPT-Live for this turn. Hold the relevant part steady and
close enough to fill the frame. “Can you read it now?” works for 40 seconds
after a screen look or a reading. Set `media_resolution=medium` to turn off
this extra reading step.

GPT-Live's own memory of faces and sights does not last through a long talk. While
Loopy is awake, Play keeps in words who each person is that she meets, with the name
somebody gave and the color they wear, and one good picture of each thing that was
picked, shown or found. No picture of a person is kept, and none is on a card, with or
without a name. A thing held near a face is cut out closer, or has no picture. Nor has one whose name tells whose it is, such as "Ada's mug". OpenAI's terms do not allow pictures to be used to say who somebody is,
even if they agree. The name on the camera's picture is found on this computer and only
written there. Play reminds GPT-Live of them after its memory was made smaller, after a
new connection and when somebody returns. Say your name once to be known by her.
Say "forget me" or "forget that" to have it dropped at once. All of it is in this
process's memory only and is gone two minutes after Loopy falls asleep. No later picture
for GPT-Live has the name or the thing on it. Those that a session recording has already
in `voice_frames` stay, as other recordings do. `--keepsake text` sends no pictures and
`--keepsake off` keeps nothing, so nobody is named in the picture either.

With `--body-motion stream` Play also keeps a few pictures of the room: one sharp still
ahead, one to the left and one to the right, with the date and time, and the points by which
Loopy knows the room again. GPT-Live sees them at the start of every connection and after its
memory was made smaller, on a card with a portrait of Loopy from the front. One quiet line,
after her hello, says when they were taken and whether anybody has moved her since, or in the
day before. Ask "has somebody moved you?", "what's behind me?" or "what was on the table this
morning?". Small things are hard to make out on the card.

The pictures come from rests of the head that happen anyway, and no movement is made for them.
While Loopy is awake, each rest also checks whether she still stands where she stood. There is
no pose that she goes back to for it. When she was moved, when the room looks different, as it
does by lamplight, or after a day, a new set replaces the old one once all three are there, or
two of them for three minutes. A picture leaves out everybody whom the live eyes or the face
tracker see. It is cut down to what is beside them, or not taken. Somebody whom neither of them
notices, from behind for example, can still be on one. So can a photo on the wall and whatever
a screen shows. The points are numbers and no picture, but some of them may lie on people.

Unlike what else Play remembers of a talk, these pictures outlast it, so that Loopy finds out on
waking whether she was turned meanwhile. They are in one file, `~/.local/share/loopy/room/room.npz`,
which only your user can read. It is replaced and never collected. When Play starts and finds one
that is over a week old, it deletes it. Neither the file nor the card is in a session recording.
Say "forget the room" or "forget everything" to have the file deleted and nothing new kept until
Loopy wakes again. "Forget me" drops the pictures and keeps the points. Once Play has ended you
can delete the file yourself. `--keepsake text`, `--keepsake off` and `--body-motion plans` keep
no pictures of the room, but leave a file from before where it is. With `text` "forget the room"
and "forget everything" still delete it. With the other two only you can. `--room-file` names
another place. The simulator writes nothing unless that is given.

Play also writes the talk down as it goes: who is called what, what somebody asked of
Loopy, what she promised, what is still open, what was picked, which jokes worked and the
last few turns word for word. GPT-6 Luna turns the transcript into these lines a few
turns at a time, for about a third of a cent in ten minutes. GPT-Live gets them back at
the same moments. A corrected name replaces the wrong one. "Forget that" drops the last
exchange and whatever says the same. "Forget what I said about the code" drops every turn
with that word. "Forget me" drops everything that person said, or may have said if the voices
cannot be told apart, and their face and picture if Play knows which one is theirs. None of
it goes into the history for the next connection. Saved
notes, the memory database and recordings stay as they are, and GPT-Live has heard what
it has heard until its connection ends. The notes are in this process's memory only and
gone when Play ends. `--talk-notes off` keeps none.

With `--body-motion stream` GPT-Live also knows the time and the day, from this computer's
clock and in its zone. Play tells it quietly: all of it once Loopy has said hello and after
its memory was made smaller, then a few words when somebody begins to speak and the last ones
are over a minute old, and every five minutes while nobody does. She mentions it when asked.
In the simulator, `--pretend-time '2026-12-26T23:58 x10'` starts at another moment, and ten
times as fast.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/suncatcher-still.webp">
    <img src="illustrations/small/suncatcher.webp" width="400" alt="A stained glass star swings from an antenna. Little amber, rose and blue panes of light move over Loopy’s shell.">
  </picture></a>
</p>

With `--body-motion stream` Loopy has pastimes once everybody, herself included, has
been quiet for 20 seconds. She daydreams, looks at something in the room, lets her eyes
wander all round it as far as head and body turn, watches the light in the window, plays
with her ears, dozes a little, and rests in between, half a minute or so and sometimes two.
Beside somebody who is busy she turns into the room and keeps them in the corner of her eye:
no nods, no copying, no head on one side. A look at her, a word or a wave brings her back.
When she has found something new and it is quiet, she may ask you to come and see: she looks
from it up at you, back at it and at you again, and waits. If you do not come she lets go
and looks at it alone. That happens at most once in a quarter of an hour, never while you
type, telephone or talk, and not again before you have had time for her. To know what there
is to look at she keeps a coarse map of the room's colors while she is awake, with people
cut out, in memory only. Ask her what she has been up to or what she likes in here. When you
look up at her after three quiet minutes, or come to see what she has found, she may say one
small thing.
`--keepsake off` ends that remark and what GPT-Live hears of her pastimes, not the
pastimes. `LOOPY_THINGS=vision` lets Apple Vision choose what stands out. That has not
been tried on a Mac yet.

To switch back, run `loopy end`, then use the current revision in place
of `N`. Apply saves the settings and starts the sleeping backend.

```sh
loopy apply --revision N --set live_model=gemini-3.8-live-extended-thinking --set speech_eagerness=null
loopy play
```

To return to GPT-Live, repeat with the new revision, `--set live_model=gpt-live-1.2`
and `--set speech_eagerness=high`. Saved choices survive restarts. Duplex
remains a simulator option. See the [physical results](../research/measurements/gpt-live-1.2-play-2026-12-20.md).

Play has a [second voice from Google](#a-second-voice-for-play-from-google) too, which does nearly all that GPT-Live does. It's off until you choose it.

With GPT-Live, `--character new` (or `--set character=new`) selects the alternative voice prompt. The default is `classic`. See [the v70 comparison](v70.md) for setup.

`--voice` (or `--set voice=...`) chooses what she sounds like with GPT-Live. `marin` is the default, also for `tools/robot/launch.sh`. Its other English voices are `gleam`, `meridian`, `halo`, `vesper`, `willow`, `stone`,
`pearl`, `quartz`, `ripple`, `aabha`, `delta`, `cinder` and `beacon`. **A voice that somebody designed isn't supplied**, because it belongs to one OpenAI account. To give her one of your own, design it from a description in the
account of your `OPENAI_API_KEY`. Then save the id that OpenAI gives it, and the description, as `~/.local/share/loopy/live-voices/foghorn.json`:

```json
{"id": "voice_...", "prompt": "the description it was made from", "gain_db": 1.5}
```

Start her with `--voice foghorn`. A name has small letters, digits and dashes. The description also goes into her instructions. `gain_db` is how much louder than Marin she probably has to be played to sound as loud, 16 at most, and you can
leave it out. An optional `"tone": [[2600, 0.9, -4]]` turns a part of her spectrum up or down: Hz, how narrow, and dB, four of them at most.
`gain_db` is only where she starts, because GPT-Live makes the same voice up to 5 dB louder or softer from one session to the next. While she speaks, her loudness is measured and evened out, by 12 dB down or 6 dB up at most.
If there's no voice of that name, or its file is broken, Play says so and doesn't start. Put the file right, or choose another voice with `loopy apply --revision N --set voice=marin`.

`--mouth cheeky` (or `--set mouth=cheeky`) lets the new character swear now and then, the way a small child does who's proud of the word. `clean` is the default everywhere, also for `tools/robot/launch.sh`.
She's told to be well-behaved by herself with children, strangers, guests on a call and anybody who is sad, hurt, frightened or really angry. **That's an instruction to the voice model and no filter.** Nothing
listens for the words and takes them out, so ask everybody who can hear her first. Asked to leave it, she leaves it for that talk. With `clean` she says ‘rats’, also when somebody asks her for worse.

**`--will on` (or `--set will=on`) lets her want things herself.** Off is the default. It needs the new character and the streaming body. The model that carries out what GPT-Live passes on is then her helper, and works for her. What people want they ask of her, and a
kind, a tired or a brisk word is enough. An order to "assistant" or "robot" waits until somebody talks to her. A stop, safety, a real need, a plain question, a child, "forget that" and sleep never wait.

She also does things that nobody has asked for. When it has been quiet for 25 seconds the app may leave her a moment, once in three to six minutes. She says in a few words what she'd like, and it's done: a look, a small movement, or something that she looks up. None
of it moves her while she has been asked to keep still, while people talk with each other, in a sad hour or within 75 seconds of her last movement of her own, and it ends by itself after some seconds. She can't put herself to sleep, forget things, let go of a hold or say which town she
is in, and she can't have [the pictures of her home](#what-she-knows-of-her-home) looked through. If you tell her to stop or be quiet right after such a thing, the pauses double for that session. If you ask for quiet at any time she has no moment for 20 minutes, and for 15 after sad news. She goes by certain words for both, and can miss them.

What she set out to find or see and couldn't is kept for three days in `~/.local/share/loopy/errands`, on this computer, for your user alone. What has a name in it that she knows, or was told in confidence, stays out of that file. She tries it again in a quiet moment, twice
at most, and then lets it go with a word. "Forget that" empties the list. Striking a card with `tools/robot/book.sh` doesn't, so say it to her as well if one of these may have come of it. If an answer that you wait for is lost with the connection, she asks for it once more by herself.

**Each of those wishes is one more paid request to OpenAI**, with the talk and the picture as for any request of yours, and a question that she looks up goes to the web without anybody having asked, six times an hour at most. If she thinks back by herself and no page of her book has the answer, her store at mem.store gets the question, with the names of whoever is there. With GPT-Live asking the model, a request comes to about 75 cents, by our own
estimate of December 2026, and a quiet hour can have a dozen. `--helper own` makes that about 5 cents: Loopy then asks the model herself, and not GPT-Live with everything it was ever told. One picture goes along, and the last lines of the talk, 24 at most: what she said, was told and did in the last minute and a half, and what people said, **also if that was long before**. The line that says who is speaking always goes along, with their name if she knows it, until only one person has been about for two minutes. OpenAI is asked not to store it. It is on trial, and all
made-up talks that were held to try `--will on` ran with it. `--helper hosted` is the default.

With `--will on` you can also ask her how her own body is doing: how long she's been awake, how warm she is inside, how quick the Wi-Fi to her body is and how often it was lost, her motors, eyes, ears and hat. The app knows most of that anyway. For the warmth, the Wi-Fi and the pace of the motors
it asks the robot, once for each such question. What it finds goes to her voice at OpenAI, like everything else that she's told. **She can't read her battery**, or whether she's plugged in, because Reachy Mini tells no program. She says so, and that somebody has to look at the light.

With GPT-Live and the streaming body, a quick decision can be asked for about every line that is said near Loopy and about every sentence of her own: whom it is for, and which look or small
movement it asks for. `--decide shadow` (or `--set decide=shadow`) only writes the answer into the log (`loopy.decide`, without the words), beside what the rules made of the line, and changes nothing.
With `--decide on` it has a word in whom a line is for. Her voice is never held back from a line that it finds rather for her than not, and a plain no keeps her quiet. Between the two the rules
go on. A look that somebody asked her for is dropped as said to others only if both say so. She also begins a plain look sooner, to a side or to whoever speaks. In talks with the real voice that took about 1.7 s
after the last word, and 3.6 s with the backend. The backend keeps all its tools, and whichever of the two is first looks. While music plays only "look at me" is begun like that, since a turn ends a dance
and may be sung. Movements and her own words are only written down. If there is no answer, the rules and the backend do it all as before.

From Gemini she also learns with `--decide on` that somebody [takes her in their hands](#in-somebodys-hands) or sets her down, that her eyes are to [stay on something](#what-somebody-asks-her-to-watch) or may leave it, and that somebody has had enough of the
[game on her chest](#the-screen-on-her-chest). Any words will do for these three. Without it only certain words count. They are asked with the same lines, so nothing more is sent for them.

`--decide off` is the default everywhere, also with a paid key, because the words of everybody near Loopy go to Google with it. `auto` in an older profile means off as well. The profile still loads, `loopy status` says that nobody has chosen it yet, and `--feel` and `--inner` wait with it.
If one of those two is on in it, `loopy apply` refuses every other change until you choose: `--set decide=on`, or all of `--set decide=off --set feel=off --set inner=off`.

Who decides is `--decider`. `gemini` is the default. `--decider own --decider-model DIR` asks a small model on this computer instead, and nothing leaves it for that. It needs no Google project and costs nothing, and `--feel` doesn't work with it. **Such a model is not supplied.** If it's missing, Loopy
says so and the rules go on alone, as with `--decide off`: a plain look then takes two seconds or more. `loopy play` leaves `--inner` off then as well. `tools/robot/launch.sh` names what is missing and doesn't start.

**`--decider gemini` sends words from your room to Google, and something about the people in it.** The model is Gemini Decision 2. With each line that Loopy hears, and not only those for her, it gets up to eight
lines of the talk before it, hers as well, with a number for whoever spoke. About the people it gets how many are in view, where the voice comes from, whether she sees anybody there and whether
whoever speaks looks at her. It also gets whether music plays, where she looks, whether somebody has just asked her to turn there, when she last spoke, and what she is doing and has just done, such as taking
a picture. With each sentence of her own it gets the lines before it. It gets no sound and no picture. The name of anybody she knows is replaced by a letter,
also when they aren't there: whoever she has seen since she woke up and can name, whoever is in the gallery of faces or voices, and whoever has a page in her book, as far as those are switched on. Every other name goes along as it
was heard, and so does a name that was written down in another way. Ask everybody in the room first. It uses the key of Robotics ER (`GEMINI_API_KEY`) and
needs a Google project with paid billing, because on a free tier Google may use what it is sent. If `er_paid_tier` is not set, Loopy says so and does not start: put `LOOPY_ER_PAID_TIER=1` into `.env` before the
first start, or use `--set er_paid_tier=true`. It costs about 30 cents an hour and stops at 2 dollars until the app starts again.

**How she feels, and what she wants and doesn't say, are two more switches.** Both need `--decide`, and both are off until you choose them.

With `--feel shadow` the quick decision also says what each line does to Loopy: whether somebody is kind to her, teases her, is mean and means it, is sad, and so on. It fades by itself. Her mood goes into the log
(`loopy.decide`), without words or names, and with `--her-memory on` the clear ones go into [her book](#her-book-a-memory-from-before-today) as moments. `--feel on` also ends a sulk or a sorrow of her body that was none, begins
one that it missed, chooses among the poses of rest that she has, and lets her say how she feels when somebody asks. It begins no movement of its own. Google then also gets that somebody came in, that everybody has gone, that a song
began or ended, and that nobody has said anything for a minute.

With `--inner write` GPT-6.2 Astra is asked in a pause what she would like and hasn't said. She keeps that wish for a minute and can tell it when somebody asks what she's thinking. `--inner look` also lets her look where the wish
says, while nobody talks and at most once in two minutes. Whoever begins to speak has her eyes again at once. **The last minute of the talk goes to OpenAI for this**, with the names of who said what, who is there and where, what she has
heard and done, and with `--feel` how she feels. GPT-Live has heard that talk anyway, and OpenAI is asked not to store this. It costs about a cent each time and stops at a dollar until the app starts again. A wish never goes
into her book, but the recording of a session has it. A wish, and somebody's own news behind her mood, she tells only while everybody who is there was also there when it was said.

### A second voice for Play, from Google

Play can speak with Google's Gemini Live 1 and its ready-made voice Kore instead of GPT-Live. She keeps her body, her character and most of what she can do. **GPT-Live 1.2 with Marin stays the default**, and nothing
changes until you choose the other one. It has only been tried with made-up visitors in the simulator, never on a robot, and no person has judged it. She moves sooner with it, and loses more of what she should know or keep
([what was compared](../research/measurements/gemini-live-1.md)).

**It sends Google what OpenAI gets otherwise.** Ask everybody in the room first.

| What goes to Google | When |
| --- | --- |
| The sound of the microphone, all of it, also what people say to each other | All the time that she is awake |
| A picture of her camera, with whoever is in it | About one a second while she is awake, also with `--proactive-video off`. That switch only says whether she may speak up by herself about what she sees. The body that Play has needs the camera, so with it she always sends them |
| The names of those whom she knows by face or voice, where somebody is and what her body is doing | As quiet notes while she is awake |
| The lines of her book that are for whoever is there, and the answers of her store and her history | With `--her-memory read`, once she knows who is there and when somebody asks |
| Pictures of her album | With `--album on`, each one that she takes, looks at or is asked about |
| What people said and told her on other days, from the [local notebook](#memory-and-conversation) | Only with `memory` on, as the first profile of `loopy play` has it: the last six with each connection, and whatever she looks up there. `tools/robot/launch.sh` leaves it off with this voice, and so do the lines for `loopy play` below |

Wherever this guide says that her voice at OpenAI gets something, it is Google then.

**OpenAI still gets** the text of the talk for the notes of the talk (`--talk-notes`) and questions for the web (`--web`), and with the switches that are off by default also what goes there for `--deep-thought`, `--inner`, `--curious`, `--draws`
and `--places`. With `memory` and `autonomy` on, as in the first profile of `loopy play`, it also gets what she researches in the background, for you and by herself, and the notes of the local notebook that she works over ([what it costs](start.md#what-it-costs)).

So you need `GEMINI_API_KEY` or `GOOGLE_API_KEY`, and `OPENAI_API_KEY` as well. Without the second she names the switches that need it and does not start. `--talk-notes off --web off` lets her start with Google alone,
without a memory then, because that needs the notes.

**With a free key Google may use what it is sent, and people may read it.** So beside a robot she wants to hear that your Google project has paid billing, as for the quick decision and the object search. Put `LOOPY_ER_PAID_TIER=1` into `.env` before the first start, or
use `--set er_paid_tier=true`. Otherwise she says why and does not start. `tools/robot/launch.sh` looks for it where it finds the keys, in the `.env` of the main checkout. Loopy can't check your billing, so look at that of your project yourself. In the simulator she only warns: let nobody talk there who doesn't know it.

It costs about 5 cents for every minute awake, so 3 dollars for an hour, with whatever she does in it. There is no helper behind this voice. That is our estimate from the [list prices](https://aistudio.google.com/docs/models/gemini-live-1#pricing)
of December 2026. There is no limit for a day, and **Play never goes to sleep by itself**.

**Her book is only read.** Only `--her-memory read` and `off` work with it, and not the MemStore tools. She reads from a copy that is made when the app starts and is deleted when it ends. So

- nothing of such a talk gets into her book, her store or her pictures of the home, and no night works on it
- "forget that" counts only until the app ends. The same goes for "forget me" and "forget the room". To take something out for good use [`tools/robot/book.sh`](#her-book-a-memory-from-before-today), or say it again when she speaks with GPT-Live
- pictures that she takes with `--album on` are gone when the app ends
- her store can be asked, and nothing is written there
- the recording still lies on this computer, as with GPT-Live. `tools/robot/launch.sh` puts it into a folder that ends in `-v70-kore`, and her [history](#what-was-said-on-other-days) passes over that, also when it is built anew

With `--her-memory off` there is no such copy. She then keeps what she learns of the room, as with GPT-Live, and with `memory` on also writes into the local notebook.

With her book, when somebody asks about another person ("Did Ada tell you anything?"), this voice is not trusted to turn it down by itself. The answer is held back, and one of [six recorded sentences](../assets/sound/README.md#kores-short-replies) is played. **Those are
not supplied.** Without them she is told to leave it open and turns it down in her own words. She waits without a word while she looks something up, and the log says what is missing.

For a talk with the robot, with the time until which it has room:

```sh
tools/robot/launch.sh --robot "$LOOPY_HOST" --yes-the-robot-is-clear 13:52 --live-model gemini-live-1 --vad-silence-ms 1060
```

Add `--memory read` for her book. For `loopy play`, after `loopy end`:

```sh
loopy apply --revision N --set live_model=gemini-live-1 --set thinking_level=MINIMAL --set vad_silence_ms=1060 --set speech_eagerness=null --set memstore=false --set memory=false --set autonomy=false --set er_paid_tier=true
loopy play
```

That also switches off the MemStore tools, the local notebook and the research in the background. Without the streaming body she can't look anything up then. `--set web=on` lets her, and asks OpenAI.

And back, with the new revision:

```sh
loopy apply --revision N --set live_model=gpt-live-1.2 --set thinking_level=LOW --set vad_silence_ms=600 --set speech_eagerness=high --set memory=true --set autonomy=true
loopy play
```

Add `--set memstore=true` if you had the MemStore tools on, and leave out what you had off before. `loopy config` shows what is on.

`MINIMAL` is the one to choose. Only with it she waits for her book before she answers, and moves without a word about it. 1060 ms is the pause after which somebody has finished, as in our trials. Her eagerness (`--speech-eagerness`), the cheaper helper and
other voices are for GPT-Live alone.

### Her book, a memory from before today

Loopy can know you again tomorrow. `--her-memory read` (or `--set her_memory=read`) lets what she knows come to her mind, and `on` also lets her learn something new. For `tools/robot/launch.sh` the option is
`--memory`. **Off is the default. Ask everybody at home first**, and whoever comes by while it's on. It needs GPT-Live and the streaming body. With [Gemini Live 1](#a-second-voice-for-play-from-google) only `read` works, and "forget that" doesn't last. To know who is there, it needs faces or voices of people who
have said yes and whom you [put in](#gestures-while-loopy-talks). With anybody else she has only what is for everyone.

| What is kept | Where | How long |
| --- | --- | --- |
| The words of a session, everybody's, with the name or number of whoever spoke and who was there. Only with `on` | This computer, `~/loopy-data/her-book/days/` | Until a night has made cards of them |
| Cards of a sentence or two, and pages of a few short lines about each person, her games, her music and herself | This computer, `~/loopy-data/her-book/` | Until you take them out |
| Moments, in `moments.json`: when something happened, who was there and what it was. With `--feel` also how she felt and because of whom | This computer, `~/loopy-data/her-book/` | Until you take them out. Nothing goes because it's old |
| A few words about what a night left out, and why | This computer, `~/loopy-data/her-book/` | A week, or until anything is to be forgotten |
| Pictures, only with `--album on` | See [her photo album](#her-photo-album) | Until you take them out |
| Most cards. Not what somebody told her in confidence, nor what those who can read in her store haven't heard themselves | Her own store at [mem.store](https://mem.store), if you give her a key | Until it's erased there |

| What goes out | To whom | When |
| --- | --- | --- |
| What she knows of whoever is there, as quiet notes for her voice | OpenAI, GPT-Live | While she is awake, with `read` and `on` |
| "Do you remember ...?" as a question, with the names of whoever is there | Her store at mem.store | When somebody asks and no page answers it, with `read` and `on`. With `--will on` also when she wonders herself |
| The whole talk of a session with its names, also what was said in confidence, her moments of it, and what she knows already | OpenAI, GPT-6.2 Astra, paid. OpenAI is asked not to store it | In the night, twice at most, only after `on` |
| Cards of a week ago that stood out, and what came since | The same | In the night, when there are any |
| Three or four things that anybody may hear, for a dream | The same. The dream itself goes to her store as a dream | In the night, only after `book.sh dreams on` |
| Her weekly questions, what is right and what she said | The same. Her store gets the questions alone | Once a week, only if you write a `quiz.json` |
| The cards, and what is to be forgotten there. If nothing on this computer says it, that is the wish itself in its own words, also when it's about something told in confidence | Her store at mem.store | In the night |
| What her store says for each page | OpenAI, GPT-6.2 Astra, paid | In the night |
| Her pictures, each with its line, its day and the names on it | OpenAI's voice when she looks at one, and her store at mem.store | See [her photo album](#her-photo-album) |

The night costs about 15 cents for the pages and 5 to 10 for each session, by our own estimate. Fifty weekly questions add about 6 cents. MemStore has its own price. `OPENAI_API_KEY` is the one that GPT-Live uses. `LOOPY_MEMSTORE_TOKEN` in `.env` opens her
store. Make an account at mem.store for her alone. It is the same key as for [MemStore and rollups](#memstore-and-rollups), so if you have put your own there, her cards go into **your** store. A key that begins with
`msa_` belongs to everybody in an organization and is not used for her book. `LOOPY_WIKI_TOKEN` is for the wiki of such an organization, and you don't need it. With it the night also copies those pages that rest on her memories alone and are about nobody. `"wiki": false` in
`~/loopy-data/her-book/book.json` leaves them out. Copies that she has already stay in `pages.json`, as `wiki: ...`, until you delete them there.

**If something is missing she says so in the log and goes on.** Without a book, or with one that can't be read, she wakes up without a memory. Without the key for her store nothing goes there: the
cards and pictures stay on this computer and come to her mind from there, but no page is written anew. Without `OPENAI_API_KEY` the words of a session wait in `days/`. Without a net, or when the store's money for the day is used up, the rest waits for the next night.

Begin a book while she sleeps, and name everybody who is at home and has said yes:

```sh
tools/robot/book.sh seed --home "Ada,Bruno" --reads Ada
```

`--reads` names everybody who can look into her store. What is about somebody's life only goes there if all of them were there when it was said. Leave `--reads` out, and nothing of that kind goes at all. Use the
names that you gave in for the faces and voices. `book.sh` runs `python -m loopy.book` with Play's own Python on the Mac. Anywhere else, use that command.

Pages are read before she wakes. Once somebody has been known for some seconds, what she knows of them goes to the voice, once, after her hello. Every line says who may hear it, and is told only while nobody
else is there. With an unknown face or voice in the room she has only what is for anyone. What is for one person alone needs more: their own face in view now, and none beside it without a name. An answer of her store
took 3.8 to 6.1 s in our trials on 28 December 2026. If nothing comes back she says that she doesn't remember.

`launch.sh` starts the night by itself once she is in bed, after `on`, and after `read` if something is to be forgotten. **After `loopy play` nobody does, so the words stay in `days/` until you run**
`tools/robot/book.sh night`. Each card is checked against the words by code and by a second look of the model, at most eight are kept of a session, and then its words are deleted. Each card goes to her store once, and
a second time if it never arrived. Then her pages are written anew from there.

Beside the talk the night sees her moments. What moved her is kept more often, and a card gives its moment the words. If neither the talk nor the log tells what happened, the moment stays without words. A week later the strong ones
are looked at once more, and some stay close for good. A joke or an opinion that no page takes up stays beside its page, the newest three to a page, until it says them. What she likes best herself joins "Loopy's taste", if `pages.json` has a page of that name, and no night writes that page anew. What is over, such as a regatta that has been rowed, only comes back when somebody asks. A line with a weekday in it says when it was told, and whether that day has passed.

`tools/robot/book.sh morning` is a page for whoever can read in her store: what she kept last night, what she left out and why, her dream, and what still waits. It asks for the number of any line that you want struck. What somebody
else told her alone is only counted there. So is what you told her in confidence, until you add `--mine`.

`tools/robot/book.sh dreams on` lets her dream. After a session that left something behind, and never after a sad day or a quarrel, the night makes one dream of three or four things that anybody may hear. A second look throws it away if
somebody could take it for true or be hurt by it. She tells it in those words when somebody asks, now and then by herself, and once. Otherwise she slept like a stone. Off is the default.

With a file `quiz.json` in `~/loopy-data/her-book` she is asked once a week what she surely knows, and a few things that nobody ever told her. Write it as `[{"ask": "...", "right": "..."}]`, with `"right": ""` for the second kind. If
she says something wrong and says it again when she is asked once more, **all writing stops**, and `show`, `morning` and `night.log` say why. Forgetting goes on. Strike or correct what is wrong, and then run `tools/robot/book.sh looked`. If
somebody has told her since what nobody had told her before, that's no alarm, and `morning` names the question so that you can take it out.

| To | Use |
| --- | --- |
| see what she knows and what is on its way | `tools/robot/book.sh show`, with a name for one page. What is for one person alone is only counted |
| take one thing out | Say "forget that" to her, or `tools/robot/book.sh strike CARD`. It's gone from this computer at once, with its moment, its picture, the page `album.html` if that showed it, and a dream of it. The next night asks her store to erase it. `strike m-3` takes out a moment by its number in `moments.json` |
| take out everything about you | Say "forget me" while she sees you, and nobody else is there. It's closed at once. If it's more than three things, her store is asked only after `tools/robot/book.sh erase`, because that can't be undone |
| take out all of it | `loopy end`, then delete `~/loopy-data/her-book`. Her pictures go with it. What her store has stays there until you erase it at mem.store |

`show` also lists what is "listed": a "forget me", or a memory that says only half of what was to be forgotten. `erase` says yes to all of those. She has to be asleep for everything but `show` and reading `morning`. The recording of a
session is another copy of the talk. It's in its own folder, and nothing of this touches it.

### Her photo album

With `--album on` beside `--her-memory` (`--album on --memory on` for `tools/robot/launch.sh`) Loopy takes pictures for an album of her own. **Off is the default. Ask everybody at home first**, and whoever comes by while it's on.
Pictures of people are the most private thing she makes.

**She takes none without a yes**, unless you let her take [those that she wants herself](#pictures-that-she-wants-herself). "Take a picture of us" is one, and so is a clear yes when she asks. She may ask by herself once in a visit, for a first hat, somebody new or a game that she has won. She doesn't while somebody is sad or cross,
nor for a quarter of an hour after that or after something told in confidence. Silence and "not now" are a no. One person's yes is enough for her, so settle it among yourselves. "Wait", "not me" and "no, thanks" call it off, also
when they are written down only after the picture was taken, and then she asks nobody any more in that visit. "Hold still!" and "stop laughing!" are for whoever is in it. A no that falls right on her counting may never be written down. So say
it again, or say "not that one". If somebody in view has asked to be forgotten, she takes none.

**First she turns so that everybody is in**, as in a look around, and she looks back afterwards. She knows of somebody beside her view if she has seen them there within the last 40 seconds, or has heard a voice that she knows from there. She doesn't call whoever
is on the telephone. If you don't all fit, she takes whoever asked and as many more as she can, and asks once that you move closer together. "Take a picture of me" is for whoever asks alone. If somebody has told her to keep still, or she freezes in a
game, she doesn't turn, takes it as she is and goes on keeping still.

She counts down or doesn't, and holds still the way she does for "stay like that". For one second the pictures count. **At the end of it her shutter goes**, a small toy camera that snaps and winds on, and with it she blinks: her face dips by about five
degrees and comes back within half a second. That's how you know that it is over. With a hat on only her ears blink, and while she has to keep still there is the shutter alone. It makes no sound over a word of hers, with `--sounds` off, or within half an
hour after somebody has asked for quiet. "Stop", "wait" and somebody who walks out end it without a picture. If a stop may just have been said, she waits with the shutter until that is known.

The best of about 18 camera pictures is kept: everybody's eyes open, faces sharp and whole, her own head at rest. The others are gone at once. Then she sees
it in the camera's place, and what she says about it is its line. The names under it are those of faces that this computer knew. No model puts a name there.

| Where a picture goes | Who can see it there | When |
| --- | --- | --- |
| This computer: a file in `~/loopy-data/her-book/album/`, and the page `album.html` beside that folder | Whoever uses your account on this computer | At once, until you take it out |
| OpenAI, by the camera's way to GPT-Live, with its line and the names | OpenAI, as with all that her camera sends | Right after it was taken, and whenever she looks at it again |
| Her own store at mem.store, if `LOOPY_MEMSTORE_TOKEN` is set, with its line, its day and the names | Everybody who can look into that store | In the night, eight at most in each |

What was told in confidence, and what you have put away, never goes to her store. A picture of people goes only if you have said with `--reads` who can look in there, and all of them are at home or on it. If you live alone, pictures of you
stay here. A picture of a thing alone counts as one for anybody, and goes. **Without the key none goes.** After `loopy play` nobody starts a night, and after `launch.sh --memory read` only if something is to be forgotten. Then they wait until you run
`tools/robot/book.sh night`.

Awake, she speaks of a picture with people only while everybody there is at home or on it. A guest who asks hears that she keeps an album, and not what is in it. "Do you remember when ...?" may bring a picture back. She looks at it for some
seconds in the camera's place, with a strip that says from which day it is.

`loopy album` writes the page and opens it: her pictures, the newest first, with her lines in her own hand. A picture from a talk in confidence isn't on it, since anybody may be looking, and `loopy album` only gives its number.

| To | Use |
| --- | --- |
| take out the one she has just taken | Say "not that one". "One more" takes another |
| take out one by what is on it | Say "forget the picture of the boat". "That picture" is only one that was taken or looked at in the last three minutes, and otherwise she asks which |
| take out any other | `loopy album --strike m-3`. Under each picture the page has "Strike out" and "Put away", which put the command together |
| take out those of you | Say "forget me" while she sees you. Those of this session are gone. Older ones are put away until somebody at home strikes them out, and `loopy album` gives their numbers. If she can't tell whose voice that was, she only puts yours of this session away |
| put one away, and bring it back | `loopy album --hide m-3` and `--show m-3`. The file stays |
| put one in that somebody else has taken | `loopy album --add FILE --line "..." --words hat --who Ada`. Without `--who` it counts as one that anybody may see, and goes to her store |

What is taken out is gone for good: the file at once, with its line, its moment and the page `album.html`, and the next night asks her store to erase its copy. A card about the same event stays until you strike that as well. Nothing takes back what OpenAI has seen. "Forget that" is about what was said, and not about a picture. She
has to be asleep for every `loopy album` that changes something. If `album.json` or `moments.json` can't be read, she wakes up without her album and the log says so.

#### Pictures that she wants herself

With `--own-pictures on` beside `--album on` **she asks nobody any more**. Off is the default, and everybody at home has to know of it before you switch it on. When something is worth a picture to her, a hat, a visitor or a thing that somebody holds up, she says so in a few
words, "Hold on. I want this one", and takes it.

**Nobody has to say yes, and a no has to come quickly.** After her words there is a little more than a second before the one begins in which the pictures count, or two and a half if she sees somebody whom she has never met. Any "no", "not now", "don't" or "wait" until the
shutter ends it, whomever it was said to, and so does a hand before a face. Then she takes none of her own for a quarter of an hour. A "not now" or "not that one" within 25 seconds after the shutter takes the picture out again. She goes by certain words for
this, and can miss them. If nobody has heard her say that she takes one, there is none. Somebody whom she has never met has to hear that it is a picture.

She takes four in a session at the most, four minutes apart, and none of a thing that she has already from it. She takes none while somebody is sad or cross, on the telephone, getting changed or telling her something in confidence, as far as she can tell. "No
pictures tonight" holds for the rest of the session, until somebody asks for one. In good moments, such as a new hat or "look at this", the app tells her that this may be one, four times in a session at most. If she says aloud that she takes one and nobody passes it on, the app
does ([how](../src/loopy/runtime/snaps.py)).

They go wherever all pictures of her album go: on this computer, to OpenAI, and to her store if she has a key for one.

### What she knows of her home

With `--places on` (or `--set places=on`, and `--places on` for `tools/robot/launch.sh`) Loopy can tell where a thing is, where it was on another day and what has changed. **Off is the default. Ask everybody at home first**, and whoever comes
by while it's on, because **she keeps pictures of your home for it**. It needs GPT-Live, the streaming body, a camera and two small networks that you download once:

```bash
PY=~/.local/share/loopy/simulator-venv/bin/python
$PY -m loopy.perception.home fetch    # finds people in a picture
$PY -m loopy.perception.faces fetch   # takes a last look for a face
```

Without both of them she takes no pictures of her home, and the log says which one is missing. With `--places read` she uses what is there from before, has the pictures of this visit in memory only, and writes nothing.

| Where the pictures go | Who can see them there | When |
| --- | --- | --- |
| This computer, `~/.local/share/loopy/home`: six at most of each visit, some 300 kB, and the points by which she knows her places | Whoever uses your account on this computer | While she is awake. **They stay until you delete them.** Nothing goes because it's old |
| OpenAI, GPT-6.2 Astra, paid. OpenAI is asked not to store them. With them go the question, on which days and at what times she was awake here, where whoever asks sits, and which things came up in this visit | OpenAI | **Only when somebody asks about her home**, as far as the model that carries out requests can tell. A wish of her own sends none, also with `--will on`. Those of this visit and of the one before it go, and now and then those of one more |

They never go to her store at mem.store. The recording of a session is another matter: it has what her camera sent to the voice, with the people in it.

**Whoever is found in them is painted over**, and what was behind them is filled in from a moment when nobody was there. That is done on this computer, before a picture is kept. What finds people is a small network. Whatever it takes for somebody is painted over,
also a chair with a coat on it. In some 1,500 pictures it covered about 99 of 100 faces. It can miss a face on the screen of a telephone. So a view in which the second network still finds a face isn't kept, and it looks once more before a picture leaves.
**Somebody whom both miss, from behind for instance, would show.** So does everything else in the room, such as a letter on the desk or what is on a screen.

| To | Use |
| --- | --- |
| delete all of it | Say "forget the room" or "forget everything". It's gone at once, also while `--places` is off, and nothing new is kept until she wakes again. With Play closed you can delete `~/.local/share/loopy/home` yourself |
| delete the pictures and let her know her places still | Say "forget me", whoever you are. That takes the pictures of every visit, not only those that you might be in. She goes on taking new ones |

If a file can't be deleted she says so. Nothing takes back what OpenAI has seen.

The pictures are taken while her head rests anyway, and she never moves for them. She knows her places by what stands out in them, also after she was carried elsewhere and back. An answer took about 1.6 s in our trials on 28 December 2026, or 4.4 when she looked
back further, and costs about 16 cents, by our own estimate. She stops at 3 dollars a day. About three in four of 28 questions about a room were answered right, and she fell for none of 14 about things that were never there. What stood behind people all the time she
doesn't know. The pictures hold about six in ten of the directions in which she has looked, so "I don't remember seeing it" doesn't mean that it isn't there.

Asked who was here, how many or when, or where a present is, she is told to say that she doesn't tell on anybody. That is an instruction to the model and no lock.

### What was said on other days

With `--history on` beside `--her-memory` (`--history on --memory read` for `tools/robot/launch.sh`) Loopy finds the exact words of earlier talks when somebody asks what was said, by whom, or on a certain day. Her helper decides which questions are for them, however they are asked. What she knows of people and of herself still comes
from [her book](#her-book-a-memory-from-before-today).

**Off is the default. This makes what people have said near her searchable, word for word. Ask everybody at home first**, also about the talks that are recorded already, and tell whoever comes by while it's on. If one of you would rather not, leave it off.

It needs GPT-Live, the streaming body, her book and some 550 MB that you fetch once, with [uv](https://docs.astral.sh/uv/) and curl:

```sh
loopy history setup    # DuckDB from PyPI, and two small models from Hugging Face
loopy history build    # takes in the recordings that are there
```

Nothing of that is supplied. If a part is missing, Loopy says in the log which one, goes on without and writes nothing down for it.

**What is indexed.** Every recording of `tools/robot/launch.sh` in `~/loopy-data/sessions/`, **also those from before you switched this on**. After each run with `--history on` the new one is taken in by itself. What `loopy play` records isn't: there she can
look back, but that talk never becomes searchable.

| What lies there | File in `~/loopy-data/history/` |
| --- | --- |
| Every line that was written down, yours and hers, with who said it, who was there and when, and the place in the sound. Also what was told in confidence, with a mark | `history.duckdb` |
| Numbers that stand for the meaning of each line and picture | The same |
| A small picture of her camera every twelve seconds, and wherever somebody speaks of something to be seen. People are in them | `stills/` |
| The words of each talk that was held with the switch on, as the app knew them, with names | `turns/` |
| When something was closed or forgotten, as times and without a word of it | `closed.json` |
| What you have asked to be forgotten, in your words, until the next `build`. A talk that only comes in then may have it, too | `wanted/` |

It is for your user alone, and it stays until you delete it. Nothing goes because it's old.

**What goes out.** Building asks nobody: both models run on this computer, and after the setup nothing of it uses the net.

| What | To whom | When |
| --- | --- | --- |
| The line that she has found and a little of what was said around it, some 300 bytes, with names | OpenAI: GPT-Live, which says it | When somebody asks her, and it may be told |
| What she then says of it | Wherever the new talk goes: OpenAI, Google with some switches, and with `--memory on` the night of her book and her store | As with all that she says |

No picture and no sound of other days goes out.

**Who can ask about whom.** She tells a line only while everybody who is there now was also there when it was said. So you can ask her what Bruno said if you were with him then, and the other way round. What was said when one person was there alone she tells only
them, and only while she sees their face. Whoever asks for their own words gets them in company, too. With a face or a voice in the room that she doesn't know she tells nothing, and never anything from a talk in which nobody could tell who was there. A program on this computer
keeps that rule, and no model. But it can only go by whom she takes you for. If she mixes two people up, one may hear what was for the other. `there.json` in that folder can say who was there in recordings from before she knew faces or voices, and then it's on you.

**Whoever uses your account on this computer can search all of it**, also what others said while you weren't there:

```sh
loopy history search "the evening with the walrus hat"    # the lines, and where the picture and the sound are
loopy history search "raft" --who Ada --when "last week"  # --open shows the pictures, on a Mac
loopy history status                                      # how much there is
```

**What was told in confidence she never repeats**, not even to whoever told her. She knows it by certain words, such as "don't tell him" or "between us", as her book does, and can miss one. The search on the computer only counts it, and `--mine` shows what the first name in `--reads` of
her book has told her so. It still lies in the database. To keep it out of there altogether, close it.

| To | Use |
| --- | --- |
| take out the line that she has just told | Say "forget that" |
| take out whatever has to do with a thing | Say "forget the raft", or use `loopy history forget "the raft"`. With more than 40 lines that asks for `--all` |
| take out all that you've said, what she answered and every picture of you | Say "forget me" while she sees you, and nobody else is there |
| delete a talk, or a part of it, from this index | `loopy history close 20260504T193000Z`, by when its recording began, as its folder is called. With `325 365` after it only those seconds go, and whatever is said or seen close to them. Do that before the first `build` for what should never come in. Delete the recording itself by hand |
| delete all of it | `loopy end`, then delete `~/loopy-data/history`. After a new `setup` a `build` makes it anew from the recordings that are left, and then what was closed or forgotten is back. So leave the switch off, and delete the recordings in `~/loopy-data/sessions/` that should be gone as well |

What goes is gone from the database and from `turns/`, with its numbers and pictures, and no building brings it back. **The recording is another copy, and nothing of this touches it.** What her book and her store have of a talk stays there, too, if you use `close` or `forget` at the
computer. [Strike that](#her-book-a-memory-from-before-today) as well. "Forget everything" doesn't reach this index, nor does anything that you say to her while `--history`
is off. Use the command then. Nothing takes back what OpenAI has heard. `tools/robot/history.sh` does the same as `loopy history` from a tree that isn't installed.

### What she reads and wonders about

Off by default. `--curious on` (or `--set curious=on`) needs `--her-memory` and the web (`--web`, as it is by itself). Some minutes into a talk a model gets its last lines and gives one or two things that Loopy doesn't know and would love to. Her own memory is asked first. What the world
knows is looked up. What only you can tell she asks you, in a pause that is really one: eighteen seconds without a sound, somebody she knows and nobody else, who has eyes for her, no telephone, music, sad news or goodbye, and no last line that trails off or was a question. That is twice in a
session at most, eight minutes apart, three times a day, and never the same question twice. One that nobody answers was the last of the day. The answer goes the way of everything you tell her: with `--her-memory on` her night makes a card of it.

When she daydreams, or it has been quiet for a minute and a half, she reads: up to three short pieces a day, with the paper's name and the day. Names and numbers that are not on the page throw a piece out. Her body shows the daydream that she would have had anyway. Then she may
bring one up, once, with where she has it from. At night at most one of a day's pieces goes to her store, marked as read, and only if it beats the nine before it twice (`curious/reading.py`), so nothing does before she has read ten. `--curious reads` leaves out the asking, and she never
begins with any of it by herself.

| What goes out | To whom |
| --- | --- |
| The last lines of the talk, 30 at most, some of what she likes and the names of things in the room | OpenAI, GPT-6.2 Astra, and GPT-6 Luna for a second look |
| Her questions | Her store at mem.store, with names, if no page of her book answers. Then OpenAI with what her memory said, and for a search the web |
| What she reads, and what she thought of it | OpenAI, the same two. Each page is fetched by this computer, so its makers see your network's address, as with any reader |
| The last eight lines before she asks something | Google's Gemini Decision 2, only with `--decide` and `--decider gemini` |

What was told in confidence stays out of all of these, as far as she has noticed it. The names of people she knows become P1 and P2, but for her own store. Every other name goes along as it was heard. OpenAI is asked not to store any of it. Together that costs at most 12 cents
a day, and some three cents at night.

**She reads two papers**, [Global Voices](https://globalvoices.org/) and [NASA](https://www.nasa.gov/), which let anybody pass on what they print if their name goes with it. For others write `papers.json` into the folder of her book. It takes the place of both, and each address is that of
an RSS or Atom feed:

```json
{"Global Voices": "https://globalvoices.org/feed/", "The Paper": "https://paper.example.org/feed/"}
```

Look at the terms of a paper first. Some allow only personal reading, and she gives what she reads to a paid model and tells it on.

`tools/robot/book.sh reads` shows what she has read and wondered about, and the page of the morning has what stays, with a number to strike it. With `--her-memory on` all that is in `reads.json` and `wonders.json` in the folder of her book, without names in her questions. With `read` nothing of it is kept.
"Forget that" takes along every question of that session.

### Going quiet to think

Off by default. With `--deep-thought on` (or `--set deep_thought=on`), GPT-Live and the streaming body, Loopy can go quiet over what deserves more than a quick line: a riddle, a hard choice, "what do you think, honestly?". A stronger model thinks it through for her, in about six seconds and 25 at
most, and her body looks away meanwhile. After ten seconds she gives a small sign of life. Then she says in her own words where she comes down. If you've gone on to something else, she keeps it until you ask. "Never mind" ends it. Her helper decides what is worth it, whatever the words were. What she wants to think over herself comes once in ten minutes at most.

| What goes out | To whom |
| --- | --- |
| The question, the last seven minutes of the talk, 30 lines at most, and up to three lines of what she knows from before. A picture of her camera, if it's about what she sees | OpenAI, GPT-6.3 Astra |
| The question, and what was said since | OpenAI, GPT-6 Luna, which tells whether you still want it |

OpenAI is asked not to store that. The names of people she knows become "person 1" and so on, and every other name goes along as it was heard. With `--her-memory` earlier lines that were told in confidence stay out, but the question itself goes, also if it is one. Without it she knows of no confidence, and
all of those minutes go. If somebody has come in since something in it was told in confidence, she lets the thought go and says nothing of it. It costs about three cents each time, and stops at ten dollars until the app starts again.

### The noises of her body

**The sounds are not supplied**, and this is off by default. Ours came out of a paid voice model. `tools/dev/body_sounds.py` makes
them in any of GPT-Live's voices or in your own, with your key and for about 60 cents ([how](../assets/sound/README.md#noises-of-her-body)).
Without them she moves in silence. She isn't told that she could make such a noise, and `loopy doctor`, `launch.sh` and the log say what is missing.

With the sounds, `--body-sounds on` (or `--set body_sounds=on`), the streaming body and `--sounds`, some of her movements
can be heard: a sneeze, a yawn, a snore as she dozes, a hiccup, a sigh, a few whistled notes as she looks up and away, and an
"ahem" for somebody beside her who has not looked at her for ten minutes or did not come to see what she has found. The movement
has the clock: the sneeze bursts as the head goes down, the yawn opens as it goes up, and the snore goes in and out with her
breath. By herself she makes one no oftener than every four minutes, which came to seven to nine in an hour in which nobody
needs her (90 simulated hours), and at most two of the throat until she sleeps. None comes while anybody speaks or right after, into
a song, within a minute of a stop, in a sad hour, at night, or for half an hour after somebody has asked for quiet. Then she
moves in silence, as she does with the switch off. Whoever asks for one ("sneeze!", "can you whistle?") gets it with its noise
at any hour, as soon as nobody speaks. A stop ends movement and noise together. Nobody has heard them on the robot yet.

### What somebody asks her to watch

On by itself with the streaming body, unless you say `--keeps-looking off` (or `--set keeps_looking=off`). She goes on looking at a
thing or a view that somebody has asked her to look at: "look at the lighthouse", "keep looking at the kite", "what a
view". **For a thing she also needs the object search by Robotics ER**, which is off until you set `GEMINI_API_KEY` and
`LOOPY_ER_PAID_TIER=1` ([setup](start.md#first-install)), or in a saved profile `er=on`, `er_track=on` and `er_paid_tier=true`.
Without it she can't look for a thing or follow it, and only stays with a view or a direction that she has turned to for somebody.
**Then no picture goes anywhere for this.**

When the tracker loses a thing that stood still she stays with its place, breathing and with her judgment awake,
and Robotics ER is asked in the background, ever more seldom, whether it is there. **Each time one picture of the room goes to
Google for it**, every 30 seconds at most after the first few. A camera that is silent for a moment
has lost nothing. It ends with "look at me", "you may look away", any other wish, a stop or sleep, and with her name,
unless that comes with a question about what she looks at ("Loopy, which one is yours?") from whoever shows it to her.
With `--decide on` by Gemini other words do as well: "see what I have carved", and "that's enough scenery" ends it.
A profile that was saved while this was off by default keeps its `off` until you set `keeps_looking=auto`. One from before the switch
existed says nothing about it, so with the streaming body it's on after the update, and with the object search the pictures go to Google
as above. Set `keeps_looking=off` if you don't want that.

By herself she comes back after about a minute without a word (two at a view, and one more while something changes there),
when people have spoken of other things for about 20 seconds (45 at a view, and 30 more after "keep looking"), and
15 seconds into a song, to which she would dance, and after five minutes in any case. Whoever begins to speak or comes
into view gets a short glance, every 14 to 26 seconds at most. From a plain "turn to your right" she still comes back by
herself after 8 to 12 quiet seconds, or after 20, but not in a sentence of her own nor while anybody speaks of what is
there. "Turn back" means the last thing or place that somebody asked for. Take it as a trial.

### Slow ways of the head

The head trembles a little while it creeps, because the legs under it rub
([measured](../research/measurements/creeping-2026-12-29.md)). With `--glide ways` (or `--set glide=ways`) and the
streaming body she rests while a way is that slow, and then goes it in one go of .8 s. Her breath in a pause stays as it is.
`--glide all` rests that out too. Gestures, looks, dances and stops are not touched. Off is the default, and it
has had only a short trial on one robot. `tools/robot/ladder.py` tries it on yours, as planned and with `all`. Only its
report tells which was which, so somebody who looks on can say first which was calmer.

| Option | What she does |
| --- | --- |
| `--slow` | Six slow ways, each twice in a row |
| `--long` | Three rounds of two long slow stretches. Her ears spread once before the first and twice before the second |
| `--downs --ask FOLDER` | Her face sinks slowly, six times twice, which is where she trembles most. A page shows a big A or B and then asks which was calmer. Start it first with `python tools/robot/downs.py FOLDER` and open `http://localhost:8791`. It's for this computer alone, and the answers stand in the report |

Two more choices go further. `one` is `ways`, but a long slow way is never gone in two goes, up or down. `fall` is `one`, and she goes
down in a second with a slow start and a quick end, because the face still shakes two to three times as much on the way down as on
the way up. Nobody has seen these two on the robot. `tools/robot/ladder.py --downs --against ways:one` (or `ways:fall`, or any
two) compares them there in six blind pairs, four of them the longest way down.

### Patience with pauses

Off by default. GPT-Live takes a pause of about a second and a half for an end, and its answer is here half a second later.
Whoever was only looking for words has often gone on by then, so she begins, notices and breaks off. With `--patience some` or
`on` (or `--set patience=on`) the first words of a reply wait between the wire and the loudspeaker
([how](../src/loopy/providers/first_words.py)). That goes by `--quick-words`, the body's own ears for words, **whose model is not supplied**.
Without them it does nothing, and the log says so. A reply that comes sooner after somebody's last word than an answer can
waits until 1.2 s of quiet have passed. If they go on it is dropped, and the voice is told that nobody has heard it, also when the
loudspeaker has it and hasn't sounded it yet. An answer to a finished sentence never waits, because it takes longer by itself. Nor
does what the app asked for, an "mm", or anything while a song plays.

`on` knows more. By the words ([which](../src/loopy/judgment/patience.py)) and by their tune it can tell "so, for example" from an end,
and then waits until 2.8 s have passed, 2.5 s more than without it at the most. After a plain end .8 s are enough. Once in four
minutes at the most she tells somebody who is stuck to take their time, instead of the answer to half a sentence. The tune needs a
small model: `python -m loopy.sound.turns fetch`, 8.7 MB. Without it the words have to do, and the log says so. It hears eight
seconds of the microphone on this computer, and nothing leaves for it.

GPT-Live's own setting for this, `--speech-eagerness`, holds for a whole session and makes every answer later. The status has the
counts under `live_media.patience`.

### In somebody's hands

On by itself with the streaming body and a camera, unless you say `--held off` (or `--set held=off`). She knows that somebody has her in
their hands. It begins with words about it ("may I pick you up", "I'm carrying you over") within a minute and an alarm of the
motion sensor in her head, and never while a dance or a song runs. That is judged on this computer. Where you have chosen `--decide on`
with Gemini, she also understands it in other words ("up you go"). Until she stands again her torso stays as it is. She breathes,
her ears live, her head looks 15 degrees aside at most by herself and 40 when somebody asks, and she neither dances nor dreams.
"I'm setting you down" makes her still until she stands. Her voice at OpenAI is told once that she is held and once that she stands,
with the turn that was left over. **A lift without a word isn't noticed**, and without that decision words that it doesn't know don't count.
A profile that was saved while this was off by default keeps its `off` until you set `held=auto`. One from before the switch existed
says nothing about it, so with the streaming body and a camera it's on after the update. Set `held=off` if you don't want that.

It ends when she can feel that she stands. For that all of her rests for a moment every ten seconds, since her own breath shakes
the sensor far more than calm hands do ([how](../src/loopy/perception/held.py)). When neither hands nor a desk were felt for 150
seconds she lets go of it too, and the log says so. What she watches for somebody goes on through these rests and after she
stands. "I'm setting you down" ends it. Hands at her hat are not taken for this, unless somebody has just spoken of holding her. `--held log` only writes down what she would have known. Then she does not
rest for it, so it says little about the end. The thresholds come from a robot on a desk and, for hands, only from pictures. No sensor has
recorded hands yet, so take it as a trial and keep hold of her. Whatever the switch says, a recorded run on the robot now
keeps all readings of that sensor in `motion_sensor.jsonl`, on this computer, if it has a camera and the streaming body.

### A hat with a sensor

Loopy can feel her hat. A Shelly BLU Door/Window ZB lies in it, a magnet on her head, and the Mac listens
over Bluetooth with `--hats mac` (or `--set hats=mac`). It is off by default. The ear is a process of its own in
`~/.local/share/loopy/hats-venv`, a Python with `pyobjc-framework-CoreBluetooth`. Play goes on without it.
It needs `--body-motion stream`, so for the installed Play set `body_motion=stream` as well. macOS allows Bluetooth to
whoever starts Play, such as Terminal, and `loopy status` says when it does not.

`loopy hats` shows in big letters whether the hat is on. It moves nothing. The first time, bring the magnet to
the sensor and take it away again, and it learns which sensor is hers. `loopy hats --forget` learns another.

With the hat on she keeps still for four seconds, for the hands at it. Then she moves gently: a sway instead of
a dance, 15 degrees from upright at most and 60 degrees a second. The same holds while nobody hears the
sensor and the hat was on when last heard of. She never takes silence for a bare head.

She does not lie down in it. Told to sleep she asks for it to be taken off, keeps still and lies down once it is.
After a minute the talk ends and she stays up, with her motors on. `loopy status` says why. `loopy end` waits
25 seconds for somebody to take it off and otherwise ends with that reason. Take it off and run it again. If
the sensor is wrong, look at her head and run `loopy end --bare`.

The sensor only knows whether its magnet is near. A hat that sits a little off can read as bare, so look before
she lies down.

### The screen on her chest

Off by default, and **you need the screen for it**. Ours is a Seeed reTerminal Sticky, a small e-paper screen with a battery, Wi-Fi and
480 by 800 dots. It's held on her chest by thin Velcro dots and has no cable to the robot. With `--chest on` (or `--set chest=on`),
GPT-Live and `--body-motion stream` it shows one thing at a time, by rank:

| | |
| --- | --- |
| “Put ‘soup at eight’ on your chest.” “Take it down.” | What somebody dictates, in their words, with the day and the time. It stays until somebody takes it down, also while she sleeps and after Play has ended. |
| “Write something on your screen.” | Words of her own, whatever she likes, under “Loopy says:”. She may also do it unasked. They step aside for a game and while she sleeps, and go when Play ends. With the next Play they come back. |
| “Draw me.” “Draw something.” | With `--draws on`, a small picture of her own with a title in her hand, some 10 to 15 seconds later. She may also draw unasked. It stands until something else is wanted there, a game begins or she sleeps, and is kept nowhere. |
| “Let's play the chest game.” | A word that everybody can read and she can't. She asks yes-or-no questions. The card goes when she says the word, gives up, or somebody says “that's it”. With `--decide on` by Gemini it also goes once somebody has had enough, however they say so. |
| “Go to sleep.” | “Not in.” in her own hand, and that “Hey Loopy” counts as knocking, if the wake phrase is on. |
| otherwise | Her lighthouse. |

**Everybody in the room can read what stands there**, guests too, and whoever sees her in a video call. She's told to say so when a message goes up, and it stays there while
nobody is with her. So dictate nothing that is for one person alone.

**She may write there herself, and nobody checks what.** Words of her own, and those that her helper makes up for her, stand under “Loopy says:”. So does a message if people here haven't said most of its words, and every figure in it, in the last five
minutes. Her helper knows more than everybody may read, such as what she remembers. She's told to keep what somebody told her to herself, but that is an instruction to the model and no lock. The app compares words only for that heading, and it can be wrong. What
was said in another script, such as Hindi, it can't compare, and then it takes the message for yours.

What you dictate goes wherever the rest of the talk goes, which is OpenAI and, with some switches, Google. Her voice at OpenAI is also told what stands on her chest, again with each new connection, for as long as it stands there. A message is
kept in `~/.local/share/loopy/chest/chest.json`, for your user alone, until somebody has it taken down. The screen itself needs no service on the internet.

**With `--draws on` she draws there**, when somebody asks her to or because she likes to. Off is the default. For each drawing GPT-6.2 Astra at OpenAI gets one sentence of what is to be seen, without the names that she knows, and writes flat shapes that the app draws
(`src/loopy/providers/draws.py`, `operator/chest_sketch.py`). If it is somebody or something before her, **the newest picture of her camera goes along**, with everybody who is in it. None goes once somebody whom she has seen in this session has asked to be forgotten.
OpenAI is asked not to store any of it. Nothing of that photo is in the drawing. A drawing took 6 to 14 seconds in our trials and costs about 7 cents, and after two dollars in a day her pencils are blunt. What
somebody has dictated steps aside for a drawing only if they say that it may.

She offers the game now and then, ten to seventeen minutes apart, and stops once nobody has taken up two offers in a row. By itself nothing changes while somebody is on the telephone or in a video call, as far as
she can tell from what is said. The word for the game stands in no log, no status and no answer of a function until the
game is over, and until then the voice gets no camera picture, because there may be a mirror.

On its battery and 15 minutes without the app our screen sleeps. It looks for the app every quarter of an hour, or every hour after a day, and its top button wakes it at once.
If the router has given it another address, the app finds it as `chest.local`, if it has a key and calls itself `chest`.

The screen fetches its pictures from the Mac over plain HTTP in your own network, so whoever can listen in there could read them. Only the address of the screen gets one. It is told to fetch
them by ESPHome's own protocol, which is encrypted if you give it a key. That is
the business of a process of its own in `~/.local/share/loopy/chest-venv`, a Python with `aioesphomeapi`
(`uv venv ~/.local/share/loopy/chest-venv`, then `uv pip install --python ~/.local/share/loopy/chest-venv/bin/python aioesphomeapi`).
Once, `loopy chest --at ADDRESS` tells the app where the screen is. It asks for the key of its API, shows it to nobody and keeps it in `~/.local/share/loopy/chest/screen.json` for your user alone. `loopy chest`
puts a card up without Play and tells where somebody touches it. Without the screen Play goes on as if there were none, and `loopy status`
has the reason and its battery. `tools/robot/launch.sh --chest on` leaves the switch off, and says so, if the Mac knows of no screen or has no `chest-venv`:
she would offer to wear something that nobody can read. Without a word from the app for 15 minutes ours takes everything down but a message.

In the simulator the pictures are written into `~/.local/share/loopy/chest/simulator/pictures`, or below `--chest-folder`.
`operator/chest_cards.py` draws the cards. On a real screen they have had only a first short trial.

**The program on the screen is not supplied.** Ours is made with [ESPHome](https://esphome.io). Yours has to do this in ESPHome's native API:

| It offers or sends | What that is |
| --- | --- |
| the action `show` with `url` and `id` (string), `grey` and `keep` (bool) | It fetches the PNG from `url` and puts it up. That lies on its side, 800 by 480 dots, in black and white or in four greys. `grey` asks for the slow way with greys, and `keep` says that this is a message that stays up without the app. If it shows that `id` already it only says so |
| the event `esphome.shown`, `esphome.failed` or `esphome.busy`, with the `id` | How that went. A picture of its own has the `id` `resting` or `blank` |
| the event `esphome.touched`, with `x` and `y` | Where somebody has touched it. Only `loopy chest` tells you, and she makes nothing of it yet |
| a sensor of the class `battery` | How full it is, in percent |

Without a screen, or without `chest-venv`, leave the switch off. If it's on all the same, Play goes on, she says that her screen doesn't answer, and the log says what is missing.

### MemStore and rollups

Physical GPT-Live Play uses the MemStore MCP server at `https://mem.store/mcp`.
Keep Loopy’s personal `LOOPY_MEMSTORE_TOKEN` and optional workspace
`LOOPY_MEMSTORE_SERVICE_TOKEN` in the ignored `.env`. Leave Memory and
MemStore enabled. Use `loopy apply --revision N --set memstore=false` to
disconnect both while keeping the local notebook. Simulator and Mac partner
checks leave the connection off.

| Say | What Loopy does |
| --- | --- |
| “Remember my boat is blue.” | Save to the local notebook. |
| “Save to MemStore that my boat is blue.” | Send this note to Loopy’s personal store. |
| “Ask MemStore about the boat.” | Recall from that store without searching teammates. |
| “Give me my personal briefing.” | Summarize the personal check-in. |
| “Give me the workspace briefing.” | Summarize the separate workspace check-in. |
| “List my rollups.” or “What rollups do I have?” | List the personal store’s subscriptions. |
| “Read my latest rockets rollup.” | Read the latest issue for the named topic. |
| “Create a daily rollup about rockets at eight AM.” | Propose an archived digest in the store’s time zone. |
| “Move my rockets rollup to every Tuesday at seven AM.” | Propose a schedule change. |

You can also rename, pause, resume, run, preview or cancel a named rollup.
Listen for the proposed change. To proceed, say **“confirm rollup”** as the
next request within 45 seconds. A different turn, sleep or a changed
subscription invalidates the proposal. New rollups default to no email.
Add “by email” to use the store’s configured contact. Running or previewing
an existing email rollup can send mail. Cancellation is permanent. If a
write has an uncertain outcome, check the list before trying again.

“What’s in my latest rollup?” works with one subscription. With several,
name a topic so Loopy can choose the right one. Loopy can distinguish
a pending issue from a quiet period with nothing new to report.

Only the personal connection offers `rollups`. The workspace connection only
uses `checkin`. Short results go into the conversation and may be spoken
aloud and captured in the private recording. Use briefings and saved notes
with the people in earshot in mind.

### Mac test partner

| Command | Behavior |
| --- | --- |
| `loopy check audio` | Speak a generated phrase and listen locally with the Mac. No Reachy connection. |
| `loopy check voice` | Exercise Reachy speech, sleep and wake over the air with movement disabled. |
| `loopy check` | Start an isolated Play session, try conversation, two quick and three slow nods, memory, sleep, wake and recall, then End. |
| `loopy check interactive` | Enter one spoken prompt per line, read the local transcript and measurements, then follow up. An empty line finishes. |
| `loopy check explore` | Try interruption, a dance, a double nod paired with “yes”, a wave and continuity. Finish with 100 seconds of quiet to observe initiative. |
| `loopy check objects` | Show a moving red ball on the built-in display, hide and move it, look away, find it again, stop and read a two-line sign. Face the laptop screen toward Loopy. |

Use `--seconds 60` to limit conversation time. The default is 180 seconds
for the standard script, 420 for explore and 300 for the other robot checks.
A shorter limit can skip later interactions. The maximum is 420 seconds.
Startup and shutdown are separate. Checks refuse to attach to existing sessions.
They use built-in CoreAudio devices directly, without changing defaults or volume.
Local Whisper analyzes the independent microphone signal. Robot checks save
the Mac recording alongside the report as `partner-mic.wav`. A matched
envelope can show gaps and latency. Transcription alone cannot prove continuity.
The object check records the on-screen positions and the randomly chosen
sign in `partner-target.jsonl`. Compare the sign with the answer in
`partner.json` and the audio.
The robot sees only its own camera. The screen is a repeatable target for
testing, and a real toy adds changes in shape, distance and lighting.
The partner retries an unrecognized wake or return-to-target request once
and saves both attempts. For a new web search it allows up to 45 seconds
from the prompt and waits for speech after the result arrives. An early
acknowledgment can otherwise sound like a complete reply.
A turn's `objects` entry records the tracker's last
observation and cumulative counts. A quiet interval lists any change in
the private notebook separately from speaker output. Chord can choose silence.

In `partner.json`, each turn lists the commanded and measured angle ranges
separately. For admitted nods, `movement.plan_delay_s` starts at the end of
the Mac prompt and `observed_pitch_peaks_s` is relative to the planned start.
Peaks come from robot telemetry. Slow telemetry can miss a small or fast
movement. Use the independent side view to check a disputed count. A request
receipt alone says nothing about physical completion.
For short replies `waveform_match` locates a distinct copy of the recorded
output on the Mac mic. When both signals are available, `motion_minus_speech_s`
compares the first observed movement with the acoustic onset. A turn of the
torso can precede a nod. For a nod, `nod_minus_speech_s` bounds the time
between the two pitch samples that straddle a 1.5° drop from the preceding
high point, relative to the same Mac microphone onset. Negative values mean
movement came first. An interval spanning zero leaves the order unresolved.
A missing match leaves timing unknown.
For spoken waves, `movement.antenna_span_deg` lists the measured ranges
for each antenna when the robot provided enough samples. `partner-end.json`
records the shutdown result before offline transcription starts.
For audio diagnosis, `audio_counters.mic_discontinuity_reasons` separates
backwards stream clocks, gaps, source flags and receipt timing. These counters
are independent of dropped frames in the app queues. When available,
`audio_counters.mic_opus` includes the decoder's cumulative gap count
and concealment duration in nanoseconds.

For a movement check, add `--camera` to keep a timestamped side view of Loopy.
For example, run `loopy check --camera --seconds 140`. The current crop is
for the MacBook pointing at the robot on this desk. A Terminal window
opens for the built-in camera. macOS may ask for camera access the first
time. Frames stay in `partner-camera/` on the Mac. This optional camera
is independent of the camera Loopy uses.

Robot recordings and local reports live in private `~/loopy-data/sessions/`
folders. A check gets its own Chord database and cannot teach personal memory
its test story. The normal app still sends its usual inputs to the configured
providers. Inform anyone else in the room before recording or using ER.

### Installed profile

The first Mac configuration selects [v62](../research/body-gym/releases/v62.md)
and the [v1 stack](../plan.md). Saved settings win on later starts. The app uses
the native simulator Python and face environments, local body gym environment,
local voice environment and cached recorded performances. The accepted wake
model runs over a private pipe to the existing Linux Python environment in
OrbStack. Both processes are on the same machine. The Mac owns robot media.
Physical Play keeps its data in `~/.local/share/loopy/play/state.sqlite`.
Simulator and diagnostic sessions use separate databases. The older direct
CLI options below remain available for experiments.

## Laptop simulator on macOS

Run these commands from the checkout. The launcher also works from OrbStack
and opens the SDK on the Mac, where the webcam, microphone and speakers live.

```sh
scripts/loopy-sim setup    # first use, or after dependency changes
scripts/loopy-sim daemon   # terminal 1
scripts/loopy-sim app      # terminal 2, starts asleep
scripts/loopy-sim viewer   # optional 3D window, separate terminal
scripts/loopy-sim status
scripts/loopy-sim wake
scripts/loopy-sim sleep
```

From OrbStack, the daemon command opens a Mac Terminal window. Click Allow
when macOS asks for camera access. Terminal then appears under System Settings
→ Privacy & Security → Camera. Allow the microphone prompt as well.
After changing permissions, restart the daemon and Loopy. In status, check
`connection_mode` is `simulator`, `capabilities.camera` is true, and
`audio.mic_seconds` advances. Wake opens the usual Gemini voice and vision
session using the existing API key. Stop Loopy with Ctrl-C in terminal 2,
then stop the daemon in terminal 1.

The launcher uses separate Mac Python environments under
`~/.local/share/loopy` and a dedicated simulator control socket. For a
manual launch on a machine with local capture devices, start
`reachy-mini-daemon --mockup-sim` and run `loopy-app --run --mode simulator`.
The optional viewer opens the SDK's MuJoCo model and follows the mock body's
reported joint positions. In OrbStack, `scripts/loopy-sim viewer` opens a Mac
Terminal and a window titled **MuJoCo : scene**. You can reopen it during a conversation.
The daemon applies head and antenna targets immediately. The laptop camera
stays fixed when the simulated head turns. Motor load, camera-on-head tracking
and the robot microphone array need a physical unit.

### GPT-Live-1.2 with Gemma v62 and Chord

From the implementation checkout, use the simulator setup above. Set
`OPENAI_API_KEY` for the Mac app process or in the checkout's ignored
`.env`. Confirm everyone in range of the webcam and microphone agrees
before opening a live session. Run this block in a native Mac shell so the
checkpoint and fresh Chord database resolve on the simulator host.

```sh
trial=$(mktemp -d)
scripts/loopy-sim app --live-model gpt-live-1.2 --speech-eagerness high \
  --coordination chord --coordination-database "$trial/chord.sqlite" \
  --live-history-mode reconstruct --body-controller gemma \
  --body-checkpoint "$HOME/.local/share/loopy/models/v62/checkpoint" \
  --body-camera-fps 4 --body-face-follow --body-idle-motion
```

Check status in a second terminal. Expect `connection_mode=simulator`,
`live_provider=openai`, Marin, and Responses delegation. Wake opens the peer.
While engaged, `live_media` reports outbound audio and video bytes.
The Mac initiates WebRTC from local ICE candidates without waiting for
a third-party STUN lookup. The trial network must allow outbound WebRTC.
Use the trial scorecard for visual understanding and measured gestures.
Interrupt revokes the current peer. Sleep ends the conversation.
The standalone simulator defaults to Gemini. Managed Mac Play defaults to GPT-Live.

For a synthetic rehearsal on the Mac, run `scripts/loopy-sim daemon --no-media`
in a separate terminal and install the room renderer with
`scripts/loopy-sim setup-room`. Run the fixture from this checkout with
the simulator environment and the existing face and body workers.

```sh
sim="$HOME/.local/share/loopy/simulator-venv"
export REACHY_FACE_PYTHON="$HOME/.local/share/loopy/simulator-face-venv/bin/python"
PYTHONPATH="$PWD/src" "$sim/bin/python" tools/diagnostics/gpt_live_fixture.py \
  --checkpoint "$HOME/.local/share/loopy/models/v62/checkpoint"
```

The fixture creates a private temporary directory for its room, WAV files,
sockets and Chord database. A scripted peer negotiates WebRTC locally and
starts its prerecorded “yes” from the microphone audio clock. Check
`motion_during_yes` alongside `pitch_peaks` and `request_plan_minus_yes_onset_s`.
The report also measures Chord result readiness to scheduled speaker onset
and records microphone sequence gaps. Stop the mockup daemon when the rehearsal ends.

### Use a local room as the simulator camera

Point `--sim-room` at the pregenerated Atlas trial directory. The directory contains
`refined.spz` and `room.json`, which places the virtual robot at the measured
tabletop edge. The renderer reads the mockup's head pose for every frame and
applies the Wireless camera mount, including its optical offset. Turns, tilts
and translations therefore change the view presented to Loopy's vision consumers.

```sh
scripts/loopy-sim setup-room        # once, installs the pinned Spark renderer
scripts/loopy-sim daemon --no-media # terminal 1, starts the mockup without the webcam
scripts/loopy-sim app --sim-room '~/loopy-data/experiments/camera-replay-atlas-v1' # terminal 2
```

The quoted tilde resolves on the Mac when the launcher runs from OrbStack.
A running mockup daemon can also serve the room camera. The app uses laptop
audio in either case. Rendering is local and works offline. Enabled vision
providers receive the room view through the usual Loopy camera feed. The
external MuJoCo viewer shows the robot's reported pose.

For another room, pass a local SPZ file or a room manifest. The optional
`room.json` beside an SPZ supplies its placement. Without a manifest, the
neutral camera starts at the splat world's origin looking along negative Z.
A manifest contains `splat` (a filename relative to the manifest) and
`world_from_neutral_head` (a rigid 4×4 transform from the neutral SDK
head frame into the splat's Y-up world, with translation in metres).
A directory selects its manifest's splat. Passing a specific SPZ selects
that file with the same placement, e.g. `draft.spz`. For older Atlas trials
run `atlas_trial.py export-room` with the original replay and trial paths to
recover the measured placement. [Replay commands](../research/camera-replay/README.md)

The viewer needs Node 20+ and Chrome. `CHROME_PATH` overrides the default
macOS Chrome executable. The virtual camera renders rectified 640×360 RGB.
Local tracking requests up to 15 frames per second. The shared model feed
publishes at most one frame per second. Frames are rendered on demand from
the latest pose, so slow rendering does not build up a queue of old views.
The 2026-11-21 mockup check followed an 18° head turn with 12° body yaw,
then a combined 10° pitch, 6° roll and 7 mm forward translation. The
published JPEG returned within 0.24 mean absolute RGB levels of the original
neutral view. The checks used a local refined room and kept Loopy asleep.

### Run Gemini Live with the trained Gemma body controller

From the checkout, start the mockup and the app in separate terminals. The
example uses the generated library room in the local dataset checkout.

```sh
scripts/loopy-sim daemon --no-media
```

```sh
scripts/loopy-sim app --body-controller gemma --coordination off \
  --sim-room ../../../loopy-data/experiments/atlas-static-people-v1/release/rooms/library
```

Run `scripts/loopy-sim viewer` to see the robot, then `scripts/loopy-sim wake`.
With the tilt-trained checkpoint, try saying “Tilt your head to your right and
hold it,” then “Now tilt to the left.”
Gemini Live sends deliberate movement to `direct_body`. Conversational checkpoints
accept independent demeanor changes through `set_body_state`. Gemma runs locally
using recent room frames, measured poses and the preceding two seconds of
microphone audio. It proposes
timed waypoints for the existing 50 Hz writer. A new directive supersedes the
old one. `scripts/loopy-sim interrupt` clears the active directive and
`scripts/loopy-sim sleep` closes the session. The `body_controller` field in
`scripts/loopy-sim status` shows the current instruction, admitted plan count
and worker fault, if any.

Add `--body-hud` to the Gemma app command to include the latest sensor dashboard
as a seventh image. Gemma still receives the six camera frames, numeric pose
history and audio. A missing dashboard or one older than 1.5 seconds is skipped.
`body_controller.hud_decisions` counts predictions that received the extra image.
Gemini Live uses the raw view unless you also select `--hud on`.

The installed Mac checkpoint includes `directive_head.pt` for learned head
tilts. `continue_decisions` counts predictions asking the writer to continue
its existing trajectory. After an interrupt or an expired directive, fresh
observations resume under the quiet instruction. To compare with the original
checkpoint on this Mac, pass `--body-checkpoint '~/loopy-body-gym/adapter-original'`.

To run the 24-family baseline, add
`--body-checkpoint '~/loopy-body-gym/baseline-diverse-v1'` to the same app
command. Its training examples include raw camera inputs and inputs with the
sensor dashboard. See the [curriculum and replay instructions](../research/body-gym/DIVERSE.md).

To run the E4B correction pilot on this Mac, use
`--body-checkpoint '~/loopy-body-gym/e4b-spatial-v1'` with `--body-controller gemma`.
On a fresh Mac, `scripts/loopy-sim setup-body-policy e4b` caches the pinned
E4B backbone. Copy the trained checkpoint into the indicated directory.
E4B accepts the same optional `--body-hud`. A laptop microphone supplies mono
audio. The gym can also supply a simulated Reachy direction reading for a source
fixed in the room. See the [correction experiment](../research/body-gym/SPATIAL.md).

For the E4B controller with learned tilt and torso alignment, pass
`--body-checkpoint '~/loopy-body-gym/e4b-tilt-v3'`. In the viewer, try
“Tilt your head to your right and hold it,” then ask for the left side.
Watch the line between Loopy's eyes. It should slope while the nose keeps
pointing in roughly the same direction.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/nose-to-nose-still.webp">
    <img src="illustrations/small/nose-to-nose.webp" width="400" alt="A little spotted ladybug takes off from the tip of an antenna and lands between Loopy’s two lenses.">
  </picture></a>
</p>

The conversational E4B candidate takes separate room and own-speech audio.
With the mockup daemon running, launch it on the Mac using a fresh directory
for file-backed audio:

```sh
scripts/loopy-sim app --body-controller gemma --body-hud \
  --body-checkpoint '~/loopy-body-gym/e4b-conversation-v1' \
  --sim-room '~/loopy-data/experiments/camera-replay-atlas-v1' \
  --sim-audio-dir "$(mktemp -d /tmp/loopy-conversation.XXXXXX)"
```

Set `LOOPY_BODY_PERSONALITY` before launch to supply a performance direction.
The [conversational gym guide](../research/body-gym/CONVERSATION.md) covers the
training data, measured behavior and replay.

To run voice trials while using the Mac for other audio, start the mockup daemon
with `--no-media`. Add `--sim-audio-dir /path/to/fresh-run` to the app command
with `--sim-room` (or `--no-camera`). Once Loopy is awake, atomically rename
a completed mono 16 kHz PCM16 WAV into `fresh-run/mic/01-request.wav`.
The simulator reads each filename once in sorted order and supplies silence
between files. Loopy's playback samples go to `fresh-run/speaker.wav` at 24 kHz.
The simulated speaker paces playback in real time so the body controller sees
Loopy's audible words and voice together when Gemini delivers audio in bursts.
Each app launch needs a fresh output file. Both Gemini and Gemma receive their
microphone input from this route. The Mac microphone and speakers stay available
to other apps.

To place a speaker in the simulated room, write `mic/01-request.json` before
renaming the matching WAV into the inbox. This places the speaker 1.2 m ahead
and 0.8 m to Loopy’s left at neutral head height.

```json
{"frame": "neutral_head", "speaker_position_m": [1.2, 0.8, 0.0]}
```

Coordinates in this frame are fixed to the perch, with metres forward, left
and up. With `--sim-room`, use `"frame": "room"` for a point in the splat’s
world coordinates. The mock direction sensor uses the measured head rotation
and translation while the file plays. A voiced packet from a tagged file
supplies a lateral bearing with the same front/back ambiguity as the robot.
An ordinary WAV supplies audio with unknown direction. Add
`--hud-sound-direction` to show the bearing in the HUD, or
`--no-er-direction` to disable direction readings.

With the conversational Gemma checkpoint, Gemini can set
`hold_across_interruptions` on a `direct_body` request to stay still.
If someone talks over Loopy, the writer discards the old trajectory and waits
at her current pose for the rest of the request’s 20-second lifetime. A new
body instruction can release it earlier. The hold begins when the app receives
Gemini’s tool call.

The launcher uses the trained checkpoint in `~/loopy-body-gym/adapter` on the
Mac. To use another run, pass `--body-checkpoint PATH` pointing to the directory
containing `head.pt` and `adapter/adapter_config.json`. For a fresh Mac, run the
ordinary simulator setup, `scripts/loopy-sim setup-room` and
`scripts/loopy-sim setup-body-policy`, then place the trained checkpoint there.
The last command installs the inference environment and caches the pinned Gemma
base. `LOOPY_BODY_PYTHON` selects an existing inference interpreter. Use the
usual Gemini Live credential. Supply another local room to change the scene,
or use a media-enabled daemon and omit `--sim-room` for the laptop webcam.
`--body-controller classic` selects the default Loopy controller.

The expressive E4B experiment uses both Gemma and a small playback-audio encoder.
On a fresh Mac, run `scripts/loopy-sim setup-body-policy e4b-speech` to cache both
pinned models. The Mac has the selected checkpoint at `~/loopy-body-gym/expressive-v2`.
With the simulator daemon running, start the app in a generated room.

```sh
scripts/loopy-sim app --body-controller gemma --body-hud \
  --body-checkpoint '~/loopy-body-gym/expressive-v2' \
  --sim-room ../../../loopy-data/experiments/atlas-static-people-v1/release/rooms/library
```

Use `LOOPY_BODY_PERSONALITY` for the system prompt. The study covers eight scripted
personalities and independent changes in arousal and valence. See the
[measured controller comparison](../research/measurements/body-gym-expressivity-2026-11-23.md).

For the opt-in controller with autonomous quiet scans, marked speech delivery,
and lateral speaker attention, use `--body-checkpoint '~/loopy-body-gym/expressive-v3'`
in the same command. Its [speech, environment and native worker measurements](../research/measurements/body-gym-emotional-reactivity-2026-11-23.md)
include a side-by-side simulator recording.

To try the performances from the silent review, use
`--body-checkpoint '~/loopy-body-gym/expressive-v4'`. The separate
`~/loopy-body-gym/expressive-v4-recovery` checkpoint adds a filter for quoted
speech and a retreat from a previous forward lean. A streamed curious, joyful,
or concerned state gives the most consistent way to compare the performances.
Automatic speech cues are sensitive to the Gemini voice and wording.
[Human review, speech trials and simulator recording](../research/measurements/body-gym-readable-emotions-2026-11-23.md)

For Gemini Live with the learned speech and body controller, use the installed
Mac checkpoint `~/loopy-body-gym/expressive-v5-phrases`. It can change
expression during a single reply, including a nod, a shake, a retreat, or
a response to good news. It times the motion from Gemini's partial words and
the audible playback. A streamed hold or direct body instruction takes precedence.

```sh
scripts/loopy-sim app --body-controller gemma --body-hud \
  --body-checkpoint '~/loopy-body-gym/expressive-v5-phrases' \
  --sim-room ../../../loopy-data/experiments/atlas-static-people-v1/release/rooms/library
```

The earlier `~/loopy-body-gym/expressive-v4-semantic` checkpoint associates
one speech-linked gesture with a reply. Both versions use the same simulator
and viewer. [Phrase-by-phrase results and comparison video](../research/measurements/body-gym-phrase-control-2026-11-23.md)

To try the correction from the second silent review, substitute
`~/loopy-body-gym/expressive-v6-evidence` as the checkpoint. It waits for
stronger evidence of disappointment in Loopy's own words. [Reviewed example and tradeoffs](../research/measurements/body-gym-disappointment-evidence-2026-11-23.md)

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/just-crumbs-still.webp">
    <img src="illustrations/small/just-crumbs.webp" width="400" alt="A blue cover lifts to reveal only crumbs. Loopy slowly lets one antenna fall.">
  </picture></a>
</p>

For a more visible expression of doubt during Loopy’s own speech, use
`~/loopy-body-gym/expressive-v7-uncertainty`. [Watch the simulator comparison and see the recognition results](../research/measurements/body-gym-uncertainty-motion-2026-11-23.md)

The optional `~/loopy-body-gym/expressive-v8-personalities` checkpoint varies the timing and ending of spoken doubt by personality. [Six simultaneous Mac replays](../research/measurements/body-gym-personality-conditioned-doubt-2026-11-23.md)

To try the Gemma E4B speech-to-waypoint adapter, pass
`--body-checkpoint '~/loopy-body-gym/expressive-v10-motor-sft'` in the same
simulator command. It generates up to four timed targets from the available
words of Loopy’s own first phrase, personality, current pose and affect.
Arousal changes the strength and number of bounces on celebrations. Later
clauses use the v8 phrase controller. The v8 checkpoint performs better on
several speech panels. [Mac comparison and held-out results](../research/measurements/body-gym-celebration-sft-2026-11-23.md)

To try speech attribution, use `--body-checkpoint '~/loopy-body-gym/expressive-v11-speech-stance'`.
This E4B checkpoint checks whose feeling Loopy is describing before she moves.
For example, she can keep listening as her own voice says someone else was
thrilled, then react when she expresses her own delight. Performance varies
with the wording and persona. [Matched recordings and simulator results](../research/measurements/body-gym-speech-attribution-2026-11-24.md)

To try word-timed speech gestures in the Mac simulator, select
`--body-controller gemma --body-checkpoint '~/loopy-body-gym/expressive-v13-speech-commit'`.
This E4B checkpoint estimates when individual words in Gemini’s outgoing audio become
audible. It uses the words heard so far, elapsed time and recent playback energy
to decide when to nod, shake, lean or celebrate. The usual body controls and
personality-conditioned motion decoder apply. [Recorded comparisons and limitations](../research/measurements/body-gym-speech-commit-2026-11-24.md)

To preview the celebration movement trial on the Mac, use
`--body-controller gemma --body-checkpoint '~/loopy-body-gym/trial-v15-joy'`.
The trial changes head roll and antenna movement during early expressions of delight.
[Simulator comparisons and video details](../research/measurements/body-gym-motion-shapes-2026-11-24.md)

To try the reviewed movements with Gemini Live in the Mac simulator, use
`scripts/loopy-sim app --body-controller gemma --body-hud --body-checkpoint '~/loopy-body-gym/trial-v16-augmented'`.
You can append your usual `--sim-room` and `--sim-audio-dir` options.
The checkpoint uses a new curious look during speech. System 2 can request
joy, curiosity or concern and vary the strength with numeric arousal.
The comparison videos show the outgoing speech and the low and high state settings.
[Simulator evidence and recordings](../research/measurements/body-gym-reviewed-performances-2026-11-24.md)

To keep the reviewed speech gestures and use the learned speaker turns, select
`--body-controller gemma --body-checkpoint '~/loopy-body-gym/trial-v17-listening'`.
This Mac simulator checkpoint adjusts torso assistance to the current head position
when listening to a person. To also try the formal and understated personality
performances, use `--body-checkpoint '~/loopy-body-gym/trial-v17-coordinated'`.
[Library and studio comparisons](../research/measurements/body-gym-personality-and-listening-2026-11-24.md)

To run the Gemma E4B controller that can recover from a bowed or turned pose in the Mac simulator, use
`scripts/loopy-sim app --body-controller gemma --body-hud --body-checkpoint '~/loopy-body-gym/trial-v18-responsive'`.
It can select another demonstration of the same emotional gesture from its current posture.
When a new speaker is off to one side, it can raise its head as it starts turning.
[Mac replays and three-room comparison](../research/measurements/body-gym-posture-recovery-2026-11-24.md)

To try the two-beat antenna celebration during Loopy’s own speech or a joyful
System 2 request, use the separate E4B simulator checkpoint
`--body-checkpoint '~/loopy-body-gym/trial-v20-celebration'` with the same command.
[Speech playback, head camera and timing results](../research/measurements/body-gym-visible-celebration-2026-11-24.md)

For a system prompt that describes both Loopy and a visitor, use the separate
E4B checkpoint `--body-checkpoint '~/loopy-body-gym/trial-v22-roles'`. It uses
the v20 movements and compares the two likeliest roles on multi-character
prompts. Set `LOOPY_BODY_PERSONALITY` before launching to warm the chosen role.
[Mac timing and role-swap tests](../research/measurements/body-gym-personality-control-2026-11-24.md)

To try the three-part celebration with Gemini Live, choose the separate Mac
checkpoint `--body-controller gemma --body-checkpoint '~/loopy-body-gym/trial-v24-speech-celebration'`.
Use your usual `--sim-room` and `--sim-audio-dir` to run with a pregenerated room
and file-backed audio. The controller starts this movement when the speech
policy recognizes delight in Loopy’s own marked playback. In `scripts/loopy-sim status`,
the three entries in `body_controller.speech_celebration_bursts` count admitted
first, second and final bursts. [Voiced simulator comparison](../research/measurements/body-gym-voiced-celebration-2026-11-24.md)

For quiet pleasure as well as full celebration, use
`--body-controller gemma --body-checkpoint '~/loopy-body-gym/trial-v25-quiet-pleasure'`
on the Mac. The optional E4B readout listens to Loopy’s own audible words and
voice. A quiet response uses a smaller version of the personality’s single
gesture. [Speech-strength trials](../research/measurements/body-gym-quiet-pleasure-2026-11-24.md)

For Loopy’s usual conversational voice, select
`--body-controller gemma --body-checkpoint '~/loopy-body-gym/trial-v26-conversational-pleasure'`
on the Mac. This E4B trial learned from Loopy’s replies to ordinary questions.
The companion checkpoint at `~/loopy-body-gym/trial-v26-expressive-listener-r2`
also uses fresh room-speech bearings and both audio streams to decide whether
to look toward a person who starts talking during Loopy’s reply. The directional
gym trials supply a synchronized bearing alongside the room audio.
[Conversational and speaker-interruption trials](../research/measurements/body-gym-conversational-pleasure-2026-11-24.md)

To let a person pause Loopy’s autonomous motion by voice, use
`--body-controller gemma --body-checkpoint '~/loopy-body-gym/trial-v28-spoken-control'`
with the same room and audio options. E4B reads Gemini Live’s completed
microphone transcript. A recognized request pauses autonomous motion for up
to 20 seconds and can survive a conversational interruption. “You can move
again” can release a pause created by this readout. A deliberate System 2
instruction takes priority. The simulator status field
`body_controller.last_spoken_control` reports the decision, whether it took
effect, and latency from receipt of the transcript.
[Spoken-control study and comparison](../research/measurements/body-gym-spoken-control-2026-11-24.md)

To try the exploration-sensitive curiosity gesture in the Mac simulator, use
`--body-controller gemma --body-checkpoint '~/loopy-body-gym/trial-v30-curious-listener'`.
System 2 can vary the gesture with the `exploration` strength. This checkpoint
inherits v28’s spoken holds, graded pleasure, and celebration. Both checkpoints
use the app’s updated handling of gestures interrupted during Loopy’s speech.
[Curiosity study and video](../research/measurements/body-gym-curious-listener-2026-11-24.md)

To try visual curiosity in the library, start the mock daemon as usual, then run
this from the checkout. Each car moves across the tabletop in turn. The body
controller gets one room-camera exposure per second. The audio directory keeps
the laptop microphone and speakers available for other apps.

```sh
scripts/loopy-sim app --body-controller gemma --body-hud \
  --body-checkpoint '~/loopy-body-gym/trial-v31-visual-interest' \
  --sim-room ../../../loopy-data/experiments/atlas-static-people-v1/release/rooms/library \
  --sim-room-toys research/body-gym/scenarios/library-cars.json \
  --sim-audio-dir /tmp/loopy-library-audio
```

The scenario gives each car an RGB color and a repeating series of
`[time_s, forward_m, left_m]` positions relative to the neutral head. Set
`table_z_m` to the tabletop height in that same frame. Omit `--sim-room-toys`
to use the original room image. [Visual attention study and simulator footage](../research/measurements/body-gym-visual-interest-2026-11-24.md)

For a more expressive reaction to a moving object, use the same command with
`--body-checkpoint '~/loopy-body-gym/trial-v32-attentive'`. The gesture turns the
head and perks one antenna. Gemini Live can change its amplitude by sending
`set_body_state` with an `exploration` value
from 0 to 1. A new sighting or a speaker can take priority during the glance.
The controller waits one second after the glance settles before starting an
unsolicited scan in a quiet room. [Expression, control and interruption measurements](../research/measurements/body-gym-object-expression-2026-11-24.md)

To try a short draw-back and forward peek, use
`--body-checkpoint "$HOME/loopy-body-gym/trial-v34-gather"` on the Mac.
The same `exploration` setting controls the forward travel and lift. The
original replay shows the robot alongside the 1 fps feed used in that recording.
[Comparison and camera replay](../research/measurements/body-gym-attention-posture-2026-11-24.md)

The v31, v32 and v34 visual checkpoints now sample the simulated head camera at
4 fps by default. Each System 1 decision receives six pose-stamped images, with
the four newest exposures and two older views for context. Inference can take
longer than 250 ms on the Mac. Check the exposure timestamps when measuring
responsiveness. Pass `--body-camera-fps 1` to reproduce the older replay.
Conversation checkpoints without the visual attention model default to 1 fps.
Gemini Live has a separate video stream. [Camera cadence measurements](../research/measurements/body-gym-camera-cadence-2026-11-24.md)

To try Loopy's double head tilt during her own uncertain speech, use
`--body-checkpoint "$HOME/loopy-body-gym/trial-v37-baffled"` with the same
simulator command. This checkpoint inherits v32's visual attention and adds a
gesture fitted to starting poses from earlier simulations.
[Spoken comparison and held-out readings](../research/measurements/body-gym-spoken-doubt-2026-11-24.md)

To try the same line at different emotional strengths, use
`--body-checkpoint "$HOME/loopy-body-gym/trial-v39-tempo"` instead. Use
`set_body_state` to set `arousal` to 0.18 or 0.86. With the same words, pose
and personality, the higher setting produced more head roll and quicker
transitions. [Watch the matched simulator example](../research/measurements/body-gym-spoken-doubt-2026-11-24.md#does-arousal-change-what-a-viewer-sees)

To try the learned correction for Loopy's own spoken doubt and curiosity on
the Mac, use `--body-checkpoint "$HOME/loopy-body-gym/trial-v40-selective"`
with the Gemma simulator command. “I wish I knew. That one has me stumped”
and “I wonder what makes those tiny bells ring?” exercise the two expressions.
The controller can also misread factual statements as curiosity.
[Speech examples and calibration results](../research/measurements/body-gym-own-speech-evidence-2026-11-24.md)

To try a startle while Loopy is listening to a person, use
`--body-checkpoint "$HOME/loopy-body-gym/trial-v41-follow"` on the Mac.
This trial takes the ordinary room microphone stream and a fresh speaker
bearing. Its fitted room-sound detector can trigger a personality-specific
recoil while Loopy keeps track of the speaker.
[Matched sound and speaker tests](../research/measurements/body-gym-conversation-startle-2026-11-24.md)

The Mac simulator also has a trial that inclines toward a speaker after a
downcast-sounding phrase. Use
`--body-checkpoint "$HOME/loopy-body-gym/trial-v42-concern"` with the same
Gemma command. It needs room audio and a fresh speech bearing. The policy
worker for this checkpoint uses the body gym’s `listener` extra.
[Listener recordings, simulator clip and recognition results](../research/measurements/body-gym-listener-affect-2026-11-24.md)

For a trial that also responds to a pleased voice, select
`--body-checkpoint "$HOME/loopy-body-gym/trial-v44-listener"` with the same
Gemma simulator command. A short pause within a delivery preserves the current
acknowledgement. Another speaker bearing or a longer pause can trigger a fresh
one. The recorded Mac trial used file-fed audio and simulated speaker bearings.
[Side-by-side clip and held recording results](../research/measurements/body-gym-shared-delight-2026-11-24.md)

The optional `--body-checkpoint "$HOME/loopy-body-gym/trial-v45-prefix-priority"`
can also acknowledge a person's tone while they are still speaking. The
controller keeps listening through pauses of up to 1.4 seconds. The streamed
`exploration` setting changes the confidence required to act early.
Try 0 for a reserved listener, 0.5 for the usual setting, or 1 for a more
sensitive listener. The higher settings can mistake a downcast voice for a
pleased one. [Timing, controls and recorded examples](../research/measurements/body-gym-causal-listener-2026-11-24.md)

To keep a tilt responsive while Loopy is already turning, add
`--body-checkpoint "$HOME/loopy-body-gym/trial-v47-posture-control"` to the
Gemma simulator command on the Mac. This version uses the measured head
angle at the first decision for the new instruction to set the supporting
torso target in a demonstrated tilt. [Moving-scan comparison and conversation with sound](../research/measurements/body-gym-moving-tilt-2026-11-24.md)

To retime slow tilts from the current head pose with the existing command reader,
select `--body-checkpoint "$HOME/loopy-body-gym/trial-v48-timing-only"`.
For the experimental reader of tilt speed and size, try
`--body-checkpoint "$HOME/loopy-body-gym/trial-v48-timed-tilt"` in the Mac
simulator. One tested instruction is “Could you tilt your head just a little
to your right? Do it very slowly and stay there.” The body worker caches
the instruction reading and advances the demonstration from the pose where
it received the request. Some descriptions and negations can still trigger
a tilt. [Listening film and control measurements](../research/measurements/body-gym-slow-tilt-2026-11-24.md)

To try a more animated listening response with the same command reader, select
`--body-checkpoint "$HOME/loopy-body-gym/trial-v49-listener-rhythm"` in the
Mac simulator. A pleased-sounding speaker can elicit two small rises. Arousal
controls how widely the antennas move. The comparison includes the same speaker
reading the same sentence twice. [Film and listening results](../research/measurements/body-gym-listener-rhythm-2026-11-24.md)

The final control trial uses `--body-checkpoint "$HOME/loopy-body-gym/trial-v50-scope-r2"`.
It combines the earlier single-rise listener with the learned reader for requests,
negations and descriptions. Use `trial-v48-timing-only` for everyday listening. The control trial
can still miss requests that combine a fixed gaze with a head tilt.
[Checkpoint comparison](../research/measurements/body-gym-convergence-2026-11-24.md)

### Direct Gemini Live and the conversational body

For local body experiments, add `--body-stub` to a Gemma run. This opens a silent local session on wake and turns off coordination. The body still receives camera frames and room audio. From the same Mac and control socket, `loopy-ctl body-state --affect curious --arousal 0.85 --exploration 0.9` sets the demeanor for this wake cycle. `loopy-ctl body-prompt "Tilt your head to your right."` sends one scoped movement request. Pass `--socket PATH` before the command when using a custom socket.

Add `--body-face-follow` to use the local face detector and bounded gaze follower when Gemma has released gaze. The face follower drives yaw and pitch through the same writer. Explicit requests, holds and active learned trajectories take priority. The detector interpreter can be selected with `REACHY_FACE_PYTHON`. On a physical trial, `--head-tracking-watchdog monitor` records sustained measured head error without withdrawing motion for that error. The default is `stop`. Status reports the measured error, the current allowance, and the consecutive miss count.

In `stop` mode, two consecutive tracking misses near the shell can trigger
one small retreat. Loopy cancels the move and waits for the next health
reading. A good reading releases the hold. A third miss withdraws motion.
This uses the predicted clearance and measured orientation error. The robot
has no direct contact measurement in this loop.

The direct CLI defaults to 28°/s. The physical Play profile allows up to 42°/s and refreshes the target at most every 160 ms. It waits 240 ms to acquire a face. For smaller shifts beyond 5.5° horizontally or 4° vertically, it waits for 180 ms of persistent drift. A displacement of 10° or more can trigger a correction immediately. The tracker sends a short camera observation when one face moves at least 6° sideways or changes apparent distance. A new observation wakes the policy and is available in Gemma's multimodal prompt for 1.25 seconds. While Loopy follows a face, the local tracker maintains gaze, and Gemma can acknowledge a change with its antennas. Distinct moving objects, a separate speaker, room impacts and explicit body requests can still take priority. Private status includes the latest tracker text, room sound admissions, and the source of the last learned plan.

Add `--body-mirror-distance` for a small forward or backward lean along the current gaze. Both face-box dimensions must grow by at least 18% or shrink by the inverse ratio for 180 ms. Loopy can lean up to 7 mm and ease back as the person returns. This uses apparent size from one camera.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/a-little-closer-still.webp">
    <img src="illustrations/small/a-little-closer.webp" width="400" alt="A green inchworm peeks out of a red apple. Loopy leans close enough for a tiny nose bump.">
  </picture></a>
</p>

Add `--body-stub-voice` alongside `--body-stub` to speak short English body commands in the silent Gemma trial. It uses the robot's microphone and the gym environment's cached Whisper base.en weights. For example, “look left,” “nod your head,” “tilt your head to your right and hold it,” and “resume tracking” go through the same body admission as typed requests. Ordinary commands yield back to tracking after five seconds. Explicit holds last up to twenty seconds and “resume tracking” releases them sooner. The stub stays silent and discards ambient transcripts. Its private status reports recognized utterances and accepted command counts.

Play has puppy tilt on. For a direct run, use `--body-mirror-tilt mirror`. This includes face follow and uses the Reachy SDK’s local YuNet face detector on the existing camera stream. MediaPipe Face Mesh measures the eye line within each detected face crop. Horizontal aim is halfway between the face-box center and the eye midpoint. A horizontal correction leaves a 2.25° margin in physical Play. Vertical aim follows the eye line, falling back to 40% of face height. Mirroring uses the current gaze when there is room. Near the rim it can borrow up to 5° of pitch during the tilt. The roll returns before the gaze settles. On calibrated hardware, the follower also corrects persistent image error once the writer and measured head have settled. The correction grows by up to 5° per second and is capped at 12° in either direction. Private status reports this correction and the signed residual in `face_follow` (positive is Reachy’s left). Face Loopy upright, then tilt your head and hold. After establishing a steady, near-upright reference for 0.2 seconds and seeing a tilt of at least 13° from that reference for 0.20 seconds across fresh frames, Loopy perks one antenna if free and starts rolling 70 ms after the trigger, aiming for three quarters of the observed angle, up to 15°. The gesture lasts up to 1.15 seconds before a 0.45-second return. Loopy can relax sooner if you straighten, tilt the other way, or leave her view. The tilt estimate uses the gravity reference at the face’s position and the median of three frames. Another tilt requires a fresh upright pause. A deliberate gesture or an active head trajectory takes priority. The `puppy_tilt` status field reports eye-line angle, requested and fitted roll, temporary pitch change, limited fits and triggers. Check the writer and measured pose for actual travel. Use `loopy-ctl body-mirror-direction opposite` to reverse the next response, or `mirror` to restore the original direction. On the physical robot the image is paired with measured orientation at receipt, so fast camera movements can reduce accuracy.

Add `--body-idle-motion` for subtle movement when Gemma releases the body. This also enables face follow. After a fresh, empty view, Loopy occasionally glances toward straight ahead and back. Each glance covers 30% of the angle from center, capped at 10°, then scaled by the current exploration strength. A face box interrupts the glance during acquisition, and a tracked face suspends scheduled empty-room scans. While idle, Loopy also varies torso yaw under the current camera heading and sways both antennas by the same signed joint offset. Each varies by up to 4°. The private status field `idle_motion` reports the requested offsets. Directed holds and active Gemma trajectories own the body.

During quiet intervals, the center of the torso swivel also drifts toward half the camera heading, at up to 2°/s. This lets a torso pointed away from a stationary person unwind while Loopy keeps looking at them. Tracking corrections suspend the drift. The status fields `balance_deg` and `swivel_deg` show the slow shift and the smaller movement around it.

With the conversational Gemma controller selected, Gemini can give Loopy a deliberate request or initiate a gesture as it speaks. An explicit request such as “tilt your head to your right and hold it” goes to the learned controller as one instruction. “You can move again” releases a hold. The controller continues to use the head camera, room audio and its own marked speech during the conversation.

`set_body_state` changes ongoing demeanor. A named affect selects its preset. Supplying only arousal, valence, or exploration adjusts those values individually. Changes survive interruptions and subsequent gestures through the current wake cycle. The operator-selected personality still supplies the body’s underlying style.

On checkpoints with phrase timing, `direct_body` can attach a speech accent to a short quote from Loopy’s current reply. The body matches the quote against scheduled playback and shares one gesture with its local speech response. A pending or admitted cue is a handoff receipt. Measured movement during a cue and the camera HUD provide feedback about what actually moved. Saying “do it again” asks for a fresh gesture.

In a five-request simulator comparison, Extended Thinking on E4B v48 relayed all five requests with this prompt. [Gemini Live simulator trials](../research/measurements/body-gym-live-body-contract-2026-11-24.md)

### Let Robotics ER choose the simulator's gestures

After the ordinary simulator setup, run the following on the Mac or in OrbStack:

```sh
scripts/loopy-sim setup-gestures
scripts/loopy-sim daemon
scripts/loopy-sim viewer                       # separate terminal
scripts/loopy-sim app --er-gestures --er-paid-tier --video-format jpeg --er-trace /tmp/loopy-gestures.jsonl
scripts/loopy-sim wake                         # separate terminal
```

Use the paid-tier flag with a Gemini project that has billing enabled. Set
`--er-budget-usd` for the daily ER budget. Add `--er shadow` to observe ER's
decisions without playing them. The optional Python environment downloads the
pinned v8 intent adapter, base planner and v4 residual generator on first use.
The worker uses Apple MPS when available. Set `LOOPY_GESTURE_DEVICE=cpu` for
CPU inference. Wait for the worker-ready log and app socket before waking.

Say “Loopy, nod twice slowly.” A `queued` receipt acknowledges the request;
`first_writer_output` and `completed` refer to simulator playback. The trace
includes the chosen intent, generation time and any rejection. When the request
allows an unspecified amplitude, playback may use a smaller checked excursion.
Interrupt a slow shake with “look right.” Pointing uses a neutral-aligned,
approximate pinhole model of the fixed webcam. This mode disables the face-following
reflex because virtual head turns cannot recenter a face in the laptop image.
“Straighten your head and face forward” uses Loopy's centering action to level a
held tilt. Camera updates wait while a gesture is being generated or played.
End the trial with `scripts/loopy-sim sleep` and close the app, viewer and daemon.

### Try timed pose goals

Start the simulator daemon and viewer as above. Launch the app with the experimental planner:

```sh
scripts/loopy-sim app --er-pose-goals --er-paid-tier --er-budget-usd 4 --video-format jpeg --er-trace /tmp/loopy-pose-goals.jsonl
```

Wake Loopy in a second terminal. Try “turn just your head to an absolute yaw of 17 degrees and hold,”
“straighten your head and face forward,” and “nod twice slowly with a one-second pause between nods.”
Use `scripts/loopy-sim sleep` when finished.

ER supplies up to eight timed waypoints over sixteen seconds. Each names an absolute target or an
offset from the settled starting pose. Available axes are head yaw, pitch, roll, body yaw, both
antenna angles in degrees, and head height in millimetres. ER lists each axis it wants to change.
Unspecified axes retain their previous
targets. Each waypoint has a travel time and an optional hold. Travel is rounded to the nearest
40 ms and a hold is rounded up. The trace's `pose_goals` event records those choices.

The app checks an eased path from the measured starting pose, then the pinned v4 residual
generator adds movement on the changing axes between waypoints. The app checks the generated
path at 50 Hz for clearance, joint feasibility, speed, arrivals and holds before playback.
The controller bounds each requested axis before calculating travel times. For the farthest
left or right turn, ER can turn head and torso together toward ±50° head yaw and ±45° body
yaw. A head-only turn keeps the torso at its existing heading. A straight neck lift uses only
`height_mm`, bounded to ±12 mm. The trace records both waypoint lists under `clamped` with
reason `axis_limit` (or `height_limit` for a height-only correction).
When a waypoint would bring the head too close to the shell, the controller shortens that leg
and preserves its travel and hold times. The gesture trace records both sets of targets as
`clamped`. If the generator adds an unsafe deviation between reachable targets, the controller
checks the eased path without that deviation and records `residual_limited`. If a leg would
exceed an axis speed limit, the controller lengthens its travel and records `retimed`.
Holds keep their requested duration. The sixteen-second limit applies to the adjusted sequence.
For a plain “look up,” ER receives a suggested pitch based on
the current pose and the clearance between the head and shell. Final head and body targets stay
held. Ordinary antenna cues may resume after playback. The measured yaw, centering and pause
results are in the [trial report](../research/measurements/er-pose-goals-2026-11-20.md).

To repeat the comparison on the Mac, run this from the checkout after simulator and gesture
setup. It uses a fresh in-process SDK mockup for each turn, live ER, a synthetic image and
scripted transcripts. It prints receipts and mockup measurements and shares the app's ER budget.

```sh
PYTHONPATH=src:. ~/.local/share/loopy/simulator-venv/bin/python tools/diagnostics/pose_goal_trial.py --er-paid-tier --budget-usd 4
```

### Test Robotics ER with Gemini Live switched off

Add `--er-only` to the simulator launch. This opens only the Robotics ER session on wake.
ER takes spoken requests directly from the microphone, uses current camera frames, and responds
through its body tools. Loopy stays silent. Visual heartbeats default to zero so scripted turns have
the ER socket to themselves. Set `--er-heartbeat 2` to exercise unsolicited visual decisions.

```sh
scripts/loopy-sim app --er-only --er-pose-goals --er-paid-tier --er-budget-usd 4 --er-trace /tmp/loopy-er-only.jsonl
```

With the daemon and viewer running, wake Loopy from a second terminal.

```sh
scripts/loopy-sim wake
scripts/loopy-sim status
```

Once `embodied.state` shows `idle`, speak or send a repeatable typed request.

```sh
scripts/loopy-sim er-prompt "Turn only your head to an absolute yaw of 12 degrees and hold."
```

A typed prompt returns a queue receipt. Check `pose_goals`, `tool_call` and `gesture` events
for the decision and playback. If you speak while ER is deciding, the microphone can hold
one short follow-up in memory for up to six seconds from onset. If ER shows no activity
for four seconds after speech ends, the app sends one text cue on the same turn. ER closes
a tool turn with a private text completion. If it repeatedly calls `ack` after an action,
the app opens a fresh ER connection and preserves the admitted motion. The trace records
`audio_buffered` and then a separate audio request when ER takes that turn. If the slot
is full or the follow-up expires, the trace records `audio_dropped` with the reason.
Run `scripts/loopy-sim sleep`
when you're finished.
Add `--hud on` at launch to send the 768×768 motion dashboard to ER. The upper rectangle shows
the camera. The lower panel renders Loopy's head, torso and both antennas from the robot's CAD
meshes using frame-matched pose telemetry. Nine small indicators show the measured angles and
X/Y/Z displacement. A missing measurement displays `Pose unavailable`. If an admitted
gesture has a shortened target, the operator feed and app log show the requested and accepted
values. ER receives the warning as text with its next turn. Translation uses millimetres. ER can request Z with
`height_mm`, and X/Y provide visual feedback. The gauge endpoints show nominal axis limits.
Gemini Live gets the conversation dashboard with speaker activity and emotion. The operator's
image preview follows ER in an ER-only trial. ER uses
coordinates on the square image for pointing. Loopy maps points inside the camera rectangle
back to the webcam and rejects points on the panel. The request trace lists the delivered
dashboard frame IDs under `dashboard_frames`.
If speech seems to do nothing, check `embodied.speech_detection` in status. It reports the
current microphone RMS, the speech threshold and whether an utterance is active.
An `audio` request in the ER trace confirms that speech passed the local detector.
Status reports `gemini_live_enabled: false`. Use `--er-arm transcript` for typed-only input or
`--er shadow` to inspect tool decisions without playing them. The paid-tier flag and daily
ER budget still apply.

## Prepare and check offline

```sh
uv sync --extra wake --extra hud    # plain `uv sync` removes the wake and HUD extras
uv venv --python 3.12 .venv-face
uv pip install --python .venv-face/bin/python -r tools/dev/face-requirements.txt
source .venv/bin/activate
loopy-app
.venv/bin/python tools/evaluation/simulate_robust_runtime.py
.venv/bin/python -m pytest -q -rs
```

The default invocation prints a preview without reading credentials, connecting
to the robot or opening a cloud session. The simulation uses synthetic devices
and a fake provider. These checks do not establish physical acceptance.

The SDK uses NumPy 2; the MediaPipe 0.10.18 worker uses NumPy 1.26.4 in
`.venv-face`. Keep both environments. Dependencies are locked in `uv.lock` and
`tools/dev/face-requirements.txt`. This workstation also has system GStreamer,
PyGObject and the Rust WebRTC plugin; `uv sync` alone does not install those.
The SDK is pinned to 1.11.0 because media timing uses some private SDK fields;
the [upgrade validation](../research/measurements/sdk-1.11.0-2026-09-28.md) records
the compatibility checks and separates the laptop client from robot-daemon changes.

## Run with the robot

The managed way is `loopy` (installed by `scripts/install_loopy.sh`): it starts
the app under the session manager with the saved settings and session recording,
then opens the Pi operator UI. See [the control panel](../research/loopy-control-panel.md).

To run the app directly during an attended session, start it in one terminal:

```sh
export GST_PLUGIN_PATH="/opt/gst-plugins-rs/lib/x86_64-linux-gnu${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}"
loopy-app --run --seconds 330
```

Then use a second terminal to wake or control it:

```sh
loopy-ctl status
loopy-ctl wake
loopy-ctl interrupt
loopy-ctl sleep
```

Set the hardware identity for your robot before connecting. Startup checks the device ID and refuses another managed app or local motion owner.
Startup holds the supplied pose. It does not enable motors or alter torque,
gains or daemon control policy. Wake and wind-down use the local body routines.
Keep Loopy upright with her head and antennas clear during attended testing.

Two checkouts can't drive her at the same time, whether they belong to one repository or to two. An app takes the lock of its
checkout, `.reachy-app.lock`, and then the robot's own, `~/.local/share/loopy/locks/robot-<hardware ID>.lock`. If either is
taken, it stops before it connects. `tools/robot/launch.sh --check` says whether the robot's own lock is free. Update every
checkout and worktree before you keep two repositories side by side. One from before the second lock takes only the first,
so it doesn't notice an app of another repository and isn't noticed there. The simulator and `launch.sh --dry-run` leave the
robot's own lock alone. The locks count for one account on one computer and say nothing of an app on another. The Linux
machine beside a Mac belongs to that computer: a tool that starts in there takes the Mac's locks as well.

A lock is free again as soon as its app has stopped or crashed, so its file is never a stale one to clear away. Stop the app that
holds it. If you delete the file meanwhile, a second app can take her. The robot's own lies in the home folder of your account,
whatever `HOME` says.

Normal startup loads `GEMINI_API_KEY` or `GOOGLE_API_KEY` from the environment or
existing ignored configuration. No cloud session opens until wake. Manual wake
is the default. A trained **Hey Loopy** candidate is available for an explicit
attended `--wake-trial`; see the [trial instructions](../research/handoffs/wake-trial-2026-09-27.md).
Candidate manifests are refused without that option, and the private status
reports trial mode, model hash and threshold. One short greeting
follows a quiet manual wake. An opening request, interruption
or wake-word activation suppresses that greeting. Sleep is explicit;
there is no inactivity timer. **Ctrl-C stops the app and closes its resources,
preserving torque and power.** It does not request the tucked sleep pose.

Useful options:

- `--no-camera`: disable cloud video; local face tracking continues.
- `--no-face-tracking`: disable the local detector. Combine with `--no-camera`
  to avoid camera capture.
- `--no-motion`: no motor commands; voice and enabled camera services remain.
- Trial Duplex in the simulator with `scripts/loopy-sim app --live-model gemini-live-duplex-1`
  on macOS. On Linux, start a local `reachy-mini-daemon --mockup-sim --no-media`
  and use `loopy-app --run --mode simulator --live-model gemini-live-duplex-1 --no-camera --no-motion --no-face-tracking --sim-audio-dir "$HOME/loopy-sim-audio"`.
  Keep Chord and reconstructed history enabled. Duplex selects JPEG at up to
  1 FPS, a 250 ms playback reserve and automatic turn-taking. It requires
  GEMINI_API_KEY. Wake only for a deliberate session and obtain consent before
  any capture. Sleep promptly because silence is billed. See the
  [RFC](../research/gemini-live-duplex-rfc.md) for the physical deployment gate.
- Try [Gemini Live 1](#a-second-voice-for-play-from-google) in the simulator with `scripts/loopy-sim app --live-model gemini-live-1 --thinking-level MINIMAL --vad-silence-ms 1060`.
  With `--her-memory read` it needs a `--memory-folder` of its own, and with `--history on` a `--history-folder`. It refuses those of the robot.
- Select standard Gemini Live with `scripts/loopy-sim app --live-model gemini-3.8-live`.
  Add the same option to an existing Gemma simulator command to keep its body controller.
  The standalone simulator defaults to `gemini-3.8-live-extended-thinking` at `--thinking-level LOW`.
  The extended model also accepts `MEDIUM` and `HIGH`. [Voice and motion timing comparison](../research/measurements/body-gym-live-responsiveness-2026-11-24.md)
- `--seconds 0`: run until stopped (the default).
- `--mode local`: use the existing daemon on the robot's CM4. Deployment,
  actual on-bot media and sustained load still need measured acceptance.

See [operation and deployment](../deploy/README.md) for the private sidechannel,
optional background tasks, fault handling and wake assets. The service template
is not installed or enabled.

## How the parts fit

- **Audio** flows from the robot microphone through GPT-Live to the robot speaker in Play. Capture and playback
  follow SDK clocks. Playback keeps the user-selected 800 ms reserve (`--playback-reserve-ms`, or `tools/robot/launch.sh --reserve-ms`;
  1600 ms before 2026-09-27). A smaller one grows by 200 ms after every gap in a word, up to 800. There are 3000 ms SDK
  queues and 2500 ms scheduling cap. Bounded admission waits for capacity without
  discarding speech. An independent receiver processes interruption while PCM
  admission waits. Operator interruption also fences old provider output.
- **Vision and attention** share one camera reader. It feeds the local
  320×240 detector at up to 15 Hz and supplies the provider video path.
  GPT-Live receives H.264 over WebRTC. Attention rejects observations older
  than 0.45 s. Receipt timestamps estimate when frames became available.
  Detector failure withdraws tracking while healthy voice/video continue.
- **Motion** in Play uses a 42°/s gaze cap. The calibrated tracker aims at
  the eye line when available. Mirrored tilts fit the current gaze. Search
  and expressive look-aways yield and return through the same writer.
  Requested gestures take priority over automatic speech accents.
  Interruption, sleep and faults still cancel output through the runtime.
- **Character:** prompt 2.2.0 uses selective record-based continuity alongside
  persistent Loopy identity, English conversation, limited Hindi comprehension
  and explicit activity and memory receipts. Helping with a technical task or using a tool
  does not change her personality. Queued movement is never claimed as completed.
- **Lifetime:** background tasks can survive conversational interruption;
  correction or cancellation invalidates their obsolete results. Sleep waits
  for cloud resources to close. Closure failures retain ownership and expose
  pending status instead of starting another session.

A direct `loopy-app` run saves no recordings; the managed `loopy` command
records every session under `~/loopy-data/sessions/` (user decision, 2026-09-27).
With a Gemini voice, audio and enabled camera frames go to Google while awake. With
GPT-Live, `--decide` sends it the last lines of the talk, and in words how many
people are there, where they speak from and whether they look at her. It is off by
default. Optional background work is explicit.

## Diagnostics and acceptance

Check the [operating precautions](start.md) before using hardware.
Attended checks still to run are in [research/testing-todo.md](../research/testing-todo.md).
Earlier acceptance of
framing, following, search and object recognition remains separate from this
new runtime's physical acceptance and prompt behavior.

For motion regressions, use the [motion diagnostic skill](../.agents/skills/reachy-motion-diagnostics/SKILL.md)
and `tools/diagnostics/reachy_known_good_nod.py` (offline preview by default). For audible
cutoffs, use the [acoustic-loop skill](../.agents/skills/reachy-acoustic-loop/SKILL.md).
Zero counted drops do not prove continuous sound, and enabled motors do not
prove target following. Preserve actual fault and ownership checks.

The [runtime contracts](../research/robust-runtime.md), [body lifecycle](../research/body-lifecycle.md)
and [attention design](../research/visual-attention-live-actions.md) describe the
current implementation. Head/body motion is exclusive: a gesture or look pauses
tracking, which resumes after settling and a fresh frame. The primary app disables
continuous breathing and speech bobbing. Tracking tolerates a 4-degree comfort
zone and debounces small drift for 150 ms, while larger shifts respond promptly.
When a new head request replaces a moving path, the writer brakes first, then
starts the new gesture's clock. Cancellation stops at the resulting pose; it
does not snap back or restart the old bit. `center` stays at neutral head/body.
These latest changes passed offline checks and await attended acceptance; see the
[trial record](../research/measurements/robust-attended-2026-09-20.md).
Longer-term persona layers remain deferred.

<p align="center">
  <a href="illustrations/README.md"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="illustrations/small/right-of-way-still.webp">
    <img src="illustrations/small/right-of-way.webp" width="400" alt="Loopy rides up to a tiny snail, brakes and politely backs up. Two antennae answer two feelers.">
  </picture></a>
</p>

## Chord/Pi coordination and operator UI

The optional coordinator adds durable research, provenance memory and bounded
idle cognition, operated from Pi. Python remains the sole SDK/media
and motor owner. Build and runbooks: [coordinator/README.md](../coordinator/README.md).

Use Pi's regular coding-agent interface with the Loopy extension:

```sh
./scripts/loopy_pi.sh --loopy-control-socket /tmp/loopy-1000/control.sock
```

Run `/loopy` for the dashboard, `/loopy help` for commands, or use Pi chat with
the Loopy tools. Attachment and quitting leave the app running; `/loopy sleep`
and `/loopy full-stop` are explicit controls. The launcher uses pinned Pi 1.1.0
and requires the coordinator build. The managed `loopy` and direct `loopy-app` commands both default to
`--coordination chord`. Capability
promotion is explicit. No robot session is started by a build or Pi attach.

## Live conversation history

Loopy starts with Chord and `--live-history-mode reconstruct` by default, including in the laptop simulator. Build the coordinator with Node 24 or newer from the checkout (`cd coordinator && pnpm install --frozen-lockfile && pnpm run build`). The Mac simulator setup command includes this build.

During a long conversation Loopy prepares each exchange once, when it is over: its exact dialogue and historical camera frames. She puts the whole talk together only when a new session needs it, because that takes longer with every minute and holds her body up. She keeps up to four selected frames for each of the last three completed exchanges and up to two for older exchanges. A quiet handoff gives a fresh Live session this history and forwards microphone samples captured during the switch. Sleep ends the conversation, and so does a lost voice when the notebook has died and part of the talk was never stored: she wakes up again without it. Saved memories have their own retention and recall settings.

Inspect `live_history` in status for the selected mode, readiness, source gaps and last handoff. `body_orders` in the same status counts the orders that reached the robot more than 30 ms after the one before while she was up, with the jobs that were at work meanwhile (`app.py motor_writer` is the writer itself). The log says it at once when there are ten in a minute, and again when she goes to bed. With `--live-history-mode shadow`, Loopy prepares history while the current provider handles compression. Use `--live-history-mode native` for provider-only context management. Explicitly disabling coordination also selects native history.
