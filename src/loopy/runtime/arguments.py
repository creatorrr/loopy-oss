"""Direct application CLI and pure argument validation."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from loopy.paths import CHECKOUT_ROOT as ROOT
from loopy.prompts.texts import MODEL
from loopy.providers import live_voice
from loopy.providers.gemini_contracts import DUPLEX_MODEL, LIVE_MODELS

GPT_LIVE_MODEL = "gpt-live-1.2"
LIVE1_MODEL = "gemini-live-1"
PLAY_MODELS = (GPT_LIVE_MODEL, LIVE1_MODEL)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true", help="Connect to the selected robot; start ASLEEP")
    p.add_argument("--operator-config", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--mode", choices=("network", "local", "simulator"), default="network",
                   help="simulator uses the local --mockup-sim daemon and laptop media")
    p.add_argument("--body-controller", choices=("classic", "gemma"), default="classic",
                   help="Use the trained local Gemma System 1 controller with Gemini Live in simulator or wireless network mode")
    p.add_argument("--body-stub", action="store_true", help="Use a silent local System 2 controlled by loopy-ctl")
    p.add_argument("--body-stub-voice", action="store_true", help="Transcribe short body commands locally in the silent stub")
    p.add_argument("--body-mirror-distance", action="store_true", help="Mirror a sustained approach or retreat with a small head lean")
    p.add_argument("--body-mirror-tilt", choices=("mirror", "opposite"),
                   help="Answer a sustained face tilt using SDK eye landmarks; includes face-follow")
    p.add_argument("--body-mirror-policy", type=Path,
                   help="Optional local NPZ model for deciding when to answer a tilt or lean")
    p.add_argument("--body-face-follow", action="store_true", help="Let fresh local face detections guide idle Gemma gaze")
    p.add_argument("--body-idle-motion", action="store_true",
                   help="Add inward glances, small torso swivels and paired antenna sway during idle Gemma gaze")
    p.add_argument("--voice-view", choices=("off", "line", "rear", "front", "rear-motion", "front-motion"), default="rear-motion",
                   help="Marks on GPT-Live's camera with the streaming body. The little figure can stay or appear only for motion")
    p.add_argument("--body-motion", choices=("plans", "stream"), default="plans",
                   help="Who moves the body between requests. Plans plays the checkpoint's own gestures as today. "
                        "Stream runs the v70 motion engine and composed performances")
    p.add_argument("--body-fixes", action="store_true",
                   help="Repair four faults of --body-motion plans: the pose of a picture is that of its exposure, a lost Gemma "
                        "worker is restarted, paths allow for a turning torso, and the checkpoint may choose its speech gestures. "
                        "Stream always has them")
    p.add_argument("--motion-bank", type=Path,
                   help="Motion clips for --body-motion stream, an NPZ with its JSON beside it. Default the starter bank")
    p.add_argument("--line-reader", type=Path,
                   help="Folder of the small model that tells Loopy's body what a line is for, such as a joke or bad news. "
                        "For --body-motion stream")
    p.add_argument("--line-reader-python", type=Path, help="Python with torch and transformers for --line-reader")
    p.add_argument("--look-reader", type=Path,
                   help="Folder of the small model that tells Loopy's body what only pictures show, such as that somebody "
                        "pets her or points. For --body-motion stream on a Mac")
    p.add_argument("--look-reader-python", type=Path, help="Python with mlx-vlm for --look-reader")
    p.add_argument("--quick-words", type=Path,
                   help="Python with mlx-audio that writes down what people say on this Mac, for Loopy's body alone and a second "
                        "before the conversation has it. Its model lies in models beside its environment. For --body-motion stream")
    p.add_argument("--quick-ears", choices=("auto", "off"), default="auto",
                   help="Auto lets the body of --body-motion stream hear the wireless robot a quarter of a second sooner than the "
                        "conversation does, which stays as it is. Where that way fails the body hears with the conversation again")
    p.add_argument("--quick-pictures", action="store_true",
                   help="Do not hold the wireless robot's pictures back, for anybody. For --body-motion stream. How late they then "
                        "are has not been measured, so --body-camera-lag has to be found again")
    p.add_argument("--glide", choices=("off", "ways", "all", "one", "fall"), default="off",
                   help="Slow ways of the head are rested out and gone in one go, because it trembles when it creeps. all does that with her "
                        "breath too, the others leave that as it is. one never goes a long slow way in two goes, and fall goes down with a slow "
                        "start and a quick end besides. For --body-motion stream")
    p.add_argument("--body-sounds", choices=("off", "on"), default="off",
                   help="She can be heard to sneeze, yawn, snore, hiccup, sigh, whistle to herself and clear her throat, with the movement, seldom, and when "
                        "somebody asks for it. For --body-motion stream with --sounds. The sounds are not supplied (assets/sound/README.md), and without them she moves in silence")
    p.add_argument("--held", choices=("auto", "off", "log", "on"), default="auto",
                   help="She knows that she is in somebody's hands, by their words and the motion sensor in her head, until she can feel that she stands. On: her body keeps "
                        "still, her head looks about a little, and she doesn't dance or dream. log only writes down what she would have known. auto is on with --body-motion stream and a camera, which it needs")
    p.add_argument("--keeps-looking", choices=("auto", "off", "on"), default="auto",
                   help="What somebody asks her to look at, a thing or a view, she goes on looking at until they release her, also when the tracker loses it. She "
                        "lives meanwhile, and glances at whoever speaks now and then. auto is on with --body-motion stream, which it needs. For a thing it also needs --er on, and Robotics ER then gets "
                        "a picture now and then to look for it. Without that only a view or a direction counts, and nothing is sent for it")
    p.add_argument("--patience", choices=("off", "some", "on"), default="off",
                   help="The beginning of a reply waits until whoever speaks has finished, and is dropped unheard if they go on. some waits only while "
                        "they speak and for as long as no real answer comes sooner. on also hears by the words and their tune that a sentence is still open, waits up to 2.5 s for it, and is sooner "
                        "after a plain end. For GPT-Live or Gemini Live 1 with --body-motion stream, a camera and --quick-words, whose model is not supplied. Without that it does nothing. "
                        "python -m loopy.sound.turns fetch gets the ear for the tune")
    p.add_argument("--hats", choices=("off", "mac", "replay"), default="off",
                   help="A hat with a door sensor in it. mac listens to that over the Mac's Bluetooth: with the hat on she moves gently and does not lie "
                        "down. replay plays --hats-file in the simulator. For --body-motion stream. loopy hats shows what the sensor says and learns it")
    p.add_argument("--hats-file", type=Path, help="Reports of the sensor for --hats replay, one in each line")
    p.add_argument("--chest", choices=("off", "on"), default="off",
                   help="A small screen on her chest: what somebody dictates for it, a word for her to guess, and that she's not in while she sleeps. Everybody in the room can read it, "
                        "and the service that is her voice is told what stands there. You need the screen and a program for it (docs/operation.md). In the simulator its "
                        "pictures go into a folder. For GPT-Live or Gemini Live 1 with --body-motion stream. loopy chest tells the app where the screen is")
    p.add_argument("--curious", choices=("off", "reads", "on"), default="off",
                   help="She reads a short true piece now and then while she daydreams, wonders about what she doesn't know, and has some of it found out. On: she also asks somebody "
                        "there something, or tells of what she has read, once or twice in a session, in a real pause. The last lines of the talk go to OpenAI for it, without the names that she knows, and her own store "
                        "gets her questions. At most 12 cents a day, and about three more at night. Needs --her-memory and --web")
    p.add_argument("--deep-thought", choices=("off", "on"), default="off",
                   help="What deserves more than a quick line she goes quiet over, while a stronger model thinks it through for her. OpenAI gets the last seven minutes of the talk for it, up to three lines of what she "
                        "knows from before, and a picture if it is about what she sees. The names that she knows stay here. About three cents each time, and ten dollars at most until the app starts again. For GPT-Live or Gemini Live 1 with --body-motion stream")
    p.add_argument("--draws", choices=("off", "on"), default="off",
                   help="She draws on that screen, when somebody asks her to or because she likes to. OpenAI gets one sentence of what, without the names that she knows, and the newest picture of her "
                        "camera if it is somebody or something before her. About 7 cents each, and two dollars a day at the most. For --chest")
    p.add_argument("--chest-folder", type=Path, help="Where that and what stands there is kept. By default in ~/.local/share/loopy/chest")
    p.add_argument("--head-tracking-watchdog", choices=("stop", "monitor"), default="stop",
                   help="Action on sustained commanded-to-measured head error")
    p.add_argument("--body-checkpoint", type=Path, help="Extracted Gemma body adapter directory")
    p.add_argument("--motors-on-wake", action="store_true",
                   help="A Hey Loopy to an app that was started with the motors off switches them on, as play does, and gets her up")
    p.add_argument("--speech-director", type=Path,
                   help="Optional local NPZ readout for acting out a line in the Gemma speech pass")
    p.add_argument("--speech-gestures", choices=("auto", "playful", "checkpoint"), default="auto",
                   help="How to perform automatic speech gestures. Auto uses playful on Gemma v62.")
    p.add_argument("--body-hud", action="store_true", help="Include the latest sensor dashboard as an extra image for Gemma")
    p.add_argument("--body-camera-fps", type=int, choices=(1, 4),
                   help="Camera sampling rate for the local Gemma body controller")
    p.add_argument("--sim-room", type=Path, help="Simulator camera input: local room directory, room.json or .spz file")
    p.add_argument("--sim-room-toys", type=Path, help="Animate tabletop cars from a local scenario JSON in the simulator room")
    p.add_argument("--sim-audio-dir", type=Path, help="Read microphone WAVs from DIR/mic and write simulated speaker audio to DIR/speaker.wav")
    p.add_argument("--body-camera-lag", type=float, default=.36,
                   help="With --body-fixes or stream, seconds from exposure to receipt on the wireless robot, 0 to 0.6. "
                        "Refitted while Loopy moves. 0 trusts the pose at receipt")
    p.add_argument("--pretend-time", default="", metavar="MOMENT", help="Simulator wall clock at startup, e.g. 2026-12-26T23:58, "
                   "with an optional multiplier such as x10")
    p.add_argument("--host", default=None, help="Network host; local and simulator modes use 127.0.0.1")
    p.add_argument("--hardware-id", default="configure-your-reachy")
    p.add_argument("--socket", type=Path)
    p.add_argument("--wake-model", type=Path)
    p.add_argument("--wake-manifest", type=Path)
    p.add_argument("--wake-trial", action="store_true",
                   help="Opt into an attended candidate-model trial; does not promote the manifest")
    p.add_argument("--no-motion", action="store_true")
    p.add_argument("--no-motion-recovery", action="store_true",
                   help="Keep motion latched off after an SDK/health link loss until restart (pre-2026-09-27 behavior)")
    p.add_argument("--robot-outage", choices=("exit", "wait"), default="exit",
                   help="exit: stop after the 15 s health grace (default); wait: close cloud, pause wake and "
                        "poll until the robot verifies again (research/measurements/network-blip-recovery-2026-09-27.md)")
    p.add_argument("--no-camera", action="store_true", help="Disable cloud video; local tracking remains available")
    p.add_argument("--no-face-tracking", action="store_true", help="Disable the local face detector")
    p.add_argument("--tracking-speed", type=float, help="Tracking speed cap in deg/s (1–45); default 28 with Gemma face follow, 18 otherwise")
    p.add_argument("--body-assist", choices=("off", "on"), default="off",
                   help="Turn the torso under a sustained gaze. Gemma uses idle motion for this between gestures.")
    p.add_argument("--reach-model", choices=("worst", "refined"), default="worst",
                   help="Head-shell envelope: worst (default; fixed worst-case servo error) or refined (the "
                        "writer's servo model of its own commands: ~3 deg more yaw at the edges, less looking up "
                        "and straight down; see the measured limitations in "
                        "research/measurements/reach-refined-2026-09-28.md)")
    p.add_argument("--speech-eagerness", choices=("low", "medium", "high"),
                   help="GPT-Live reply timing (default high)")
    p.add_argument("--character", choices=("classic", "new"), default="classic",
                   help="Who Loopy is with GPT-Live, for comparison")
    p.add_argument("--voice", default="marin", help="GPT-Live's voice: marin, another English one of its own, or one that you have designed yourself, by the name of its file in "
                   "~/.local/share/loopy/live-voices. docs/operation.md tells how to make one. Gemini Live 1 has Kore")
    p.add_argument("--mouth", choices=("clean", "cheeky"), default="clean",
                   help="cheeky: with --character new Loopy swears now and then, in fun, and is told not to before children, guests or anybody who is low")
    p.add_argument("--will", choices=("off", "on"), default="off",
                   help="on: the helper behind GPT-Live's voice is Loopy's own. She also hands it what she wants herself, and what people want they ask of her. "
                        "Each wish of her own is one more paid request to OpenAI, once in three to six quiet minutes at most. Needs --character new and --body-motion stream")
    p.add_argument("--helper", choices=("hosted", "own"), default="hosted",
                   help="Who asks the model behind GPT-Live's voice. hosted: GPT-Live does, with all it was ever told. own: Loopy does, with the last lines of the talk, one picture and always the name of whoever is speaking, if she knows it. That costs a small part of it and is on trial")
    p.add_argument("--helper-model", choices=("gpt-6.2-astra", "gpt-6.2-sol"), default="gpt-6.2-astra",
                   help="Which model that is. Sol costs a quarter of Astra")
    p.add_argument("--helper-tier", choices=("ultrafast", "priority", "default"), default="ultrafast",
                   help="How fast it is asked to be. priority costs two thirds of ultrafast and default a third, by the price list of 30 December 2026. From 1 March 2027 ultrafast costs twice as much")
    p.add_argument("--decide", choices=("auto", "off", "shadow", "on"), default="off",
                   help="A quick decision about every line near Loopy: whom it is for, and which look or small movement it asks for. shadow only "
                        "writes it down beside the rules, on gives it a word in whom a line is for and begins plain looks. With gemini it also tells from any words that somebody lifts her, shows her something or has had "
                        "enough of a game on her chest. --decider says who makes it. auto, which older profiles have, is the same as off: nobody's words go to Google for it before somebody has chosen that")
    p.add_argument("--decider", choices=("gemini", "own"), default="gemini",
                   help="Who makes the quick decision. gemini: Gemini Decision 2. The words of the last lines go to Google for it, with how many people are in view, "
                        "where the voice comes from and whether whoever speaks looks at her. The names of people she knows become letters, also of those who aren't there. "
                        "Every other name goes along, so --decide is off unless you choose it. Needs --er-paid-tier and GEMINI_API_KEY. own: a small model on this computer, "
                        "and nothing leaves it for that. Such a model is not supplied. Without one the rules judge alone")
    p.add_argument("--decider-model", type=Path, help="Folder of the small model for --decider own. The Python of --line-reader-python runs it")
    p.add_argument("--feel", choices=("off", "shadow", "on"), default="off",
                   help="How Loopy feels and why, asked with every line of --decide. Google then also gets that somebody came in, that everybody has gone, that a song began or ended, and that it was quiet "
                        "for a minute. shadow only writes it into her log and, with --her-memory on, into the moments of her life on this computer. "
                        "on also ends a hurt or a sorrow of the body that was none, begins one that it missed, and lets her say how she feels when she is asked. Needs --decide")
    p.add_argument("--inner", choices=("off", "write", "look"), default="off",
                   help="What Loopy wants without saying it, one wish at a time. In pauses the last minute of the talk goes to OpenAI for it (GPT-6.2 Astra, about a cent each time), with the names of who said what "
                        "and who is there, and how she feels if --feel is not off. write only notes the wish, and she can tell it when she is asked. look lets her look where the wish says as well, at most once in two minutes. Needs --decide")
    p.add_argument("--live-model", choices=(*LIVE_MODELS, *PLAY_MODELS), default=MODEL,
                   help="Live voice model used for the conversation. gemini-live-1 is a second voice for Play, Google's ready-made Kore. Google then gets the microphone, a picture of the camera about once a second, the names "
                        "that Loopy knows and the lines that are read to her from her book, which she only reads. On a free tier Google may use all that, so beside a robot it needs --er-paid-tier. OpenAI still gets what the other features send there")
    p.add_argument("--proactive-video", choices=("on", "off"), default="off", help="Whether Gemini Live 1 may speak up by herself about what she sees. With off Google gets the pictures all the same")
    p.add_argument("--thinking-level", choices=("MINIMAL", "LOW", "MEDIUM", "HIGH"), default="LOW",
                   help="How much a Gemini voice thinks before it answers. MINIMAL is for Gemini Live 1 only, and the one to choose there: only with it she moves without a word about it and waits for her book before she answers")
    p.add_argument("--media-resolution", choices=("low", "medium", "high"), default="medium",
                   help="GPT-Live high retains up to 1920px camera detail at 2 FPS and enables local Mac text reading. Gemini selects the provider detail level.")
    p.add_argument("--include-thoughts", choices=("on", "off"), default="on")
    p.add_argument("--live-history-mode", choices=("native", "shadow", "reconstruct"), default="reconstruct",
                   help="Reconstruct Live conversations from local sources (default). Shadow prepares history; native uses provider compression.")
    p.add_argument("--video-format", choices=("png", "jpeg"), default="png",
                   help="Gemini frames: up to 768x432. GPT-Live uses the camera view over WebRTC.")
    p.add_argument("--playback-reserve-ms", type=int, default=800,
                   help="Speaker scheduling reserve before audio plays (200-2000). User-selected 800 on "
                        "2026-09-27 (was 1600 for measured network gaps); raise it if speech stutters")
    p.add_argument("--vad-silence-ms", type=int, default=600,
                   help="Gemini Live end-of-speech silence in ms (100-3000); 0 keeps the server default (~800). "
                        "User-selected 600 on 2026-09-28 (was 500, which split more turns)")
    p.add_argument("--coordination", choices=("off", "chord"), default="chord",
                   help="chord runs the Node coordinator for background research and memory")
    p.add_argument("--coordination-promote", action="append", default=[],
                   choices=("interaction", "cognition", "memory", "autonomy"))
    p.add_argument("--coordination-socket", type=Path)
    p.add_argument("--coordination-database", type=Path)
    p.add_argument("--coordination-research-pricing", type=Path)
    p.add_argument("--memstore", action="store_true",
                   help="Enable named MemStore requests with a dedicated LOOPY_MEMSTORE_TOKEN in physical GPT-Live Play. Requires Memory.")
    p.add_argument("--worker-model", default="gpt-6.2-astra")
    p.add_argument("--worker-effort", choices=("low", "medium", "high", "xhigh", "max"), default="high",
                   help="Reasoning effort for background research and memory consolidation")
    p.add_argument("--worker-speed", choices=("default", "fast", "ultrafast"), default="ultrafast",
                   help="Research service tier; Fast and Ultrafast require matching verified pricing")
    p.add_argument("--seconds", type=float, default=0, help="Optional whole-app duration; 0 waits for stop")
    p.add_argument("--behavior", choices=("off", "shadow", "on"), default="shadow")
    p.add_argument('--behavior-provider', choices=('local', 'openai', 'celeris'), default='local',
                   help='Local Qwen, OpenAI Decisions, or Celeris celeris-1-decision for behavior interpretation; OpenAI is trial-only in Shadow, Celeris outside Shadow needs --behavior-gate celeris')
    p.add_argument("--behavior-gate", choices=("legacy", "distill", "celeris"), default="legacy",
                   help="distill: local Distill/n64 text calibration (addressed p>=.85, act concentration>=.7); "
                        "celeris: expressive trial (user addressed p>=.65, act concentration>=.45; confirmed replies use known origin); "
                        "legacy: both concentrations>=.7")
    p.add_argument("--reads-url", default="http://127.0.0.1:8080")
    p.add_argument("--behavior-trace", type=Path)
    p.add_argument("--behavior-disposition", action="store_true")
    p.add_argument("--behavior-autonomy", action="store_true")
    p.add_argument("--behavior-vision", action="store_true", help="Include current frozen image in local semantic reads; experimental contention")
    p.add_argument("--identity-gallery", type=Path, help="External enrollment manifest; observe-only trial")
    p.add_argument('--identity-provider', choices=('local', 'celeris'), default='local',  # and never OpenAI, whose terms forbid it whoever agrees
                   help='Local Qwen or Celeris celeris-1-decision for enrolled-face comparisons. With --body-motion stream, local is '
                        'the gallery that tools/dev/faces.py keeps on this computer, if there is one: no picture leaves it')
    p.add_argument("--identity-trace", type=Path)
    p.add_argument("--keepsake", choices=("on", "text", "off"), default="on",
                   help="Keep in mind each person in words and each thing with a picture while Loopy is awake and remind GPT-Live of them when "
                        "its own memory was made smaller. text sends no pictures. With --body-motion stream, on also keeps pictures of the "
                        "room without the people in it, on this computer only and beyond the end of Play")
    p.add_argument("--room-file", type=Path, help="Where the pictures of the room are kept. By default in ~/.local/share/loopy/room, and "
                                                  "in the simulator nowhere")
    p.add_argument("--hud", choices=("off", "preview", "on"), default="off",
                   help="Perception annotations: local preview or upstream delivery")
    p.add_argument("--hud-calibration", type=Path, help="Robot-specific HUD calibration JSON")
    p.add_argument("--hud-sound-direction", action="store_true",
                   help="Show experimental sound direction on the HUD and Pi; calibration is still required")
    p.add_argument("--hud-fibo-url", default="http://127.0.0.1:8092", help="Local FIBO detection service")
    p.add_argument("--hud-fibo-harness", type=Path, help="Pinned FIBO harness directory")
    p.add_argument("--talk-notes", choices=("on", "off"), default="on",
                   help="Keep short notes of the talk in memory and give them to GPT-Live when its own memory was made smaller. "
                        "GPT-6 Luna writes them from the transcript")
    p.add_argument("--her-memory", choices=("off", "read", "on"), default="off",
                   help="What Loopy knows from before today. read lets it come to her mind when she sees somebody or is asked, and with --will on also when she wonders herself. Then it asks her own store at mem.store if "
                        "LOOPY_MEMSTORE_TOKEN is set. on also keeps the talk on this computer until she sleeps. Then a large OpenAI model makes a few notes of it, which costs "
                        "money, and they go to that store (python -m loopy.book night). python -m loopy.book seed begins a book. Ask everybody at home first. It takes the place "
                        "of the notebook in the conversation. With Gemini Live 1 beside a robot only off or read, from a copy that is gone when the app ends")
    p.add_argument("--memory-folder", type=Path, help="Where that is. By default in ~/loopy-data/her-book")
    p.add_argument("--history", choices=("off", "on"), default="off",
                   help="When she thinks back she can also find what was said on other days, word for word, and tells it only to those who were there. All recordings of tools/robot/launch.sh are searchable then, on this "
                        "computer, and this talk is written down for it. What she finds goes to OpenAI's voice, which says it. Ask everybody first. Needs loopy history setup and loopy history build once, and --her-memory")
    p.add_argument("--history-folder", type=Path, help="Where that is. By default in ~/loopy-data/history")
    p.add_argument("--album", choices=("off", "on"), default="off",
                   help="Let Loopy take pictures for an album of her own, when somebody asks for one or says yes to her. They lie beside what she knows from before, on this computer (loopy album shows "
                        "them), and OpenAI's voice sees each as it sees her camera. In the night they also go to her own store, if she has a key for one, but for what was told in confidence. Ask everybody first. Needs --her-memory")
    p.add_argument("--own-pictures", choices=("off", "on"), default="off",
                   help="Loopy also takes a picture when she wants one herself, four in a session at most, and asks nobody. She says so just before, and any no ends it. Ask everybody first. For --album")
    p.add_argument("--places", choices=("off", "read", "on"), default="off",
                   help="What Loopy knows of her home: where things are and were, and which of her places she stands at. on keeps a few pictures of each visit on this computer, with "
                        "everybody painted over as far as two small networks find them. read uses those that are there, has this visit's only in memory, and writes nothing. When somebody asks her about it, and never for a wish of her own, "
                        "the pictures of two or three visits go to OpenAI with the question. Saying forget the room deletes them. Ask everybody first. "
                        "Needs python -m loopy.perception.home fetch and python -m loopy.perception.faces fetch once")
    p.add_argument("--places-folder", type=Path, help="Where they are kept. By default in ~/.local/share/loopy/home, and in the simulator nowhere")
    p.add_argument("--web", choices=("auto", "on", "search", "off"), default="auto",
                   help="Let GPT-Live look things up, tell the weather and the news, and know its town, all within seconds. "
                        "auto does that with --body-motion stream, and search is without the weather and the news. It takes the place of Background research in the conversation")
    p.add_argument("--web-budget-usd", type=float, default=1., help="What a day of that may cost. A look on the web is a little over a cent")
    p.add_argument("--place", default="auto", help="The town Loopy is in, as in \"Lisbon\" or \"Paris, Texas\". auto goes by what people have said, and else "
                                                   "asks a public service once per wake, when it is needed, which town the network's address belongs to. off never asks")
    p.add_argument("--diarization", choices=("off", "preview", "on"), default="off",
                   help="Anonymous speakers: local preview or timestamped upstream context")
    p.add_argument("--diarization-python", type=Path, default=ROOT / '.venv-diarization/bin/python',
                   help="Isolated Nemotron worker interpreter")
    p.add_argument("--diarization-model", type=Path, default=Path.home() / 'loopy-data/models/nemotron-diarization',
                   help="Local pinned Nemotron weights; never downloaded during robot operation")
    p.add_argument('--voice-gallery', type=Path, help='External enrolled voice profiles; requires speaker tracking')
    p.add_argument('--voice-python', type=Path, default=ROOT / '.venv-voice/bin/python')
    p.add_argument('--voice-model', type=Path, default=Path.home() / 'loopy-data/models/wespeaker-resnet34')
    p.add_argument("--allow-image-contention", action="store_true", help="Explicit experimental comparison of shared-service latency")
    p.add_argument("--recorded-moves", action="store_true", help="Enable named dance and emotion performances")
    p.add_argument("--sounds", action="store_true", help="Opt-in scoped nonverbal sound playback")
    p.add_argument("--onset-delay-ms", type=int, default=0, help="Experimental extra delay, once per utterance (0-300)")
    er = p.add_argument_group("Robotics ER embodied layer (research/multimodal-fusion-plan.md)")
    er.add_argument("--er-only", action="store_true", help="Run Robotics ER with the Gemini Live conversation disabled")
    er.add_argument("--er-pose-goals", action="store_true", help="Plan simulator gestures as timed pose goals")
    er.add_argument("--er-gestures", action="store_true", help="Use ER and the trained gesture models in the simulator")
    er.add_argument("--er", choices=("off", "shadow", "on"), default="off",
                    help="shadow validates and traces ER gaze without moving; on admits it")
    er.add_argument("--er-arm", choices=("auto", "transcript", "audio"), default="auto",
                    help="ER input (default transcript with Gemini Live, direct audio with --er-only)")
    er.add_argument("--er-heartbeat", type=float, help="Seconds between visual heartbeats (default 2, or 0 with --er-only)")
    er.add_argument("--er-thinking", choices=("minimal", "low", "medium", "high"), default="low")
    er.add_argument("--er-look-hold", type=float, default=1.5,
                    help="Seconds an admitted ER look holds its target before tracking resumes (1-6); "
                         "user-selected 1.5 on 2026-09-27")
    er.add_argument("--er-speech-pause", type=float, default=2.0,
                    help="Seconds visual heartbeats pause after speech (0-30); spoken requests still carry frames; "
                         "user-selected 2 on 2026-09-27")
    er.add_argument("--er-budget-usd", type=float, default=100.0, help="Daily runaway stop, persisted")
    er.add_argument("--er-trace", type=Path, help="JSONL receipts; never media or transcript text")
    er.add_argument("--er-media-resolution", choices=("low", "medium", "high", "default"), default="low",
                    help="Image tokens per frame; low measured equal on coarse targets at a quarter of the cost")
    er.add_argument("--er-paid-tier", action="store_true",
                    help="Assert the Gemini key's project is on paid billing (required with --er, with --decider gemini and for Gemini Live 1 beside a robot)")
    er.add_argument("--no-er-direction", action="store_true", help="Disable physical or simulated microphone direction readings")
    er.add_argument("--er-track", choices=("off", "on"), default="off",
                    help="on: an ER look seeds a local camera-rate object tracker that the head follows at "
                         "--tracking-speed; ER re-grounds it, and Live leaves object looks to ER "
                         "(research/measurements/er-local-tracker-design-2026-09-27.md)")
    er.add_argument("--er-track-seconds", type=float, default=8.0,
                    help="Stop following this long after ER last confirmed the tracked thing (1-30)")
    er.add_argument("--er-reground", type=float, default=3.0,
                    help="Seconds between ER re-grounding checks while tracking; 0 asks only on low confidence")
    er.add_argument("--er-calibration", choices=("sdk", "measured", "measured-pitch"), default="sdk",
                    help="Camera focal lengths for ER gaze. sdk: as shipped (fx 667, fy 556 at 1280x720; looks "
                         "overshoot ~1.4x in pitch). measured: fx 862, fy 868 from the 2026-09-27 recordings. "
                         "measured-pitch: fy only; the SDK's fx overshoot now offsets the yaw backlash "
                         "(research/measurements/pitch-calibration-2026-09-28.md)")
    pointer = p.add_argument_group("Perceptron pointer: ER decides and names, Perceptron finds the named thing "
                                   "(research/measurements/perceptron-mk15-probe-2026-09-28.md)")
    pointer.add_argument("--pointer", choices=("off", "perceptron"), default="off",
                         help="perceptron: ask Perceptron Mk1.5 for every labelled ER look and track re-ground "
                              "(PERCEPTRON_API_KEY first, OPENROUTER_API_KEY as the fallback)")
    pointer.add_argument("--pointer-mode", choices=("shadow", "on"), default="shadow",
                         help="shadow: log both answers and their angular gap, move nothing; on: re-ground tracks "
                              "by name and re-aim refused looks, through the same gates as ER looks")
    pointer.add_argument("--pointer-trace", type=Path,
                         help="JSONL of pointer answers; default next to --er-trace as <name>.pointer.jsonl")
    pointer.add_argument("--pointer-reground", type=float, default=1.5,
                         help="Seconds after a track was last grounded before the pointer re-grounds it (0.5-30)")
    pointer.add_argument("--pointer-timeout", type=float, default=2.0,
                         help="Per-provider request timeout in seconds (0.5-10); one 3.5 s deadline overall")
    pointer.add_argument("--pointer-budget-usd", type=float, default=2.0,
                         help="Pointer spend cap per app run (about $0.13 an hour at ER's pace)")
    return p


def er_input_settings(args: argparse.Namespace) -> tuple[str, float]:
    arm, heartbeat = args.er_arm, args.er_heartbeat
    if arm == "auto":
        arm = "audio" if args.er_only else "transcript"
    if heartbeat is None:
        heartbeat = 0.0 if args.er_only else 2.0
    return arm, heartbeat


def asks_openai(args: argparse.Namespace) -> list[str]:
    """What can't do without OpenAI's key beside a voice of Google, by the switches that turn it off. Background research is not among it: without the key a profile leaves it off by itself."""
    web = args.web in ("on", "search") or args.web == "auto" and args.body_motion == "stream"
    return [switch for switch, there in (("--talk-notes", args.talk_notes == "on"), ("--web", web), *((f"--{name.replace('_', '-')}", getattr(args, name) != "off")
                                         for name in ("deep_thought", "inner", "curious", "draws", "places"))) if there]


def _settle(args: argparse.Namespace, saved: bool) -> None:
    """What "auto" comes to. With the new body it is on where that asks no service which somebody has not chosen. It means nothing to the old one."""
    stream, sees = args.body_motion == "stream", not args.no_camera
    if args.held == "auto":
        args.held = "on" if stream and sees else "off"
    if args.keeps_looking == "auto":
        args.keeps_looking = "on" if stream else "off"
    if args.decide == "auto":  # the last lines of the talk go to Google with it, so somebody has to choose it
        args.decide = "off"
        if saved:  # ``config.readiness`` says so, and ``config.effective`` leaves out what hangs on it
            args.feel = args.inner = "off"


def validate_args(args: argparse.Namespace, *, saved: bool = False) -> None:
    """``saved``: they come from a profile that was accepted once. Then a voice whose file has gone since is for ``config.readiness`` to tell, or no command could mend it."""
    from urllib.parse import urlparse
    _settle(args, saved)
    if urlparse(args.hud_fibo_url).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('HUD FIBO must use a local service')
    if args.body_checkpoint is not None and args.body_controller != "gemma":
        raise ValueError("--body-checkpoint requires --body-controller gemma")
    if args.speech_director and (args.body_controller != "gemma" or args.speech_gestures == "checkpoint"):
        raise ValueError("--speech-director needs Gemma with playful or auto speech gestures")
    if args.body_motion == "stream" and args.body_controller != "gemma":
        raise ValueError("--body-motion stream requires --body-controller gemma")
    if args.line_reader is not None and (args.body_motion != "stream" or args.line_reader_python is None):
        raise ValueError("--line-reader needs --body-motion stream and --line-reader-python")
    if args.look_reader is not None and (args.body_motion != "stream" or args.look_reader_python is None):
        raise ValueError("--look-reader needs --body-motion stream and --look-reader-python")
    if args.thinking_level == "MINIMAL" and args.live_model != LIVE1_MODEL:
        raise ValueError("MINIMAL thinking is only for Gemini Live 1")
    if args.live_model == LIVE1_MODEL:
        if args.voice not in ("marin", "Kore"):
            raise ValueError("Gemini Live 1 uses --voice Kore")
        if args.mode == "network" and (args.her_memory == "on" or args.memstore):
            raise ValueError("Gemini Live 1 only reads her book. Use --her-memory read or off and no direct MemStore tools")
        if args.mode == "network" and not args.er_paid_tier:
            raise ValueError("Gemini Live 1 needs --er-paid-tier. Google gets what is said near Loopy, the pictures of her camera and what is read to her from her book, and may use it on a free tier. If your "
                             "Google project has paid billing, say so with LOOPY_ER_PAID_TIER=1 in .env or the environment before the first start, or with --set er_paid_tier=true in a saved profile")
        args.voice = "Kore"
        args.video_format = "jpeg"
    elif args.live_model == GPT_LIVE_MODEL and not saved:
        live_voice.chosen(args.voice)
    if args.decide != "off":
        own = args.decider == "own"
        missing = [name for name, there in ((f"--live-model {' or '.join(PLAY_MODELS)}", args.live_model in PLAY_MODELS), ("a camera", not args.no_camera),
                                            ("--body-motion stream", args.body_motion == "stream"), ("--er-paid-tier", own or args.er_paid_tier)) if not there]
        if missing:
            raise ValueError(f"--decide needs {' and '.join(missing)}." + (
                "" if own or args.er_paid_tier else " It sends the last lines of the talk and a few words about the people there to Google, which may use them on a free tier. If your Google "
                "project has paid billing, say so with LOOPY_ER_PAID_TIER=1 in .env or the environment before the first start, or with --set er_paid_tier=true in a saved profile"))
        if own and (args.decider_model is None or args.line_reader_python is None):
            raise ValueError("--decider own needs --decider-model and --line-reader-python. Her small model is not supplied. Without one leave --decide off, and the rules judge alone, "
                             "or choose --decider gemini, which asks Google")
    if args.feel != "off" and args.decider == "own":
        raise ValueError("--feel needs --decider gemini: the small model has not learned how anything feels to her")
    if args.decide == "off" and (args.feel != "off" or args.inner != "off"):
        raise ValueError("--feel and --inner need --decide shadow or on, which reads the lines and keeps the log. auto, which older profiles have, means off. "
                         "Choose shadow or on, or set --feel off and --inner off as well")
    if args.will == "on" and (args.live_model not in PLAY_MODELS or args.body_motion != "stream" or args.character != "new"):
        raise ValueError("--will needs GPT-Live or Gemini Live 1, --body-motion stream and --character new")
    if args.her_memory != "off" and (args.live_model not in PLAY_MODELS or args.body_motion != "stream" or args.talk_notes != "on" or args.keepsake == "off"):
        raise ValueError("--her-memory needs GPT-Live or Gemini Live 1, --body-motion stream, --talk-notes on and a keepsake: they know who is there")
    if args.history != "off" and args.her_memory == "off":
        raise ValueError("--history needs --her-memory: it is asked by the same word, and her memory knows who may hear what")
    if args.curious != "off" and (args.her_memory == "off" or args.web not in ("on", "auto")):
        raise ValueError("--curious needs --her-memory, which is asked first, and --web on")
    if args.album != "off" and (args.her_memory == "off" or args.keepsake != "on" or args.no_camera):
        raise ValueError("--album needs --her-memory, --keepsake on and a camera: a picture is something that she remembers")
    if args.own_pictures != "off" and args.album == "off":
        raise ValueError("--own-pictures needs --album on, where they go")
    if args.places != "off" and (args.live_model not in PLAY_MODELS or args.body_motion != "stream" or args.no_camera or args.keepsake != "on"):
        raise ValueError("--places needs GPT-Live or Gemini Live 1, a camera, --body-motion stream and --keepsake on: the pictures are taken by what recognises the room")
    if args.quick_words is not None and args.body_motion != "stream":
        raise ValueError("--quick-words needs --body-motion stream")
    if args.quick_pictures and args.body_motion != "stream":
        raise ValueError("--quick-pictures needs --body-motion stream")
    if args.glide != "off" and args.body_motion != "stream":
        raise ValueError("--glide needs --body-motion stream")
    if args.body_sounds == "on" and not (args.body_motion == "stream" and args.sounds):
        raise ValueError("--body-sounds needs --body-motion stream and --sounds")
    if args.held != "off" and (args.body_motion != "stream" or args.no_camera):
        raise ValueError("--held needs --body-motion stream and a camera")
    if args.keeps_looking == "on" and args.body_motion != "stream":
        raise ValueError("--keeps-looking needs --body-motion stream")
    if args.patience != "off" and (args.live_model not in PLAY_MODELS or args.body_motion != "stream" or args.no_camera):
        raise ValueError("--patience needs GPT-Live or Gemini Live 1, a camera and --body-motion stream")
    if args.hats != "off" and args.body_motion != "stream":
        raise ValueError("--hats needs --body-motion stream")
    if args.hats == "replay" and (args.mode != "simulator" or args.hats_file is None):
        raise ValueError("--hats replay needs --mode simulator and --hats-file")
    if args.chest != "off" and (args.live_model not in PLAY_MODELS or args.body_motion != "stream"):
        raise ValueError("--chest needs GPT-Live or Gemini Live 1 and --body-motion stream")
    if args.deep_thought != "off" and (args.live_model not in PLAY_MODELS or args.body_motion != "stream"):
        raise ValueError("--deep-thought needs GPT-Live or Gemini Live 1 and --body-motion stream")
    if args.draws != "off" and args.chest == "off":
        raise ValueError("--draws needs --chest on, which she draws on")
    if args.body_camera_fps is not None and args.body_controller != "gemma":
        raise ValueError("--body-camera-fps requires --body-controller gemma")
    if not 0 <= args.body_camera_lag <= .6:
        raise ValueError("--body-camera-lag must be 0 to 0.6 seconds")
    if args.body_hud and args.body_controller != "gemma":
        raise ValueError("--body-hud requires --body-controller gemma")
    if args.body_stub_voice and not args.body_stub:
        raise ValueError("--body-stub-voice requires --body-stub")
    if args.body_mirror_policy and not (args.body_mirror_tilt or args.body_mirror_distance):
        raise ValueError("--body-mirror-policy requires --body-mirror-tilt or --body-mirror-distance")
    if args.body_mirror_tilt or args.body_idle_motion or args.body_mirror_distance:
        args.body_face_follow = True
    if args.tracking_speed is None:
        args.tracking_speed = 28. if args.body_face_follow else 18.
    if (args.body_stub or args.body_face_follow) and args.body_controller != "gemma":
        raise ValueError("Body iteration options require --body-controller gemma")
    if args.body_face_follow and args.no_face_tracking:
        raise ValueError("--body-face-follow conflicts with --no-face-tracking")
    if args.body_stub:
        args.coordination = "off"
    if args.recorded_moves and args.body_controller != 'gemma':
        raise ValueError("Recorded performances are not available without Gemma")
    if args.body_controller == "gemma":
        if args.mode == "local" or args.no_motion or args.no_camera:
            raise ValueError("The Gemma body controller requires network or simulator mode, motion and camera")
        if args.mode == "network" and (not args.host or not args.body_checkpoint):
            raise ValueError("Physical Gemma sessions require an explicit --host and --body-checkpoint")
        if args.er_only or args.er_gestures or args.er_pose_goals:
            raise ValueError("The Gemma body controller allows only ER gaze")
        if args.body_assist == "on" and not args.body_idle_motion:
            raise ValueError("Gemma --body-assist on requires --body-idle-motion")
        args.behavior = "off"
        args.no_face_tracking = not args.body_face_follow
        if args.body_hud and args.hud == "off":
            args.hud = "preview"
    if args.live_model in PLAY_MODELS:
        model_name = "Gemini Live 1" if args.live_model == LIVE1_MODEL else "GPT-Live"
        if args.mode not in ("network", "simulator") or args.er_only or args.body_stub or args.er_gestures:
            raise ValueError(f"{model_name} requires network or simulator mode with a live voice and no ER gestures")
        if args.mode == "network" and not args.host:
            raise ValueError(f"Physical {model_name} sessions require an explicit --host")
        if args.mode == "simulator" and args.er != "off" and not args.sim_room:
            raise ValueError(f"{model_name} with simulated ER needs a calibrated --sim-room")
        if args.live_history_mode != "reconstruct" or args.coordination != "chord":
            raise ValueError(f"{model_name} requires Chord and reconstructed history")
        if args.live_model == GPT_LIVE_MODEL:
            args.speech_eagerness = args.speech_eagerness or "high"
        elif args.speech_eagerness:
            raise ValueError("--speech-eagerness requires GPT-Live")
    elif args.speech_eagerness is not None:
        raise ValueError("--speech-eagerness requires GPT-Live")
    if args.live_model == DUPLEX_MODEL:
        if args.mode != "simulator" or args.er_only or args.body_stub:
            raise ValueError("Duplex requires simulator mode with a live voice provider until acceptance")
        if args.live_history_mode != "reconstruct" or args.coordination != "chord":
            raise ValueError("Duplex requires Chord and reconstructed history for context handoffs")
        args.video_format = "jpeg"
        args.vad_silence_ms = 0
        args.include_thoughts = "off"
        args.playback_reserve_ms = 250
    if args.web == "auto":
        args.web = "on" if args.body_motion == "stream" and args.live_model in PLAY_MODELS else "off"
    if args.web != "off" and args.live_model not in PLAY_MODELS:
        raise ValueError("--web requires GPT-Live or Gemini Live 1")
    if not math.isfinite(args.web_budget_usd) or not 0 < args.web_budget_usd <= 50:
        raise ValueError("--web-budget-usd must be above 0 and at most 50")
    if not args.place.strip() or len(args.place) > 80:
        raise ValueError("--place is auto, off or a town")
    if args.pretend_time and args.mode != "simulator":
        raise ValueError("--pretend-time requires --mode simulator")
    if args.sim_room and args.mode != "simulator":
        raise ValueError("--sim-room requires --mode simulator")
    if args.sim_room_toys and not args.sim_room:
        raise ValueError("--sim-room-toys requires --sim-room")
    if args.sim_audio_dir:
        if args.mode != "simulator" or not (args.sim_room or args.no_camera):
            raise ValueError("--sim-audio-dir requires simulator mode with --sim-room or --no-camera")
    if args.mode == "simulator":
        args.hardware_id = "mockup-sim"
    if args.hud_calibration:
        from loopy.perception.hud import HudCalibration
        HudCalibration.load(args.hud_calibration, args.hardware_id)
    args.er_arm, args.er_heartbeat = er_input_settings(args)
    if args.er_only:
        args.er = "shadow" if args.er == "shadow" else "on"
        args.behavior = "off"
    if args.coordination == 'off':
        args.live_history_mode = 'native'
    promoted = set(args.coordination_promote)
    if promoted and args.coordination != 'chord':
        raise ValueError('Capability promotion requires --coordination chord')
    if 'autonomy' in promoted and not {'cognition', 'memory'} <= promoted:
        raise ValueError('Autonomy requires cognition and memory promotion')
    if not math.isfinite(args.tracking_speed) or not 1 <= args.tracking_speed <= 45:
        raise ValueError("Tracking speed must be between 1 and 45 deg/s")
    if not 200 <= args.playback_reserve_ms <= 2000:
        raise ValueError("Playback reserve must be between 200 and 2000 ms")
    if args.vad_silence_ms != 0 and not 100 <= args.vad_silence_ms <= 3000:
        raise ValueError("End-of-speech silence must be 100-3000 ms, or 0 for the server default")
    if args.behavior_vision and args.behavior == "on" and not args.allow_image_contention:
        raise ValueError("Active multimodal behavior requires explicit image contention opt-in")
    if args.behavior_vision and args.behavior_provider == 'openai':  # beside what was said, names and all
        raise ValueError('OpenAI reads behavior from words alone. Leave --behavior-vision out')
    if args.behavior_provider == 'openai' and args.behavior == 'on':
        raise ValueError('Cloud behavior is available in Shadow until its policy is calibrated')
    if (args.behavior_provider == 'celeris' and args.behavior == 'on'
            and getattr(args, 'behavior_gate', 'legacy') != 'celeris'):
        raise ValueError('Celeris behavior needs --behavior-gate celeris to run outside Shadow')
    shared_local = args.behavior_provider == args.identity_provider == 'local'
    if args.identity_gallery and (args.no_face_tracking or (args.behavior != "off" and shared_local and not args.allow_image_contention)):
        raise ValueError("Identity needs tracking; image contention with active behavior needs explicit opt-in")
    if args.voice_gallery and args.diarization == 'off':
        raise ValueError('Named voice recognition requires speaker tracking')
    if not 0 <= args.onset_delay_ms <= 300:
        raise ValueError("Onset delay must be 0 to 300 ms")
    if bool(args.wake_model) != bool(args.wake_manifest):
        raise ValueError("Provide both --wake-model and --wake-manifest")
    if args.wake_trial and not args.wake_model:
        raise ValueError("--wake-trial requires --wake-model and --wake-manifest")
    if not math.isfinite(args.seconds) or args.seconds < 0:
        raise ValueError("--seconds must be finite and nonnegative")
    if args.er_pose_goals:
        args.er_gestures = True
        if args.body_assist != "off":
            raise ValueError("--er-pose-goals requires --body-assist off to preserve the planned body heading")
    if args.er_gestures:
        if args.mode != "simulator" or args.no_motion or args.pointer != "off":
            raise ValueError("--er-gestures requires simulator motion and --pointer off")
        args.er = "shadow" if args.er == "shadow" else "on"
        args.behavior = "off"
    if args.mode == "simulator" and not args.sim_room and (args.er_gestures or args.er_only):
        if args.er_track == "on":
            raise ValueError("The fixed simulator webcam supports one-shot looks; disable --er-track")
        # A stationary webcam cannot recenter a face when the virtual head turns.
        args.no_face_tracking = True
    if args.er != "off":
        if not args.er_paid_tier:
            raise ValueError("--er requires --er-paid-tier: the key cannot report its billing tier")
        if args.behavior != "off":
            raise ValueError("--er requires --behavior off; Qwen is dropped for ER")
        if args.no_camera:
            raise ValueError("--er needs camera frames; remove --no-camera")
        if not (args.er_heartbeat == 0 or .5 <= args.er_heartbeat <= 60):
            raise ValueError("--er-heartbeat is 0 or 0.5 to 60 seconds")
        if not (math.isfinite(args.er_look_hold) and 1 <= args.er_look_hold <= 6):
            raise ValueError("--er-look-hold is 1 to 6 seconds")
        if not (math.isfinite(args.er_speech_pause) and 0 <= args.er_speech_pause <= 30):
            raise ValueError("--er-speech-pause is 0 to 30 seconds")
        if not math.isfinite(args.er_budget_usd) or not 0 < args.er_budget_usd <= 1000:
            raise ValueError("--er-budget-usd must be above 0 and at most 1000")
    if args.er_calibration != "sdk" and args.er == "off":
        raise ValueError("--er-calibration needs --er shadow or on")
    if args.er_track == "on":
        if args.er == "off":
            raise ValueError("--er-track needs --er shadow or on")
        if args.no_face_tracking:
            raise ValueError("--er-track needs the 15 fps local camera stream; remove --no-face-tracking")
        if not math.isfinite(args.er_track_seconds) or not 1 <= args.er_track_seconds <= 30:
            raise ValueError("--er-track-seconds must be 1 to 30")
        if not math.isfinite(args.er_reground) or not (args.er_reground == 0 or 1 <= args.er_reground <= 30):
            raise ValueError("--er-reground is 0 or 1 to 30 seconds")
    if args.pointer != "off":
        if args.er == "off":
            raise ValueError("--pointer needs --er shadow or on: ER decides and names what to look at")
        if args.er_trace is None and args.pointer_trace is None:
            raise ValueError("--pointer needs --er-trace or --pointer-trace: its answers are only useful logged")
        if not math.isfinite(args.pointer_reground) or not .5 <= args.pointer_reground <= 30:
            raise ValueError("--pointer-reground must be 0.5 to 30 seconds")
        if not math.isfinite(args.pointer_timeout) or not .5 <= args.pointer_timeout <= 10:
            raise ValueError("--pointer-timeout must be 0.5 to 10 seconds")
        if not math.isfinite(args.pointer_budget_usd) or not 0 < args.pointer_budget_usd <= 50:
            raise ValueError("--pointer-budget-usd must be above 0 and at most 50")
    if args.mode in ("local", "simulator") and args.host not in (None, "127.0.0.1", "localhost"):
        raise ValueError("Local and simulator modes require a loopback host")
    if args.mode == "network" and args.run and (not args.host or args.host == "configure-your-reachy.invalid"):
        raise ValueError("Network operation requires an explicit --host or configured LOOPY_HOST")
    args.host = "127.0.0.1" if args.mode in ("local", "simulator") else args.host or "configure-your-reachy.invalid"
    if any(c in args.host for c in "/\\\r\n\x00"):
        raise ValueError(f"The robot's host is a name or an IP address alone, without http:// and without a slash, and not {args.host!r}")
    if not args.hardware_id:
        raise ValueError("Invalid hardware identity")
