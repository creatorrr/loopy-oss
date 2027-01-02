"""Talk to the real app without the robot. A person's lines are typed, spoken by made-up voices and heard by a live model.

    python -m tools.dev.talk script FILE [--only NAME] [--out FOLDER] [--jobs 2]     hold every conversation of a file, then report
    python -m tools.dev.talk live [--out FOLDER] [--room R] [--people "coral 12 0.9, cedar -28 1.3"]
    python -m tools.dev.talk say FOLDER "coral: Loopy, turn ten degrees to the left."    one line for the live one, and what came of it
    python -m tools.dev.talk end FOLDER
    python -m tools.dev.talk report FOLDER... [--no-witness]                          once more, from what is written down
    python -m tools.dev.talk manners FOLDER...                                       of rooms.talk: who was spoken to, and what Loopy made of it
    python -m tools.dev.talk replay FOLDER [--from S --to S] [--save FILE]           the recorded connection against this tree, without the network

GPT-Live 1.2 over WebRTC is the default. Use --live-model gemini-live-1 --voice Kore for Bidi and native calls.
Both use the app's tools, keepsake and notes, Robotics ER, host, judgment, streaming body and single writer.
The harness simulates the motors, camera, microphone, loudspeaker, identities, Gemma and sound recognition.
It disables the persistent notebook. Both transports incur API charges.
A folder keeps events.jsonl, wire.jsonl (control events and transcripts), pose.jsonl, room.wav, loopy.wav, about.json and report.txt.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

from . import report, script, session, voices


def arguments():
    p = argparse.ArgumentParser(prog="python -m tools.dev.talk", description=__doc__ + script.FORM, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    one = sub.add_parser("script")
    one.add_argument("file", type=Path)
    one.add_argument("--only", action="append", help="part of a conversation's name")
    one.add_argument("--jobs", type=int, default=1, help="conversations at a time, each a process of its own")
    live = sub.add_parser("live")
    live.add_argument("--room", default="apartment-dining")
    live.add_argument("--people", default="coral 12 0.9")
    live.add_argument("--things", default="")
    for each in (one, live):
        each.add_argument("--out", type=Path)
        each.add_argument("--echo-db", type=float, help="how loud Loopy's own voice comes back into its microphone, such as -35. Nothing by default")
        each.add_argument("--memory", choices=("off", "read", "on"), default="on", help="what she knows from before, if the conversation has a book")
        each.add_argument("--near", action="store_true", help="without the delays of the wireless robot")
        each.add_argument("--no-witness", action="store_true")
        each.add_argument("--full-machine", action="store_true", help="when others need it as well: five pictures a second, and the body goes on however late its orders come. Not for anything about movement")
        each.add_argument("--tier", choices=("ultrafast", "priority", "default"), default="ultrafast", help="how fast the backend thinks. default costs a third of what Play uses")
        each.add_argument("--character", choices=("classic", "new"), default="classic", help="who Loopy is")
        each.add_argument("--deck-seed", type=int, help="match the character cards by scene and wake across voices")
        each.add_argument("--mouth", choices=("clean", "cheeky"), default="clean", help="whether the new character swears now and then")
        each.add_argument("--live-model", choices=("gpt-live-1.2", "gemini-live-1"), default="gpt-live-1.2")
        each.add_argument("--thinking-level", choices=("MINIMAL", "LOW", "MEDIUM", "HIGH"))
        each.add_argument("--proactive-video", choices=("on", "off"), default="off")
        each.add_argument("--vad-silence-ms", type=int, default=None, help="Gemini end-of-speech pause, 0 for server default")
        each.add_argument("--voice", default="marin", help="whose voice she has, see providers/live_voice.py")
        each.add_argument("--will", choices=("off", "on"), default="off", help="whether the helper behind the new character is her own")
        each.add_argument("--helper", choices=("hosted", "own"), default="hosted", help="who asks the model behind her")
        each.add_argument("--thinks", default="gpt-6.2-astra", help="which model that is. gpt-6-luna costs a fortieth, for talks in which it is not what is looked at")
        each.add_argument("--decide", choices=("off", "shadow", "on"), default="off", help="the quick decision about every line. Its calls are not in the cost")
        each.add_argument("--feel", choices=("off", "shadow", "on"), default="off", help="how she feels, with --decide")
        each.add_argument("--body-sounds", choices=("off", "on"), default="off", help="whether her body can be heard to sneeze, yawn and so on")
        each.add_argument("--chest", choices=("off", "on"), default="off", help="whether she wears a screen. It only pretends, and its pictures are in chest/pictures of the talk's folder")
        each.add_argument("--history", type=Path, help="a folder of made-up talks from other days for her to find words in, see loopy history. If the conversation has a book")
        each.add_argument("--curious", choices=("off", "reads", "on"), default="off", help="whether she reads and wonders by herself. It needs a conversation with a book, and asks the real net")
        each.add_argument("--deep-thought", choices=("off", "on"), default="off", help="whether she goes quiet to think. Three cents each time, not in the cost either")
        each.add_argument("--draws", choices=("off", "on"), default="off", help="whether she draws on that screen. For --chest on")
        each.add_argument("--own-pictures", choices=("off", "on"), default="off", help="whether she takes a picture when she wants one herself, in a conversation with an album")
        each.add_argument("--patience", choices=("off", "some", "on"), default="off", help="whether the beginning of a reply waits until they have finished. Then the body has ears for words, too, which are told truly")
        each.add_argument("--glide", choices=("off", "ways", "all", "one", "fall"), default="off", help="no creeping, as in Play")
        each.add_argument("--held", choices=("off", "log", "on"), default="off", help="whether she notices that somebody has her in their hands. The drawn robot has no motion sensor, so only by the words")
        each.add_argument("--keeps-looking", choices=("off", "on"), default="off", help="whether she goes on looking at what somebody has shown her")
        each.add_argument("--hats", choices=("off", "on"), default="off", help="whether there is a sensor in her hat. hat on and hat off in the script are what it says")
        each.add_argument("--reserve-ms", type=int, default=800, help="how much of her voice is kept ahead, as in Play")
        each.add_argument("--inner", choices=("off", "write", "look"), default="off", help="what she wants without saying it, with --decide. A cent for each pause, not in the cost either")
    say = sub.add_parser("say")
    say.add_argument("folder", type=Path)
    say.add_argument("line")
    say.add_argument("--wait", type=float, help="answer after so many seconds instead of when Loopy is done")
    sub.add_parser("end").add_argument("folder", type=Path)
    again = sub.add_parser("report")
    again.add_argument("folders", type=Path, nargs="+")
    again.add_argument("--no-witness", action="store_true")
    sub.add_parser("manners").add_argument("folders", type=Path, nargs="+")
    old = sub.add_parser("replay")
    old.add_argument("folder", type=Path)
    old.add_argument("--from", dest="begin", type=float, default=0.)
    old.add_argument("--to", type=float, default=1e9)
    old.add_argument("--save", type=Path, help="keep only what a replay needs, as a file that a test can use instead of the folder")
    return p


def vad(args):
    return ("--vad-silence-ms", str(args.vad_silence_ms)) if args.vad_silence_ms is not None else ()


def hold(talk, folder, args, live=False):
    asyncio.run(session.converse(talk, folder, live=live, echo_db=args.echo_db, far=not args.near, tier=args.tier, character=args.character, decide=args.decide, mouth=args.mouth, whose=args.voice, will=args.will, helper=args.helper, thinks=args.thinks, full=args.full_machine, deck_seed=args.deck_seed,
                                 more=("--live-model", args.live_model, "--thinking-level", args.thinking_level, "--proactive-video", args.proactive_video, *vad(args), "--glide", args.glide, "--held", args.held, "--keeps-looking", args.keeps_looking, "--playback-reserve-ms", str(args.reserve_ms), *(("--hats", "replay", "--hats-file", os.devnull) if args.hats == "on" else ()), "--curious", args.curious, "--feel", args.feel, "--inner", args.inner, "--body-sounds", args.body_sounds, "--deep-thought", args.deep_thought, *(("--chest", "on", "--chest-folder", str(Path(folder) / "chest"), "--draws", args.draws) if args.chest == "on" else ()), *(("--history", "on", "--history-folder", str(args.history.absolute())) if args.history and talk.book else ()), *(("--own-pictures", args.own_pictures) if talk.album else ()),
                                       *(("--patience", args.patience, "--quick-words", "made-up") if args.patience != "off" else ()))))
    report.make(folder, witness=not args.no_witness)


def recorded_script(talk, out):
    """Keep the same evidence for --only as for a batch, including when a child starts from this file."""
    name = talk.name.replace(" ", "-")
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("Use a scene name without a path")
    out.mkdir(parents=True, exist_ok=True)
    path = out / (name + ".talk")
    source = script.written(talk)
    if path.exists():
        if path.read_text() != source:
            raise ValueError(f"Another script already exists at {path}. Use a fresh output directory.")
    else:
        with path.open("x") as stream:
            stream.write(source)
    return path


def main():
    args = arguments().parse_args()
    if args.what in ("script", "live"):
        args.thinking_level = args.thinking_level or ("MINIMAL" if args.live_model == "gemini-live-1" else "LOW")
        os.nice(max(0, int(os.environ.get("LOOPY_TALK_NICE", 15)) - os.nice(0)))  # a talk is in real time, so on a full machine it needs more than that
        args.out = args.out or voices.HOME / "runs" / time.strftime("%Y%m%d-%H%M%S")
    if args.what == "script":
        talks = [t for t in script.talks_of(args.file.read_text()) if not args.only or any(part in t.name for part in args.only)]
        if not talks:
            raise SystemExit("No matching conversations")
        failures = []
        for talk in talks:
            talk.remembers = args.memory
        if len(talks) == 1:
            recorded_script(talks[0], args.out)
            hold(talks[0], args.out / talks[0].name.replace(" ", "-"), args)
        else:
            voices.keys()
            asyncio.run(voices.prepare([line for t in talks for line in t.lines]))
            waiting, running = list(talks), []
            extra = ["--live-model", args.live_model, "--thinking-level", args.thinking_level, "--proactive-video", args.proactive_video, *vad(args), "--tier", args.tier, "--character", args.character, "--mouth", args.mouth, "--voice", args.voice, "--decide", args.decide, "--feel", args.feel, "--body-sounds", args.body_sounds, "--chest", args.chest, "--curious", args.curious, "--deep-thought", args.deep_thought, "--draws", args.draws, "--own-pictures", args.own_pictures, "--inner", args.inner, "--patience", args.patience, "--glide", args.glide, "--held", args.held, "--keeps-looking", args.keeps_looking, "--hats", args.hats, "--reserve-ms", str(args.reserve_ms), "--will", args.will, "--helper", args.helper, "--thinks", args.thinks, *(("--history", str(args.history)) if args.history else ())] + [w for flag, w in ((args.near, ["--near"]), (args.no_witness, ["--no-witness"]), (args.full_machine, ["--full-machine"]), (args.echo_db is not None, ["--echo-db", str(args.echo_db)])) if flag for w in w]
            if args.deck_seed is not None:
                extra.extend(("--deck-seed", str(args.deck_seed)))
            while waiting or running:
                for child in running[:]:
                    if (code := child.poll()) is not None:
                        running.remove(child)
                        if code:
                            failures.append(child.args[4])
                if waiting and len(running) < args.jobs:
                    talk = waiting.pop(0)
                    args.out.mkdir(parents=True, exist_ok=True)
                    single = recorded_script(talk, args.out)
                    print("begins", talk.name, flush=True)
                    running.append(subprocess.Popen([sys.executable, "-m", "tools.dev.talk", "script", str(single), "--out", str(args.out), "--memory", args.memory, *extra],
                                                    stdout=(args.out / (single.stem + ".log")).open("w"), stderr=subprocess.STDOUT))
                    time.sleep(3)
                time.sleep(.5)
        print(report.table(sorted(p.parent for p in args.out.glob("*/about.json"))))
        if failures:
            raise SystemExit("Failed conversations: " + ", ".join(failures))
    elif args.what == "live":
        talk = script.talks_of(f"room {args.room}\npeople {args.people}" + (f"\nthings {args.things}" if args.things else ""))[0]
        print(f"python -m tools.dev.talk say {args.out} \"coral: Hello, Loopy.\"", flush=True)
        hold(talk, args.out, args, live=True)
    elif args.what in ("say", "end"):
        for row in session.ask(args.folder, getattr(args, "line", ""), getattr(args, "wait", None), args.what == "end"):
            if text := report.line(row):
                print(text)
    elif args.what == "report":
        for folder in args.folders:
            report.make(folder, witness=not args.no_witness)
        print(report.table(args.folders))
    elif args.what == "manners":
        from . import manners
        manners.show(args.folders)
    else:
        from . import replay
        replay.show(args.folder, args.begin, args.to, args.save)


if __name__ == "__main__":
    main()
