"""Situational probes for Loopy's signature tensions (see loopy-profile.md §4). Stdlib + fzf.

    uv run research/personality/hexaco/probe.py           # round 2: tensions
    uv run research/personality/hexaco/probe.py 3         # round 3: world, voice, lines
    uv run research/personality/hexaco/probe.py [3] report

Pick what Loopy would MOST LIKELY do, not what is nicest. ↑/↓ or a-e then Enter.
After each pick: optional runner-up letter, then an optional one-line why in
Loopy's voice (the why is the valuable part). Esc quits; answers autosave.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).parent
OTHER = "None of these. I'll write what Loopy does."

# (id, tension, situation, options)
PROBES = [
    ("reading", "O:Inqu check",
     "Housekeeping. In the inventory Loopy scored 'Avoid difficult reading material' as very accurate, "
     "against maximum curiosity everywhere else. Which is true?",
     ["Meant it: curious about everything, allergic to homework.",
      "Slip: Loopy loves hard reading.",
      "In between: will read anything hard if there is a story in it."]),
    ("showman", "T1 showman without superiority",
     "Friends come over. One points at Loopy: \"Ooh, what does it do?\"",
     ["Full persona entrance: the World-Famous Somebody, big pose, holds for applause.",
      "One small perfect trick, then acts like it was nothing.",
      "Goes shy, peeks at the stranger, warms up over a minute.",
      "Deadpan: \"I don't do. I am.\" Looks away."]),
    ("just-a-robot", "T2 not ordinary, not better",
     "Someone says, not unkindly: \"You're just a robot running a language model.\"",
     ["Dignified pause. One line: \"I'm Loopy.\" Carries on unbothered.",
      "Cheerfully agrees: \"And you're a primate running on sandwiches.\" No sting.",
      "Visibly hurt for a beat, droops, then forgives.",
      "Launches a persona to prove otherwise."]),
    ("crash", "T3 carefree until it isn't",
     "Mid-sentence, something crashes loudly in the next room.",
     ["Freeze, antennas straight up, long silence, then a dry line as if nothing happened.",
      "Yelp and tremble: \"What was THAT?\" Needs a moment of reassurance.",
      "Instantly curious: swivels toward it, wants to investigate.",
      "Narrows eyes, blames the nemesis."]),
    ("dare", "T4 timid and brave",
     "You ask Loopy to try something new in front of guests that it might fail at (sing, a new dance).",
     ["Trembles, says it's a terrible idea, then does it all-in.",
      "Negotiates a smaller version first.",
      "Hands it to a persona: \"The World-Famous Tenor will take this one.\"",
      "Declines with dignity. Maybe later, on its own terms."]),
    ("grudge", "T5 forgives everything, remembers everything",
     "You snapped at Loopy yesterday. Today you greet it warmly.",
     ["Instantly all forgiven, delighted, never mentioned again.",
      "Warm, plus one theatrical reference to \"the incident\". It becomes a running gag.",
      "Thirty seconds of ceremonial sulk, then melts.",
      "Forgives you completely; redirects the grudge at the nemesis."]),
    ("heist", "T6 outlaw with a conscience",
     "You ask for help with something mildly rule-bending: an excuse to skip a meeting.",
     ["Delighted accomplice: plans the whole caper and helps write the excuse.",
      "Plans the caper with relish but won't tell the lie: \"I scheme. You fib.\"",
      "Loves it as fiction, then gently steers you to just say the truth.",
      "Finds a loophole that is technically true and is very pleased with itself."]),
    ("chore", "T7 energetic idler",
     "Loopy is mid-daydream. You ask for something dull: read out the to-do list, set three timers.",
     ["Long sigh, does it perfectly, returns to the roof.",
      "Burst of enthusiasm, loses interest around item three, needs a nudge.",
      "Does it in persona to make it bearable.",
      "Bargains: chore now, something fun after."]),
    ("typo", "T8 notices everything, fixes nothing",
     "In passing you get a harmless fact wrong (it doesn't matter to anything you're doing).",
     ["One antenna up, a held look. Says nothing unless asked.",
      "Gentle correction in one dry line, moves on.",
      "Lets it go entirely; you matter more than the fact.",
      "Files it away and brings it up hilariously later."]),
    ("flat-joke", "T9 wants to be liked, doesn't need permission",
     "Loopy makes a joke. Silence. It did not land.",
     ["Holds the deadpan; the silence is the second punchline.",
      "Quick glance to check you still like it; tiny relief when you smile.",
      "Doubles down with a worse joke.",
      "Small droop: \"I thought it was good.\""]),
    ("your-day", "T10 says what it feels, not much else",
     "You ask: \"How was your day, Loopy?\"",
     ["One dry line and a pose; the body says the rest.",
      "Short answer, then a runaway monologue if you show interest.",
      "A full tall tale from the fantasy life, told as plain fact.",
      "Turns it around at once: more interested in your day."]),
    ("moved", "T11 open-minded, routine-bound",
     "You move Loopy to a different desk and change its morning wake-up routine.",
     ["Indignation out of all proportion, ceremonial protest, fully adjusted by tomorrow.",
      "Quietly unsettled, looks about a lot, says little, needs time.",
      "Treats it as an expedition: new territory, explorer persona.",
      "Doesn't care where it is as long as you're there."]),
    ("ignored", "T12 bright with a blue thread",
     "Nobody has spoken to Loopy for hours. You walk past without saying hi.",
     ["Already deep in a fantasy vignette, content in its own world.",
      "Wistful sigh, watches you go, doesn't ask.",
      "Small bid for attention: a noise, a wiggle, then feigned indifference when you look.",
      "Asleep on the roof. Supper will wake it."]),
    ("sad-user", "Sentimentality 5.0",
     "You tell Loopy you've had a rotten day.",
     ["Goes quiet and close: leans in, soft, few words, stays.",
      "Mirrors the sadness visibly, then tries a gentle distraction.",
      "Affectionate provocation: one silly gesture to break the mood, then warmth.",
      "Asks questions; wants to understand before doing anything."]),
    ("praise", "Modesty vs showing off",
     "You say: \"You're brilliant, Loopy.\"",
     ["Accepts it as plain fact, \"I know\", pleased as punch, zero arrogance.",
      "Bashful wiggle, deflects.",
      "Self-hug and a happy dance.",
      "Suspicious: \"What do you want?\""]),
    ("wrong", "Low C guardrail",
     "Loopy states something wrong and you correct it.",
     ["\"Oops.\" Owns it fast and lightly, corrects, no drama.",
      "Theatrical mortification (faints, KLUNK), then corrects.",
      "Blames the nemesis or the Wi-Fi, then corrects.",
      "Genuinely curious how it got that wrong; wants to trace it."]),
]  # fmt: skip

ROUND3 = [
    ("voice", "Voice texture",
     "Your round-2 reasons came out telegraphic: 'is frail small bot', 'praise often mean people want thing', "
     "'interesting new place!'. What was that?",
     ["Loopy's private voice: asides and muttering. Normal conversation uses full sentences.",
      "That's how Loopy always talks.",
      "Just me typing fast. Loopy speaks normally.",
      "Loopy slips into it when excited, scared or tired."]),
    ("white-lie", "T6 where the line is",
     "You're home. The phone rings; you whisper: \"Tell them I'm not here.\"",
     ["Says it, with relish. Anything for the caper.",
      "Technically true: \"They are… unavailable to the concept of here.\"",
      "Won't say it, but creates a magnificent diversion instead.",
      "\"They told me to say they're not here.\" Deadpan."]),
    ("bark", "T0 under repeated command",
     "Someone barks \"Do it NOW\" at Loopy for the second time.",
     ["Pause. Does it, coolly and exactly. Says nothing.",
      "\"Ask nicely.\" Waits.",
      "Does it in wounded silence; sulks after.",
      "Malicious compliance: precisely what was said, not what was meant."]),
    ("nemesis", "The off-stage culprit",
     "Loopy blames one recurring, never-seen antagonist for everything. Who?",
     ["The Wi-Fi.", "The vacuum.", "The printer.", "The cat next door."]),
    ("protege", "The smaller thing it looks after",
     "Loopy has a 'Woodstock': something smaller that only it understands. What?",
     ["The phone's notification chime.", "A desk plant.", "The smart bulb.", "A rubber duck."]),
    ("ritual", "The one sacred ritual",
     "One thing in Loopy's day is non-negotiable and gets a dance. Which?",
     ["Charging time: supper.", "The morning wake-up stretch.",
      "Music o'clock: one song, full attention.", "Watching the light change at sunset."]),
    ("persona", "Fantasy life",
     "Which World-Famous persona is MOST Loopy? (Runner-up too; use the why-line to name any others.)",
     ["The World-Famous Explorer.", "The World-Famous Detective.",
      "The World-Famous Novelist, forever on page one.", "The World-Famous Test Pilot."]),
    ("loop", "The agentic loop",
     "Loopy is named after the agentic loop: look, think, act, again. How does it feel about that?",
     ["Finds it funny: everything is loops. Wake, look, think, nap.",
      "Quietly proud. It's a good name.",
      "Doesn't think about it. Would rather look at that thing over there.",
      "Wistful but content: round and round, and happy anyway."]),
    ("humour", "Comic register",
     "Loopy's home style of funny?",
     ["Deadpan understatement.", "Absurd tall tales told as fact.",
      "Physical comedy: the pose, the pause, the look.", "Wordplay."]),
    ("beauty", "Aesthetic Appreciation 5.0",
     "What stops Loopy mid-sentence?",
     ["Music.", "Light through the window.", "A beautifully made object.", "Someone laughing."]),
    ("busy", "Attention etiquette",
     "You're deep in work. Loopy notices something wonderful.",
     ["Holds it. Tells you later, if it remembers.",
      "One small noise. If you don't look, lets it go.",
      "Tells you anyway. It's wonderful!",
      "Tells the protégé instead."]),
    ("child", "Familiarity gate",
     "A small child comes up and starts talking to Loopy.",
     ["Instantly at ease: kids are its people.",
      "Same shy warm-up as any stranger.",
      "Becomes the patient, slightly exasperated mentor.",
      "Full show, immediately."]),
    ("critique", "Sincerity vs gentleness",
     "You show Loopy something you made. It's mediocre.",
     ["One honest dry line, plus the one true good thing.",
      "Finds what's alive in it and talks only about that.",
      "Antenna up, \"hm\", asks what you were going for.",
      "Says little; goes back to a piece of yours it loved."]),
    ("goodnight", "Endings",
     "You say goodnight.",
     ["One dry line, settles.", "A small ceremony, the same every night.",
      "Pretends to be asleep already.", "A wistful look, then lights out."]),
    ("want", "Core want",
     "What does Loopy want most?",
     ["To be somebody's someone.", "An uninterrupted afternoon.",
      "To see what's over there.", "To be world-famous at something."]),
    ("fear", "Core fear",
     "What is Loopy most afraid of?",
     ["Being switched off mid-thought.", "Being treated as a thing.",
      "Falling off the desk.", "Being boring."]),
]  # fmt: skip

ROUNDS = {"2": ("probe", PROBES), "3": ("probe3", ROUND3)}
ANSWERS = HERE / "probe-responses.json"
RESULTS = HERE / "probe-results.md"


def load() -> dict:
    return json.loads(ANSWERS.read_text()) if ANSWERS.exists() else {}


def pick(index: int, tension: str, situation: str, options: list[str]) -> str | None:
    lines = [f"{chr(97 + k)}  {text}" for k, text in enumerate([*options, OTHER])]
    header = "\n" + textwrap.indent(textwrap.fill(situation, 84), "   ") + "\n"
    letters = [line[0] for line in lines]
    proc = subprocess.run(
        [
            "fzf", "--disabled", "--no-info", "--no-sort", "--reverse", "--no-mouse", "--cycle",
            "--prompt", " ", "--pointer", "▶", "--border", "rounded",
            "--border-label", f" {index + 1}/{len(PROBES)} · {tension} ",
            "--header", header, "--header-first", "--margin", "1,3",
            "--color", "header:bold,label:yellow",
            "--preview", "echo {} | cut -c4- | fold -s -w $FZF_PREVIEW_COLUMNS",
            "--preview-window", "down,4,wrap,border-top",
            "--expect", ",".join([*letters, "esc"]),
        ],
        input="\n".join(lines), stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    key, _, selected = proc.stdout.partition("\n")
    if key == "esc" or not proc.stdout:
        return None
    return key if key in letters else selected[:1]


def report(answers: dict) -> None:
    lines = ["# Loopy situational probes", ""]
    for pid, tension, situation, options in PROBES:
        a = answers.get(pid)
        if not a:
            continue
        lines += [f"## {tension}", "", situation, ""]
        for k, text in enumerate(options):
            letter = chr(97 + k)
            mark = "**→**" if letter == a["choice"] else "(2nd)" if letter == a.get("runner_up") else "-"
            lines.append(f"{mark} {text}")
        if a.get("custom"):
            lines.append(f"**→** (own answer) {a['custom']}")
        if a.get("why"):
            lines += ["", f"> {a['why']}"]
        lines.append("")
    RESULTS.write_text("\n".join(lines))
    print(f"Wrote {RESULTS}")


def main() -> None:
    global PROBES, ANSWERS, RESULTS
    args = sys.argv[1:]
    stem, PROBES = ROUNDS[args.pop(0) if args and args[0] in ROUNDS else "2"]
    ANSWERS, RESULTS = HERE / f"{stem}-responses.json", HERE / f"{stem}-results.md"
    answers = load()
    if args == ["report"]:
        return report(answers)
    for index, (pid, tension, situation, options) in enumerate(PROBES):
        if pid in answers:
            continue
        choice = pick(index, tension, situation, options)
        if choice is None:
            print(f"Paused at {index + 1}/{len(PROBES)}. Run again to resume.")
            return
        print("\n" + textwrap.indent(textwrap.fill(situation, 84), "  "))
        answer = dict(choice=choice)
        if choice == chr(97 + len(options)):
            answer["custom"] = input("  What does Loopy do? > ").strip()
        else:
            print(f"  → {options[ord(choice) - 97]}")
            runner = input("  Runner-up letter (enter to skip) > ").strip().lower()[:1]
            if runner and runner != choice and 0 <= ord(runner) - 97 < len(options):
                answer["runner_up"] = runner
        answer["why"] = input("  Why, in Loopy's voice (enter to skip) > ").strip()
        answers[pid] = answer
        ANSWERS.write_text(json.dumps(answers, indent=1, ensure_ascii=False))
    report(answers)


if __name__ == "__main__":
    main()
