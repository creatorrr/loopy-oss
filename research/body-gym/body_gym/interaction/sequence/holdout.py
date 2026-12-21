"""Locked second set of authored spoken lines. Use for evaluation and decontamination only."""

import json
import sys
from pathlib import Path

if __package__:
    from .challenge import synthesize
else:
    from challenge import synthesize

# Groups deliberately mix initial claims, adopted stances and reporting.
PAIRS = (
    (
        "yes",
        "Absolutely,| sign me up for the morning swim.",
        "Your map was correct.| We reached the lake just before sunset.",
        "Sam chose to sign up for the morning swim.",
        "The note says yes, but the signature is missing.",
    ),
    (
        "no",
        "No,| those shoes belong to the person upstairs.",
        "It sounded like thunder. I disagree| with that explanation.",
        "He answered no when they asked about the shoes.",
        "The second row has no entry for the middle seat.",
    ),
    (
        "unsure",
        "Maybe| the envelope slipped behind the radiator.",
        "It sounded familiar. I cannot tell| which song was playing.",
        "The stranger wondered which song was playing.",
        "The witness was unsure of the name of the street.",
    ),
    (
        "curiosity",
        "Where did| all those feathers come from?",
        "You built a telescope. How far| can you see with it?",
        "The astronomer asked how far the telescope could see.",
        "The diagram shows where the feathers attach to the wing.",
    ),
    (
        "delight",
        "Fantastic!| The little engine runs again.",
        "I heard the result. I am thrilled| that your team won.",
        "The mechanic called the new engine fantastic.",
        "The paper said the winning team was thrilled.",
    ),
    (
        "disappointment",
        "What a pity| that the lighthouse is closed today.",
        "The curtain fell. I am so sad| the play is over.",
        "A visitor complained that the lighthouse was closed.",
        "The actor was sad to leave the theater.",
    ),
    (
        "yes",
        "Yes.| That is exactly the time I had in mind.",
        "You prefer a quiet lunch. I agree.| Let us go outside.",
        "The printed ticket confirms the time of arrival.",
        "She agreed that it was time for lunch.",
    ),
    (
        "no",
        "I do not agree| with changing the rules halfway through.",
        "That was a good suggestion, but no,| I cannot take the job.",
        "A player refused to change the rules.",
        "The email says the job has already been taken.",
    ),
    (
        "unsure",
        "I am uncertain| whether this key fits the lock.",
        "I checked twice. I still have no idea| where the spare tire is.",
        "The key is labeled as a spare.",
        "She said she had no idea where to buy a tire.",
    ),
    (
        "curiosity",
        "Why does| the shadow bend around that corner?",
        "I can see the ripples. What happened| just before the splash?",
        "The ranger explained why the shadow bends around the corner.",
        "The first paragraph describes what happened before the splash.",
    ),
    (
        "delight",
        "I am so happy| to see you back here again.",
        "You finished the puzzle already. That is incredible|!",
        "The singer told us it was a happy occasion.",
        "The box describes the puzzle as incredible.",
    ),
    (
        "disappointment",
        "I feel disappointed| about missing the fireworks.",
        "We did our best. It is heartbreaking| to see the tree fall.",
        "They were disappointed to miss the fireworks.",
        "The neighbor called the news heartbreaking.",
    ),
)


def main(root):
    from kokoro import KPipeline

    p = KPipeline(lang_code="a", device="cpu", repo_id="hexgrad/Kokoro-82M")
    out = root / "heldout"
    out.mkdir(exist_ok=True)
    progress = out / "progress.json"
    rows = json.loads(progress.read_bytes()) if progress.exists() else []
    for i, (goal, *examples) in enumerate(PAIRS):
        for j, text in enumerate(examples):
            k = 4 * i + j
            if k < len(rows):
                continue
            voice = ("af_bella", "am_fenrir")[(i + j) % 2]
            # A silent bar after terminal punctuation is unnecessary for synthesis.
            item = synthesize(
                p, out, f"held-{k:02d}", text, voice, goal if j < 2 else "wait", i
            )
            rows.append(item)
            print(k, item["cue"], flush=True)
            (out / "progress.json").write_text(json.dumps(rows, indent=2))
    (out / "catalog.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
