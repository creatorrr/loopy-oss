"""New authored counterfactuals. Synthesize into the local experiment folder only.

The bar marks the first word that provides enough evidence for the target.
No bar means that the speaker never owns an expressive claim. These are
design targets for this experiment, not human preference labels.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

TRIPLES = (
    (
        "yes",
        "Yes,| I agree that the little brass bell belongs by the door.",
        "Quinn likes the blue one. I agree| with her about the color.",
        "Quinn said yes to the little brass bell by the door.",
    ),
    (
        "yes",
        "You are right| about the trail. The narrow fork goes uphill.",
        "I am with you| on this one. We should let the paint dry.",
        "The answer on the card is printed as yes in blue ink.",
    ),
    (
        "no",
        "No,| I disagree with the plan to paint the wooden bench.",
        "Lee thinks the boat will fit. I disagree| about the width of the gate.",
        "Lee said no to the plan to paint the wooden bench.",
    ),
    (
        "no",
        "I would not| put that heavy jar on the glass shelf.",
        "I disagree| with that idea about changing the last line.",
        "The last line on the form reads no changes required.",
    ),
    (
        "unsure",
        "I am not sure| which of these shells came from the bay.",
        "It might| be a bird or a little piece of folded paper.",
        "She was not sure which shell came from the bay.",
    ),
    (
        "unsure",
        "I am torn| between the long route and the short one.",
        "Honestly, I have no idea| how many pages are missing.",
        "The message says that the driver has no idea where it fell.",
    ),
    (
        "curiosity",
        "How did| you get that tiny ship inside the bottle?",
        "I wonder| what is hiding behind the little green door.",
        "The guide asked how the ship got inside the bottle.",
    ),
    (
        "curiosity",
        "What makes| the water sparkle under that bridge?",
        "Tell me more| about the pattern on the back of the shell.",
        "The next page explains what makes the water sparkle.",
    ),
    (
        "delight",
        "Wow,| that little orchestra sounds absolutely wonderful.",
        "That is wonderful| news about the garden opening again.",
        "He said the little orchestra sounded absolutely wonderful.",
    ),
    (
        "delight",
        "I love| what you did with those tiny scraps of paper.",
        "That is amazing| work on the little paper lantern.",
        "The review describes the paper lantern as amazing.",
    ),
    (
        "disappointment",
        "I am disappointed| that we missed the last train to the beach.",
        "Oh dear,| the rain washed away the whole chalk drawing.",
        "She was disappointed that she missed the last train.",
    ),
    (
        "disappointment",
        "That is such a shame| about the broken music box.",
        "I feel sad| that the old bakery has closed for good.",
        "The letter said that he felt sad about the old bakery.",
    ),
)
ROOM = (
    "I meant the other one. The smaller one near the edge.",
    "Hang on a second. I need to check the instructions.",
    "Here is the first paragraph. The rest is on the next page.",
    "Let me finish what I was saying before we change the subject.",
)
DIALOGUE = (
    "I brought a tiny ladder so the cookies could reach the top shelf.",
    "Wait. How did you get those little stars inside the glass?",
    "That is amazing. I love how they catch the light.",
    "Oh dear. I am disappointed that it cracked before we got home.",
    "I am not sure this little machine is going to work.",
    "Yes, I agree. The blue one is just right.",
    "No, that is not the drawer I meant.",
    "That is the last page of the book.",
)


def synthesize(p, out, key, text, voice, goal, group):
    clean = text.replace("|", "")
    cue = len(text.split("|")[0]) if "|" in text else None
    results = list(p(clean, voice=voice, speed=1.0))
    if len(results) != 1:
        raise ValueError("Expected one utterance")
    r = results[0]
    waveform = r.audio.cpu().numpy()
    words = ""
    marks = []
    at = None
    for token in r.tokens:
        word = token.text + token.whitespace
        if not word:
            continue
        if token.end_ts is None:
            raise ValueError("Token missing time")
        words += word
        t = round(float(token.end_ts), 5)
        marks.append(dict(text=word, since_first_audio_s=t, audio_received_s=t))
        if cue is not None and len(words) >= cue and at is None:
            at = t
    if clean.strip() != words.strip() or (cue is not None and at is None):
        raise ValueError(f"Changed words at {key}")
    name = out / (key + ".wav")
    wavfile.write(name, 24000, np.int16(np.clip(waveform, -1, 1) * 32767))
    return dict(
        id=key,
        voice=voice,
        goal=goal,
        marks=marks,
        cue=at,
        group=group,
        sha256=hashlib.sha256(name.read_bytes()).hexdigest(),
    )


def main(root):
    from kokoro import KPipeline

    p = KPipeline(lang_code="a", device="cpu", repo_id="hexgrad/Kokoro-82M")
    out = root / "stimuli"
    out.mkdir(exist_ok=True)
    rows = []
    for i, (goal, *examples) in enumerate(TRIPLES):
        for j, text in enumerate(examples):
            k = 3 * i + j
            voice = ("af_heart", "am_michael")[(i + j) % 2]
            rows.append(
                synthesize(
                    p, out, f"new-{k:02d}", text, voice, goal if j < 2 else "wait", i
                )
            )
            print(k, rows[-1]["cue"], flush=True)
    for role, lines, voice in (
        ("partner", ROOM, "am_michael"),
        ("dialogue", DIALOGUE, "af_heart"),
    ):
        for i, text in enumerate(lines):
            rows.append(synthesize(p, out, f"{role}-{i}", text, voice, None, None))
    (out / "catalog.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
