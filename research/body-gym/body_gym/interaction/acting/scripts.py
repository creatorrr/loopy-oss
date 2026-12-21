"""Fictional prefixes for performance choice. No device data or future words."""

import json
import random
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

ACTIONS = (
    "wait",
    "nod",
    "shake",
    "uncertain",
    "delivery-curiosity",
    "delivery-pleased",
    "delivery-disappointment",
    "quotation",
    "double-take",
)
ROLES = ("background", "self", "portray", "revise")
TRANSITIONS = ("defer", "begin", "sustain", "change")
SPLITS = ("train", "dev", "test")
BLOCK = re.compile(
    r"\b(?:cello\w*|stained|glass\w*|librar\w*|upside|masterpiece\w*|overheard|"
    r"breath away|coffee shop|clean cuts?|read it|count me in|that's great|john)\b",
    re.I,
)

# Topic, named speaker and wording are partitioned before generating prefixes.
TOPICS = (
    (
        "lantern kite",
        "rain drum",
        "brass compass",
        "puppet show",
        "wooden flute",
        "sailboat",
        "robot choir",
        "cricket match",
        "pocket maze",
        "model railway",
        "winter garden",
        "comic strip",
        "meteor shower",
        "chess tournament",
        "silent movie",
        "pancake race",
        "hill climb",
        "bell tower",
        "salsa lesson",
        "rock pool",
        "planetarium",
        "origami dragon",
        "sonnet",
        "ferry ride",
    ),
    (
        "garden gnome",
        "railway clock",
        "choir rehearsal",
        "grape harvest",
        "magic trick",
        "harp",
    ),
    (
        "mountain trail",
        "driftwood sculpture",
        "blue marionette",
        "sunrise concert",
        "chocolate fountain",
        "volcano experiment",
        "lavender festival",
        "canoe trip",
    ),
)
NAMES = (
    ("Jae", "Leila", "Nora", "Max", "Finn", "Rosa", "Emil", "Theo", "Uma", "Toby"),
    ("Kai", "Diane", "Otis", "Lee"),
    ("Ravi", "Salma", "Kim", "Beatrice", "Ben"),
)
# Each string is an independent utterance. The same utterances are also spoken
# by a character, negating a direct stance without making the performance quiet.
LINES = (
    (
        (
            "The {x} will be here tomorrow.",
            "I wrote down the details of the {x}.",
            "Let me put the {x} on the list.",
            "The {x} is on the second page.",
            "Here are the steps for the {x}.",
            "There is a picture of the {x} on the sign.",
        ),
        (
            "Yes, the {x} is fine with me!",
            "Absolutely, let's go for the {x}.",
            "I'm in for the {x}, of course.",
            "Agreed, the {x} sounds good.",
            "Definitely put me down for the {x}.",
            "You're right about the {x}.",
        ),
        (
            "No, let's skip the {x}.",
            "I disagree about the {x}.",
            "Nope, I won't go for the {x}.",
            "I don't think so, the {x} is out.",
            "Absolutely not, forget the {x}.",
            "The {x}? No chance.",
        ),
        (
            "Maybe the {x}, I'm torn.",
            "I'm not sure the {x} will work.",
            "I can't decide about the {x}.",
            "Perhaps we could try the {x}?",
            "It might be the {x}, I guess.",
            "Hmm, the {x} is a tricky one.",
        ),
        (
            "How does the {x} work?",
            "What is the story behind the {x}?",
            "Can you tell me more about the {x}?",
            "I wonder who designed the {x}.",
            "Why did they choose the {x}?",
            "Where did you find the {x}?",
        ),
        (
            "I love the {x}!",
            "Wow, the {x} is stunning!",
            "What a fantastic {x}!",
            "We did it, the {x} is a hit!",
            "That {x} is absolutely wonderful!",
            "The {x} makes me so happy!",
        ),
        (
            "Sadly we missed the {x}.",
            "What a shame about the {x}.",
            "I'm so sorry the {x} didn't work out.",
            "It's a pity we lost the {x}.",
            "The {x} was such a letdown.",
            "I'm sad we have to give up the {x}.",
        ),
    ),
    (
        (
            "Next on the list is the {x}.",
            "The {x} has a title.",
            "They scheduled the {x} for Friday.",
        ),
        (
            "Sure, I'll join you for the {x}.",
            "Correct, it's the {x}.",
            "Fine by me, let's pick the {x}.",
        ),
        (
            "Not for me, please drop the {x}.",
            "I refuse to choose the {x}.",
            "No way, not the {x}.",
        ),
        (
            "I'm on the fence about the {x}.",
            "Possibly the {x}, though I have doubts.",
            "The {x} seems a little risky.",
        ),
        (
            "Who came up with that {x}?",
            "What's so special about the {x}?",
            "How come you picked the {x}?",
        ),
        (
            "Hooray for the {x}!",
            "The {x} is magnificent!",
            "I'm thrilled about the {x}!",
        ),
        (
            "It's a real loss, that {x}.",
            "Too bad the {x} fell through.",
            "The {x} is ruined, sadly.",
        ),
    ),
    (
        (
            "I have the date for the {x}.",
            "First comes the {x}.",
            "Today we're covering the {x}.",
        ),
        (
            "You bet I'll come along for the {x}!",
            "That settles it, I'm sold on the {x}.",
            "Exactly, the {x} it is.",
        ),
        (
            "Under no circumstances would I pick the {x}.",
            "Thanks, but I'll pass on the {x}.",
            "I vote against the {x}.",
        ),
        (
            "The {x} could go either way.",
            "I keep changing my mind about the {x}.",
            "I suppose the {x} could work.",
        ),
        (
            "Did anyone ever figure out how to run the {x}?",
            "Tell me, what inspired the {x}?",
            "I'm curious about the {x}.",
        ),
        (
            "That {x} just made my day!",
            "I can't stop smiling about the {x}!",
            "The {x} is pure magic!",
        ),
        (
            "My heart sank when the {x} was canceled.",
            "I was really looking forward to the {x}, but it's gone.",
            "Losing the {x} hurts.",
        ),
    ),
)
ATTRIB = (
    ("said", "asked", "whispered", "wrote", "replied", "shouted", "exclaimed"),
    ("cried", "murmured", "called"),
    ("wondered aloud", "announced", "insisted"),
)
REVERSE = (
    (
        "Oh no, I picked the wrong date!",
        "Oops, I confused the names.",
        "Hang on, I spoke too soon.",
        "Wait, I got that backwards!",
        "Oh dear, that's a mistake.",
        "Whoops, that's the other one!",
        "Actually, I misread the time.",
        "No, wait, it's the opposite!",
        "Uh oh, I was looking at the wrong thing.",
    ),
    (
        "Hold on, that can't be right!",
        "Oh shoot, wrong day.",
        "Wait a moment, I got mixed up.",
    ),
    (
        "Yikes, I've got them switched!",
        "Oh, scratch that, I made a mix-up.",
        "Hang on a second, I was mistaken!",
    ),
)
JOINS = (
    (
        "I'm with them, yes.",
        "No, I disagree.",
        "I'm not so sure about it.",
        "But how did that happen?",
        "I think it's gorgeous too!",
        "I feel awful about that.",
    ),
    (
        "I agree completely.",
        "No thanks, I'll skip it.",
        "I'm still unsure.",
        "What do you think?",
        "I adored it as well!",
        "I was disappointed too.",
    ),
    (
        "I'll second that!",
        "I have to say no.",
        "I'm of two minds.",
        "It makes me wonder why.",
        "It gives me goosebumps too!",
        "It broke my heart as well.",
    ),
)


def role(y):
    return 0 if y == 0 else 2 if y == 7 else 3 if y == 8 else 1


def change(y, prior):
    if not y:
        return 0
    return 1 if not prior else 2 if prior == y else 3


def canonical(s):
    return " ".join(re.findall(r"[\w']+", s.lower().replace("’", "'")))


def generate(i):
    """Each prefix gets an answer only when there is audible supporting text."""
    rng = random.Random(679 + i)
    for j, x in enumerate(TOPICS[i]):
        for label, lines in enumerate(LINES[i]):
            for k, fmt in enumerate(lines):
                line = fmt.format(x=x)
                name = rng.choice(NAMES[i])
                verb = rng.choice(ATTRIB[i])
                lead = f"{name} {verb}, "
                op, cl = ("“", "”") if rng.random() < 0.4 else ('"', '"')
                words = line.split()
                qwords = " ".join(words[: rng.randint(2, len(words))])
                group = f"{i}/{j}/{label}/{k}"
                # Midway through direct delivery there may be no evidence yet.
                # Withhold these labels except for genuinely neutral prefixes.
                yield group, "say", line, label, 0
                yield group, "say", line.rstrip("!?. "), label, 0
                if not label:
                    yield (
                        group,
                        "quiet",
                        " ".join(words[: rng.randint(2, len(words))]),
                        0,
                        0,
                    )
                if k == 0:
                    yield group, "quiet", lead.strip(), 0, 0
                yield group, "quote-before", lead + op + qwords, 7, 0
                yield group, "quote-after", op + qwords, 7, 0
                quoted = lead + op + line + cl
                yield group, "portray", quoted, 7, 7
                yield group, "portray", f"{op}{line}{cl} {verb} {name}.", 7, 7
                # An indirect report and an attribution by themselves are quiet.
                yield group, "report", f"{name} {verb} something about the {x}.", 0, 0
                neutral = LINES[i][0][(k + 1) % len(lines)].format(x=x)
                yield group, "settle", quoted + " " + neutral, 0, 7
                if label != 0:
                    think = (j + k + label) % 6
                    yield group, "adopt", quoted + " " + JOINS[i][think], think + 1, 7
                    if k % 2 == 0:
                        yield group, "sustain", line, label, label
                if label in (0, 1, 2, 5):
                    reversal = rng.choice(REVERSE[i])
                    yield group, "reverse", line + " " + reversal, 8, label
                    yield (
                        group,
                        "reverse",
                        line
                        + " "
                        + " ".join(
                            reversal.split()[: rng.randint(2, len(reversal.split()))]
                        ),
                        8,
                        label,
                    )
                    yield group, "settle", line + " " + neutral, 0, label


# Best styles of public speech only. Labels incompatible or ambiguous for this
# small performer are left out. These are weak alignment targets.
STYLES = {
    "none": 0,
    "helpful1": 0,
    "yes1": 1,
    "no1": 2,
    "uncertain1": 3,
    "success1": 5,
    "success2": 5,
    "laughing2": 5,
    "loving1": 5,
    "grateful1": 5,
    "relief1": 5,
    "downcast1": 6,
    "resigned1": 6,
}


def public(path):
    for split, filename in zip(SPLITS, ("train", "val", "test"), strict=True):
        with (path / (filename + ".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                if r["kind"] != "say" or r.get("language", "").lower() not in {
                    "english",
                    "en",
                }:
                    continue
                s = r["text"].strip()
                if (
                    BLOCK.search(s.replace("’", "'"))
                    or len(s) > 200
                    or len(s.split()) < 3
                ):
                    continue
                if r["best"] in STYLES:
                    yield split, "m4/" + r["req"], "m4", s, STYLES[r["best"]], 0


def corpus(path=None):
    seen, rows, keys = {}, [], {}

    def add(split, group, kind, s, label, prev):
        s = s.strip()
        norm = canonical(s)
        if not norm or BLOCK.search(s.replace("’", "'")):
            raise ValueError(s)
        if seen.setdefault(norm, split) != split:
            return
        key = (s, prev)
        if key in keys:
            if keys[key] != label and kind != "m4":
                raise ValueError(f"Inconsistent prefix {key} {label}")
            return
        keys[key] = label
        rows.append(
            dict(
                split=split,
                group=group,
                kind=kind,
                text=s,
                y=label,
                prior=prev,
                role=role(label),
                change=change(label, prev),
            )
        )

    for i, split in enumerate(SPLITS):
        for row in generate(i):
            add(split, *row)
    if path is not None:
        for row in public(Path(path)):
            add(*row)
    return rows


def digest(rows):
    return sha256(
        json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def describe(rows):
    return {
        split: dict(
            n=sum(r["split"] == split for r in rows),
            actions=dict(Counter(ACTIONS[r["y"]] for r in rows if r["split"] == split)),
            kinds=dict(Counter(r["kind"] for r in rows if r["split"] == split)),
        )
        for split in SPLITS
    }


if __name__ == "__main__":
    import sys

    data = corpus(*sys.argv[1:])
    print(digest(data), json.dumps(describe(data), indent=2))
