
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "services/structured_reads"))
"""Evaluation items and their intended labels.

Written and committed before the model was run on any of them, so no label was
chosen after seeing an output. An expected value of None means the item is
deliberately ambiguous on that question and is not scored. A set means any
member counts as correct.
"""

# ---- 1. programming-language identification (10) -----------------------------

PROG_LANGS = ["python", "rust", "javascript", "go", "c", "sql", "bash", "ruby", "java", "haskell"]
PROG_ITEMS = [
    ("python", "def greet(name):\n    print(f\"Hello, {name}!\")\n\nif __name__ == \"__main__\":\n    greet(\"world\")"),
    ("rust", "fn main() {\n    let v: Vec<i32> = vec![1, 2, 3];\n    let total: i32 = v.iter().sum();\n    println!(\"{}\", total);\n}"),
    ("javascript", "const items = [1, 2, 3];\nconst doubled = items.map((x) => x * 2);\nconsole.log(doubled);\ndocument.getElementById('out').textContent = doubled.join(',');"),
    ("go", "package main\n\nimport \"fmt\"\n\nfunc main() {\n\tch := make(chan int)\n\tgo func() { ch <- 42 }()\n\tfmt.Println(<-ch)\n}"),
    ("c", "#include <stdio.h>\n#include <stdlib.h>\n\nint main(void) {\n    int *p = malloc(sizeof(int) * 4);\n    printf(\"%p\\n\", (void *)p);\n    free(p);\n    return 0;\n}"),
    ("sql", "SELECT c.name, COUNT(o.id) AS orders\nFROM customers c\nLEFT JOIN orders o ON o.customer_id = c.id\nGROUP BY c.name\nHAVING COUNT(o.id) > 5;"),
    ("bash", "#!/usr/bin/env bash\nset -euo pipefail\nfor f in *.log; do\n  gzip \"$f\" && echo \"compressed $f\"\ndone"),
    ("ruby", "class Dog\n  attr_reader :name\n  def initialize(name)\n    @name = name\n  end\n  def speak\n    puts \"#{@name} says woof\"\n  end\nend\nDog.new('Rex').speak"),
    ("java", "public class Main {\n    public static void main(String[] args) {\n        java.util.List<String> xs = new java.util.ArrayList<>();\n        xs.add(\"a\");\n        System.out.println(xs.size());\n    }\n}"),
    ("haskell", "module Main where\n\nfactorial :: Integer -> Integer\nfactorial 0 = 1\nfactorial n = n * factorial (n - 1)\n\nmain :: IO ()\nmain = print (map factorial [1..5])"),
]

# ---- 2. human-language identification (10) -----------------------------------

HUMAN_LANGS = ["english", "french", "german", "spanish", "italian", "portuguese", "dutch", "japanese", "swedish", "polish"]
HUMAN_ITEMS = [
    ("english", "The train to the coast leaves at half past nine tomorrow morning."),
    ("french", "Le train pour la côte part demain matin à neuf heures et demie."),
    ("german", "Der Zug zur Küste fährt morgen früh um halb zehn ab."),
    ("spanish", "El tren hacia la costa sale mañana por la mañana a las nueve y media."),
    ("italian", "Il treno per la costa parte domani mattina alle nove e mezza."),
    ("portuguese", "O comboio para a costa parte amanhã de manhã às nove e meia."),
    ("dutch", "De trein naar de kust vertrekt morgenochtend om half tien."),
    ("japanese", "海岸行きの電車は明日の朝九時半に出発します。"),
    ("swedish", "Tåget till kusten avgår i morgon bitti klockan halv tio."),
    ("polish", "Pociąg na wybrzeże odjeżdża jutro rano o wpół do dziesiątej."),
]

# ---- 3. unit comparison (12): which quantity is larger -----------------------

UNIT_ITEMS = [
    ("second", "3 kilometers", "2 miles"),
    ("equal", "1 kilogram", "1000 grams"),
    ("first", "5 feet", "1 meter"),
    ("equal", "90 minutes", "1.5 hours"),
    ("second", "2 liters", "1 US gallon"),
    ("first", "100 centimeters", "1 yard"),
    ("second", "1 pound", "500 grams"),
    ("equal", "60 seconds", "1 minute"),
    ("second", "10 inches", "30 centimeters"),
    ("first", "1 metric ton", "900 kilograms"),
    ("first", "2 weeks", "10 days"),
    ("equal", "32 degrees Fahrenheit", "0 degrees Celsius"),
]

# ---- 4. support tickets (6) --------------------------------------------------

TICKET_QUESTIONS = {
    "urgent": {"type": "noul", "instructions": "Does the customer need a reply within the hour?"},
    "team": {
        "type": "choice",
        "instructions": "Which team should handle it?",
        "criteria": {
            "outage": "service down or broken",
            "billing": "charges, refunds",
            "feature": "requests and how-to questions",
        },
    },
    "tone": {"type": "score", "instructions": "How upset is the customer?", "criteria": ["calm", "annoyed", "furious"]},
}
# expected: urgent is True/False/None; team and tone are sets of acceptable argmax names, or None
TICKET_ITEMS = [
    ("outage", "Since this morning the dashboard shows a blank page after login. Our whole team is locked out and we have a client demo at noon.",
     {"urgent": True, "team": {"outage"}, "tone": {"annoyed", "furious"}}),
    ("billing", "I was charged twice for my March invoice. Could you refund the duplicate when you get a chance? Thanks!",
     {"urgent": False, "team": {"billing"}, "tone": {"calm"}}),
    ("feature", "Is there a way to export reports as CSV? If not, it would be a nice addition.",
     {"urgent": False, "team": {"feature"}, "tone": {"calm"}}),
    ("mixed", "Your latest update broke the export button AND you still haven't refunded the double charge from last month. This is getting ridiculous.",
     {"urgent": None, "team": {"outage", "billing"}, "tone": {"annoyed", "furious"}}),
    ("ambiguous-slow", "Hi, quick question - the app has been a little slow today, not sure if it's on my end. No rush.",
     {"urgent": False, "team": {"outage", "feature"}, "tone": {"calm"}}),
    ("ambiguous-threat", "I need to talk to someone NOW. Nothing works and nobody answers. I'm cancelling if this isn't fixed today.",
     {"urgent": True, "team": {"outage", "billing"}, "tone": {"furious"}}),
]

# ---- 5. cross-check against ordinary generation (5) --------------------------
# (suite, index) pairs drawn from the suites above.
CROSSCHECK = [("ticket", 0), ("ticket", 1), ("ticket", 2), ("human", 5), ("unit", 0)]

# ---- 6. extra, not in the brief: decisions a desk robot would need ------------
# State is something a nearby person just said. The robot is called Loopy.

ROBOT_CONTEXT = "A small desk robot called Loopy hears the following through its microphone."
ROBOT_QUESTIONS = {
    "addressed": {"type": "noul", "instructions": "Is the speaker talking to the robot?"},
    "reaction": {
        "type": "choice",
        "instructions": "Which expression should the robot show?",
        "criteria": {
            "happy": "praise, good news, a warm greeting",
            "curious": "a question for the robot, or something new to look at",
            "sad": "bad news, or the speaker is upset",
            "startled": "a sudden loud event or alarm",
            "none": "not meant for the robot; stay still",
        },
    },
}
ROBOT_ITEMS = [
    ("Loopy, you're the best little robot, I love you!", {"addressed": True, "reaction": {"happy"}}),
    ("Hey Loopy, do you know what this thing I'm holding is?", {"addressed": True, "reaction": {"curious"}}),
    ("(on the phone) Yeah, send me the invoice by Friday, and cc accounting.", {"addressed": False, "reaction": {"none"}}),
    ("Loopy, bad news, my grandmother's in the hospital.", {"addressed": True, "reaction": {"sad"}}),
    ("[loud crash] Whoa! What was that?!", {"addressed": None, "reaction": {"startled"}}),
    ("Can you pass the salt, Priya?", {"addressed": False, "reaction": {"none"}}),
    ("Good morning Loopy! Guess what, I got the job!", {"addressed": True, "reaction": {"happy"}}),
    ("Hmm, these loopy nested loops again... for i in range(n), for j in range(n)...", {"addressed": False, "reaction": {"none"}}),
]
