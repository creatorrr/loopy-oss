"""What the made-up voices say to teach the ear for stops (``stops.py``).

[stop] is an order, (stop) may be one or not and counts for nothing, and a bare word is none. Every keyword is found in the sound by its own
phonemes, in the order in which it comes in the text. An English voice gets ruko and bas in phonemes, ``SAID``.
"""

import re

WORDS = ("stop", "freeze", "still", "wait", "halt", "ruko", "bas")
SAID = dict(ruko=["ɹˈuːkoʊ", "ɹˈʊkoː", "ɾˈʊkoː", "ɹˈʊkəʊ", "ɾˈuːkoː"], bas=["bˈʌs", "bˈəs", "bˈʌːs", "bˈəːs"])
FIRST = ["", "", "", "", "", "", "loopy, ", "loopy ", "okay, ", "no, ", "hey, ", "hey loopy, ", "please ", "now ", "okay loopy, ", "loopy, please ", "oh, ", "ah, ", "no no no, ", "alright, ", "whoa, ", "just ", "and "]
AFTER = {"stop": ["", "", "", "", "", "", " it", " that", " dancing", " moving", " now", " please", " loopy", " right there", " right now", " wiggling", " the music", " for a second"],
         "freeze": ["", "", "", "", "", " now", " loopy", " please", " right there", " everybody"],
         "still": ["", "", "", "", "", " please", " for a moment", " loopy", " now", " for ten seconds", " like that"],
         "wait": ["", "", "", "", "", " wait", " a second", " a moment", " please", " loopy", " there"],
         "halt": ["", "", "", "", " loopy", " right there", " now"],
         "ruko": ["", "", "", "", "", " loopy", " please", " ek minute"],
         "bas": ["", "", "", "", "", " loopy", " karo", " please"]}
STILL = ["hold", "hold", "hold", "stay", "keep", "stand", "sit", "be"]


def order(rng, word):
    """One spoken order with its brackets."""
    first, after = rng.choice(FIRST), rng.choice(AFTER[word])
    one = f"{rng.choice(STILL)} [still]" if word == "still" else f"[{word}]"
    if word in ("stop", "wait", "ruko", "bas", "freeze") and rng.random() < .22:  # said again and again, and each counts
        one = rng.choice([" ", ", ", "! "]).join([one] * rng.choice([2, 2, 3]))
        after = ""
    if word == "bas" and rng.random() < .15:
        first = "okay "
    end = rng.choice(["!", "!", ".", "", "!!"])
    return (first + one + after + end).strip()


# None of these is an order to Loopy. The first word of a sentence is one until the next word has come, so it counts for nothing.
NOT = """don't stop
don't stop now
please don't stop
no don't stop
don't stop dancing
never stop
never stop dancing
don't you ever stop
I can't stop laughing
she just won't stop talking
we couldn't stop smiling
it doesn't stop raining here
the rain finally stopped
he stopped at the light
they stopped by yesterday
we were stopping for lunch
it's a nonstop flight
is this the last stop
the bus stop is around the corner
get off at the next stop
that was our third stop
I'll stop by the shop on the way home
could you stop by later
let's stop for coffee
we should stop at the bakery
did you stop at the store
when does the music stop
where does this train stop
I told him to stop smoking
you have to stop at a red light
the doctor said he should stop eating sugar
the car didn't stop in time
there's no way to stop it
nothing can stop us now
keep dancing until I say stop
keep going till I say stop
I'll keep wiggling till you say stop
when I say stop you have to stop
just tell me when to stop
she pulled out all the stops
the full stop goes at the end
stops and starts all day long
a stopwatch would help
the stopper is stuck in the bottle
I can't wait to see you
we had to wait in line for an hour
wait times are awful today
he's a waiter at that place
I don't want to wait any longer
they made us wait outside
what are you waiting for
it was worth the wait
what does it weigh
how much weight did you lose
the weight of the box
put the weights back
she's waiting at the airport
you wouldn't have to wait long
the pipes might freeze tonight
put it in the freezer
the lake is frozen
it's freezing outside
deep freeze pizza is fine
did the screen freeze again
my computer keeps freezing
the breeze is nice today
she sneezed twice
a brief moment of peace
the trees are bare
three of these please
cheese and crackers
I'm still hungry
is it still raining
we're still waiting for the food
are you still there
he still hasn't called
she still lives in Boston
do you still have my book
it's still early
still water or sparkling
the hold music is terrible
hold the door for me
hold my hand
can you hold this
the project came to a halt
traffic ground to a halt
he halted at the gate
it's not my fault
add some salt
the hall is cold
I bought a hat
call them back
the bus is late
we missed the bus
the bus was full
take the bus to town
my boss is nice
the boss said no
turn up the bass
the bass is too loud
it's in the bus station
he plays bass guitar
the bath is running
I was but a child
no fuss at all
let us go
thus it ended
the shop is closed
top of the list
put it on top
the top drawer
one more step
watch your step
a drop of water
drop it on the table
pop the balloon
hop on
hip hop is great
the stock went up
stock up on rice
stuck in traffic
the stuff on the shelf
start the music
start again
let's start over
what a star
stay for dinner
stand by the window
stomp your feet
she stepped outside
spot on
spotted a bird
swap places with me
the laptop is dead
crop the picture
chop the onions
the cop was friendly
shut the door
scoop of ice cream
a rookie mistake
look over there
look at Loopy go
took ages
who could it be
roof over our heads
the coop is empty
cuckoo clock
sudoku every morning
go loopy go
come on loopy
good job loopy
that was great
do it again
keep going
keep dancing
faster faster
wow look at that
what a good dancer
turn left
turn around
nod your head
look at me
come here
one two three four
yes yes yes
no no no
okay okay
hey
hello loopy
thank you loopy
what time is it
tell me a joke
play the music
turn it up
sing along
clap your hands
goodbye
good night
wake up
sit down
stand up
go to sleep
do what I do
copy me
wave at grandma
what's that noise
who's at the door
dinner is ready
where's the remote
pass the salt please
what do you think
that's so funny
no way
really
of course
maybe later
I love this song
the weather is nice
how was your day
see you tomorrow
(stop) by the shop on your way
(stop) me if you've heard this one
(stop) signs are red
(wait) for me at the station
(wait) till you see this
(wait) until it's done
(wait) what did you say
(freeze) the leftovers
(halt) is an old word
(still) not working
(stop) motion films are fun
(stop) worrying about it
(stop) thinking about work
(wait) times are long""".splitlines()
WHO = "I you we they he she mom dad grandma Tom Sarah everyone somebody nobody".split()
THEN = ["and then we went home", "but it was too late", "so I called him", "because of the rain", "and that was that", "you know", "I think", "after lunch", "before the movie", "with my sister", "like last time", "on Sunday"]


def other(rng):
    """A sentence that is no order."""
    text = rng.choice(NOT)
    if rng.random() < .35 and "(" not in text:
        text = text + " " + rng.choice(THEN)
    elif rng.random() < .15 and "(" not in text:
        text = f"{rng.choice(WHO)} said {text}"
    return text + rng.choice([".", ".", "", "!", "?"])


def plain(text):
    return re.sub(r"[\[\]()]", "", text)


def marks(text):
    """[(keyword, "order" | "maybe" | "not")] in turn."""
    out = []
    for m in re.finditer(r"(\[|\()?\b(" + "|".join(WORDS) + r")\b(\]|\))?", text.lower()):
        out.append((m[2], "order" if m[1] == "[" else "maybe" if m[1] == "(" else "not"))
    return out


# Sentences of these are for the last test alone.
HELD_ORDERS = ["Okay buddy, [stop]!", "Loopy, that's enough, [stop]!", "Ooh, [stop], [stop]!", "Right, [freeze]!", "Three, two, one, [freeze]!", "Quick, [freeze]!", "Now hold very [still].",
               "Can you hold [still]?", "Hold [still], little one.", "Hang on, [wait]!", "No no, [wait]!", "[Wait], [wait], [wait]!", "Everybody [halt]!", "Loopy, [halt]!", "[Stop]!", "[Freeze]!", "[Wait]!",
               "[Halt]!", "Hold [still]!", "[Stop] now!", "[Stop] the dance!"]
HELD_NOT = ["Don't stop, this is great.", "You never stop, do you?", "He got off at the wrong stop.", "I stopped counting at ten.", "Shall we stop somewhere to eat?", "We waited for ages.",
            "I can hardly wait for summer.", "It might freeze over the weekend.", "The freezer is making ice.", "I'm still thinking about it.", "Everything came to a halt.", "The bus never came.",
            "Our boss is on holiday.", "Go on, keep dancing.", "That was a big step.", "On top of the cupboard.", "What a lovely shop.", "The stock market fell.", "Look over here.", "Please pass the cheese.",
            "Turn the bass down a little.", "I'll keep wiggling till you say stop.", "Say stop when you've had enough.", "Up and down, up and down.", "Great moves, little robot!"]
