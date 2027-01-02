"""What System 2 may ask the body to perform, and the clock that runs it.

Plans are immutable data. PerformanceRun takes observed events and the time and says which step
is active. It decides counts, holds and stops. It never touches a motor.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, fields, replace
from math import isfinite

# The same names in the same order as body_gym.v70.contract. A test compares them.
SKILLS = (
    # attention
    "look", "glance", "inspect", "follow", "scan", "double_take", "side_eye", "check_in",
    # conversation
    "nod", "shake", "tilt", "lean_in", "lean_back", "listen", "think", "agree_big", "doubt",
    # surprise and recovery
    "ear_perk", "ear_flick", "startle", "flinch", "freeze", "recover", "peek",
    # feeling
    "perk_up", "bounce", "wiggle", "giggle", "laugh", "proud", "droop", "bow", "sulk",
    "forgive", "relief", "shy", "awe", "grumble",
    # little dramas
    "sneeze", "doze", "wake_start", "daydream", "caught", "yawn",
    # music and games
    "groove", "sway", "headbang", "antenna_dance", "conducted", "copy_head", "copy_rhythm",
    "wait_turn", "take_bow",
    # deliberate
    "greet", "farewell", "hold", "settle", "still",
    # added later
    "hiccup", "applaud", "shiver",
)
MOODS = ("calm", "curious", "delighted", "playful", "suspicious", "startled", "tender",
         "sad", "sulky", "shy", "proud", "sleepy")
# These go on until something ends them. Every other skill finishes by itself.
LASTING = frozenset({
    "follow", "listen", "think", "freeze", "sulk", "doze", "daydream", "groove", "sway", "headbang",
    "antenna_dance", "conducted", "copy_head", "copy_rhythm", "wait_turn", "hold", "settle", "still"})

TARGETS = ("speaker", "person", "object", "sound", "direction", "away")
DIRECTIONS = ("left", "right", "up", "down", "ahead")  # from Loopy's side
SIZES = ("small", "normal", "large", "maximum")
SPEEDS = ("slow", "normal", "fast")
# Named as in the gym's EVENT_KINDS. "drop" is the drop in a song.
EVENTS = ("laugh", "clap", "bang", "odd_sound", "speech", "silence", "music_start", "music_stop", "drop",
          "arrive", "leave", "approach", "wave", "show_object")
STARTS = ("now", "after", "word", "beat", *EVENTS)
# Axes a person can ask to leave alone, as pose fields.
KEEP = dict(gaze=("pitch", "yaw"), tilt=("roll",), torso=("body",), lean=("x", "y", "z"),
            antennas=("right", "left"))

NOISES = ("sneeze", "yawn", "snore", "hiccup", "ahem", "whistle", "sigh")  # what her body can be heard to do, see ``sound.body_sounds``

FREEZES = frozenset({"freeze", "hold", "still"})  # stop where the body is, not in a posture
MAX_STEPS, MAX_RULES, MAX_COUNT = 8, 4, 16
MAX_SECONDS = 300
LASTING_S = 6.     # a lasting skill with no stated end
PATIENCE_S = 8.    # wait for a finished repetition this long before moving on
BEAT_WAIT_S = 3.   # start without a beat when no music is heard
LATE_S = 1.5       # a word spoken longer ago than this has lost its moment
RULE_GAP_S = 4.    # one laugh sets off one giggle
ONCE = frozenset({"music_start", "music_stop"})  # told once each time, so the next one is another however soon it comes


def keeps_still(args):
    """Whether a request to the body asks for nothing but to be still."""
    steps = args["perform"].get("steps") if "perform" in args else None
    return all(step.get("skill") in FREEZES for step in steps) if steps else bool(args.get("hold_across_interruptions")) and not args.get("movement")


def _number(value, low, high):
    return type(value) in (int, float) and isfinite(value) and low <= value <= high


def _text(value, limit):
    return isinstance(value, str) and len(value) <= limit and value.isprintable() and (not value or value.strip())


# The tool may give a numeric cue ("3") while the caption spells it
# ("three"), or vice versa. Only compare whole tokens from Loopy's voice.
COUNT_WORDS = {str(n): word for n, word in enumerate("zero one two three four five six seven eight nine ten".split())}


def _tokens(text):
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.casefold().replace("’", "'"))
    return [COUNT_WORDS.get(word, word) for word in words]


def _unfinished(text):
    return re.search(r"[^\W_]['’]?$", text) is not None


def whole_words(spoken, known=None):
    """The words said so far, as a step's ``word`` is compared with them, without a last one that may yet grow: "no" can become "now".

    ``known`` is all the text there is, some of it still to be said. Leave it out when nothing more comes.
    """
    words = _tokens(spoken)
    if known is None or not words or not _unfinished(spoken):
        return words
    text, last = _tokens(known), len(words) - 1
    whole = text[last:last + 1] == words[-1:] and (len(text) > len(words) or not _unfinished(known))
    return words if whole else words[:-1]


def _require(valid, problem):
    if not valid:
        raise ValueError(problem)


@dataclass(frozen=True, slots=True)
class Step:
    skill: str
    target: str = ""
    name: str = ""  # which person, object, sound or direction
    size: str = "normal"
    speed: str = "normal"
    count: int | None = None
    hold_s: float = 0.  # keep the final pose this long
    when: str = "after"  # "now" and "after" both mean in turn
    word: str = ""
    who: str = ""  # whose event, for when and until
    for_s: float | None = None
    until: str = ""  # "stop" or an event
    noise: str = ""  # one of her body's own, if somebody asked for that and the skill does not say so

    def __post_init__(self):
        _require(self.skill in SKILLS, "unknown skill")
        _require(self.target in ("", *TARGETS), "unknown target")
        _require(self.size in SIZES and self.speed in SPEEDS, "unknown size or speed")
        _require(self.when in STARTS, "unknown when")
        _require(self.noise in ("", *NOISES), "unknown noise")
        _require(self.until in ("", "stop", *EVENTS), "unknown until")
        _require(_text(self.name, 60) and _text(self.who, 60) and _text(self.word, 40),
                 "name, who and word must be short plain text")
        if self.target in ("person", "object", "direction"):
            _require(self.name, f"{self.target} needs a name")
        _require(not self.name or self.target in ("person", "object", "sound", "direction"),
                 "name needs a person, object, sound or direction target")
        _require(self.target != "direction" or self.name in DIRECTIONS,
                 "direction must be " + ", ".join(DIRECTIONS))
        _require(self.count is None or type(self.count) is int and 1 <= self.count <= MAX_COUNT,
                 f"count must be 1 to {MAX_COUNT}")
        _require(_number(self.hold_s, 0, 20), "hold_s must be 0 to 20")
        _require(self.for_s is None or _number(self.for_s, .2, MAX_SECONDS), f"for_s must be 0.2 to {MAX_SECONDS}")
        _require((self.when == "word") == bool(self.word), "word goes with when=word")
        _require(not self.word or 1 <= len(_tokens(self.word)) <= 4, "word must be one to four words")
        _require(not self.who or self.when in EVENTS or self.until in EVENTS, "who needs an event")

    @property
    def cued(self):
        """Waits for something that may never come, unlike a turn or a beat."""
        return self.when == "word" or self.when in EVENTS

    @property
    def reps(self):
        """Repetitions that end this step, or None when time or an event ends it."""
        if self.count is not None:
            return self.count
        return None if self.for_s or self.until or self.skill in LASTING else 1

    @property
    def summary(self):
        if self.cued:
            words = "on the word '" + self.word + "'," if self.word else "on " + self._event(self.when) + ","
        else:
            words = "on the beat," if self.when == "beat" else ""
        places = dict(speaker="toward the speaker", away="away", sound="at the " + (self.name or "sound"),
                      direction=self.name)
        parts = [words, self.skill.replace("_", " "),
                 places.get(self.target, "toward " + self.name if self.target else ""),
                 *(value for value in (self.size, self.speed) if value != "normal")]
        if self.count:
            parts.append(f"x{self.count}")
        if self.for_s:
            parts.append(f"for {self.for_s:g} s")
        if self.until:
            parts.append("until " + ("told to stop" if self.until == "stop" else self._event(self.until)))
        if self.hold_s:
            parts.append(f"then hold {self.hold_s:g} s")
        return " ".join(filter(None, parts))

    def _event(self, kind):
        return kind.replace("_", " ") + f" ({self.who})" * bool(self.who)


@dataclass(frozen=True, slots=True)
class Rule:
    """Whenever step.when happens, do the step. It lapses after expires_s."""
    step: Step
    expires_s: float = 600.

    def __post_init__(self):
        _require(isinstance(self.step, Step) and self.step.when in EVENTS, "a rule needs an event in when")
        _require(_number(self.expires_s, 10, 3600), "expires_s must be 10 to 3600")

    def data(self):
        return {**_data(self.step), "expires_s": self.expires_s}


@dataclass(frozen=True, slots=True)
class Performance:
    steps: tuple[Step, ...] = ()
    style: str = ""
    keep: tuple[str, ...] = ()  # KEEP names to leave alone
    timeout_s: float | None = None  # filled in from the steps when omitted
    cancel_on: tuple[str, ...] = ()
    rules: tuple[Rule, ...] | None = None  # None keeps the standing rules, () ends them

    def __post_init__(self):
        steps, rules = self.steps, self.rules
        _require(isinstance(steps, tuple) and len(steps) <= MAX_STEPS and all(isinstance(s, Step) for s in steps),
                 f"steps must be a list of up to {MAX_STEPS}")
        _require(rules is None or isinstance(rules, tuple) and len(rules) <= MAX_RULES
                 and all(isinstance(r, Rule) for r in rules), f"rules must be a list of up to {MAX_RULES}")
        _require(steps or rules is not None, "nothing to perform")
        _require(_text(self.style, 300), "style must be up to 300 plain characters")
        for name, options in (("keep", tuple(KEEP)), ("cancel_on", EVENTS)):
            values = getattr(self, name)
            _require(isinstance(values, tuple) and all(v in options for v in values)
                     and len(set(values)) == len(values), f"unknown or repeated {name}")
        _require(len(self.keep) < len(KEEP), "keep leaves nothing to move")
        _require(self.timeout_s is None or _number(self.timeout_s, 1, MAX_SECONDS), f"timeout_s must be 1 to {MAX_SECONDS}")
        _require(not {e for s in steps for e in (s.when, s.until)} & set(self.cancel_on),
                 "cancel_on repeats an event a step waits for")
        if rules:
            _require(len({(r.step.when, r.step.who) for r in rules}) == len(rules), "two rules share an event")
        for number, (step, following) in enumerate(zip(steps, steps[1:], strict=False), 2):
            _require(step.until != "stop" or step.reps or step.for_s or following.cued,
                     f"step {number} can never start because a stop ends everything")
        if self.timeout_s is None:
            object.__setattr__(self, "timeout_s", _patience(steps))

    @property
    def kept(self):
        """Pose fields the performance must not own."""
        return frozenset(f for name in self.keep for f in KEEP[name])

    @property
    def cues(self):
        """What must be noticed for this plan to work: "word", "beat", event names, and "who" for whose."""
        steps = (*self.steps, *(r.step for r in self.rules or ()))
        named = {e for s in steps for e in (s.when, s.until)} | set(self.cancel_on)
        return frozenset(named & {"word", "beat", *EVENTS} | ({"who"} if any(s.who for s in steps) else set()))

    @property
    def summary(self):
        """One line for logs and for a body that reads instructions."""
        parts = [s.summary for s in self.steps] + ["whenever " + r.step.summary[3:] for r in self.rules or ()]
        line = "; ".join(parts or ["end the standing rules"])
        return line[0].upper() + (line[1:] if len(line) <= 500 else line[1:499] + "…")

    def data(self):
        """Plain JSON values. read_performance reverses it."""
        result = _data(self)
        for name in ("steps", "rules"):
            if name in result:
                result[name] = [r.data() if isinstance(r, Rule) else _data(r) for r in getattr(self, name)]
        return result


def _patience(steps):
    known = sum((s.for_s or (LASTING_S if s.reps is None else 3 * s.reps)) + s.hold_s for s in steps)
    waits = any(s.cued or s.until for s in steps)
    return min(MAX_SECONDS, max(30., known + 10) + 90 * waits)


def _data(value):
    result = {f.name: getattr(value, f.name) for f in fields(value) if getattr(value, f.name) != f.default}
    return {k: list(v) if isinstance(v, tuple) else v for k, v in result.items()}


def _read(kind, data, where, **built):
    _require(isinstance(data, dict), f"{where} must be an object")
    unknown = data.keys() - {f.name for f in fields(kind)}
    _require(not unknown, f"{where} has unknown {', '.join(sorted(map(str, unknown)))}")
    try:
        return kind(**{**data, **built})
    except (TypeError, ValueError) as error:
        raise ValueError(f"{where}: {error}") from None


def _read_rule(data, where):
    _require(isinstance(data, dict), f"{where} must be an object")
    step = _read(Step, {k: v for k, v in data.items() if k != "expires_s"}, where)
    return _read(Rule, {k: v for k, v in data.items() if k == "expires_s"}, where, step=step)


def read_performance(data):
    """Check untrusted JSON values strictly. Raises ValueError naming the faulty part."""
    _require(isinstance(data, dict), "performance must be an object")
    built = {}
    for name, read in (("steps", lambda d, at: _read(Step, d, at)), ("rules", _read_rule)):
        if isinstance(data.get(name), (list, tuple)):
            built[name] = tuple(read(d, f"{name[:-1]} {i}") for i, d in enumerate(data[name], 1))
    for name in ("keep", "cancel_on"):
        if isinstance(data.get(name), list):
            built[name] = tuple(data[name])
    return _read(Performance, data, "performance", **built)


@dataclass(frozen=True, slots=True)
class Seen:
    """One observation. A "rep" is one finished repetition of the numbered step.

    Leave out events Loopy caused, or a giggle could answer itself.
    """
    kind: str  # an EVENTS name, "word", "beat" or "rep"
    at: float
    text: str = ""  # the word Loopy just said, or whose event it was
    step: int | None = None


@dataclass(frozen=True, slots=True)
class Cue:
    index: int
    step: Step
    phase: str  # "wait" keeps the last pose until the step's cue, then "move" and "hold"
    since: float
    reps_left: int | None
    ends_at: float  # when this changes if nothing more is observed


class PerformanceRun:
    """Which step is active. Transition times do not depend on how often advance is called."""

    def __init__(self, plan, now):
        _require(plan.steps, "nothing to run")
        self.plan, self.start, self.now, self.deadline = plan, now, now, now + plan.timeout_s
        self.index, self.phase, self.since, self.reps_left = 0, "wait", now, None
        self.began = self.last_rep = now  # when the latest step and its latest repetition began
        self.heard = deque(maxlen=256)  # since the last cue that was used
        self.history = []  # (time, step, "move" | "hold" | "missed")
        self.outcome = None
        self.advance(now)

    @property
    def cue(self):
        if self.outcome is None:
            return Cue(self.index, self.plan.steps[self.index], self.phase, self.since, self.reps_left, self._due()[0])

    def advance(self, now, seen=()):
        """Take what was observed since the last call. Returns the Cue, or None once over."""
        for item in sorted(seen, key=lambda s: s.at):
            self._run_to(min(item.at, now))
            if self.outcome is None:
                self._take(item)
        self._run_to(now)
        return self.cue

    def stop(self, now, reason="told to stop"):
        """Final. No later step can start, whatever is observed afterwards."""
        self._run_to(now)
        self.outcome = self.outcome or reason

    def _run_to(self, now):
        while self.outcome is None:
            at, action = self._due()
            if at > now:
                break
            self.now = max(self.now, at)
            self._change(action)
        self.now = max(self.now, now)

    def _take(self, item):
        if item.at < self.start:  # it takes a moment to notice things, and this one was no answer to the plan
            return
        if item.kind in self.plan.cancel_on:
            self.outcome = "cancelled by " + item.kind.replace("_", " ")
        elif item.kind == "word":
            self.heard.extend(replace(item, text=word) for word in _tokens(item.text))
        elif item.kind != "rep":
            self.heard.append(item)
        elif self.phase == "move" and item.step == self.index and self.reps_left:
            self.reps_left, self.last_rep = self.reps_left - 1, self.now
            if not self.reps_left:
                self._change("end")

    def _find(self, kind, who):
        for i, item in enumerate(self.heard):
            if item.kind == kind and item.at > self.began and (not who or who.casefold() == item.text.casefold()):
                return i

    def _find_start(self, step):
        """Where a cued step's cue is in what was heard. Events count once the step before it began."""
        if step.when != "word":
            return self._find(step.when, step.who)
        phrase = _tokens(step.word)
        spoken = [(i, item.text) for i, item in enumerate(self.heard) if item.kind == "word"]
        for k in range(len(spoken) - len(phrase) + 1):
            if [word for _, word in spoken[k:k + len(phrase)]] == phrase:
                return spoken[k + len(phrase) - 1][0]

    def _due(self):
        """The next change that needs no further observation, as (time, action)."""
        step = self.plan.steps[self.index]
        options = []
        if self.phase == "wait":
            if step.when == "beat":
                beats = [s.at for s in self.heard if s.kind == "beat" and s.at >= self.since]
                options.append((min(beats, default=self.since + BEAT_WAIT_S), "start"))
            elif not step.cued:
                options.append((self.since, "start"))
            elif (found := self._find_start(step)) is not None:
                late = step.when == "word" and self.heard[found].at < self.since - LATE_S
                options.append((self.heard[found].at, "skip" if late else "start"))
        else:
            following = self.plan.steps[self.index + 1] if self.index + 1 < len(self.plan.steps) else None
            cued = following is not None and following.cued
            # A counted gesture is finished first. Anything open or held gives way at once.
            if cued and (self.phase == "hold" or step.reps is None) and (found := self._find_start(following)) is not None:
                options.append((self.heard[found].at, "next"))
            if self.phase == "hold":
                options.append((self.since + step.hold_s, "next"))
            else:
                if step.for_s:
                    options.append((self.since + step.for_s, "end"))
                if step.until in EVENTS and (found := self._find(step.until, step.who)) is not None:
                    options.append((self.heard[found].at, "end"))
                if step.reps:
                    options.append((self.last_rep + PATIENCE_S, "end"))
                elif not step.for_s and not step.until and not cued:
                    options.append((self.since + LASTING_S, "end"))
        return min([*options, (self.deadline, "timeout")], key=lambda option: option[0])

    def _change(self, action):
        step = self.plan.steps[self.index]
        if action == "timeout":
            self.outcome = "timeout"
        elif action == "end" and step.hold_s:
            self._enter("hold")
        elif action in ("start", "skip"):
            if step.cued:
                for _ in range(self._find_start(step) + 1):
                    self.heard.popleft()
            if action == "start":
                self._enter("move")
                self.began = self.last_rep = self.now
                self.reps_left = step.reps
            else:
                self.history.append((self.now, self.index, "missed"))
                self._following()
        else:
            self._following()

    def _enter(self, phase):
        self.phase, self.since = phase, self.now
        self.history.append((self.now, self.index, phase))

    def _following(self):
        if self.index + 1 == len(self.plan.steps):
            self.outcome = "finished"
        else:
            self.index, self.phase, self.since, self.reps_left = self.index + 1, "wait", self.now, None


class StandingRules:
    """Reactions that outlive the request, such as giggling whenever someone laughs."""

    def __init__(self):
        self.rules = {}  # rule: (lapses at, ready again at)

    def set(self, rules, now):
        """Pass Performance.rules. None changes nothing and an empty list ends them all."""
        if rules is not None:
            # Music that began just before is told only now, and it is what the rule is for.
            self.rules = {rule: (now + rule.expires_s, now - LATE_S * (rule.step.when in ONCE)) for rule in rules}

    def wait_for(self, kind, now):
        """Whether something is to be done when this happens."""
        return any(rule.step.when == kind and now < lapses for rule, (lapses, _) in self.rules.items())

    def advance(self, now, seen=()):
        """The reaction due now as a one-step Performance, or None. Old events are never replayed."""
        self.rules = {rule: times for rule, times in self.rules.items() if now < times[0]}
        for rule, (lapses, ready) in self.rules.items():
            step = rule.step
            if any(s.kind == step.when and now - LATE_S <= s.at and ready <= s.at
                   and (not step.who or step.who.casefold() == s.text.casefold()) for s in seen):
                self.rules[rule] = (lapses, now + RULE_GAP_S * (step.when not in ONCE))
                return Performance((replace(step, when="now", who=step.who if step.until in EVENTS else ""),))
