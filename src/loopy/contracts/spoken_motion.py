"""Closed grammar shared by the two speech adapters for explicit single moves."""
import re

_COUNTS = dict(zip("one two three four five six seven eight".split(), range(1, 9), strict=True))
_COUNTS.update(once=1, twice=2, thrice=3)
_PACE = {"quick": "fast", "quickly": "fast", "fast": "fast", "slow": "slow", "slowly": "slow"}
_SIZE = {"small": "small", "little": "small", "big": "large", "large": "large", "maximum": "maximum"}
_OPPOSITE = {"look_left": "look_right", "look_right": "look_left", "tilt_left": "tilt_right",
             "tilt_right": "tilt_left", "look_up": "look_down", "look_down": "look_up"}


def revise_movement(text: str, previous: dict) -> dict | None:
    """Edit one recent, admitted motion. No dialogue or model text is executable."""
    if previous.get('movement') is None or len(text) > 160:
        return None
    words = re.sub(r"[, —–]+", " ", text.strip().lower().rstrip(".!? ")).strip()
    words = re.sub(r"^(?:(?:loopy|please|now|actually|this time|ok(?:ay)?|(?:can|could|would) you) )+", "", words)
    if previous['movement'] in ('look_left', 'look_right'):
        further = re.fullmatch(
            r"(?:yes |no (?=turn |go |look |all the way))?(?:(?:(?:turn|go|look) )?(?:(a (?:little(?: bit)?|bit) )?"
            r"(?:more|further|farther)|all the way)|keep turning)( and (?:hold(?: it)?(?: there)?|stay there))?"
            r"(?: please)?", words)
        if further:
            size = "maximum" if "all the way" in words else "small" if further[1] else "normal"
            args = dict(previous, endpoint="hold", cycles=1, size=size)
            if further[2]:
                args['hold_across_interruptions'] = True
            direction = previous['movement'].removeprefix("look_")
            args["instruction"] = f"Turn {direction} again, size {size}, and hold."
            return args
    if words.endswith((" and", " but")):
        return None
    match = re.fullmatch(
        r"(?:(?:do (?:it|that)|try (?:it|that)|make (?:it|that)) )?"
        r"(?:(again|once more|one more time|the same)\b(?: but)? ?)?"
        r"(?:(?:to )?(the other (?:side|way)|opposite direction)\b(?: and)? ?)?"
        r"(?:(once|twice|thrice|(?:one|two|three|four|five|six|seven|eight|[1-8]) times?)\b ?)?"
        r"(?:(?:a (?:little|bit) |much |even )?(bigger|larger|smaller)\b(?: and)? ?)?"
        r"(?:(?:very |a (?:little|bit) |much |even )?(faster|slower|quickly|slowly|fast|slow))?"
        r"(?: this time| instead| please)?", words)
    if not match or not any(match.groups()):
        return None
    again, reverse, count, size, speed = match.groups()
    if not any((reverse, count, size, speed)):
        return dict(previous) if again else None
    args = dict(previous)
    if reverse:
        if args['movement'] not in _OPPOSITE:
            return None
        args['movement'] = _OPPOSITE[args['movement']]
    if count:
        token = count.split()[0]
        args['cycles'] = int(token) if token.isdigit() else _COUNTS[token]
        if (args['movement'].startswith('look_') and args['cycles'] > 1 and previous['cycles'] == 1
                and not args.get('hold_across_interruptions')):
            args['endpoint'] = 'return'
    if size:
        levels = ('small', 'normal', 'large', 'maximum')
        index = levels.index(args.get('size', 'normal')) + (-1 if size == 'smaller' else 1)
        args['size'] = levels[min(3, max(0, index))]
    if speed:
        args['speed'] = 'slow' if speed.startswith('slow') else 'fast'
    # A fresh description keeps the accent reservation and movement journal in
    # sync with the slots, including an opposite direction or a new count.
    action = args['movement'].replace('_', ' ')
    args['instruction'] = (f"{action.capitalize()} {args['cycles']} times, "
                           f"size {args['size']}, speed {args['speed']}, {args['endpoint']}.")
    return args


def spoken_movement(text: str) -> dict | None:
    """Convert a complete, single imperative to the same slots used by Play."""
    if not text or len(text) > 256:
        return None
    command = " ".join(text.lower().split()).rstrip(".!? ")
    command = re.sub(r"^(?:hey )?loopy[, ]+", "", command)
    command = re.sub(r"^(?:now[, ]+)?(?:please )?(?:(?:can|could|would) you )?(?:please )?", "", command)
    # One new action following cancellation of object pursuit. The new
    # primary motion displaces ER through the same writer as every other move.
    command = re.sub(r"^stop (?:looking for|following) it[.!,:; ]+(?=nod )", "", command)
    # Live ASR often separates a trailing adverb into its own sentence.
    words = re.sub(r"[.!] +(?=(?:very )?(?:quickly|slowly|fast)$)", " ", command)
    words = re.sub(r"[, ]+", " ", words).strip().removesuffix(" please")
    words = re.sub(r"\bnod(?: your head)? up and down\b", "nod", words)
    words = re.sub(r"^(nod|shake)(?: your head)? (?:yes|no)\b", r"\1", words)
    words = re.sub(r" (quickly|slowly|fast|slow) (once|twice|thrice|\w+ times?)$", r" \2 \1", words)
    words = re.sub(r"^(turn|look|tilt)(?: your head)? (?:just )?(?:a little|a bit|slightly) (?:to )?(?:the |your )?(left|right|up|down)$",
                   r"\1 \2 a little", words)
    words = re.sub(r"^(?:give (?:me|us) |do )?an? (?=(?:(?:little|big|small|large|quick|slow|fast) )*(?:wiggle|nod|shake)\b)",
                   "one ", words)
    words = re.sub(r"^wiggle your (?:body|head)(?= |$)", "wiggle", words)
    explicit_return = re.search(r" and (?:come |turn |look |go )?back(?: to (?:the )?cent(?:er|re))?$", words)
    if explicit_return:
        words = words[:explicit_return.start()]
    hold = re.search(r" and (hold(?: it)?(?: there)?|stay there|keep it there)$", words)
    if hold:
        if explicit_return:
            return None
        words = words[:hold.start()]
    small = re.search(r" (?:a little|a bit|slightly)$", words)
    if small:
        words = words[:small.start()]
    limit = re.fullmatch(r"((?:look|turn)(?: your head)?) all the way (?:to )?(?:your |the )?(left|right)", words)
    if limit:
        words = f"{limit[1]} {limit[2]}"
    action = re.fullmatch(
        r"(?:(quickly|slowly|fast) )?(nod|shake|wiggle|turn|look|tilt)(?: your head)?"
        r"(?: (?:to )?(?:your |the )?(left|right|up|down))?"
        r"(?: (once|twice|thrice|(?:one|two|three|four|five|six|seven|eight|[1-8]) times?))?"
        r"(?: (?:very )?(quickly|slowly|fast|slow))?", words)
    # Both "two small quick nods" and "two quick small nods" are natural.
    words = re.sub(r"\b(small|little|big|large|maximum) (quick|slow|fast)\b", r"\2 \1", words)
    request = re.fullmatch(
        r"(?:give me |do )?(one|two|three|four|five|six|seven|eight|[1-8]) "
        r"(?:(quick|slow|fast) )?(?:(small|little|big|large|maximum) )?(nod|shake|wiggle)s?", words)
    if action:
        pace, verb, direction, count, trailing = action.groups()
        if pace and trailing or small and limit:
            return None
        pace, size = pace or trailing, "maximum" if limit else "small" if small else None
        if verb in ("nod", "shake", "wiggle"):
            if direction or hold:
                return None
            movement = verb
        else:
            if not direction or (verb == "tilt" and direction not in ("left", "right")):
                return None
            movement = ("tilt_" if verb == "tilt" else "look_") + direction
    elif request and not hold and not small:
        count, pace, size, movement = request.groups()
    else:
        return None
    token = (count or "once").split()[0]
    cycles = int(token) if token.isdigit() else _COUNTS[token]
    # "Turn left" changes the viewing direction. A glance back to the
    # starting pose is appropriate for repeated beats or an explicit return.
    heading = movement.startswith("look_") and cycles == 1 and not explicit_return
    return dict(instruction=command.capitalize() + ".", purpose="request", movement=movement,
                cycles=cycles,
                speed=_PACE.get(pace, "normal"), size=_SIZE.get(size, "normal"),
                endpoint="hold" if hold or heading else "return",
                **({"hold_across_interruptions": True} if hold and heading else {}))
