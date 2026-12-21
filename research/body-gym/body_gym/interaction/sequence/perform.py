"""Simulator-only composition of a speech decision, acoustic forecast and recorded movement."""

import json
import re
from dataclasses import astuple
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from scipy.signal import correlate

from body_gym.conversation_contract import FIELD
from loopy.motion.body_policy import empty_plan

from ..evaluate import label
from ..shape import SCALE
from .forecast import HISTORY, Projection
from .frontend import Streaming
from .laugh import Laugh
from .repertoire import archive, plan
from .score_laugh import Trigger

RETURN_STUDIES = {
    "hold-fixed",
    "hold-adaptive",
    "hold-trained",
    "hold-long",
    "hold-short",
}

ACTS = {
    "delivery-delight",
    "delivery-curiosity",
    "delivery-disappointment",
    "nod",
    "shake",
    "uncertain",
    "warm",
    "downcast",
}


def unfinished_word(obs):
    """Only consider the words already released by this turn's playback clock."""
    if not obs.get("playback_turn") or obs.get("playback_words_tail"):
        return False
    words = (obs.get("playback_words") or "").strip()
    return bool(re.fullmatch(r"""["'‘“(]*\w+(?:[-'’]\w+)*""", words))


def echo(pair):
    """Is recent microphone input a scaled, delayed copy of what Loopy just said?

    Useful for injected copies in simulation. This is not acoustic echo cancellation.
    """
    if len(pair) < 3200:
        return False
    room = pair[-3200:, 0].astype(np.float64)
    own = pair[-12800:, 1].astype(np.float64)
    power = np.dot(room, room)
    if power < 1e-6 or np.max(abs(own)) < 0.001:
        return False
    dot = correlate(own, room, mode="valid", method="fft")
    integral = np.r_[0, np.cumsum(own**2)]
    level = integral[len(room) :] - integral[: -len(room)]
    return bool(np.any(dot**2 > 0.56**2 * power * (level + 1e-8)))


@lru_cache(maxsize=6)
def models(root, detector, expanded=False):
    if expanded == "webrtc":
        from .vad_control import Table

        return Table.load(root / "gpu/forecast/webrtc.pt"), None, 1.0
    path = "gpu/expanded/small.pt" if expanded else "gpu/forecast/selected.pt"
    if expanded == "distilled":
        path = "gpu/expanded/distillation/selected.pt"
    timing = Projection.load(root / path)
    if not detector:
        return timing, None, 1.0
    folder = root / "gpu" / detector
    settings = json.loads((folder / "dev.json").read_bytes())["selected"]
    return timing, Laugh.load(folder / "selected.pt"), settings["cutoff"]


class Hearing:
    def __init__(self, root, detector=None, *, expanded=False):
        self.net, self.laugh, cut = models(root, detector, expanded)
        self.trigger = Trigger(cut)
        self.front = Streaming()
        self.pending = []
        self.past = np.empty((0, 2), np.float32)
        self.history = []
        self.rest = None
        self.last_self = -100.0
        self.last_room = -100.0
        self.room_from = -100.0
        self.last_positive = -100.0

    def append(self, x):
        self.pending.append(x)

    @torch.inference_mode()
    def update(self, now):
        if self.pending:
            pair = np.concatenate(self.pending)
            self.pending.clear()
            self.past = np.concatenate([self.past, pair])[-32000:]
            fresh = self.front.push(pair)
            if self.rest is not None:
                self.rest.receive(
                    self.history, fresh, now, len(self.front.tail), self.net
                )
            self.history.extend(fresh)
            self.history = self.history[-HISTORY:]
        if len(self.history) < 2:
            return None
        pred = (
            self.net(torch.from_numpy(np.stack(self.history))[None])[0, -1, 0]
            .sigmoid()
            .numpy()
        )
        room, own = np.sqrt(np.mean(self.past[-3200:] ** 2, axis=0)) > 0.004
        if own:
            self.last_self = now
        copied = room and echo(self.past)
        if room and not copied:
            if now - self.last_room > 0.48:
                self.room_from = now
            self.last_room = now
        prob = 0.0
        if (
            self.laugh is not None
            and now - self.last_room < 0.48
            and not own
            and not copied
        ):
            prob = self.laugh.probability(self.past[:, 0])
        if self.trigger.update(now, prob) and self.laugh is not None:
            self.last_positive = now
        return dict(
            room_now=bool(room and not copied),
            own_now=bool(own),
            echo=bool(copied),
            forecast=np.round(pred[:2, :3], 4).tolist(),
            laugh=round(prob, 5),
        )


class Performer:
    """Transforms proposals before arbitration. It never writes a motor target or reads the scene."""

    def __init__(self, root, arm):
        self.pickup = arm == "pickup"
        self.vivid = arm == "vivid"
        if self.pickup or self.vivid:
            arm = "expressive"
        self.arm = arm
        self.recheck = arm in ("repair", "revise", "expressive")
        self.reading = self.revised = None
        self.boundary = arm == "boundary"
        self.styles = None
        if arm in ("style", "focus-public"):
            from .accent import load

            self.styles = load(root.parent.parent / "variety")
        elif arm in ("shared", "context", "context40", "focus", "expressive"):
            self.styles = (None, archive(root.parent.parent / "variety"))
        self.tempo = (
            self.recheck
            or self.boundary
            or arm
            in (
                "tempo",
                "style",
                "shared",
                "context",
                "context40",
                "focus",
                "focus-public",
            )
        )
        if self.tempo:
            arm = "tempo"
        self.carry = arm in ("phrase", "reflection", "tempo")
        self.early_read = arm in ("word", "tempo")
        self.late_read = self.early_read or arm in ("late", "closed")
        self.confirm = self.late_read and arm != "late"
        self.recovery = arm in (
            "recovery",
            "resolved",
            "late",
            "settle",
            "phrase",
            "reflection",
            "closed",
            "word",
            "tempo",
        )
        self.inflection = arm in (
            "inflection",
            "webrtc",
            "inflection-pause",
            "deliberate",
        )
        self.inflection = self.inflection or self.recovery or arm in RETURN_STUDIES
        self.phrasing = self.inflection or arm in ("phrasing", "phrasing-pause")
        self.stoppable = self.phrasing or arm in (
            "stoppable",
            "clause",
            "paired",
            "paired-pause",
        )
        self.blend = arm == "mixed" or self.stoppable
        self.follow_through = arm == "gestures" or self.blend
        self.responsive = arm in ("responsive", "trim") or self.follow_through
        self.normalize = arm == "trim" or self.blend
        if not self.responsive and arm not in (
            "score",
            "express",
            "express-laugh",
            "student",
        ):
            raise ValueError(arm)
        self.truncated = None
        self.last_phrase = None
        self.recent_rms = []
        self.yielded = None
        self.oriented_turn = None
        self.hearing = Hearing(
            root,
            {"express-laugh": "laugh", "student": "student"}.get(arm),
            expanded="webrtc"
            if arm == "webrtc"
            else "distilled"
            if self.blend
            else self.follow_through,
        )
        self.bank = archive(root)
        if arm in RETURN_STUDIES:
            from .release import Clock

            self.hearing.rest = Clock.load(
                root,
                arm == "hold-adaptive",
                trained=arm == "hold-trained",
                fixed_ms={"hold-short": 240, "hold-long": 720}.get(arm, 480),
            )
        self.anchor = None
        self.axes = set()
        self.last = None
        self.started = -100.0
        self.end = -100.0
        self.when_oriented = -100.0
        self.full_orientation = -100.0
        self.last_interruption = -100.0
        self.continuations = set()
        self.kind = None
        self.counts = {}
        self.carrying = False
        self.stops = []

    def continue_phrase(self, driver):
        """Keep one accepted simulation path interruptible across punctuation.

        Only the phase-3 cancellation reference changes. The mark on the speech
        clock, gesture receipt, samples, start time and end time stay untouched.
        """
        b, t = driver.body, driver.now()
        if (
            not self.carry
            or self.kind not in ACTS
            or not self.last_phrase
            or b.speech_performance != (*self.last_phrase, 3)
            or not b.samples
            or not self.started <= t < min(self.end, self.started + 2.0)
            or self.yielded == self.last_phrase
            or self.last_interruption >= self.started
            or driver.hold
            or b.hold_until > t
            or b.precise_request is not None
            or b.active_cue is not None
            or b.pending_cue is not None
            or b.effect is not None
            or b.directive_token is not None
            or t - self.hearing.last_room < 0.32
        ):
            return
        obs = b.marked_playback.observation(t)
        phrase = obs.get("playback_phrase")
        if (
            obs.get("playback_turn") != self.last_phrase[0]
            or not phrase
            or phrase <= self.last_phrase[1]
            or obs.get("playback_previous_gesture") != self.kind
            or obs.get("playback_gesture_done")
            or obs.get("playback_words_tail")
        ):
            return
        self.last_phrase = (self.last_phrase[0], phrase)
        b.speech_performance = (*self.last_phrase, 3)
        self.carrying = True
        self.counts["continued"] = self.counts.get("continued", 0) + 1

    def on_tick(self, driver, x):
        self.hearing.append(x)
        if not self.stoppable:
            return
        self.recent_rms = (self.recent_rms + [float(np.sqrt(np.mean(x[:, 0] ** 2)))])[
            -3:
        ]
        b = driver.body
        if (
            self.last_phrase is None
            or b.speech_performance is None
            or b.speech_performance[:2] != self.last_phrase
            or self.kind not in ACTS
            or b.effect
            or b.precise_request
            or b.active_cue
            or driver.hold
            or (
                driver.now() - self.started > 0.36
                and not (self.carrying and driver.now() < self.end)
            )
            or len(self.recent_rms) < 3
            or min(self.recent_rms) <= 0.006
        ):
            return
        is_copy = echo
        if self.arm == "reflection" or self.tempo:
            from .reflection import copied

            is_copy = copied
        if is_copy(np.concatenate([self.hearing.past, *self.hearing.pending])):
            return
        # An overlapping voice may start on the exact handover tick. Cancel only
        # our own still-starting accent. Never advance to another motor sample.
        self.yielded = self.last_phrase
        if self.carrying:
            self.stops.append(round((driver.now() - 1.0) * 50) + 1)
        self.last_phrase = None
        b.clear_plan()
        b.playback_revision += 1
        self.end = driver.now()
        self.counts["early-stop"] = self.counts.get("early-stop", 0) + 1

    def interrupt(self, driver):
        # A cut revokes even an autonomous accent attached to our earlier speech.
        if self.kind in ("return", "orient"):
            driver.body.clear_plan()
        if self.responsive:
            # A pending anonymous accent also belongs to the interrupted exchange.
            driver.body.playback_revision += 1
        self.reset()
        self.last_interruption = driver.now()
        self.hearing.last_positive = -100.0
        if getattr(self.hearing, "rest", None) is not None:
            self.hearing.rest.clear()

    def reset(self):
        self.carrying = False
        self.last_phrase = None
        self.truncated = None
        self.anchor = None
        self.axes.clear()
        self.last = None
        self.kind = None
        self.end = -100.0

    def new_evidence(self, driver, obs):
        """Request an independent read of a new audible clause after a partial start.

        Only the private semantic reader gets a new text window. The scheduler,
        speech clock and actuator arbiter retain the original ownership record.
        """
        turn = obs.get("playback_turn")
        phrase = (turn, obs.get("playback_phrase"))
        t = driver.now()
        if (
            not self.phrasing
            or not turn
            or not phrase[1]
            or obs.get("playback_gesture_done")
            or not obs.get("playback_words", "").strip()
            or obs.get("playback_previous_gesture") != self.last
            or self.last not in ACTS
            or obs.get("system2_directed")
            or obs.get("playback_words_tail")
            or obs["remaining"][0] > 0.03
            or driver.hold
            or driver.body.hold_until > t
            or driver.body.precise_request is not None
            or driver.body.active_cue is not None
            or driver.body.effect is not None
            or self.yielded == phrase
            or t - self.last_interruption < 0.36
        ):
            return False
        if self.last_phrase:
            return (
                self.last_phrase[0] == turn
                and self.last_phrase != phrase
                and t - self.started < 0.4
            )
        return bool(
            self.truncated
            and self.truncated[:2] == (phrase, self.last)
            and t - self.truncated[2] < 2.0
        )

    def choice(self, driver, obs, action, event):
        b = driver.body
        t = driver.now()
        f = self.hearing.update(t)
        event["sensors"] = f
        clock = getattr(self.hearing, "rest", None)
        if clock is not None and clock.last is not None:
            event["pause"] = clock.last
        active = bool(action.get("count"))
        gesture = label(action)
        directed = (
            obs.get("system2_directed")
            or b.precise_request is not None
            or b.effect is not None
            or b.active_cue is not None
            or driver.hold
            or b.hold_until > t
        )
        if (
            self.tempo
            and not directed
            and active
            and not gesture
            and set(action) == {"count", "axes", "target", "seconds"}
            and obs.get("playback_turn")
            and 0 < obs.get("playback_turn_age", 0) < 1.44
            and not obs.get("playback_words")
            and not obs.get("playback_words_tail")
            and obs.get("playback_phrase") == 0
            and not obs.get("playback_gesture_done")
            and not obs.get("playback_previous_gesture")
            and not obs.get("system2_first_observation")
            and not obs.get("new_tracker_update")
            and "room_onset_age" not in obs
            and not getattr(b, "pending_cue", None)
            and not getattr(b, "directive_token", None)
            and f
            and f["own_now"]
            and not f["room_now"]
        ):
            # Only transcript-enabled simulator turns opt in to this check.
            # An unmarked audio plan may express the opposite of the next word.
            return empty_plan(9), "before-first-word"
        if directed or (
            active and gesture not in ACTS and action.get("celebration_phase") is None
        ):
            self.reset()
            return action, "external"
        if not f or t - self.last_interruption < 0.36:
            return (empty_plan(9), "cut") if gesture in ACTS else (action, "pass")
        p = np.asarray(f["forecast"])
        room = f["room_now"] and (p[0, 0] > 0.62 or p[0, 2] > 0.55)
        own = obs.get("playback_turn")
        phrase = (own, obs.get("playback_phrase"))
        wait = obs["remaining"][0] > 0.03
        can_settle = (
            self.arm == "settle"
            and own is not None
            and self.last_phrase is not None
            and self.last_phrase[0] == own
            and self.last_phrase != phrase
            and self.kind == obs.get("playback_previous_gesture")
            and self.kind in ("nod", "shake")
            and self.started + 0.40 <= t < self.end
            and not obs.get("playback_words_tail")
            and not obs.get("playback_gesture_done")
            and not wait
            and not active
        )
        if self.blend and self.last_phrase and self.last_phrase != phrase:
            if own == self.last_phrase[0] and t - self.started < 0.4 and not wait:
                self.truncated = (phrase, self.last, t)
            self.last_phrase = None
        recent_talk = t - self.hearing.last_self < 2.8
        new_voice = (
            self.hearing.room_from > self.when_oriented
            and t - self.hearing.room_from < 1.2
        )
        awake = not f["echo"] and t - self.hearing.last_room < 0.32
        independent = not own and not f["own_now"] and p[0, 1] < 0.6
        if self.responsive:
            new_voice = new_voice and b.listening_turn.number != self.oriented_turn
            if room and own:
                self.yielded = phrase
            if f["echo"] and action.get("listener_tone"):
                return empty_plan(9), "copy"
        if self.arm == "score":
            if (action.get("playback_gesture") and room) or (
                action.get("listener_tone") and p[0, 1] > 0.6
            ):
                return empty_plan(9), "defer"
            return action, "pass"
        if active and action.get("listener_tone"):
            if not independent or f["echo"] or t - self.last_interruption < 0.6:
                return empty_plan(9), "defer"
            if self.last in ("laugh", "warm", "downcast") and t - self.started < 3.0:
                return empty_plan(9), "acknowledged"
        blocked = room or (
            self.responsive and (self.yielded == phrase or (awake and p[0, 0] > 0.62))
        )
        if (active and action.get("playback_gesture") and blocked) or (
            active and action.get("listener_tone") and wait
        ):
            gesture = None
            action = empty_plan(9)
            active = False
            event["deferred"] = True

        def realize(act, metadata=None):
            pose = driver.w.motion.pose
            anchor = self.anchor if self.anchor is not None else np.array(astuple(pose))
            gain = float(
                np.clip(
                    0.82 + 0.25 * (p[1, 0] if act in ("laugh", "warm") else p[1, 1]),
                    0.8,
                    1.06,
                )
            )
            subtle = (
                self.tempo
                and act == "orient"
                and t - self.full_orientation < 9.0
                and not own
                and not f["own_now"]
                and p[0, 2] < 0.20
            )
            if subtle:
                event["small_orientation"] = True
            accent = None
            if (
                self.styles
                and act == "delivery-delight"
                and not event.get("revision_of")
            ):
                from .accent import movement, select

                reader, source = self.styles
                start = perf_counter()
                selected = select(
                    reader,
                    obs,
                    act,
                    action,
                    event.get("speech_style"),
                    context=self.arm in ("context", "context40", "focus", "expressive")
                    and not event.get("independent_clause"),
                    threshold=0.40
                    if self.arm in ("context40", "focus", "focus-public", "expressive")
                    else 0.80,
                    focus=self.arm == "focus-public"
                    and not event.get("independent_clause"),
                )
                event["style_ms"] = round(1000 * (perf_counter() - start), 4)
                if selected:
                    event["interpretation"] = selected
                    if selected["accent"]:
                        event["accent"] = selected["accent"]
                        accent = movement(event["accent"], source, self.bank)

            def candidate_for(variant):
                return plan(
                    self.bank,
                    act,
                    anchor,
                    driver.w.measured,
                    pose,
                    driver.w.motion.reach,
                    gain,
                    owned=self.axes if act == "return" else None,
                    responsive=self.responsive,
                    stop=self.stoppable,
                    template=action,
                    preflight=not self.stoppable
                    or variant is not None
                    or (
                        self.vivid
                        and act
                        in (
                            "nod",
                            "shake",
                            "delivery-curiosity",
                            "delivery-delight",
                            "delivery-disappointment",
                        )
                    ),
                    crossing=self.phrasing,
                    inflection=self.inflection,
                    recovery=self.recovery,
                    subtle=subtle,
                    early_lift=self.tempo,
                    accent=variant,
                    vivid=self.vivid,
                    style=event.get("accent"),
                )

            candidate, scale = candidate_for(accent)
            if accent is not None and candidate is None:
                event["withheld_accent"] = event.pop("accent")
                candidate, scale = candidate_for(None)
            event["amplitude"] = scale
            if candidate is None:
                return empty_plan(9), "unavailable"
            event["origin"] = anchor.tolist()
            if metadata:
                candidate.update(metadata)
            return candidate, act

        if (
            not wait
            and not active
            and independent
            and awake
            and t - self.hearing.last_positive <= 0.36
            and t - self.started > 0.5
        ):
            if "warm" not in b.listening_turn.acknowledged and self.last not in (
                "laugh",
                "warm",
                "downcast",
            ):
                return realize("laugh", dict(listener_tone="warm"))
        if (
            not wait
            and not active
            and recent_talk
            and new_voice
            and room
            and t - self.when_oriented > 2.4
        ):
            # A small orientation is compatible with a non-amused answer as well.
            return realize("orient")
        if gesture in ACTS:
            repair = False
            if self.recheck and event.get("recheck") and not blocked:
                from .correction import OPPOSITE, eligible

                repair = (
                    eligible(self, driver, obs)
                    and action.get("playback_turn") == own
                    and action.get("playback_phrase") == phrase[1]
                    and gesture == OPPOSITE[self.kind]
                )
            if wait and not repair:
                return empty_plan(9), "busy"
            if (
                (
                    self.tempo
                    or self.arm
                    in (
                        "deliberate",
                        "resolved",
                        "late",
                        "settle",
                        "phrase",
                        "reflection",
                        "closed",
                        "word",
                    )
                )
                and not repair
                and not (event.get("pickup") and gesture == "delivery-delight")
                and not (self.late_read and event.get("late_read"))
                and action.get("playback_gesture")
                and unfinished_word(obs)
            ):
                # No pending action. A later prefix or a cut gets a fresh decision.
                return empty_plan(9), "unfinished-word"
            metadata = {
                k: action[k]
                for k in (
                    "listener_tone",
                    "playback_turn",
                    "playback_phrase",
                    "playback_gesture",
                )
                if k in action
            }
            if action.get("playback_gesture") and obs.get("playback_previous_gesture"):
                # Do not start another full performance based on the fallback
                # clause classifier. Allow the current thought to develop.
                previous = obs.get("playback_previous_gesture")
                if repair:
                    event["revision_of"] = previous
                    return realize(gesture, metadata)
                if (
                    self.truncated
                    and self.truncated[:2] == (phrase, gesture)
                    and t - self.truncated[2] < 2.0
                    and not blocked
                    and (not self.phrasing or event.get("independent_clause"))
                ):
                    # A *new*, independently classified clause agrees with an
                    # accent that barely began. Replan from the current pose.
                    event["reconfirmed"] = True
                    return realize(gesture, metadata)
                if self.phrasing and self.truncated and self.truncated[0] == phrase:
                    return empty_plan(9), "changed-clause"
                if previous == "delivery-curiosity" and gesture == "delivery-delight":
                    metadata["playback_gesture"] = previous
                    return realize("curiosity-follow", metadata)
                return empty_plan(9), "same-turn"
            if self.blend and not self.stoppable and gesture == "uncertain" and active:
                anchor = (
                    self.anchor
                    if self.anchor is not None
                    else np.array(astuple(driver.w.motion.pose))
                )
                event["origin"] = anchor.tolist()
                event["reused"] = True
                return action, "uncertain"
            return realize(gesture, metadata)
        if active:
            return action, "pass"
        if (
            can_settle
            and not blocked
            and not awake
            and self.anchor is not None
            and self.axes
        ):
            # The former speech gesture no longer owns this clause. Reuse only
            # the initial posture, without reserving the new semantic cue.
            delta = (np.asarray(astuple(driver.w.motion.pose)) - self.anchor) / SCALE
            if np.max(abs(delta[list(self.axes)])) > 0.06:
                event.update(release_check=True, clause_release=True)
                return realize("return")
        key = (own, obs.get("playback_phrase"))
        if (
            not wait
            and own
            and self.last == "delivery-delight"
            and key not in self.continuations
            and obs.get("playback_previous_gesture")
            in ("delivery-delight", "delivery-pleased")
            and obs.get("playback_phrase", 0) > 0
            and obs.get("playback_phrase_age", 0) > 0.32
            and t - self.started > 2.0
            and not blocked
            and p[0, 1] > 0.60
        ):
            return realize(
                "emphasis",
                dict(
                    playback_turn=own,
                    playback_phrase=key[1],
                    playback_gesture="delivery-pleased",
                ),
            )
        if not wait and self.anchor is not None and not own and t > self.end + 0.36:
            if self.kind != "return" and self.axes and t - self.last_interruption > 0.6:
                distance = np.max(
                    abs(
                        (np.asarray(astuple(driver.w.motion.pose)) - self.anchor)
                        / SCALE
                    )[list(self.axes)]
                )
                release = not awake or t > self.end + 1.0
                if self.follow_through and self.kind == "orient":
                    # Stay attentive until the other voice pauses. A listener
                    # gesture may take this posture over without first resetting.
                    release = t - self.hearing.last_room > 0.48
                    if clock is not None:
                        release = not awake and clock.ready(t, self.hearing.last_room)
                        event["release_check"] = release
                if distance > 0.06 and release:
                    return realize("return")
                if distance <= 0.06:
                    self.reset()
        return action, "defer" if event.get("deferred") else "continue"

    def before(self, driver, obs, action, event):
        start = perf_counter()
        result, choice = self.choice(driver, obs, action, event)
        self.counts[choice] = self.counts.get(choice, 0) + 1
        event["decision"] = choice
        event["extra_ms"] = round(1000 * (perf_counter() - start), 3)
        if result is not action:
            event["proposed"] = action
            event["action"] = result
        return result

    def handover(self, driver, obs, event, action):
        """Only use samples already heard while the current proposal was in flight."""
        if event.get("pickup") and action.get("playback_gesture") in (
            "delivery-delight",
            "delivery-pleased",
        ):
            from .pickup import current

            if not current(
                driver, obs, driver.body.marked_playback.observation(driver.now())
            ):
                event.update(
                    decision="expired-opening", prepared=action, action=empty_plan(9)
                )
                return event["action"]
            event["early_positive"] = True
        if event.get("revision_of") and action.get("playback_gesture"):
            from .correction import eligible, same_evidence

            heard = driver.body.marked_playback.observation(driver.now())
            if not eligible(self, driver, heard) or not same_evidence(obs, heard):
                event.update(
                    decision="stale-change", prepared=action, action=empty_plan(9)
                )
                return event["action"]
            if self.arm in ("revise", "expressive"):
                from .correction import refresh

                # Only return yaw when it belongs to the active speech motion.
                active = np.asarray(FIELD)[
                    np.any(np.asarray(driver.body.plan["axes"]), axis=0)
                ]
                updated = refresh(
                    action, event["origin"], driver.w.motion.pose, self.kind, active
                )
                event["prepared"] = action
                if updated is None:
                    event.update(decision="revision-unavailable", action=empty_plan(9))
                    return event["action"]
                action = event["action"] = updated
        if self.confirm and event.get("late_read") and action.get("playback_gesture"):
            from .brief import closed

            heard = driver.body.marked_playback.observation(driver.now())
            if not closed(obs, heard):
                self.counts["unconfirmed"] = self.counts.get("unconfirmed", 0) + 1
                event.update(
                    decision="unconfirmed", prepared=action, action=empty_plan(9)
                )
                return event["action"]
        if (
            not self.follow_through
            or not (action.get("playback_gesture") or event.get("release_check"))
            or "origin" not in event
            or driver.hold
            or driver.now() - self.last_interruption < 0.36
        ):
            return action
        h = self.hearing
        if len(h.pending) < 3:
            return action
        recent = np.concatenate(h.pending)
        rms = np.sqrt(np.mean(recent[:, 0].reshape(-1, 320) ** 2, axis=1))
        if np.sum(rms > 0.006) < 3 or echo(np.concatenate((h.past, recent))):
            return action
        self.yielded = (obs.get("playback_turn"), obs.get("playback_phrase"))
        self.counts["in-flight-yield"] = self.counts.get("in-flight-yield", 0) + 1
        event.update(decision="in-flight-yield", prepared=action, action=empty_plan(9))
        return event["action"]

    def accepted(self, driver, event):
        if "origin" not in event:
            return
        self.kind = event["decision"]
        self.carrying = False
        action = event["action"]
        if event.get("revision_of"):
            self.revised = action["playback_turn"]
        self.truncated = None
        self.last_phrase = (
            (action["playback_turn"], action["playback_phrase"])
            if "playback_turn" in action
            else None
        )
        self.anchor = np.asarray(event["origin"])
        self.started = driver.now()
        self.end = self.started + event["duration"] / 50
        self.axes.update(
            np.asarray(FIELD)[
                np.any(np.array(event["action"]["axes"]), axis=0)
            ].tolist()
        )
        if self.kind == "orient":
            self.when_oriented = self.started
            if not event.get("small_orientation"):
                self.full_orientation = self.started
            self.oriented_turn = driver.body.listening_turn.number
        if self.kind == "emphasis":
            self.continuations.add(
                (event["action"]["playback_turn"], event["action"]["playback_phrase"])
            )
        if self.kind != "return":
            self.last = self.kind

    def idle(self, driver):
        if self.kind == "return" and driver.now() >= self.end:
            self.reset()

    def summary(self):
        if self.stops:
            return dict(decisions=self.counts, carried_stops=self.stops)
        return dict(decisions=self.counts)
