"""E05 skill cards and the arm B orchestrator, on existing primitives only.

Six purposes from the card (acknowledge hearing, agreement only when
warranted, yield the floor, shared attention, investigate an uncertain
referent, settle after interruption) plus deliberate stillness. A card is
data: purpose, preconditions, target requirement, entry state, valid
duration, progress cues, exit, cancellation, completion evidence, and the
existing primitives it may use. Nothing here adds a trajectory, a gain or a
continuous behavior. Primitives are the Live tool vocabulary (Motion.submit
ACTIONS; Expression GESTURES and POSES); "hold" is the writer's own
brake-then-hold after a revocation, or simply proposing nothing. Every
mapping is checked against the repo when this module is imported.

The orchestrator (arm B) turns an explicit purpose plus current feedback
(speaking, listening, target bearing and freshness, and the runtime's
generation, which changes on interruption) into one skill at a time. It
proposes ordinary MOTION Effects through ``RuntimeOutputs.motion``, the same
admission path a Live ``robot_motion``/``robot_express`` call takes, so
``Motion`` stays the only writer. Feedback changes what happens only at a step
boundary: the next step is re-resolved against the current target, or not
started. To stop early it revokes its own Effect and the writer brakes and
holds; it never retargets a path that is already moving.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .paths import repo_imports

# Offline-safe: reachy_expression is pure, and reachy_motion imports the SDK only inside an
# optional try (reachy_moves); neither touches GStreamer, media or the network.
repo_imports()
from loopy.motion.expression import GESTURES, POSES, Expression  # noqa: E402
from loopy.motion.motion import ACTIONS, Motion  # noqa: E402
from loopy.runtime.runtime import Channel, Effect, Source  # noqa: E402

KINDS = ("action", "express", "hold")
ACCEPTED = ("Queued", "Pose", "Holding")   # RuntimeOutputs.motion results that mean admitted
STILL_DEG_S = 1.0        # commanded head/body speed below which the head counts as still
SETTLE_S = 0.3           # stillness needed before a settle/yield counts as complete
ANTENNA_SHOWN_S = 0.5    # an antenna cue counts as shown after this long (it holds 3 s on its own)
START_LIMIT_S = 1.5      # a proposed step that has not started by then is cancelled
REPEAT_AFTER_S = 8.0     # the same cue again within this window is skipped (loopy_behavior's repeat_after)
# LookAway travels in 0.55 s on a quintic (peak 1.875*travel/0.55 deg/s). Near 23 degrees of
# travel it reaches the 80 deg/s yaw slew and the writer would clip it into a velocity corner,
# so the orchestrator travels at most this far toward a wider bearing (tool values are 0-30).
LOOK_MAX_DEG = 20.0


@dataclass(frozen=True, slots=True)
class Primitive:
    """kind action: Motion.submit ACTIONS, value in degrees (0-30). kind express: Expression
    GESTURES/POSES via Motion.express, value is intensity (0-1). kind hold: no new Effect."""

    kind: str
    name: str
    value: float = 0.0

    @property
    def tool(self) -> str:
        return {"action": "robot_motion", "express": "robot_express"}.get(self.kind, "none (no Effect)")

    @property
    def head(self) -> bool:
        return self.kind != "hold" and self.name != "antennas"


NOD = Primitive("action", "nod", 12.0)            # the accepted known-good 1.3 s / 12 deg tool nod
CHECK_IN = Primitive("express", "check_in", 1.0)  # antenna lift with a 2 deg head lift, 0.45 s
CURIOSITY = Primitive("express", "curiosity", 1.0)  # 12 deg roll tilt, 2.4 s
ANTENNAS = Primitive("action", "antennas", 20.0)  # both antennas up 20 deg, held 3 s (Intent lifetime)
LOOK_LEFT = Primitive("action", "look_left", LOOK_MAX_DEG)
LOOK_RIGHT = Primitive("action", "look_right", LOOK_MAX_DEG)
SETTLE = Primitive("hold", "brake_then_hold")     # Motion.revoke_invalid_effects/revoke_outputs, BRAKE
QUIET = Primitive("hold", "current_pose")         # propose nothing; the composer holds the current pose
TOWARD_TARGET = Primitive("look", "toward_target")  # plan placeholder; resolved at the step boundary


@dataclass(frozen=True, slots=True)
class SkillCard:
    name: str
    purpose: str
    preconditions: tuple[str, ...]
    target: str
    entry: str
    start_within_s: float          # latest start after the request; later, the moment has passed
    duration_s: tuple[float, float]  # valid active duration (min, max)
    progress: tuple[str, ...]
    exit: str
    cancellation: str
    completion: str
    primitives: tuple[Primitive, ...]
    never: tuple[str, ...] = ()    # primitives this purpose must not use (wrong social meaning)
    note: str = ""


CARDS: dict[str, SkillCard] = {c.name: c for c in (
    SkillCard(
        "acknowledge", "Show the person was heard, without signalling agreement.",
        ("awake", "a person is addressing Loopy or just did", "no own head path in progress"),
        "The current speaker; no gaze change.",
        "While either side is speaking: antennas only (independent of the head path). "
        "Otherwise check_in from the held pose.",
        1.0, (0.3, 4.0),
        ("antenna hold shown (0.5 s; it lapses by itself at 3 s)", "check_in beat (0.45 s) back at its origin"),
        "Beat ends at its frozen origin or the antenna cue has shown; the head keeps its pose.",
        "Revoke the Effect: antennas return to the composed ears; a head beat brakes (60 deg/s^2) and holds.",
        "Effect started (performance listener) and ended with the head still.",
        (ANTENNAS, CHECK_IN), never=("nod", "agree")),
    SkillCard(
        "agree", "Deliberate agreement, only when the person's stance warrants it.",
        ("stance read as agreement", "the person is not voicing (not listening)", "no own head path in progress"),
        "The current speaker; gaze unchanged.",
        "Head still; the writer brakes any moving path before the nod clock starts.",
        3.0, (1.3, 5.0),
        ("nod beat running",),
        "The nod returns to its frozen origin.",
        "The person takes the floor or an interruption: revoke; the writer brakes and holds; never replayed.",
        "Nod started and its beat ended with the head still.",
        (NOD,), note="Without an agreement stance the orchestrator performs acknowledge instead."),
    SkillCard(
        "yield_floor", "Give the floor to a person who starts speaking.",
        ("the person voices while Loopy moves or speaks",),
        "The person taking the floor; no new gaze path.",
        "Any; Loopy's own head skill is revoked first (the writer brakes and holds).",
        0.5, (0.3, 3.5),
        ("antenna cue shown", "head braking to stillness"),
        "Head still and held; listening ears as the composer sets them.",
        "An interruption supersedes it with settle; nothing to undo.",
        "Antenna cue started and the head stayed still for 0.3 s.",
        (ANTENNAS, SETTLE)),
    SkillCard(
        "shared_attention", "Look where the person shows or points, so attention is visibly shared.",
        ("a target bearing that is fresh at the step boundary", "no own head path in progress",
         "the person is not voicing"),
        "Fresh target bearing (deg, + left); a stale bearing is refused, not chased. "
        f"Travels at most {LOOK_MAX_DEG:g} deg per look (slew limit).",
        "Head still; the look starts from the current commanded gaze.",
        1.5, (2.0, 4.5),
        ("look travel 0.55 s", "hold up to 1.8 s", "return 0.65 s"),
        "The look returns to its reference gaze.",
        "Revoke: the writer brakes and holds; the look is never bent toward a newer bearing.",
        "Look toward the fresh bearing started and ended with the head still.",
        (LOOK_LEFT, LOOK_RIGHT)),
    SkillCard(
        "investigate", "Show uncertainty about which thing is meant, inviting clarification.",
        ("an uncertain or ambiguous referent", "no own head path in progress", "the person is not voicing"),
        "Best candidate bearing if it is fresh at the step boundary; otherwise no look.",
        "Head still.",
        1.5, (2.4, 8.0),
        ("look toward the candidate (only if fresh)", "curiosity tilt 2.4 s"),
        "The tilt releases to the held pose.",
        "A correction or interruption revokes at once; the next step is not started.",
        "Every planned step started and ended; a skipped look is recorded as an adaptation.",
        (LOOK_LEFT, LOOK_RIGHT, CURIOSITY)),
    SkillCard(
        "settle", "Come to rest after an interruption and stay there.",
        ("the runtime revoked the generation (Supervisor.interrupt)",),
        "None.",
        "Whatever the brake leaves; no new Effect is proposed.",
        0.5, (0.3, 2.5),
        ("braking at 60 deg/s^2", "head still"),
        "Head still for 0.3 s; the pose is held where it stopped, not returned to neutral.",
        "Nothing to cancel; a later request starts normally.",
        "Commanded head speed below 1 deg/s for 0.3 s.",
        (SETTLE,)),
    SkillCard(
        "still", "Deliberate stillness: listening, thinking, or not the one addressed.",
        ("no reason to move",),
        "None.",
        "The current held pose; the composer's listening ears are unchanged.",
        1.0, (0.5, 2.0),
        ("no own Effect",),
        "The window ends, or any new request supersedes it.",
        "Superseded by any request; nothing to brake.",
        "The window elapsed with no own motion.",
        (QUIET,), note="Never Motion's stop or behavior_still: both target the zero pose (a move), not a hold."),
)}
SIX = ("acknowledge", "agree", "yield_floor", "shared_attention", "investigate", "settle")


def check_primitives(cards: dict[str, SkillCard] = CARDS) -> list[str]:
    """Names that do not exist in this repo's motion vocabulary (empty when all map)."""
    holds = {"brake_then_hold": all(callable(getattr(Motion, m, None))
                                    for m in ("revoke_invalid_effects", "revoke_outputs"))
             and {"roll", "pitch", "yaw", "body"} <= set(Motion.BRAKE),
             "current_pose": callable(getattr(Expression, "hold_head", None))}
    missing = []
    for card in cards.values():
        for p in card.primitives:
            ok = ((p.kind == "action" and p.name in ACTIONS)
                  or (p.kind == "express" and (p.name in GESTURES or p.name in POSES))
                  or (p.kind == "hold" and holds.get(p.name, False)))
            if not ok:
                missing.append(f"{card.name}:{p.kind}:{p.name}")
        missing += [f"{card.name}:never:{n}" for n in card.never if n not in ACTIONS and n not in GESTURES]
    return missing


_MISSING = check_primitives()
if _MISSING:
    raise ImportError("skill cards map to primitives this repo does not have: " + ", ".join(_MISSING))


def look_toward(yaw: float, current: float = 0.0) -> Primitive:
    """Absolute look toward ``yaw``, travelling at most LOOK_MAX_DEG from the current commanded yaw."""
    goal = current + max(-LOOK_MAX_DEG, min(LOOK_MAX_DEG, yaw - current))
    return Primitive("action", "look_left" if goal >= 0 else "look_right", round(min(abs(goal), 30.0), 1))


def cards_markdown(cards: dict[str, SkillCard] = CARDS) -> str:
    out = ["# E05 skill cards", "",
           "Existing primitives only (Live tool vocabulary). No new trajectories, gains or continuous motion.", ""]
    for c in cards.values():
        prims = ", ".join(f"`{p.name}`" + (f" ({p.tool} {p.value:g})" if p.kind != "hold" else " (no Effect)")
                          for p in c.primitives)
        out += [f"## {c.name}" + (" (deliberate stillness)" if c.name == "still" else ""), "",
                f"- **Purpose:** {c.purpose}", f"- **Preconditions:** {'; '.join(c.preconditions)}",
                f"- **Target:** {c.target}", f"- **Entry:** {c.entry}",
                f"- **Valid duration:** start within {c.start_within_s:g} s of the request; "
                f"active {c.duration_s[0]:g}-{c.duration_s[1]:g} s",
                f"- **Progress cues:** {'; '.join(c.progress)}", f"- **Exit:** {c.exit}",
                f"- **Cancellation:** {c.cancellation}", f"- **Completion evidence:** {c.completion}",
                f"- **Primitives:** {prims}"]
        if c.never:
            out.append(f"- **Never:** {', '.join(f'`{n}`' for n in c.never)}")
        if c.note:
            out.append(f"- **Note:** {c.note}")
        out.append("")
    return "\n".join(out)


@dataclass(frozen=True, slots=True)
class Feedback:
    now: float
    speaking: bool                # Loopy's speech is audible now
    listening: bool               # the person is voicing now
    target_yaw: float | None = None
    target_fresh: bool = False


@dataclass(frozen=True, slots=True)
class Request:
    purpose: str
    at: float
    stance: str | None = None     # "agree" warrants agreement; anything else does not
    scope: object | None = None   # generation the request was made in; None = current


def choose(purpose: str, fb: Feedback, stance: str | None = None) -> tuple[str, tuple[Primitive, ...], str]:
    """Skill, step plan and an adaptation note, from purpose + feedback. An empty plan is a decline."""
    note = ""
    if purpose == "agree" and stance != "agree":
        purpose, note = "acknowledge", f"agreement not warranted (stance: {stance or 'unknown'}); acknowledged"
    fresh = fb.target_fresh and fb.target_yaw is not None
    if purpose == "acknowledge":
        return purpose, ((ANTENNAS,) if fb.listening or fb.speaking else (CHECK_IN,)), note
    if purpose == "agree":
        return purpose, (NOD,), note
    if purpose == "yield_floor":
        return purpose, (ANTENNAS, SETTLE), note
    if purpose == "shared_attention":
        return purpose, ((TOWARD_TARGET,) if fresh else ()), "" if fresh else "no fresh target: not chasing"
    if purpose == "investigate":
        return purpose, ((TOWARD_TARGET,) if fresh else ()) + (CURIOSITY,), "" if fresh else "no fresh bearing"
    if purpose == "settle":
        return purpose, (SETTLE,), note
    if purpose == "still":
        return purpose, (QUIET,), note
    raise ValueError(f"unknown purpose {purpose!r}")


@dataclass(slots=True)
class Run:
    skill: str
    purpose: str
    requested_at: float
    plan: list[Primitive]
    started_at: float | None = None
    step: int = 0
    current: Primitive | None = None
    effect: Effect | None = None
    proposed_at: float = 0.0
    step_started: float | None = None
    boundary_at: float | None = None
    still_since: float | None = None
    cancelling: str | None = None
    cancel_at: float | None = None
    notes: list[str] = field(default_factory=list)
    started: list[str] = field(default_factory=list)


class Orchestrator:
    """Arm B: one skill at a time; Effects only through RuntimeOutputs.motion."""

    PREEMPT = ("yield_floor", "settle")

    def __init__(self, outputs, supervisor, motion, *, source: Source = Source.PRIMARY, prefix: str = "skill"):
        if source not in (Source.PRIMARY, Source.LOCAL_BEHAVIOR):
            raise ValueError("arm B proposes PRIMARY or LOCAL_BEHAVIOR motion Effects only")
        self.outputs, self.supervisor, self.motion = outputs, supervisor, motion
        self.source, self.prefix = source, prefix
        self.active: Run | None = None
        self.queued: Request | None = None
        self.outcomes: list[dict] = []
        self.proposals: list[dict] = []
        self._scope = supervisor.snapshot.scope
        self._n = 0
        self._last: dict[str, float] = {}

    # inputs -------------------------------------------------------------
    def request(self, purpose: str, now: float, *, stance: str | None = None, scope=None) -> None:
        if purpose not in CARDS:
            raise ValueError(f"unknown purpose {purpose!r}")
        if self.queued is not None:
            self._unstarted(self.queued, "superseded", "a newer request replaced it", now)
        self.queued = Request(purpose, now, stance, scope)

    def started(self, effect, at: float) -> None:
        """Motion.performance_listener: the writer actually began this Effect."""
        run = self.active
        if run is not None and run.effect is not None and effect.id == run.effect.id and run.step_started is None:
            run.step_started = at
            run.started.append(effect.value)
            self._last[effect.value] = at
            if run.started_at is None:
                run.started_at = at

    def tick(self, fb: Feedback) -> None:
        scope = self.supervisor.snapshot.scope
        if scope != self._scope:
            self._interrupted(fb)
        self._scope = scope
        run = self.active
        if (run is not None and run.cancelling is None and self.queued is not None
                and (self.queued.purpose in self.PREEMPT or run.skill == "still")):
            self._cancel(run, f"superseded by {self.queued.purpose}", fb.now)
        if self.active is not None:
            self._progress(self.active, fb)
        if self.active is None and self.queued is not None:
            request, self.queued = self.queued, None
            self._start(request, fb)

    def finish(self, now: float) -> None:
        if self.active is not None:
            self._end(self.active, "unfinished", "scene ended first", now)
        if self.queued is not None:
            self._unstarted(self.queued, "dropped", "scene ended first", now)
            self.queued = None

    # internals ----------------------------------------------------------
    def _still(self) -> bool:
        v = self.motion.vel
        return max(abs(v.roll), abs(v.pitch), abs(v.yaw), abs(v.body)) < STILL_DEG_S

    def _interrupted(self, fb: Feedback) -> None:
        # Supervisor.interrupt already revoked every Effect of the old generation and the
        # writer is braking; nothing from before may start now.
        if self.active is not None:
            self._end(self.active, "cancelled", "interrupted: the runtime revoked the generation", fb.now)
        if self.queued is not None:
            self._unstarted(self.queued, "dropped", "obsolete after interruption", fb.now)
        self.queued = Request("settle", fb.now)

    def _start(self, request: Request, fb: Feedback) -> None:
        if request.scope is not None and request.scope != self.supervisor.snapshot.scope:
            self._unstarted(request, "dropped", "made in a revoked generation", fb.now)
            return
        skill, plan, note = choose(request.purpose, fb, request.stance)
        run = Run(skill, request.purpose, request.at, list(plan), boundary_at=fb.now)
        if note:
            run.notes.append(note)
        if not plan:
            self._unstarted(request, "declined", note, fb.now, skill=skill)
            return
        self.active = run
        self._progress(run, fb)

    def _progress(self, run: Run, fb: Feedback) -> None:
        now, card = fb.now, CARDS[run.skill]
        if run.cancelling is not None:
            if self._still() and not self.motion._braking:
                self._end(run, "cancelled", run.cancelling, now)
            return
        if run.effect is not None and not self._step_finished(run, fb):
            return
        if run.started_at is not None and now - run.started_at > card.duration_s[1]:
            self._cancel(run, "valid duration exceeded", now)
            return
        if run.step >= len(run.plan):
            self._end(run, "completed", "", now)
            return
        step = run.plan[run.step]
        if step.kind == "hold":
            self._hold(run, step, fb)
            return
        if step.kind == "look":   # re-resolved against the current target at this boundary
            if not (fb.target_fresh and fb.target_yaw is not None):
                run.notes.append("target not fresh at the step boundary: look skipped")
                run.step += 1
                if run.step >= len(run.plan) and run.started_at is None:
                    self.active = None
                    self._unstarted(Request(run.purpose, run.requested_at), "declined", run.notes[-1], now,
                                    skill=run.skill)
                return
            step = look_toward(fb.target_yaw, self.motion.pose.yaw)
        if step.head and fb.listening:   # never start a head path over the person's voice
            if run.started_at is None and now - run.requested_at > card.start_within_s:
                self.active = None
                self._unstarted(Request(run.purpose, run.requested_at), "declined",
                                "the moment passed while the person was speaking", now, skill=run.skill)
            return
        if run.started_at is None and now - run.requested_at > card.start_within_s:
            self.active = None
            self._unstarted(Request(run.purpose, run.requested_at), "declined", "the moment passed", now,
                            skill=run.skill)
            return
        shown = self._last.get(step.name)
        if shown is not None and now - shown < REPEAT_AFTER_S and not step.name.startswith("look_"):
            run.notes.append(f"{step.name} already shown {now - shown:.1f} s ago: skipped")
            run.step += 1
            if run.step >= len(run.plan) and run.started_at is None:
                self.active = None
                self._unstarted(Request(run.purpose, run.requested_at), "declined", run.notes[-1], now,
                                skill=run.skill)
            return
        self._propose(run, step, now)

    def _step_finished(self, run: Run, fb: Feedback) -> bool:
        """True when the current step has finished and the run is at a boundary; may cancel or end it."""
        now, step = fb.now, run.current
        if not self.supervisor.permits(run.effect):
            self._end(run, "cancelled", "the runtime revoked or expired the Effect", now)
            return False
        if run.step_started is None:
            if now - run.proposed_at > START_LIMIT_S:
                self._cancel(run, "the step did not start", now)
            return False
        if self._step_done(run, now):
            run.step += 1
            run.effect = run.current = run.step_started = None
            run.boundary_at = now
            return True
        if run.cancelling is not None:
            return False
        if fb.listening and step.head:
            self._cancel(run, "the person took the floor", now)
            if self.queued is None:
                self.queued = Request("yield_floor", now)
        elif now - (run.started_at or now) > CARDS[run.skill].duration_s[1]:
            self._cancel(run, "valid duration exceeded", now)
        return False

    def _step_done(self, run: Run, now: float) -> bool:
        step, motion = run.current, self.motion
        if step.name == "antennas":
            return now - run.step_started >= ANTENNA_SHOWN_S and self._still()
        channel = "gaze" if step.name.startswith("look_") else "beat" if (
            step.name in GESTURES or step.name in ("nod", "shake")) else "base"
        lease = motion._effects.get(channel)
        if lease is None or lease[0].id != run.effect.id:
            if self.supervisor.permits(run.effect):   # released by the writer, e.g. local yields to listening
                self._cancel(run, "the writer released the Effect", now)
            return False
        if channel == "base":
            owned = not motion.expression.player.settled(now)
        else:
            owned = lease[1] == motion._channel_owner(channel)
        return not owned and not motion._braking and self._still()

    def _hold(self, run: Run, step: Primitive, fb: Feedback) -> None:
        now = fb.now
        if run.started_at is None:
            run.started_at = now
            run.started.append(step.name)
        if step.name == "current_pose":
            if now - run.boundary_at >= CARDS[run.skill].duration_s[1]:
                run.step += 1
                self._progress(run, fb)
            return
        if not self._still() or self.motion._braking:
            run.still_since = None
        elif run.still_since is None:
            run.still_since = now
        if run.still_since is not None and now - run.still_since >= SETTLE_S:
            run.step += 1
            run.boundary_at = now
            self._progress(run, fb)
        elif now - run.started_at > CARDS[run.skill].duration_s[1]:
            self._end(run, "cancelled", "did not settle within the valid duration", now)

    def _propose(self, run: Run, step: Primitive, now: float) -> None:
        self._n += 1
        effect = Effect(f"{self.prefix}-{self._n}", self.supervisor.snapshot.scope, self.source,
                        Channel.MOTION, step.name, now + 5.0 + CARDS[run.skill].duration_s[1])
        run.effect, run.current, run.proposed_at = effect, step, now   # set first: the writer may start it now
        if step.kind == "action":
            result = self.outputs.motion(effect, value=step.value)
        else:
            result = self.outputs.motion(effect, intensity=step.value)
        accepted = result.startswith(ACCEPTED)
        self.proposals.append({"id": effect.id, "t": now, "skill": run.skill, "primitive": step.name,
                               "value": step.value, "source": str(self.source), "result": result,
                               "accepted": accepted})
        if not accepted:
            run.effect = run.current = None
            if run.started_at is None:
                self.active = None
                self._unstarted(Request(run.purpose, run.requested_at), "declined", f"runtime: {result}", now,
                                skill=run.skill)
            else:
                self._end(run, "cancelled", f"runtime refused the next step: {result}", now)

    def _cancel(self, run: Run, reason: str, now: float) -> None:
        run.cancelling, run.cancel_at = reason, now
        if run.effect is not None and self.supervisor.permits(run.effect):
            self.supervisor.revoke_effect(run.effect.id)
        if self.active is run and self._still() and not self.motion._braking and run.effect is None:
            self._end(run, "cancelled", reason, now)

    def _end(self, run: Run, status: str, reason: str, now: float) -> None:
        self.outcomes.append({"skill": run.skill, "purpose": run.purpose, "requested_at": run.requested_at,
                              "started_at": run.started_at, "cancel_at": run.cancel_at, "ended_at": now,
                              "status": status, "reason": reason, "notes": list(run.notes),
                              "primitives": list(run.started)})
        if self.active is run:
            self.active = None

    def _unstarted(self, request: Request, status: str, reason: str, now: float, *, skill: str | None = None):
        self.outcomes.append({"skill": skill, "purpose": request.purpose, "requested_at": request.at,
                              "started_at": None, "cancel_at": None, "ended_at": now, "status": status,
                              "reason": reason, "notes": [], "primitives": []})
