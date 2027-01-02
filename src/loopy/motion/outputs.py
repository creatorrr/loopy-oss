"""Bind the offline supervisor to existing consumers, without another writer."""

from __future__ import annotations

import asyncio
import copy
import time
from uuid import uuid4

from loopy.contracts.embodiment import Emotion
from loopy.contracts.own_sound import WaitingMove
from loopy.contracts.performance import keeps_still
from loopy.motion.body import BodyState
from loopy.motion.motion import ACTIONS
from loopy.perception.held import IN_HANDS
from loopy.runtime.runtime import Channel, Effect, Source, State


class RuntimeOutputs:
    """One binding per supervisor/body/player; provider adapters retain Effects.

    The host runs watch(), audio.playback() and Motion.run() as sibling tasks.
    All are local lifetime tasks, outside Provider.run(). This object neither
    consumes the supervisor's semantic queue nor creates an SDK connection.
    """

    def __init__(self, supervisor, audio, motion):
        if audio.effect_permitted is not None or motion.effect_permitted is not None:
            raise RuntimeError("Output consumers already have an owner")
        self.supervisor, self.audio, self._motion = supervisor, audio, motion
        supervisor.bind_output_revoker(self._revoke)
        supervisor.bind_effect_revoker(self._revoke_effect)
        audio.sound_permitted = lambda e: self._permits(e, Channel.SOUND)
        self.over_talk = float("-inf")  # until when a sound of her own may come though somebody else speaks
        audio.sound_idle = lambda: not self.speech_pending and not self.speech_audible and (time.monotonic() < self.over_talk or not self.somebody_speaks())
        audio.effect_permitted = lambda e: self._permits(e, Channel.SPEECH)
        motion.effect_permitted = lambda e: self._permits(e, Channel.MOTION)
        self.policy_admission = None
        self.policy_receipt = None
        self._watching = False
        self._speech_admitted = None
        self.last_primary_motion_at = float("-inf")
        self.last_primary_release_at = float("-inf")
        self._body_results = {}
        self._initial = supervisor.snapshot
        # A newly bound runtime must not assume an upright body. Hold the supplied
        # initial pose until its first wake, including when starting in the shell.
        motion.hold_body()

    @property
    def body_snapshot(self):
        """Commanded body lifecycle; does not claim measured physical arrival."""
        return self._motion.body.snapshot

    @property
    def speech_pending(self) -> bool:
        """Include PCM awaiting admission and speech already scheduled remotely."""
        return bool(self.audio.has_pending_speech or
                    self._motion.expression.env.speech_pending(time.monotonic()))

    @property
    def speech_audible(self) -> bool:
        return self._motion.expression.env.is_speaking(time.monotonic())

    @property
    def waiting_for_sound(self) -> Effect | None:
        """A movement still waiting for Loopy's voice, up to the tick when it begins."""
        cue = getattr(self._motion.body_policy, "pending_cue", None)
        return cue.effect if isinstance(cue, WaitingMove) else None

    def somebody_speaks(self) -> bool:
        """The body's own ears know a voice from loud music. Without them whatever is loud may be one."""
        now, stream = time.monotonic(), getattr(self._motion.body_policy, "stream", None)
        heard = stream.hears_talk(now) if stream is not None else None
        return self._motion.expression.env.is_listening(now) if heard is None else heard

    @property
    def motion_ready(self) -> bool:
        return (self.supervisor.snapshot.state == State.ENGAGED
                and self._motion.enabled
                and getattr(self._motion, "tracking_relief", None) is None
                and self.body_snapshot.state == BodyState.AWAKE)

    def _revoke_effect(self, ident):
        # Recheck active leases as well as queued ones. Revoking a tool action
        # leaves unrelated speech/prosody untouched.
        self._motion.revoke_invalid_effects()
        if (revoke := getattr(self._motion.body_policy, "revoke", None)) is not None:
            revoke(ident)  # what it set up may have outlived its lease
        self.audio.revoke_invalid_effects()
        if (self._speech_admitted is not None
                and not self.supervisor.permits(self._speech_admitted)):
            self._speech_admitted = None

    def _revoke(self):
        self._speech_admitted = None
        snapshot = self.supervisor.snapshot
        scope = snapshot.scope if self.supervisor.is_current(snapshot.scope) else None
        self._motion.revoke_outputs(interrupted_scope=scope)
        if snapshot.state == State.FAULT:
            self._motion.hold_body()
        self.audio.request_interrupt()

    def _permits(self, effect, channel):
        return (effect is not None and effect.channel == channel
                and self.supervisor.permits(effect))

    def begin_utterance(self, ident):
        self.audio.utterance = ident

    def sound(self, effect, player, args):
        if (not self._permits(effect, Channel.SOUND)
                or (effect.start_before is not None and self.supervisor._clock() >= effect.start_before)):
            return "Expired or not owner. Nothing queued."
        if not self._policy(effect):
            return "Policy unavailable. Nothing queued."
        if not self.supervisor.claim_effect(effect).accepted:
            return "Already handled. Nothing queued."
        return player.handle(args, effect=effect)

    def noise(self, player, name, at=None, samples=None, over_talk=0.) -> bool:
        """A little noise that Loopy makes of her own accord, as the body's own movements are: a cheer by its name, or these ``samples``. Whether it
        is on its way. For ``over_talk`` seconds it may come though somebody else speaks, but never while she does."""
        now = self.supervisor._clock()
        effect = Effect(f"noise:{uuid4().hex}", self.supervisor.snapshot.scope, Source.LOCAL_BEHAVIOR, Channel.SOUND, name, now + 30., start_before=now + 3.)
        if not (self._permits(effect, Channel.SOUND) and player.free and self.supervisor.claim_effect(effect).accepted):
            return False
        self.over_talk = now + over_talk if over_talk else self.over_talk
        return player.cheer(name, effect, at=at) if samples is None else player.mixer.offer(samples, name=name, delay_s=0., effect=effect, at=at)

    async def speech(self, effect, pcm) -> bool:
        if not self._permits(effect, Channel.SPEECH):
            return False
        if effect != self._speech_admitted:
            if not self.supervisor.claim_effect(effect).accepted:
                return False
            self._speech_admitted = effect
        return await self.audio.output(pcm, effect=effect)

    def _policy(self, effect, *, continuous=False):
        return self.policy_admission is None or self.policy_admission(effect, continuous=continuous)

    def motion(self, effect, *, value=15.0, intensity=1.0) -> str:
        result = self._motion_result(effect, value=value, intensity=intensity)
        if self.policy_receipt is not None:
            self.policy_receipt(effect, result)
        return result

    def _motion_result(self, effect, *, value=15.0, intensity=1.0) -> str:
        if not self._permits(effect, Channel.MOTION):
            return "Expired or not owner; nothing queued."
        if not self._policy(effect):
            return "Policy unavailable. Nothing queued."
        if effect.source == Source.PRIMARY:
            # Cancel a whole local performance when deliberate work takes one
            # of its resources; its old completion timer must not regain them.
            yielding = (Source.LOCAL_BEHAVIOR, Source.EMBODIED)
            local = [e for channel, (e, _) in self._motion._effects.items()
                     if e.source in yielding and not (effect.value == "antennas" and channel == "gaze")]
            pending = self._motion._pending_head
            if pending is not None and pending.effect is not None and pending.effect.source in yielding:
                local.append(pending.effect)
            for previous in local:
                self.supervisor.revoke_effect(previous.id)
        receipt = self.supervisor.claim_effect(effect)
        if not receipt.accepted:
            return "Already handled or unavailable; nothing queued."
        if effect.source == Source.PRIMARY:
            # Attention history: an older embodied proposal must not regain gaze later.
            self.last_primary_motion_at = self.supervisor._clock()
        if effect.value in ACTIONS:
            return self._motion.submit(effect.value, value, effect=effect)
        return self._motion.express(effect.value, intensity, effect=effect)

    async def prepare_view(self, args):
        from loopy.motion.view import plan_sequence, plan_view
        motion = self._motion
        check = copy.copy(motion.reach)
        check.servo = copy.deepcopy(check.servo)
        origin, optical = motion.pose, motion.view_optical.copy()
        if 'moves' in args:
            return await asyncio.to_thread(plan_sequence, origin, copy.deepcopy(args['moves']),
                                           check.goal_clear, optical, writer_check=check)
        return await asyncio.to_thread(plan_view, origin, args['horizontal'], args['vertical'], check.goal_clear, optical)

    def body_tool(self, effect, args, *, prepared=None, playback_turn=None):
        key = (effect.scope.epoch, effect.id)
        if not self._permits(effect, Channel.MOTION) or not self.motion_ready:
            return {'status': 'rejected', 'result': 'Body unavailable. Nothing queued.', 'physical_completion': 'unconfirmed'}
        if key in self._body_results:
            return self._body_results[key]
        if not self._policy(effect):
            return {'status': 'rejected', 'result': 'Motion policy unavailable. Nothing queued.', 'physical_completion': 'unconfirmed'}
        if not self.supervisor.claim_effect(effect).accepted:
            return {'status': 'rejected', 'result': 'Already handled or unavailable. Nothing queued.', 'physical_completion': 'unconfirmed'}
        try:
            if effect.value in ('direct_body', 'set_body_state'):
                if self._motion.body_policy is None:
                    raise ValueError('Gemma body controller unavailable')
                body = self._motion.body_policy
                if effect.value == "set_body_state":
                    result = body.set_state(args)
                elif args.get("purpose") == "speech_accent":
                    result = body.speech_cue(effect, args, playback_turn)
                else:
                    if self._motion.embodied_gaze() and args.get('purpose', 'request') not in ('request', 'release'):
                        raise ValueError('Following an object')
                    args = dict(args)
                    sound = args.pop('with_sound', '')
                    if sound and body.stream is not None and body.marked_playback is not None and not body.stream.makes_itself(args, sound):
                        result = body.wait_for_sound(effect, args, sound, lambda: self._begin_late(effect, args))
                    else:
                        result = self._begin(effect, args, playback_turn)
            elif effect.value == 'set_emotion':
                state = Emotion(**args)
                self._motion.expression.mood.set_emotion(state)
                result = {'status': 'set', 'result': f"Emotion set to {state.emotion}, valence {state.valence:+.2f}.",
                          'emotion': state.summary(), 'physical_completion': 'unconfirmed'}
            else:
                operation = self._motion.queue_moves if effect.value == 'queue_moves' else self._motion.move_view
                result = operation(effect=effect, prepared=prepared, **args)
                # Revoke only after a valid request was successfully planned.
                for old, _ in tuple(self._motion._effects.values()):
                    if old.source in (Source.LOCAL_BEHAVIOR, Source.EMBODIED):
                        self.supervisor.revoke_effect(old.id)
                self.last_primary_motion_at = self.supervisor._clock()
        except ValueError as error:
            result = {'status': 'rejected', 'result': f'{error}. Nothing queued.', 'physical_completion': 'unconfirmed'}
        self._body_results[key] = result
        # Keep duplicate receipts throughout the awake epoch, bounded by supervisor admission.
        self._body_results = {k:v for k,v in self._body_results.items() if k[0] == effect.scope.epoch}
        if self.policy_receipt is not None and effect.value != 'set_body_state':
            self.policy_receipt(effect, result['result'])
        return result

    def _begin(self, effect, args, playback_turn=None):
        """Hand an admitted body request to whoever plays it, now. Raises ValueError when nobody can."""
        body = self._motion.body_policy
        # Standing reactions alone move nothing now and take nothing from anyone.
        standing = 'perform' in args and not args['perform'].get('steps')
        if (hat := self._motion.hat) is not None and not standing and not keeps_still(args) and args.get('purpose', 'request') == 'request':
            hat.waited_for = False  # somebody wants something else of her now than to sleep
            if hat.still(self._motion.now):
                raise ValueError("Somebody's hands are at her hat, and she keeps still for a moment")
            if 'performance' in args and hat.worn(self._motion.now):
                raise ValueError("She has a hat on. A gentle sway or small gestures are fine")
        if 'performance' in args and getattr(body.stream, "taken", False):
            raise ValueError(IN_HANDS)
        if 'performance' in args:
            body.heed_stop(args)
            message = self._motion.express(args['performance'], effect=effect)
            if not message.startswith('Queued'):
                raise ValueError(message)
            if body.stream is not None:
                body.hold_until, body.spoken_hold = 0., False  # like any other request, a new dance ends a hold, whoever asked for that
            body.resume_attention()
            if isinstance(body.pending_cue, WaitingMove):
                body.pending_cue = None  # an older request that still waits for its sound gives way
            result = {'status': 'accepted', 'result': message, 'physical_completion': 'unconfirmed'}
        else:
            result = (body.direct(effect, args, paired_turn=playback_turn)
                      if playback_turn else body.direct(effect, args))
            if args.get('purpose', 'request') in ('request', 'release') and not standing:
                self._motion._preempt_take(self._motion.now)
        # Releasing a hold alone makes room for a simultaneous
        # object request. An explicit stop also revokes the old
        # track, even when there is no new gaze destination.
        if standing:
            pass
        elif args.get('purpose') == 'release' and not args.get('focus'):
            self.last_primary_release_at = self.supervisor._clock()
        elif args.get('purpose', 'request') == 'request' or args.get('focus') in ('speaker', 'attention'):
            self.last_primary_motion_at = self.supervisor._clock()
            for old, _ in tuple(self._motion._effects.values()):
                if old.source == Source.EMBODIED:
                    self.supervisor.revoke_effect(old.id)
        return result

    def _begin_late(self, effect, args):
        """The sound that this request waited for has begun. It was accepted long ago, so a refusal now must be told."""
        if not self._permits(effect, Channel.MOTION) or not self.motion_ready:
            return
        try:
            self._begin(effect, args)
        except ValueError as error:
            label = args.get('performance') or args.get('movement') or 'performance'
            self._motion.movements.reject(effect.scope, label, str(error), self.supervisor._clock())

    def reserve_gesture(self, effect):
        return (self.motion_ready and effect.source == Source.EMBODIED and self._permits(effect, Channel.MOTION)
                and self._policy(effect) and self.supervisor.claim_effect(effect).accepted
                and self._motion.reserve_gesture(effect))

    def start_gesture(self, effect, clip):
        motion = self._motion
        if (effect.source != Source.EMBODIED or not self.motion_ready or not self._permits(effect, Channel.MOTION)
                or not motion.can_start_generated(effect) or not self._policy(effect)):
            return False
        motion.start_generated(effect, clip)
        return True

    def would_look(self, effect) -> bool:
        """Non-mutating admission check for shadow mode."""
        return (self._permits(effect, Channel.MOTION) and effect.source == Source.EMBODIED
                and self.supervisor.can_claim(effect) and self._motion.can_look(effect))

    def look_at(self, effect, yaw, pitch, *, ttl=3.0) -> str:
        """Absolute gaze from an embodied reasoner; never preempts PRIMARY.

        Once applied it holds for ``ttl`` and supersedes local face tracking
        for its lease (Motion.embodied_gaze). PRIMARY motion revokes it first.
        """
        if not self._permits(effect, Channel.MOTION) or effect.source != Source.EMBODIED:
            return "Expired or not owner; nothing queued."
        if not self._policy(effect, continuous=True):
            return "Policy unavailable. Nothing queued."
        if not self._motion.can_look(effect):
            return "Busy. Nothing queued."
        if not self.supervisor.claim_effect(effect).accepted:
            return "Already handled or unavailable; nothing queued."
        return self._motion.look_at(yaw, pitch, effect=effect, ttl=ttl)

    def track_at(self, effect, yaw, pitch, *, ttl=8.0) -> str:
        """Embodied object track: same admission as look_at, then local updates.

        The writer pursues the tracker's latest target at the face-tracking
        speed cap until the owner ends it, ``ttl`` passes, or the effect is
        revoked (PRIMARY motion, cancel, interrupt, sleep, fault).
        """
        if not self._permits(effect, Channel.MOTION) or effect.source != Source.EMBODIED:
            return "Expired or not owner; nothing queued."
        if not self._policy(effect, continuous=True):
            return "Policy unavailable. Nothing queued."
        if not self._motion.can_look(effect):
            return "Busy. Nothing queued."
        if not self.supervisor.claim_effect(effect).accepted:
            return "Already handled or unavailable; nothing queued."
        return self._motion.track_at(yaw, pitch, effect=effect, ttl=ttl)

    def update_track(self, effect, yaw, pitch, seen) -> bool:
        """Never admits: only the current lease owner's target moves."""
        return self._permits(effect, Channel.MOTION) and self._motion.update_track(effect, yaw, pitch, seen)

    def end_track(self, effect) -> bool:
        return self._motion.end_track(effect)

    def tracking_object(self, effect) -> bool:
        lease = self._motion._embodied_gaze
        return (effect is not None and lease is not None and lease[0].id == effect.id
                and self._motion.tracking_object)

    async def watch(self):
        if self._watching:
            raise RuntimeError("Only one output observer is allowed")
        self._watching = True
        prior = self._initial
        try:
            while True:
                snapshot = self.supervisor.snapshot
                if snapshot.state == State.FAULT:
                    if prior.state != State.FAULT:
                        self._motion.hold_body()
                elif (snapshot.state in (State.CLOSING, State.ASLEEP)
                      and (prior.state == State.FAULT or snapshot.scope != prior.scope)):
                    # Explicit sleep can acknowledge a closed provider fault
                    # without another desired_awake falling edge. A changed
                    # scope also catches wake/sleep transitions coalesced before
                    # this observer ran. Automatic fault cleanup stays FAULT.
                    if self._motion.enabled:
                        self._motion.wind_down()
                elif snapshot.desired_awake != prior.desired_awake:
                    if snapshot.desired_awake:
                        self._motion.wake_body()
                    else:
                        self._motion.wind_down()
                prior = snapshot
                # Timed observation lets the host cancel us; no queue draining.
                try:
                    await self.supervisor.wait_for(lambda s, prior=prior: (
                        s.scope != prior.scope or s.state != prior.state
                        or s.desired_awake != prior.desired_awake), timeout=3600)
                except TimeoutError:
                    pass
        except Exception:
            self.supervisor.fail(self.supervisor.snapshot.scope, "output_binding_failed")
            self._motion.hold_body()
            raise
        finally:
            self._watching = False
            await self.audio.finish_flush()
