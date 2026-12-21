# Review: local behavior controller (codex/loopy-behavior @ 45827ee+)

Overall the boundaries are right (no new writer, local can't reach `Channel.SPEECH`, deadlines rechecked in `Motion._can_start`, latest-only behavior context). The problems below are mostly about the policy consuming opportunities it can't act on, evidence expiring before its window opens, and a few lifecycle gaps that make "on" mode both less visible and noisier than the shadow trace will claim.

---

## HIGH

### 1. Opportunities are consumed by transient motor rejections — most user-triggered performances can never fire in `on`
**Where:** `BehaviorController.tick` (the `request = self._perform(...); self.handled.add(op.id)` lines) with `Motion._can_start`.

`_can_start` returns False for any non-`antennas` local action while `env.is_listening(now)`, while the queue is non-empty, or while another leased channel is live. A `listening` opportunity opens at the moment `inputTranscription` arrives — i.e. exactly while the person is still speaking. `tick` calls `_perform`, `outputs.motion` returns `"Body unavailable; no movement queued."`, `_perform` returns `None`, but `handled.add(op.id)` has already run. The 2 s window is never retried, even though `is_listening` typically clears a few hundred ms later.

**Repro:** fake `expression.env.is_listening → True`, observe `user_text` "can you help me?", inject an interpretation `QUESTION/0.9/addressed`, `tick()` → trace shows `proposed` then `rejected`; flip `is_listening → False`, `tick()` again inside the window → nothing. Same for `curious/reflect/amused/support/still` (5 of 6 performances).

**Fix:** only mark handled on acceptance or terminal reasons. Minimal: before `_perform`, `continue` (without `handled.add`) when `self.expression.env.is_listening(now)` and `name != "perk"`; and after `_perform`, `if request is None: continue` instead of adding to `handled` (the `last_performed` name cooldown already prevents spam). Better: have `outputs.motion` return a structured `(accepted, transient)` so `tick` can distinguish "busy/listening" from "expired".

### 2. User transcription is never assembled — every `inputTranscription` delta is a separate utterance
**Where:** `GeminiProvider._receive` (`self._user_number += 1; self._observe("user_text", ...)` per event) → `LoopyHost.observe_provider` → `behavior.observe(role="user", ...)`.

Live delivers input transcription incrementally. Each chunk (`"Hey"`, `" Loopy can"`, `" you"`) gets its own utterance id `…:user:N`, its own read (a read of `" you"` alone), its own `listening` opportunity, and — because `last_performed[evidence.utterance]` is keyed per fragment id — potentially its own performance and `Disposition.update`. The prefix/version machinery built for assistant text is bypassed for the role that matters most.

**Repro:** feed three `serverContent.inputTranscription` events with partial text; observe three `observation` trace entries with distinct utterances, up to three broker submissions, three opportunities.

**Fix:** accumulate `self._user_text += value` per user turn and observe the accumulated text under one id (`_user_number` increments once, at `turnComplete`/first model audio), the same way `_utterance_text` works. `observe`'s `startswith` versioning then gives prefix reuse and one reaction per utterance for free.

### 3. `end` opportunities are mostly dead: evidence TTL (3 s) expires before the window opens, and `audible_until` opens it early
**Where:** `LoopyHost.observe_provider` (`opportunity("end", …, at=max(at, audible_end), ttl=1.2)`), `BehaviorController.observe` (`ttl=3.`), `_perform` (`start_before=min(evidence.expires_at, …)`).

At `turnComplete`, the remaining PCM can be up to ~3 s in `GeminiProvider._pcm` + 500 ms in `outgoing` + 1.6 s in `BufferedPlayback`. So `audible_end` is often 2–5 s after `turnComplete`, but the final evidence expires 3 s after `observe`. `_current` then fails, and `start_before` is already past. Conversely, `env.audible_until` only reflects frames already pushed (`hear_playback`), so for a long reply the `end` window can also open while Loopy is still talking (see #4).

**Repro:** with `clock` injection, observe assistant final at t=0, set `audible_until=3.5`, `tick()` at t=3.6 → `_current` False, no fire. Set `audible_until=1.0` while `speech_pending` is still True → fires mid-reply.

**Fix:** give final assistant evidence a TTL anchored to the opportunity (`ttl=max(3., audible_end - at + 1.5)`), and in `tick`, for `kind == "end"`, `continue` (not handled) while `outputs.speech_pending or outputs.speech_audible`.

### 4. Local head performances can start during speech and brake speech-driven bobbing (priority inversion)
**Where:** `Motion._can_start` (no speaking gate; only listening), `Motion._prepare_head` (brakes when `not head_is_still`).

A `reflect`/`curious` accepted at a short-utterance `onset` or at an early `end` (see #3) calls `_prepare_head`, which sees prosody bobbing (`head_is_still` False), sets `_braking`, and `hold_head()`s mid-sentence for a 6° glance. Local accompaniment is interrupting the primary's accompaniment — the plan says the opposite.

**Fix:** in `_can_start`, for `LOCAL_BEHAVIOR` and `action != "antennas"`, also return False when `self.expression.env.is_speaking(self.now)` (or `speech_pending` via a callback). Pair with #1 so the opportunity isn't consumed.

---

## MEDIUM

### 5. A scoped sound clip parked by returning speech resumes mid-clip after the reply
**Where:** `AudioBridge._play_frames` (speech path: `mono = sidecar.mix(source) if … (not scoped or frame.sound_serial is not None) else source`), `SidecarMixer.wants_idle`, `_mix`.

For scoped clips, speech frames bypass `sidecar.mix`, so `_mix` never sees a voiced frame and never enters `fade`/`_reset`. Speech frames simply take priority in `_next_play_item`; `valid()` is only evaluated for sound frames, and none are produced while `outgoing` is non-empty. When speech ends and `sound_idle()` returns True, `wants_idle()` is True (state still `play`, `valid_fn` passes since `permits` ignores `start_before` and `expires_at = +4 s`), and `_play_frames`' `valid()` passes because `_sound_admitted_serial == frame.sound_serial`. The clip continues from its cursor, out of context.

**Repro:** `offer()` a 1 s clip, feed silent idle frames until `snapshot() == ("play", name)` and `_cursor > 0`, enqueue voiced speech frames into `outgoing`, drain them, then let `outgoing` empty with `sound_idle → True` → sound frames reappear and `mix` continues from the old cursor.

**Fix:** in the speech path, `if scoped and sidecar.snapshot()[0] != "idle": sidecar.cancel()` (or a `yield_to_speech()` that flips to `fade` and is allowed one frame). The plan's "fade in one frame" is unachievable without mixing; cancel is the honest minimum.

### 6. Autonomy bid retry storm every 10 ms in `on`
**Where:** `BehaviorController.tick` (autonomy block): no `motion_ready` check, and `bid_made` is only set on success.

If `outputs.motion` rejects (body not `AWAKE`, listening, channel busy, `intents` non-empty), each 10 ms `_maintain` tick creates an `Opportunity`, an `Evidence`, a supervisor `claim_effect`, and two trace events. The 4096-entry trace wraps in ~20 s; `opportunities` grows to ~80 live entries.

**Fix:** `if … and self.outputs.motion_ready:` and set `self.bid_made = True` (or `self.last_user_at = now` as a 60 s backoff) after any attempt, regardless of result.

### 7. `pcm_receipt` events flood the behavior trace
**Where:** `GeminiProvider._queue_pcm` → `_observe("pcm_receipt", bytes=…)` → `LoopyHost.observe_provider` else-branch → `trace.emit`.

Several events per second of speech into a 4096-entry deque evicts the `interpretation`/`performance` events the acceptance report depends on. Drop it or aggregate to a per-utterance count.

### 8. Shadow overstates what `on` would do
**Where:** `BehaviorController._perform` shadow branch.

Shadow traces `proposed` for every policy hit, ignoring `motion_ready`, listening, channel leases, queue state. With #1/#4 unfixed the gap is huge; even fixed, shadow → attended comparison needs the blocked reason. Minimal: in shadow, also compute `blocked = not outputs.motion_ready or (name != "perk" and env.is_listening(now))` and emit it in the trace.

### 9. `Association` is never wired; identity trial cancels on every barge-in
**Where:** `IdentityTrial.run` sets `self.latest` directly; `Association` is unused. The crossings/re-entry/background probes in the plan can't be evaluated. Also `is_current(scope)` includes revision, so every conversational interrupt discards an in-flight face read for no reason — compare epochs (or only `State`) instead.

### 10. Image contention opt-in only guards `behavior == "on"`
**Where:** `loopy_app.validate_args`. Default shadow still streams text reads to the same server, so shadow latency (cold/warm p50/p95, the plan's timely-coverage metric) is contaminated by identity image reads without opt-in. Change to `args.behavior != "off"`.

### 11. `Motion._expire_channels` dereferences `effect.source` before `_permits`
Any `None` effect ever claimed (unbound test path: `effect_permitted is None` → `_permits(None)` True → `express("nod")` → `_claim("beat", None)`) now raises `AttributeError` inside the motor loop. Previously `_permits(None)` simply expired it. Guard: `effect is not None and effect.source == …`.

### 12. `_express_now` marks a local gesture "started" even when `beats.trigger` refuses
**Where:** `Motion._express_now` GESTURES branch: `_emitted(effect)` runs first; `BeatSlot.trigger` returns False when a tool beat is in progress, but `_claim("beat", effect)` and the `started`/`emitted` trace still happen. Check the return, and don't emit/claim on False.

### 13. Performance → primitive mapping undermines visibility
`curious → "deadpan"` ("Curiosity tilt" authored as a deadpan pose), `reflect → look_left` at `value=6.`, `amused/support` at `intensity=.5`. Whether a 6° glance or half-amplitude gesture under the 30°/s ceiling is perceptible is a hardware question, but the catalog `meaning` strings will not survive attended acceptance as written. Flag for the authoring pass, not code.

---

## LOW

- `LoopyHost._maintain`: `self._behavior_context = context` is set even when `enqueue_behavior` returns False, and is not reset in `_new_provider`, so a rolled-over session never receives the current manner until it changes. Reset in `_new_provider`; assign only on True.
- `ReadBroker._run`: an exception in `done()` kills the task with an unretrieved exception; `submit` recreates it but the traceback is lost. Wrap `self.done` in try/except → `trace.emit("read_error")`.
- Sound requested mid-reply (`start_before=+2 s`, `expires_at=+4 s`, `sound_idle` requires `IDLE`) is effectively never audible on extended-thinking; either lengthen the deadlines or document that `sound_emoji` is an end-of-turn-only affordance.
- `ar_read._read`: `prompt_ids = self.tok.encode(rendered)` still runs for the multi-image path (media markers tokenized), skewing `n_prompt` accounting.
- `motion.performance_listener` puts Gemini call IDs into the behavior trace for PRIMARY effects; `_tool_result`'s own logging deliberately avoids that. Filter to `Source.LOCAL_BEHAVIOR`.
- Unverified contracts I can't confirm from the diff: `answers["addressed"]["noul"]` key shape from `jev_answer`, and `Expression.env.audible_until` being an attribute rather than a method. A wrong guess on either silently disables the whole policy — shadow replay should assert at least one `interpretation` event.

---

## What checks out

- Local effects cannot hold `Channel.SPEECH` (`Supervisor.permits`); `revoke_invalid_effects` only cuts speech for the speech lease; a local revoke cannot interrupt a reply.
- `_can_start` rechecks `start_before` in `_apply_intent` and on the post-brake `_pending_head` path — the "deadline expired during braking" review item is closed.
- Provisional/holding gating in `_read_done` and `tick`, and prefix-preserving versioning in `observe`/`_current`, do what the plan says.
- `crop` enforces exact `(sequence, received_at)` match between `FrameSnapshot` and `Observation`; the snapshot/observation reads in `IdentityTrial.run` have no await between them, so they're consistent.
- Onset delay is once per utterance, capped at 300 ms, and silence refills carry `utterance=""` so they never trigger it.
- `enqueue_behavior` is latest-only, scoped, expiring, and `_sender` delivers only under `_idle()`.

Fix order I'd suggest: #1 → #2 → #3/#4 together (they share the speaking gate), then #6/#7 before any shadow run, since those two corrupt the trace you'll evaluate against.