Review of `research/behavior-controller.md` + diff. Read-only, no execution.

Defaults match plan: `loopy_app.py:parser()` defaults `--behavior shadow`, `--onset-delay-ms 0`, `--sounds` / `--identity-gallery` / `--allow-image-contention` opt-in. Scope exclusions respected.

# High

## 1. Queued-but-expired local motion counted as fired
`loopy_behavior.py:BehaviorController.tick()`, `BehaviorController._perform()`, `reachy_motion.py:Motion._can_start()`, `Motion._prepare_head()`, `Motion._apply_intent()`

`_perform()` builds `Effect(..., start_before=min(evidence,opportunity))` correctly, and `Motion` rechecks `start_before` after braking. But `tick()` does:

```python
request = self._perform(name, evidence, op)
self.handled.add(op.id)
if request:
    self.last_performed[name] = now
    self.last_performed[evidence.utterance] = now
```

`_perform()` returns non-`None` for `"Queued stillness."` / `"Queued X."`. That string means intent queued behind braking/head motion, not started. If the deadline passes before `_apply_intent()` / `_express_now()`, `Motion` correctly drops it, but controller already consumed the opportunity and suppressed retries via `handled` + `last_performed[utterance]`.

Repro: awake, head busy, user question -> `curious` proposed, `outputs.motion()` returns queued string, braking > `start_before`, trace has `proposed`/`accepted`, no `started`/`emitted` from `performance_listener`/`target_listener`, no retry.

Fix: do not mark utterance performed at proposal. Only set `last_performed[utterance]` in `performance_listener`/`target_listener`, or make `_perform()` return `None` unless `_emitted()` already ran, and leave `op.id` unhandled until `start_before` passes.

Synthetic tests stubbing `motion()` with `"Queued ..."` pass without proving visibility.

## 2. Identity pair mismatch dropped; `Association` dead
`loopy_identity.py:IdentityTrial.run()`, `crop()`, `Association.accept()`, `Association.update()`

`run()` does:

```python
snapshot = tracker.get_snapshot(detected=True)
observation = motion.observation
if snapshot... and len(candidates)==1:
    last_sequence = snapshot.sequence
    query = crop(snapshot, observation, 0)
```

`crop()` requires `snapshot.sequence == observation.sequence` and equal `received_at`. If detector frame and `motion.observation` are one tick apart, `query is None` and `last_sequence` already advanced, so the later matching observation is never retried.

`Association` implements grace/unique-spatial-continuity but `IdentityTrial` never calls `accept()`/`update()`. `latest` is set unconditionally from `pending.result()`. Crossings, reentry, two-candidate ambiguity therefore persist as stale `latest`.

Repro: single face, `snapshot.seq=10`, `observation.seq=11` -> no query, `last_sequence=10`; when `observation.seq=10` arrives late it is ignored. Second person entering keeps first `latest`.

Fix: only advance `last_sequence` after `crop()` succeeds and `snapshot.sequence == observation.sequence`; wire `Association` to gate `latest`, clear on `len(matches)!=1` or `now-seen_at>grace`.

## 3. Behavior context loss on failed enqueue
`loopy_host.py:LoopyHost._maintain()`, `loopy_gemini_runtime.py:GeminiProvider.enqueue_behavior()`

```python
provider.enqueue_behavior(context, scope=snap.scope, expires_at=...)
self._behavior_context = context
```

`enqueue_behavior()` returns `False` when closing, stale scope, oversize, or expired. Host marks sent regardless, so the next tick sees `context == _behavior_context` and drops the update. Latest-only/expiring/idle delivery is otherwise correct.

Repro: manner changes while provider not `IDLE`/closing -> `enqueue_behavior()` false, model never gets update.

Fix: `if provider.enqueue_behavior(...): self._behavior_context = context`.

# Medium

## 4. Autonomy bid bypasses `motion_ready`, consumed in shadow
`loopy_behavior.py:BehaviorController.tick()` autonomy branch

Main path checks `if mode=="on" and not outputs.motion_ready: continue`. Quiet-bid path calls `_perform("perk",...)` directly with no `motion_ready` check, and sets `bid_made=True` whenever `_perform()` returns truthy — including shadow mode where `_perform()` only traces `shadow=True`.

Repro: `--behavior shadow --behavior-autonomy`, 60s quiet -> trace `quiet_bid` proposed, `bid_made=True`, no motion, single bid consumed. On-mode with body asleep -> opportunity spam every tick because `_perform()` returns `None`.

Fix: gate with `self.mode=="on" and self.outputs.motion_ready`, only set `bid_made` on started callback.

## 5. Long-transcript prefix check breaks
`loopy_behavior.py:BehaviorController.observe()`, `BehaviorController._current()`

`observe()` stores `text[-8192:]`. `_current()` requires `latest.text.startswith(evidence.text)` to allow appended-suffix reuse. Past 8192 chars the sliding tail breaks prefix relation.

Repro: transcript >8192 chars, append one token, same `version`, `_current(prefix_evidence)` false, valid prefix read rejected.

Fix: store untruncated length/prefix hash, or compare `latest_full.endswith` logic instead of truncated `startswith`.

## 6. Image-contention gate incomplete
`loopy_app.py:validate_args()`, `loopy_gemini_runtime.py:GeminiProvider._sender()`, `loopy_identity.py:IdentityTrial.run()`

Gate requires `--allow-image-contention` only for `behavior=="on" + identity`. Identity trial + 1fps Gemini video + `FaceTracker` run concurrently in shadow with no opt-in, adding the exact contention the plan says must be accepted.

Repro: `--identity-gallery ...` with default shadow still starts `identity-trial` alongside provider video.

Fix: require the flag whenever `identity_gallery` is set with provider video/tracking enabled, or record the contention measurement explicitly.

## 7. Six performances not proven visible
`loopy_behavior.py:PERFORMANCES`, `ACT_PERFORMANCE`, `BehaviorController._perform()`, `reachy_outputs.py:RuntimeOutputs.motion()`

`_perform()` accepts `result.startswith(("Queued","Pose","Holding"))` as success. Whether `antennas/deadpan/look_left/check_in/attentive/behavior_still` map to `ACTIONS/GESTURES/POSES` and produce measured head/antenna targets during speech bobbing/listening is not shown. `Motion._can_start()` correctly blocks head work while `is_listening()` except `antennas`, so head-only cues during speech are silently dropped after being counted.

Acceptance must assert `performance_listener(started)` + `target_listener(emitted)` and measured targets, not trace `proposed/accepted`. Add catalog validation that every `PERFORMANCES[name].action` resolves.

# Low

* `reachy_audio.py:AudioBridge.capture()` does `captured += SAMPLES` (480) per ingress frame even in 16kHz mode where frames are 320 samples; `stats()["mic_seconds"]` over-reports ~1.5x.
* `loopy_gemini_runtime.py:GeminiProvider._queue_pcm()` speech-lease rollover uses `expires_at=clock+3600`, so `expires_at <= clock+1` never fires; dead protection against omitted `goAway`.
* `loopy_identity.py:IdentityReader.identify()` returns `unclear` with preserved `.65` concentration; unclear should carry `0.` if `<.7` is the decision threshold, else downstream may misread concentration as correctness.
* `IdentityTrial.run()` calls `pending.result()` without handling exception; a read exception kills the trial task via `finally` instead of logging and continuing.

Priority/staleness/speech handling is otherwise sound: deliberate `PRIMARY` bypasses local `_can_start()` blocks, local cannot preempt tool beats, `ReadBroker` is one-active/one-pending with `_current()` rejection, audio uses separate speech/sound resamplers with gap-start + one-frame fade and idle-only admission.
