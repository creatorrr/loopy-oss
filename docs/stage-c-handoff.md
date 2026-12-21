# Handoff · Upgrade Loopy Play from v62 Playful to Stage C

> Historical handoff. The [public install](start.md) now downloads both add-ons. The local paths below identify the original development setup.

**Try the two trained add-ons in one private Mac partner session.** Keep the installed Gemma v62 checkpoint, GPT-Live 1.2 with Marin, Chord, ER and the existing 50 Hz motion writer. The runtime wiring is already in this working tree. Verify the candidate in physical Play, then promote the parts that improve it. No retraining, Lambda instance or adapter swap is needed.

On 21 December 2026 the Mac reported saved revision 3, `speech_gestures=auto`, both model paths null and no managed Play backend. This was a snapshot. Read [agents.local.md](start.md), [the release plan](../plan.md) and fresh status before taking ownership. Keep any other agent’s session and changes intact.

## Which files to ship

The Mac release lives at `/Users/diwank/loopy-data/experiments/loopy-stage-c-20261221`. Use the top-level files. `loopy-stage-c.zip` contains the same release, films and checksums. The Linux experiment directory is `~/loopy-data/experiments/loopy-stage-c-20261221` (`$C` below).

| Saved setting | Value or file | Purpose |
| --- | --- | --- |
| `body_checkpoint` | Keep `/Users/diwank/loopy-body-gym/trial-v62-wave-visibility` | Existing worker and speech adapter |
| `speech_director` | `director.npz`, version 5 | Reuses Gemma speech features to act a quote, wait, then give Loopy’s own reaction |
| `body_mirror_policy` | `mirror.npz`, version 2 | Decides when to answer a tilt or lean. The tracker controls direction, travel and return |

Preserve `body_mirror_tilt=mirror`, `body_mirror_distance=true`, face follow, torso assist and the 4 fps body camera. Keep `speech_gestures=auto`, which resolves to `playful` here. The experimental `lora-937/adapter` scored 22/59 on longer lines versus 34/59 for the selected director and Playful. Leave it in the research archive.

Use the application code shipped with this handoff. Commit `0e07e7f` predates the upgrade, and the release ZIP contains no application code. The original `$C/bundle/` snapshot includes unrelated work, so compare only the integration points below when checking another worktree.

| Integration point | What to preserve |
| --- | --- |
| `src/loopy/runtime/{arguments,config,app,host}.py` and `src/loopy/operator/partner.py` | Path validation, readiness, CLI round trip, worker and tracker setup, status and voice-only overrides. Existing profiles take precedence over `play_defaults()`. Keep machine-specific paths in the profile. |
| `src/loopy/motion/{body_policy,speech_motion}.py` and `src/loopy/contracts/playback_words.py` | The worker receives `LOOPY_SPEECH_DIRECTOR` from configuration. The controller can accept a post-quote reaction up to 120 ms after natural playback ends if it requested that reaction during speech. Preserve turn, clause, cancellation, clearance and ownership checks. |
| `research/body-gym/body_gym/{live_worker,speech_motor,playback_words}.py` and [director.py](../research/body-gym/body_gym/interaction/acting/director.py) | The Mac runs this code from the checkout. Include the new `interaction` and `acting` package initializers. Keep the new-clause read limited to audible words. |
| `src/loopy/perception/{mirror_policy,mirror_session,puppy_tilt,face_movement}.py` and `src/loopy/motion/motion.py` | Fresh single-face observations feed the learned decision. Holds and deliberate motion keep priority. Preserve rearming and the single writer. |

## Verify without moving Reachy

Run these from the checkout root in OrbStack. The saved exports supply this machine’s Nix library paths, GLib typelibs and gym fixtures. Take only the environment lines from the archived test script.

```bash
models=/Users/diwank/loopy-data/experiments/loopy-stage-c-20261221
(cd "/mnt/mac$models" && sha256sum -c checksums.sha256)
scripts/loopy --json status | jq '.result | {manager, state: .runtime.state}'
C="$HOME/loopy-data/experiments/loopy-stage-c-20261221"
source <(sed -n '/^export /p' "$C/logs/suite-final.sh")
.venv/bin/python -m pytest -q tests/test_speech_motion.py tests/test_mirror_policy.py \
  tests/test_body_policy.py research/body-gym/tests/test_acting.py --tb=short
```

The hashes matched, both model files loaded on the Mac and all 187 tests passed. The [simulator results](../research/body-gym/body_gym/interaction/acting/README.md) include 240 ownership checks. The Mac matched all 109 trajectories at fixed timing and kept the gesture sequence on 94/109 at measured timing. See [physical results and remaining checks](../research/measurements/stage-c-physical-2026-12-21.md) before promoting either model.

Use [the local player](https://creatorrr.github.io/loopy-oss/films/watch.html) to see what should change. Correct final expressions on short scripted lines rose from 29/88 to 75/88. The two trip endings under Speech are the clearest comparison. In Original four, expect an earlier reaction to the cello and a character tilt for the library question. Upside down and stained glass already worked in Playful.

## Test in isolation before changing the owner’s profile

This creates a temporary Mac profile from the current one. It preserves the original control socket so the partner can check for a running session. Keep `trial` in this shell. The first block only checks configuration.

```bash
models=/Users/diwank/loopy-data/experiments/loopy-stage-c-20261221
trial=$(mac mktemp -d /private/tmp/loopy-stage-c.XXXXXXXX)
scripts/loopy --json config |
  jq -e --arg d "$models" 'select(.ok) | .result |
    .settings.speech_director=($d+"/director.npz") |
    .settings.body_mirror_policy=($d+"/mirror.npz")' > "/mnt/mac${trial:?}/config.json"
mac env LOOPY_CONFIG_HOME="$trial" bash scripts/loopy --json config |
  jq -e --arg d "$models" '.ok and
    (.result.settings.speech_director == ($d+"/director.npz")) and
    (.result.settings.body_mirror_policy == ($d+"/mirror.npz"))'
mac env LOOPY_CONFIG_HOME="$trial" bash scripts/loopy doctor --no-robot
```

Proceed only if the checks pass. Follow [Mac partner instructions](operation.md#mac-test-partner) for identity, ownership, clearance, recording and any newer restrictions. Check for another private trial too. The next command uses the real robot, microphone and speaker. `check voice` disables both models. `check interactive` keeps them and uses isolated memory.

```bash
mac env LOOPY_CONFIG_HOME="$trial" bash scripts/loopy check interactive --seconds 180
```

- Ask for a story that quotes someone, then gives Loopy’s own reaction. Repeat with the opposite ending. Check whether the motion waits for the decisive word. Try a neutral report too. The model sometimes bows for someone else’s sadness.
- Ask for two quick nods, three slow nods, a directional hold and release. Compare measured counts with the [v62 partner run](../research/measurements/play-feedback-2026-12-21.md#physical-checks-with-the-mac-partner). Keep movements brisk and legible. Check that an interrupted reaction stays cancelled. The partner’s `explore` mode can generate an interruption if needed.
- With one face visible, start upright, tilt, hold, straighten and lean. Expect one answer to a held tilt and a return to gaze. Watch for fidget responses or repeated leans. If no person is visible, record the face check as untested.
- Finish with an empty line. Inspect `partner.json`, `partner-end.json` and the recording under the printed `check-*` directory. Compare speech, targets and measured motion separately. Confirm tuck, all nine torque readings off and host exit. Keep private media out of git. Remove the temporary profile after the check with `mac rm "${trial:?}/config.json"` then `mac rmdir "$trial"`.

## Promote or roll back

After a good trial, use the ordinary Mac profile from OrbStack. Refresh `scripts/loopy --json config`, review the revision and previous values, and use that revision for `N`. Only change the two keys below. If either component regresses, promote the other on its own.

**`apply` persists the new revision and starts the backend even if Play was stopped.** It returns a pending request ID. Wait for `scripts/loopy --json receipt ID` to report `completed` before calling `scripts/loopy play`. On failure or conflict inspect config and status again. A failed start can leave the new paths saved.

```bash
models=/Users/diwank/loopy-data/experiments/loopy-stage-c-20261221
scripts/loopy --json apply --revision N --set "speech_director=$models/director.npz" \
  --set "body_mirror_policy=$models/mirror.npz"
```

Check the running profile with `scripts/loopy --json status`. In `result`, verify both `applied` paths, `runtime.body_controller.speech_director=true`, `runtime.body_controller.speech_gestures=playful` and an increasing `runtime.mirror_policy.frames` with a single visible face between gestures. Check `runtime.puppy_tilt.responses`. A missing model can fall back to the prior behavior. Saved paths alone cannot prove activation.

For the original profile, end your session, use the latest revision and run `scripts/loopy --json apply --revision N --set speech_director=null --set body_mirror_policy=null`. Restore prior values instead if the baseline has changed. Check the receipt again and run `scripts/loopy end` to leave a diagnostic session closed. Record the outcome in [testing-todo.md](../research/testing-todo.md) and update [agents.local.md](start.md) if the installed profile or physical state changed.
