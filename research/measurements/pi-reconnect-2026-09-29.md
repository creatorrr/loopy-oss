# Pi UI reconnect and OpenAI default — 2026-09-29

The user reported both operator/control endpoints missing. Current WSL uptime
was about 45 minutes; the old PID did not exist and both socket directories were
absent. The previous recording stopped abruptly at about September 28 13:15 UTC:
no exit.json, partial final poller lines, no recorded application fault. These
facts establish interrupted process/host lifetime, not the exact termination
mechanism. No evidence links this interruption to the SDK mismatch warning.

Read-only preflight: expected hardware `configure-your-reachy`, daemon ready/no errors,
no managed app, local lock free, enabled motors holding a tucked posture
(pitch about 26.4 degrees, z about -44.4 mm, antennas about +/-174 degrees).

Restored the authorized recorded backend at **05:53:18 UTC**, app PID **22068**,
on main90bddec with client SDK1.11. Same Chord promotions (interaction/cognition/
memory), manual wake, autonomy off, behavior/ER off, same socket endpoints.
Recording: `~/loopy-data/sessions/20260929T055318Z-pi-ui-reconnect/`.
Verified ASLEEP, resources_closed=true, coordinator connected and null local,
motion and health faults. No wake, target test, torque or gain change requested.
The app-status, robot-state and laptop-mic recording outputs are present.
Subsequent user-operated wake/sleep cycles revealed a left antenna following
failure; see [the separate investigation](antenna-wake-2026-09-29.md). A null
runtime fault here does not imply physical antenna acceptance.

The user's separate UI choice is **OpenAI gpt-6-astra at low effort**. Pi had no
stored OpenAI authentication, so the launcher now uses the existing authorized
project OpenAI key in its child environment. Existing environment values take
precedence; no key is printed, put in argv or copied to Pi configuration.
Pi0.87.1 resolves Astra using `openai-responses`. A tiny synthetic prompt, with
tools/skills/workspace context disabled, returned exactly `READY`. No household
media, transcript or project source was included. Existing Pi processes need a
UI restart to inherit the new model defaults and credential environment.

The thirteen upstream skill symlinks had no YAML description, so Pi skipped
them with warnings. Local metadata wrappers now point at the unchanged vendored
instructions. Pi's actual loader discovers 22 skills with zero diagnostics;
all thirteen wrapper validators and link checks passed. Two credential-boundary
launcher tests, Ruff, shell syntax and diff checks passed.

[Official Astra reference](https://developers.openai.com/api/docs/models/gpt-6-astra).
