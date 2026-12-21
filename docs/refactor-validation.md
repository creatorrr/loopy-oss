# Refactor validation

The implementation is on `refactor/repo-organization` in the isolated
`reachy-organized` checkout. The original checkout, its uncommitted research
artifacts, and the robot runtime were not changed.

## Audit corrections

The follow-up audit found and repaired four Pi subprocess calls to the removed
flat CLI, stale coordinator probe imports, a wake-skill import path, and direct
execution of evaluation tools that depended on pytest adding the tests folder.
Test fixture imports now use the `tests` package explicitly. The research import
helper is idempotent. Wheels and source distributions now include the character
sheet. Current documentation links and commands were repaired.

Two pre-existing test problems were reproduced or inspected against the original
checkout. Sixteen settings tests used an expired pricing card; they now use
explicitly synthetic dates in a temporary test fixture. Production expiry checks
and archived pricing data are unchanged. A microphone-failure test expected the
old fatal-shutdown behavior and waited indefinitely; it now verifies the current
contract: voice is disabled, motion stays disabled after motor degradation,
controls remain available, and an explicit stop closes resources.

## Verification

The final complete Python run passed **1,703 tests**, with **one skipped**
(the optional external motion dataset is not installed), zero failures and zero
setup errors, in 231.20 seconds. The 12 warnings are existing PyGObject/pkgutil
deprecation warnings. No production thresholds were relaxed to obtain this result.
An earlier full run found one remaining stale service-fixture path; that was
fixed before this final run.

Additional verification:

- All 198 coordinator tests, TypeScript compilation, and Prettier checks pass.
- A clean TypeScript output directory imports without old compiled files.
- Editable installation, all three command entry points, character-sheet and
  sound-resource access work from outside the checkout without PYTHONPATH.
- Wheel and source-distribution builds include the character sheet.
- Four new path/entry-point tests include a real Node-to-Python subprocess using
  a fake private-socket backend; no hardware or provider is contacted.
- The 18-scenario Python/Node/SQLite integration rehearsal passes with internet
  transport blocked. The synthetic app rehearsal uses one motor writer and
  closes cloud resources.
- All 77 media/wake-ingress checks and 14 motor-transport/native-worker checks pass.
- Ruff, Python compilation, protocol freshness, lockfile consistency, and
  whitespace checks pass. Current documentation links resolve.

The audit environment retains Python 3.12.14 and the existing dependency
installation, with a separate editable package installation. Native tests need
C++, zlib, GL/GLib, GStreamer typelibs/plugins, and the installed collision-library
package path. The detector retains its separate MediaPipe environment. These
are local test-environment settings, not production dependency changes.

## Preserved boundaries and remaining work

The SDK submodule, model/geometry assets, recorded JSON evidence, saved settings,
and production pricing cards are unchanged. Character-sheet and prompt text,
structured-read service implementations, Gemini configuration/continuation
contracts, and ER accounting retain their prior content or executable bodies.
The lockfile changes only the local project from virtual to editable.

The original cleanup plan is still only partially implemented. Deeper
host/provider/ER/motion decomposition, production recording-launcher extraction,
test subdivision, and remaining research curation are follow-up work. This audit
validates the implemented reorganization; it does not claim those tasks are done.
No physical motion, audible continuity, provider acceptance, deployment, or
managed runtime restart was attempted.
