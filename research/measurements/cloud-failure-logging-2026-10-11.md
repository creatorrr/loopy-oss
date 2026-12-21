# Cloud-failure diagnostics — 2026-10-11

The prior attended run recorded gemini_transport_lost, then close_timeout; the
provider close code/reason was discarded. This change captures future failures
at the send/receive/close boundary without changing fault recovery semantics.

Each transport diagnostic records phase, exception class, received/sent close
codes and sanitized reasons, timestamps, last packet kind/size, and latest
video packet size. Payloads and exception string dumps are excluded; credential
patterns, URLs, long token strings and echoed structured payloads are redacted.
Only the most recent eight records are included in private status.

Supervisor snapshots expose primary_fault separately from the latest fault,
so a cleanup timeout does not erase the originating error. Explicit sleep or
a new wake clears the retained primary fault as part of normal acknowledgement.
The provider also reports its close phase; timeout logs distinguish waiting
for tasks, audio admission, or the WebSocket close. Pi's system feed shows the
transport failure and primary-to-cleanup fault chain, with full safe metadata
in expanded details. The Overview now includes provider faults too.

Validation: 196 Python runtime/provider/host/app tests passed, followed by six
focused transport/redaction checks after adding echoed-payload redaction.
143 coordinator/Pi tests passed. Ruff, formatting and build checks passed.
The missing close reason for the old incident cannot be reconstructed.

Loaded successfully with managed restart receipt
`de811a8e-eabf-479e-a6c3-65ffb215a0fd`, preserving revision 8. Loopy is asleep
and measured tucked. Recording: ~/loopy-data/sessions/20261011T064816Z-managed/.
No live disconnect was deliberately induced.
