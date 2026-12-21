# Cached Qwen behavior Shadow — 2026-10-11

The user selected `Qwen3.8-35B-A3B-Q6_K.gguf` and requested Behavior Shadow.
The launcher's legacy `~/dgemma-reads/models/` location was empty, but the exact
29,208,731,296-byte GGUF was already present in the local Hugging Face cache:
`models--empero-ai--Qwen3.8-35B-A3B-Distill-GGUF/snapshots/b1f9d1dcc3de8aa867669b0ab919384aeeb9b8d5/`.
The earlier missing-file diagnosis missed that cached copy.

The launcher now checks the local cache for the same model when its legacy path
is absent. No download or model substitution occurs. The matching vision
projector is absent, so the launcher starts a text-only service. This is enough
for the selected text-only behavior Shadow setting; face matching and image
reads remain unavailable until their projector is installed.

The first cached-model start exceeded the manager's 120-second dependency
deadline and was stopped. The manager deadline now matches the launcher's
bounded 600-second cold-load window. On retry, the model loaded in about 120
seconds, then the API and robot backend started. Manager configuration tests:
19 passed. Shell syntax, Ruff and diff checks passed.

Restart receipt `db4a5f59-e2b1-451a-a541-9fe4e958172b` completed with no blocks,
revision 16, behavior requested/loaded Shadow and Ready. Session:
`~/loopy-data/sessions/20261011T120932Z-managed/`. Loopy stayed asleep.
The API at `127.0.0.1:8080` reports the exact selected GGUF path, status ok,
n_probs 64. Two synthetic requests through the real behavior schema, with
think=never, classified a direct attention request as addressed/act=address,
taking 1.264 and 0.929 seconds. These are wiring checks, not accuracy or
attended behavioral validation. The trace is configured at
`~/loopy-data/behavior-shadow-20261011.jsonl` and is written when the controller
closes. Other saved behavior flags and the existing confidence gate were retained.

## Cached vision projector added

The user subsequently downloaded `mmproj-Qwen3.8-35B-A3B-F16.gguf` into the
same Hugging Face snapshot. The launcher now finds that cached projector too.
The first restart exposed a port handoff race: the new model started before
the old managed launcher and its children finished exiting. The manager now
waits for the verified owned launcher to exit before starting replacements,
retains ownership on a shutdown timeout, and never signals reused PIDs. The
launcher also ends a failed start promptly if its model process exits.
All 22 manager tests, shell syntax, Ruff and diff checks passed.

Restart `da259f8d-1c03-4d64-ae87-8deed494e05d` loaded both cached files and
left Behavior Shadow Ready, Loopy asleep, revision 16, session
`20261011T121711Z-managed`. The model reports vision=true. The existing synthetic
color-card probe passed first, repeated, shuffled, and concurrent image/text
requests. Image times: 1.073, 0.940, 0.511, 1.387 seconds; concurrent text 1.202
seconds. Full local output: `/tmp/loopy-projector-image-probe.json`.
This checks the image protocol, not face recognition accuracy. No gallery was
enrolled, no visual behavior input was enabled, and no download was performed
by the assistant.

Later the saved model selector was changed to `q6`, which names the uninstalled
dense 27B fallback, and Shadow correctly became blocked. Restored `distill`, the
user-requested cached 35B Q6_K, while preserving the other settings. Apply
`943ea365-0eb3-42d0-bd7f-146ba852f53e` completed at revision 19, Shadow Ready,
no blocks, asleep in session `20261011T122227Z-managed`. Pi now displays
`35B Q6_K` and `27B Q6_K` for the two model choices, including Apply previews;
the interpretation-gate preset is unchanged. 17 Pi session tests and build
passed. Existing open Pi instances need their next extension reload for the
new value labels.
