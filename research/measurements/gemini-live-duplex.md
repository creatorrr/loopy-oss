# Gemini Live Duplex simulator evidence

[Migration RFC](../gemini-live-duplex-rfc.md) · [Protocol guide](../../.agents/skills/gemini-live-duplex/SKILL.md)

**Verdict: keep the simulator gate.** The real service accepted the Loopy
integration. Timing and correctness of unsolicited speech remain unqualified.
These observations come from synthetic inputs, with no physical robot, people,
user recordings or real camera scenes.

| Exercise | Observation |
| --- | --- |
| Raw interaction creation | The service rejected string-valued maxItems in the queue_moves schema. Numeric minItems/maxItems and lowercase types worked with the Loopy tool set. |
| Duplex provider, fake speaker sink, real API | Sent a synthetic request for cat café names, then interrupted with a request for dog names. The model yielded and suggested dog names. The provider recorded eight JPEG sends and 935,040 received PCM bytes. Frame sends alone do not establish visual understanding. |
| Host, file-backed SimAudio, real API, synthetic persistence acknowledgments | A context-only handoff before the first utterance initially failed because the history loader rejected cursor zero. Allowing the prepared empty manifest fixed it. A silent color update produced no speech in the observed window. |
| Pending book-club answer, same setup | The initial implementation stayed silent through the observation window. After removing the legacy wait instruction, a run produced an incorrect book-list fragment. After putting pending updates first, the model said “Tuesday at seven PM. That's the book club time.” First estimated playback came 14.1 s after activation, following a 2.4 s replacement. The run ended before transcript closure. Single runs cannot attribute the changes to prompt ordering or demonstrate reliable completion. |
| Full app, loopback Reachy mockup, file audio, Chord, real API | Started asleep, woke via the control socket, accepted synthetic microphone audio, completed one fresh handoff, produced simulated speaker audio and accepted sleep. At inspection Chord had acknowledged all 36 source records. Final counters showed zero microphone and speaker frame drops, two microphone discontinuities and zero SDK overruns. Motion and camera were disabled. |

## Reproduction and remaining checks

For deterministic coverage run the Duplex and history integration tests.
They exercise concurrent transcripts, reconnection, tool deduplication, stale
updates, three sequential replacements, and speech arriving during replacement.

For the real app use the [simulator instructions](../../docs/operation.md).
Start a local mockup daemon with media disabled. Use a private scratch directory
for the control socket, Chord socket, database and simulated audio. Place a mono
16 kHz PCM16 WAV in its mic directory after wake. Inspect speaker.wav and
the live history status. Keep the session short and end with sleep. Each
interaction consumes service quota and may incur charges.

Before release measure readiness-to-playback delay, update recall, answer
correctness and microphone discontinuities on matched runs. Exercise actual
server drains, activity withdrawal while a tool is running, a memory correction,
echo and attended speech-linked gestures. No physical acceptance or default
migration is claimed.
