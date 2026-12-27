# Loopy v1

The first release is for one person, their existing Mac and their Reachy Mini Wireless.
Use [Play and End](docs/operation.md#play-on-the-configured-mac) for ordinary use.
Keep one working app and one Python motor writer. Spend development time on
interactions the owner can feel. Reopen a comparison when play exposes a gap.

## Decisions

| Work | Decision | What belongs in Play |
| --- | --- | --- |
| Conversation | Adopt | The owner selected [GPT-Live 1.2](research/measurements/gpt-live-1.2-play-2026-12-20.md) with Marin, high speech eagerness, WebRTC audio and video, local delegation, interruption and reconstructed history. Use Chord for research. |
| Embodiment | Adopt | [Gemma v62](research/body-gym/releases/v62.md), expressive listening, timed speech gestures, visible greetings, face pursuit, mirrored tilt and distance, torso alignment and idle movement. Keep eye contact through acquisition and fit the tilt to the available clearance. |
| Physical instructions | Finish in Play | A settled simple request or a Live tool call supplies the v8 movement family, size, speed, cycles and endpoint. Admit it once. The writer fits the path to the current posture. Gemma handles open requests. Named performances use the cached recorded libraries. Check what actually moves. |
| Objects | Finish in Play | ER points on current images, the camera-rate tracker follows, and a short search can look back, check nearby views and acquire a fresh observation. Check a moved toy, an occlusion, a look away and a deliberate cancellation. Forget the image on sleep. |
| Companion | Finish in Play | Chord, Pi, memory, tasks, daydreaming, spontaneous expression, identity gallery, diarization and named speakers. Validate personal recall and paid research separately. |
| Development loop | Adopt | Mac test partner, private diagnostic memories, real microphones, measured motion and bounded cleanup. Ask the owner for subjective judgments and physical changes to the scene. |
| Gemini and Duplex | Keep selectable | Gemini 3.8 Live Extended Thinking at LOW with Laomedeia remains the rollback option with native search and sound tools. Keep Duplex in the simulator. Revisit a comparison if ordinary play exposes a gap. |
| Voice and body coordination | Adopt | Share intent and conversational cues with Gemma. Send silent start and outcome messages for deliberate actions or substantial observed gestures. Keep continuous gaze, swaying and speech phrasing local. Test speech and motion on independent clocks. |
| More expressive body training | Independent | Keep v62 until a successor improves live expression and passes the same movement requests. |
| Qwen readers, alternate grounding, classic body, silent stub, ER-only gestures, older adapters and trajectory generators | Freeze | Keep the research, pinned releases, commands and rollback paths. No bake-off for v1. |
| Atlas, room mapping, simulator worlds, training gym, long-term object maps | Freeze | Use existing fixtures for reproductions. Persistent spatial memory is outside v1. |
| Concurrent motor writers, competing gesture planners on the same turn, repeated tiny probes, exhaustive historical checklists and manual waypoint programming | Drop from v1 | Keep the evidence and alternatives. No second device owner or mandatory repetition of old trials. |

## Release check

1. Start from a powered, clear robot. Run Play, talk, interrupt, request a dance, nod twice quickly, then three times slowly. Try a directional hold and release. Confirm measured motion, face return and audible replies.
2. Follow a named toy, look away, find it again, hide and move it, then show it. Check fresh targeting and cancellation on a new instruction. A hidden object remains unconfirmed.
3. Speak with Loopy about a previous session, let her initiate, sleep by voice, wake by name, then End. Confirm the measured tuck, all nine torque readings off and host exit. Try Play again.
4. Record short outcomes in [the current checklist](research/testing-todo.md). Tag a first release only after the integrated session works. Keep failed and untested capabilities visible.

## First play feedback, December 20

* Keep GPT-Live 1.2 on voice and Gemma v62 on the body. Give faces a little
  room to move, protect intentional looks and make expression slightly quicker.
  A deliberate gesture or hold gets the head until it finishes or is released.
  Mirror a tilt even when an antenna is busy. Allow a brief pitch adjustment
  for a gesture at high gaze, then resume eye contact.
  Keep the endpoint of a single turn. Let a new instruction, including a
  named search, take over. Use torso assist to keep the neck free.
* Keep Chord on background work. Use GPT-6.2 Astra with high effort and
  Ultrafast service for the delegate. Check web access against a real source.
* Add targeted reading of small screen text and a separate Loopy MemStore
  connection. Keep the existing local notebook, scope lookups to the current
  conversation and only send a note to MemStore on a deliberate save. Use
  separate personal and workspace check-ins. Keep rollups on the personal
  connection and confirm changes by voice. Keep memory quiet in conversation.
  Bring up the relevant detail without narrating the lookup.
* Give the voice a complete, compact rendering of the character and describe
  only the capabilities that are actually available. Reply in English with
  every speaker, including in multilingual groups. She understands Hindi too. Use she and her for Loopy.
* Let Loopy leave short notes for her programmers, spontaneously during
  reflection or on request. Read them locally with `loopy feedback`.

See the [results and remaining checks](research/measurements/play-feedback-2026-12-21.md)
and the [spoken examples](docs/operation.md#memstore-and-rollups).

[Prior implementation plans](docs/history/implementation-plans.md) and the
[earlier test backlog](research/testing-history-2026-10.md) preserve the experiments.
