# Gemini Live directing Loopy’s conversational body

Gemini Live Extended Thinking at LOW and the v48 timing-only E4B controller relayed five of five explicit movement requests within their respective turns. The earlier prompt and tools relayed three of five on the same recordings. The largest difference was a compound request to keep the head still while becoming more curious, followed by permission to move again.

| Spoken request | Earlier prompt and tools | Current prompt and tools |
| --- | --- | --- |
| Tilt right and hold | Requested right tilt and hold | Requested right tilt and hold |
| Nod twice and say yes | Requested two nods | Requested two nods |
| Do the two nods again | Requested a fresh pair | Requested a fresh pair |
| Keep still while talking and become more curious | Neither instruction arrived in this turn | Requested a hold across interruptions and separately set curious demeanor |
| You can move again | The preceding hold arrived in this turn | Released the hold |

The Mac ran the normal Loopy app, a local mockup daemon, an Atlas library room rendered from the head camera, the learned controller, and a real Gemini Live connection. Synthesized speech entered through the simulator microphone. Output went to files. The experiment recorded outgoing microphone data, transcripts, tool arguments, playback timing and sampled simulator poses. Each request had approximately 13 seconds before the next recording. A call scored when it preserved the requested movement, including count, side or hold as applicable. A late call counted in the window where it actually arrived. [Audio fixtures](/home/diwank/loopy-data/experiments/loopy-live-system1-aerz8n31/fixtures.json) · [Per-turn results](/home/diwank/loopy-data/experiments/loopy-live-system1-aerz8n31/body-contract-results.json)

During the current Extended Thinking tilt trial, measured roll went from +6.73° to +12.00° and ended there. Yaw stayed within 0.01° of zero. The earlier setup also reached +12°. The two nod rows above score the instructions Gemini sent. The experiment did not count completed pitch cycles. The five requests used one voice and one room and do not establish a latency or general reliability advantage.

## Other configurations

The non-thinking model used a simpler tool form that lets a person's movement default to a request. Across three short sessions with this form, four of five recordings reached Gemini. Three of those four produced a faithful handoff. The right tilt and hold reached +12° with negligible yaw. The repeat and the stillness-plus-curiosity request also reached System 1. On the initial double nod, Gemini transcribed “not twice” and called the tool with the nod attached to its own spoken “yes.” The release recording produced no outgoing microphone speech. An earlier session timed out during body startup before receiving test speech.

An exploratory v50 Extended Thinking session relayed one of three requests in the intended window. The tilt arrived during the subsequent stillness request. Release arrived on time. A v48 Extended Thinking variant that made the tool’s purpose optional relayed three of five within their windows. The everyday checkpoint selection remains v48. [Checkpoint selection and held-out motion results](body-gym-convergence-2026-11-24.md)

## Runtime checks

Controller tests replay both arrival orders for a local gesture and a matching Gemini speech cue. Each admits one trajectory for the same phrase, and an explicit repeat admits a new trajectory. For a nod, yaw or antenna displacement alone cannot produce a measured-nod receipt. Other checks cover an ambiguous quote, a playback cut, persistent demeanor through a hold and interruption, release, sleep reset, and the tool declarations for each Live model. [Controller tests](../../tests/test_body_policy.py) · [Provider tests](../../tests/test_gemini_runtime.py)
