# Gemini camera trial — 2026-09-20

User requested switching to Gemini vision after Marin's second rapid round:
barge-in was still poor. Prompt tuning is not an accepted interruption fix.
Marin closed with an acknowledgment and normal parking; motors remain enabled.

This is a separate visual trial, not the matched voice-only comparison.
Gemini extended thinking LOW, Laomedeia, native Google Search; same bounded
motion writer, 1600 ms playback reserve and explicit interruption handling.
Camera frames go to Gemini through `realtimeInput.video`: JPEG, maximum 640 px
longest side, quality75, at most1 FPS, 0.5 FPS during audible speech. Encoding
runs outside the asyncio loop. No image/frame contents or room audio are saved.
The prompt describes actual camera access and does not claim face tracking.
Missing frames for5 s stop the trial. Context compression enables four-minute
audio/video sessions; automatic resumption remains out of scope.

Protocol: [video field](https://ai.google.dev/api/live#BidiGenerateContentRealtimeInput),
[session compression](https://ai.google.dev/gemini-api/docs/live-api/session-management).

Run after checking single ownership and expected robot identity:

```sh
GST_PLUGIN_PATH="/opt/gst-plugins-rs/lib/x86_64-linux-gnu${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" \
  .venv/bin/python scripts/compare_live_voice.py --provider gemini --vision \
  --run --seconds 240 --output /tmp/loopy-gemini-vision1.jsonl
```

1. Hold an ordinary object in view: “What am I holding? One visible detail.”
2. Replace or rotate it: “What changed?” Wait two seconds before asking.
3. “Please nod once, then tell me a short story about this object.” Interrupt:
   “Stop. Just tell me its colour.”
4. Remove the object: “Can you still see it, or are you remembering it?”

Report visual accuracy/update, honest uncertainty, visible nod, interruption,
and speech completeness. Frames sent are transport evidence, not vision acceptance.

Validation:150 focused tests passed before the first visual trial. Gemini setup
acknowledged; round ready14:39:06SGT. The shared checkout includes another agent's
pending audio interruption/body lifecycle changes; comparison commits preserve
that integration and are not a standalone release of those companion modules.

## User verdict

After the first visual round, the user reported: “that worked! i think gemini
clearly is a winner here”. Select Gemini extended thinking LOW / Laomedeia as
the preferred primary live audio/vision loop for the next implementation layer.
This follows the earlier slight Marin voice-polish preference and repeated
poor Marin barge-in reports. It is an application choice grounded in the user's
combined experience, not a controlled claim of universal model superiority.

The user accepted the visual experience overall; they did not supply separate
scores for each object task, nod, or interruption. Do not invent those verdicts.
This does not yet select the deeper reasoning backend or validate dual-agent
coordination, local wake word, on-robot deployment, or long-run reliability.
Next architectural step: keep the local body/audio owner and make Gemini its
primary live session; introduce background reasoning behind explicit task/result
messages, with no second speaker or motor writer. That is a design direction,
not additional implementation authorized by this feedback alone.

User then requested immediate stand-down. The operator stop closed Gemini's
transport, canceled capture/playback/motion tasks and completed normal parking.
At14:42:35SGT, the app lock was free, no managed app was active, expected hardware
identity and daemon readiness were confirmed, and motors remained enabled.
No torque or gain changes. Run metadata and the user's verbatim verdict are in
`research/measurements/rapid-acoustic-2026-09-20/gemini-vision1*`.
