---
name: gemini-3-8-live
description: >
  Implement against the Gemini 3.8 Live API (WebSocket BidiGenerateContent):
  session setup, idle vs turnComplete, interaction_status, NON_BLOCKING tools,
  PCM audio rates, and image/video realtime_input. Covers gemini-3.8-live and
  gemini-3.8-live-extended-thinking. Trigger on gemini-3.8-live,
  gemini-3.8-live-extended-thinking, Gemini Live API, Live WebSocket,
  BidiGenerateContent, interaction_status, NON_BLOCKING tools, or /gemini-3-8-live.
  Not a Reachy motion skill — protocol only; see the overlay at the end for
  this repo's Intent enqueue.
---

# Gemini 3.8 Live API

API protocol skill. Official sources (snapshot ~2026-09-15…18) are listed in [references/protocol.md](references/protocol.md). Do not invent endpoints, event names, sample rates, or fields. If a fact is not in those docs, omit it or mark unknown.

Load this skill when connecting to Gemini Live, implementing `client.aio.live.connect`, handling `interaction_status` / `turnComplete`, declaring `NON_BLOCKING` tools, or sending camera frames on a Live session.

## Pick a model

| ID | Use when |
|---|---|
| `gemini-3.8-live` | Low-latency voice; one spoken reply per user turn; `turnComplete: true` is idle. Omit `thinkingConfig`. |
| `gemini-3.8-live-extended-thinking` | Multi-step reasoning, slow tools, spoken fillers while tools run. **Idle is `interaction_status == IDLE`, not `turnComplete`.** |

Full comparison (tools, thinking levels, fillers): [references/thinking.md](references/thinking.md).

Both accept **text, images, audio, video** in and **text + audio** out. Native audio sessions must use `responseModalities: ["AUDIO"]`. Need a transcript → enable output audio transcription; do not switch the response modality to TEXT.

## Setup

1. **SDK (default for Python):** `google-genai` → `client = genai.Client()` (reads `GEMINI_API_KEY`; never print it) → `async with client.aio.live.connect(model=..., config=...)`.
2. **Raw WebSocket:** first client message **must** be `BidiGenerateContentSetup`. Wait for `setupComplete` before sending anything else. Default URL is **v1beta** (API reference + get-started-websocket). The Thinking page still shows **v1alpha** — do not default to it. URLs and auth: [references/protocol.md](references/protocol.md).
3. **Required config:** `model`, `response_modalities=["AUDIO"]`, `speech_config` / voice. For extended thinking, also `thinking_config` with `thinking_level` `low` \| `medium` \| `high` (`MINIMAL` / `minimal` is not supported).
4. **3.8 gotchas:** omit `thinking_config` on `gemini-3.8-live` (error if set). Proactive audio is permanently on — `proactive_audio: false` errors. Do not send `enable_affective_dialog` (removed). Default turn coverage is `TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO` (every video frame is billed/context — send frames only when needed).

## Message loop

Keep the receive loop running for the life of the session. One server JSON object has **exactly one** of `setupComplete` | `serverContent` | `toolCall` | `toolCallCancellation` | `goAway` | `sessionResumptionUpdate` (plus optional `usageMetadata`).

**Idle (the bug this skill exists to prevent):**

- `gemini-3.8-live`: `serverContent.turnComplete == true` means the model finished speaking and is idle.
- `gemini-3.8-live-extended-thinking`: `turnComplete: true` means **that utterance** finished. The server may still be reasoning or waiting on tools. Treat idle **only** when `interaction_status` / `interactionStatus` is `IDLE`. `IN_PROGRESS` → keep listening (more audio, more tool calls). Sequences: [references/thinking.md](references/thinking.md).

Read status from the SDK message (`message.interaction_status` in the official thinking example) **and** `message.server_content.interaction_status` if present. JSON uses camelCase `interactionStatus`.

## Tools

Live API does **not** auto-execute functions. On `toolCall`, run locally and reply with `toolResponse` / `session.send_tool_response`, matching each `id`.

| Model | Declarations |
|---|---|
| Extended thinking | **Every** function **must** have `"behavior": "NON_BLOCKING"`. `BLOCKING` is a hard error. Function scheduling (`SILENT` / `WHEN_IDLE` / `INTERRUPTED`) is **not** supported. |
| `gemini-3.8-live` | `NON_BLOCKING` is the Live default; `BLOCKING` still works. Scheduling on the **FunctionResponse** is supported. |

`NON_BLOCKING` handler: enqueue work, return a `FunctionResponse` **quickly**. The model keeps speaking/reasoning; do not await HTTP or other long I/O inside the receive callback.

JSON + scheduling enums: [references/protocol.md](references/protocol.md).

## Audio

Verified against current Live overview + capabilities + thinking pages:

- **In:** raw 16-bit PCM, little-endian, native **16 kHz**, MIME `audio/pcm;rate=16000`. Server resamples other rates if you set the MIME rate.
- **Out:** raw 16-bit PCM, little-endian, **24 kHz** (`audio/pcm;rate=24000` on `inlineData`).
- Stream on `realtimeInput.audio` / `session.send_realtime_input(audio=...)`.
- Pause the mic (automatic VAD): send `audioStreamEnd` to flush. If you disable automatic VAD, send `activityStart` / `activityEnd` instead; do not send `audioStreamEnd` in that mode.

## Images and video

These Live models take vision on the **same** session (unlike GPT-Live-1). Send frames as JPEG or PNG on `realtimeInput.video` / `send_realtime_input(video=...)`. Documented cap: **max 1 FPS**. Overview also lists images as JPEG ≤ 1 FPS. There is no separate `realtimeInput.image` field in the Live reference — frames go on `video`.

Throttle frames (especially while the model is speaking). Session duration, compression, and resumption: [references/protocol.md](references/protocol.md#limits).

## Cancellation, barge-in, close

- Default activity handling is barge-in (`START_OF_ACTIVITY_INTERRUPTS`). On `serverContent.interrupted == true`, stop playback and drop the queued audio.
- Interrupted turns skip `generationComplete` and go `interrupted` → `turnComplete`. Pending tools arrive as `toolCallCancellation` with `ids[]`.
- `send_client_content(..., turn_complete=true)` **unconditionally interrupts** generation.
- Connection lifetime is ~10 minutes. Handle `goAway.timeLeft`, then resume with a stored `sessionResumption` handle (valid 2 hours after last termination).
- Close: leave the `async with` / call `session.close()`.

## Failure modes

- Treating `turnComplete` as idle on extended thinking (session still `IN_PROGRESS`).
- `BLOCKING` tools or omitted `behavior` on extended thinking.
- Setting `thinking_config` on `gemini-3.8-live`.
- `proactive_audio: false` or `enable_affective_dialog` on 3.8.
- Sending extra messages before `setupComplete`.
- Using the ephemeral-token URL (`BidiGenerateContentConstrained?access_token=`) with a long-lived API key, or putting an API key in client-side JS (use ephemeral tokens for browsers).
- Assuming TEXT response modality on native audio.

More: [references/protocol.md](references/protocol.md#failure-modes).

## Python loop (SDK)

Match official examples (`google.genai` / `client.aio.live.connect`). Do not invent a wrapper library.

```python
import asyncio
from google import genai
from google.genai import types

MODEL = "gemini-3.8-live-extended-thinking"
client = genai.Client()  # GEMINI_API_KEY in the environment

search_flights = types.FunctionDeclaration(
    name="search_flights",
    description="Searches for available flights to a destination.",
    behavior="NON_BLOCKING",
    parameters={
        "type": "OBJECT",
        "properties": {"destination": {"type": "STRING"}},
        "required": ["destination"],
    },
)

config = types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    speech_config={
        "voice_config": {"prebuilt_voice_config": {"voice_name": "Puck"}}
    },
    thinking_config=types.ThinkingConfig(thinking_level="low"),
    output_audio_transcription={},
    tools=[types.Tool(function_declarations=[search_flights])],
)

async def run(pcm16k_iter, play_pcm24k, flush_playback, run_tool) -> None:
    async with client.aio.live.connect(model=MODEL, config=config) as session:
        async def send_audio():
            async for chunk in pcm16k_iter:
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
                )

        async def recv():
            async for message in session.receive():
                status = getattr(message, "interaction_status", None)
                sc = message.server_content
                if sc is not None:
                    status = status or getattr(sc, "interaction_status", None)
                    if sc.interrupted:
                        flush_playback()
                    if sc.model_turn:
                        for part in sc.model_turn.parts or []:
                            if part.inline_data:
                                play_pcm24k(part.inline_data.data)
                    # turn_complete is not idle on this model — wait for IDLE
                if message.tool_call:
                    responses = []
                    for fc in message.tool_call.function_calls:
                        # run_tool must enqueue and return immediately (no HTTP/I/O).
                        result = run_tool(fc.name, dict(fc.args or {}))
                        responses.append(
                            types.FunctionResponse(
                                id=fc.id, name=fc.name, response={"result": result}
                            )
                        )
                    await session.send_tool_response(function_responses=responses)
                if message.go_away is not None:
                    break
                # status == "IDLE" → ready for the next user utterance; keep receiving

        await asyncio.gather(send_audio(), recv())
```

For `gemini-3.8-live`: drop `thinking_config`, and `turnComplete` **is** idle. Raw WebSocket JSON: [references/protocol.md](references/protocol.md).

## This repo (Reachy)

Gemini is the vision-capable live session. In this hackpad it owns Stewart head 6-DoF + body yaw. Tool handlers **enqueue frozen Intents** and return; they must **not** call `set_target()`. The 50 Hz motor writer started by `loopy_app.py` is the only motor writer; the Live client is `loopy_gemini_runtime.py`.
