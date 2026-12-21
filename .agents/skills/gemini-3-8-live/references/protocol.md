# Gemini 3.8 Live — protocol reference

Copy-paste JSON, URLs, and session limits. Rules of thumb live in [SKILL.md](../SKILL.md). Idle / thinking / NON_BLOCKING sequences live in [thinking.md](thinking.md).

Docs snapshot: 2026-09-15…18. Re-fetch if implementing much later.

## Official sources

- [Gemini 3.8 Live](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live)
- [Gemini 3.8 Live Extended Thinking](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live-extended-thinking)
- [Live API overview](https://ai.google.dev/gemini-api/docs/live-api)
- [Thinking in the Live API](https://ai.google.dev/gemini-api/docs/live-api/thinking)
- [Get started (WebSocket)](https://ai.google.dev/gemini-api/docs/live-api/get-started-websocket)
- [Get started (GenAI SDK)](https://ai.google.dev/gemini-api/docs/live-api/get-started-sdk)
- [Capabilities](https://ai.google.dev/gemini-api/docs/live-api/capabilities)
- [Tool use](https://ai.google.dev/gemini-api/docs/live-api/tools)
- [Session management](https://ai.google.dev/gemini-api/docs/live-api/session-management)
- [WebSockets API reference](https://ai.google.dev/api/live)
- [Ephemeral tokens](https://ai.google.dev/gemini-api/docs/ephemeral-tokens)
- Python SDK: `google-genai` — [`client.aio.live.connect`](https://googleapis.github.io/python-genai/genai.html)

Live API is **Preview**.

## WebSocket URLs

Default this skill to **v1beta** (API reference + get-started-websocket, both the protocol docs).

API key (server-to-server). Pass `key` as a query param. Never log the URL with the key expanded.

```
wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=$GEMINI_API_KEY
```

Ephemeral token (browser / client-to-server). Token as `access_token` **or** HTTP `Authorization: Token <token>`:

```
wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained?access_token=$TOKEN
```

Thinking page (2026-09-15) still prints **v1alpha** `...v1alpha.GenerativeService.BidiGenerateContent?key=$API_KEY` for both 3.8 models. Treat that as a doc split, not the default. The Python SDK picks the endpoint; do not hardcode alpha unless you are matching that page on purpose.

`google.genai.Client()` reads `GEMINI_API_KEY`. Mint ephemeral tokens from a backend (`client.auth_tokens.create`); defaults ~1 minute to start a session (`newSessionExpireTime`), ~30 minutes of messages (`expireTime`). Tokens work on Live **v1beta** only.

## Client and server messages

Client JSON has **exactly one** of:

| Field | Type | When |
|---|---|---|
| `setup` | `BidiGenerateContentSetup` | First message only |
| `clientContent` | `BidiGenerateContentClientContent` | Incremental turns (`turns[]`, `turnComplete`). Interrupts generation. |
| `realtimeInput` | `BidiGenerateContentRealtimeInput` | Streaming audio / video / text. Fields: `mediaChunks[]`, `audio`, `video`, `text`, `activityStart`, `activityEnd`, `audioStreamEnd`, `mediaResolution`. |
| `toolResponse` | `BidiGenerateContentToolResponse` | `functionResponses[]` matching tool-call `id`s |

Wait for `setupComplete` before the other three.

Server JSON: optional `usageMetadata`, otherwise **exactly one** of `setupComplete` | `serverContent` | `toolCall` | `toolCallCancellation` | `goAway` | `sessionResumptionUpdate`.

`BidiGenerateContentServerContent` fields used in this skill: `modelTurn`, `turnComplete`, `generationComplete`, `interrupted`, `inputTranscription`, `outputTranscription`, `waitingForInput`, `interactionStatus`.

`interactionStatus` enum, where it appears, and idle rules: [thinking.md](thinking.md).

## Setup JSON

`BidiGenerateContentSetup` fields (reference): `model`, `generationConfig`, `systemInstruction`, `tools[]`, `realtimeInputConfig`, `sessionResumption`, `contextWindowCompression`, `inputAudioTranscription`, `outputAudioTranscription`, `proactivity`, `historyConfig`.

`generationConfig` includes `responseModalities`, `speechConfig`, `mediaResolution`. Thinking-page raw JSON nests `thinkingConfig` under `generationConfig`. The Python/JS **SDK** flattens `response_modalities`, `speech_config`, `thinking_config` onto `LiveConnectConfig` (that is what SKILL.md uses). Get-started-websocket also shows flattened `setup.responseModalities`. Prefer the SDK shape in Python; if sending raw JSON, copy the thinking-page nesting below.

Extended thinking (from the Thinking page):

```json
{
  "setup": {
    "model": "models/gemini-3.8-live-extended-thinking",
    "generationConfig": {
      "responseModalities": ["AUDIO"],
      "speechConfig": {
        "voiceConfig": {
          "prebuiltVoiceConfig": { "voiceName": "Puck" }
        }
      },
      "thinkingConfig": { "thinkingLevel": "LOW" }
    },
    "tools": [{
      "functionDeclarations": [{
        "name": "searchFlights",
        "description": "Searches for flights between cities.",
        "behavior": "NON_BLOCKING",
        "parameters": {
          "type": "OBJECT",
          "properties": { "destination": { "type": "STRING" } },
          "required": ["destination"]
        }
      }]
    }]
  }
}
```

`gemini-3.8-live` (same page): same envelope, model `models/gemini-3.8-live`, **no** `thinkingConfig`, tools optional. Voice names in docs: `Puck`, `Kore` (native audio uses the TTS voice list).

Ack:

```json
{ "setupComplete": {} }
```

SDK equivalent is `types.LiveConnectConfig(...)` in SKILL.md. `thinking_level` values and casing: [thinking.md](thinking.md).

## Realtime input

Sample rates and PCM format: SKILL.md (Audio). MIME strings on the wire:

```json
{
  "realtimeInput": {
    "audio": {
      "data": "<base64>",
      "mimeType": "audio/pcm;rate=16000"
    }
  }
}
```

Text:

```json
{ "realtimeInput": { "text": "Hello, how are you?" } }
```

Video / image frames (JPEG or PNG, max 1 FPS). Field name is `video`:

```json
{
  "realtimeInput": {
    "video": {
      "data": "<base64 jpeg or png>",
      "mimeType": "image/jpeg"
    }
  }
}
```

SDK:

```python
await session.send_realtime_input(
    audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
)
await session.send_realtime_input(
    video=types.Blob(data=frame, mime_type="image/jpeg")
)
await session.send_realtime_input(text="Hello, how are you?")
# mic pause, automatic VAD:
await session.send_realtime_input(audio_stream_end=True)
```

Output audio arrives as `serverContent.modelTurn.parts[].inlineData` with `mimeType` `audio/pcm;rate=24000` (base64 on the wire; SDK may already decode `part.inline_data.data`).

Enable transcripts in setup: `inputAudioTranscription` / `outputAudioTranscription` (SDK: `input_audio_transcription={}`, `output_audio_transcription={}`).

## Client content vs realtime

- `realtimeInput`: continuous, VAD-derived turns, optimized for latency. Ordering vs `clientContent` is not guaranteed.
- `clientContent`: appended to history; a message **interrupts** generation. Roles `user` | `model`. `turnComplete: true` (SDK `turn_complete=True`) **unconditionally interrupts** on 3.8. Without `turnComplete`, the server waits for more messages before responding.

## Tools on the wire

Inbound:

```json
{
  "toolCall": {
    "functionCalls": [
      { "id": "call_123", "name": "searchFlights", "args": { "destination": "Seattle" } }
    ]
  }
}
```

Outbound:

```json
{
  "toolResponse": {
    "functionResponses": [
      {
        "id": "call_123",
        "name": "searchFlights",
        "response": { "output": { "flight": "DL 145", "price": "$145" } }
      }
    ]
  }
}
```

`FunctionDeclaration.behavior` (BidiGenerateContent only): `BLOCKING` wait for the result; `NON_BLOCKING` do not wait. GenerateContent default is `BLOCKING`; **3.8 Live default is `NON_BLOCKING`**. Extended thinking requires `NON_BLOCKING` on every declaration.

`FunctionResponse.scheduling` (NON_BLOCKING only; ignored otherwise; **not supported on extended thinking**): `SILENT` (context only), `WHEN_IDLE` (default; generate when idle), `INTERRUPT` (barge in). `willContinue` marks a generator-style NON_BLOCKING call.

Cancellation (barge-in of a server turn with pending tools):

```json
{ "toolCallCancellation": { "ids": ["call_123"] } }
```

Google Search tool (3.8 Live supports search grounding): `{ "googleSearch": {} }` in `tools`. Code execution, Maps, URL context, file search: **not** supported on these Live models.

## Barge-in, VAD, close

Default `activityHandling`: `START_OF_ACTIVITY_INTERRUPTS`. On `interrupted: true`, stop playback and empty the queue. Interrupted turns: no `generationComplete`; sequence is `interrupted` → `turnComplete`.

Automatic VAD is on by default (`realtimeInputConfig.automaticActivityDetection`). Tune `startOfSpeechSensitivity`, `endOfSpeechSensitivity`, `prefixPaddingMs`, `silenceDurationMs`. Docs recommend `silenceDurationMs` in the 500–800 ms range (internal default ~800 ms); 100–200 ms splits utterances.

Disable automatic VAD → client sends `activityStart` / `activityEnd`. Do not send `audioStreamEnd` in that mode.

`goAway`:

```python
if message.go_away is not None:
    print(message.go_away.time_left)
```

Then reconnect with `session_resumption=types.SessionResumptionConfig(handle=...)`. Handles are valid **2 hours** after last session termination. Store `session_resumption_update.new_handle` when `resumable` is true.

Python close: exit the `async with` (or `await session.close()`). JS: `session.close()`.

## Limits

| Item | Value |
|---|---|
| Input tokens | 131,072 |
| Output tokens | 65,536 |
| Context (native audio) | 128k tokens |
| Audio-only session (no compression) | 15 minutes |
| Audio+video session (no compression) | 2 minutes |
| WebSocket connection | ~10 minutes (`goAway` beforehand) |
| Video / stills | JPEG or PNG, max 1 FPS |
| Response modality | `AUDIO` only on native audio; use output transcription for text |

Enable `contextWindowCompression.slidingWindow` to extend past the 15 / 2 minute caps.

3.8 default `turnCoverage`: `TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO` — every video frame is in the turn. Send frames only when needed.

`mediaResolution` on the Live session config adjusts visual tokens per frame; audio is tokenized at a fixed rate per second at all resolution settings. Live capabilities example: `types.MediaResolution.MEDIA_RESOLUTION_LOW`. Per-content-item resolution on the Interactions API is a different surface — do not assume it applies to Live frames unless Live docs say so.

## Failure modes

SKILL.md lists the high-signal mistakes. Additional:

- **v1alpha vs v1beta mismatch**, or API-key URL vs `BidiGenerateContentConstrained` token URL.
- **Printing API keys** or embedding them in client-side JS (use ephemeral tokens).
- **>1 FPS video** or streaming frames while ignoring cost (`TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO`).
- **Session timeout** without compression / resumption (15 min audio, 2 min A/V, ~10 min socket).
- **Ignoring `interrupted` / `toolCallCancellation`**: stale audio and tools after barge-in.
- **Awaiting long work inside a NON_BLOCKING handler**: the model already continued; the receive loop stalls.

## Ambiguities (do not guess past this)

- Thinking page URL is v1alpha; API reference / get-started are v1beta. **Default v1beta.**
- `thinkingLevel` casing: raw JSON `"LOW"` vs SDK `"low"`. Both appear in official pages.
- `interactionStatus` placement: `BidiGenerateContentServerContent` (always with `turnComplete`) vs top-level next to `toolCall` in thinking examples vs `message.interaction_status` on the SDK object. Read all three; do not assume it is on every audio chunk.
- Get-started-websocket flattens `responseModalities` onto `setup`; thinking JSON nests it in `generationConfig`. SDK flattens onto `LiveConnectConfig`.
- Overview lists input images as JPEG ≤ 1 FPS; tutorials send JPEG **or PNG** on `realtimeInput.video`. No `realtimeInput.image` field is documented.
- `REQUIRES_ACTION` exists on the SDK enum but is deprecated in favor of `IDLE`.
- Function scheduling on extended thinking: **not supported** (model page). Do not send `scheduling` there.
- Affective dialog / optional proactive-audio config in the generic capabilities guide still describe v1beta flags; **3.8 model pages override** (affective removed; proactive locked on).
