# Gemini 3.8 Live — thinking, idle, tools

Source: [Thinking in the Live API](https://ai.google.dev/gemini-api/docs/live-api/thinking) (2026-09-15), plus the two [3.8 Live](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live) / [extended thinking](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live-extended-thinking) model pages and the [capabilities comparison](https://ai.google.dev/gemini-api/docs/live-api/capabilities#model-comparison).

Wire formats and URLs: [protocol.md](protocol.md). Agent rules: [SKILL.md](../SKILL.md).

## Which model

`gemini-3.8-live-extended-thinking` plans and calls **asynchronous** tools in the background while speaking conversational fillers ("Checking flight options now"). That is why one user request can contain **multiple** spoken turns: `turnComplete` is no longer idle.

Use `gemini-3.8-live` when you need immediate turn-taking and fast tools. Use extended thinking for multi-step diagnostics, parallel lookups, tutoring, or masking multi-second tool latency.

## Comparison

From the Thinking page (capabilities table agrees):

| Feature | `gemini-3.8-live` | `gemini-3.8-live-extended-thinking` |
|---|---|---|
| Use | Low-latency voice, direct commands, fast tools | Multi-step planning, multi-tool workflows |
| Reasoning | Interleaved; **`thinking_level` not supported** (omit `thinkingConfig`) | Background; `thinking_level`: `low`, `medium`, `high`. **`MINIMAL` / `minimal` not supported** |
| Turn boundary | `turnComplete: true` closes the turn → idle | `turnComplete: true` finishes **an utterance**; session lifecycle is `interaction_status` |
| Fillers | Model waits for tools before speaking | Streams fillers while processing |
| Tools | `NON_BLOCKING` (Live default) and `BLOCKING`; FunctionResponse scheduling `SILENT` / `WHEN_IDLE` / `INTERRUPTED` | **`NON_BLOCKING` required.** `BLOCKING` → hard error. Scheduling **not** supported |
| Function calling (model card) | Supported | Supported (**async only**) |

Optional: `include_thoughts=True` / `includeThoughts: true` on `ThinkingConfig` for thought summaries (capabilities thinking section).

Migrating from `gemini-3.1-flash-live-preview` → `gemini-3.8-live`: change the model string and **omit** `thinking_level` / `thinking_config`. `turnComplete` semantics stay the same as 3.1.

## Idle protocol

### Extended thinking — do not idle on `turnComplete`

Client **must keep listening** after `turnComplete: true`.

`InteractionStatus` (Python `google.genai.types.InteractionStatus`):

| Value | Meaning (SDK / model page) |
|---|---|
| `IN_PROGRESS` | Processing user input, background reasoning, or waiting on async tools. More audio or tool calls may follow. |
| `IDLE` | Finished processing, reasoning, and tools. Waiting for user input. |
| `INTERACTION_STATUS_UNSPECIFIED` | Unspecified. |
| `REQUIRES_ACTION` | **Deprecated** on the SDK enum — use `IDLE`. |

API reference: `interactionStatus` lives on `BidiGenerateContentServerContent` and is always sent **alongside `turnComplete`**. Thinking examples also put `interactionStatus` next to `toolCall`, and the official Python sample reads `message.interaction_status`. Check all of those. JSON name is `interactionStatus`; Python attr is `interaction_status`.

```python
status = getattr(message, "interaction_status", None)
if status is None and message.server_content is not None:
    status = getattr(message.server_content, "interaction_status", None)
if status == "IDLE":
    set_ui_state("listening")
elif status == "IN_PROGRESS":
    set_ui_state("thinking")
```

```javascript
const status = message.interactionStatus
  ?? message.serverContent?.interactionStatus;
if (status === "IDLE") setUiState("listening");
else if (status === "IN_PROGRESS") setUiState("thinking");
```

### `gemini-3.8-live` — `turnComplete` is idle

1. Server streams 24 kHz PCM in `serverContent.modelTurn`.
2. Server sends `{ "serverContent": { "turnComplete": true } }` → idle / listening.

## Extended thinking sequence

Thinking-page example (filler → tool → client result → final IDLE). Audio MIME on the wire is `audio/pcm;rate=24000`.

**1. Spoken filler; utterance complete; session still busy**

```json
{
  "serverContent": {
    "modelTurn": {
      "parts": [{ "inlineData": { "mimeType": "audio/pcm;rate=24000", "data": "..." } }]
    },
    "turnComplete": true,
    "interactionStatus": "IN_PROGRESS"
  }
}
```

**2. Async tool call (still `IN_PROGRESS`)**

```json
{
  "toolCall": {
    "functionCalls": [
      {
        "id": "call_123",
        "name": "searchFlights",
        "args": { "destination": "Seattle" }
      }
    ]
  },
  "interactionStatus": "IN_PROGRESS"
}
```

**3. Client returns the result immediately** (do not block the receive loop)

```json
{
  "toolResponse": {
    "functionResponses": [
      {
        "id": "call_123",
        "response": { "output": { "flight": "DL 145", "price": "$145" } }
      }
    ]
  }
}
```

**4. Final spoken answer → `IDLE`**

```json
{
  "serverContent": {
    "modelTurn": {
      "parts": [{ "inlineData": { "mimeType": "audio/pcm;rate=24000", "data": "..." } }]
    },
    "interactionStatus": "IDLE",
    "turnComplete": true
  }
}
```

Steps 1–2 may repeat (more fillers, more tools) until step 4.

## NON_BLOCKING tools

Declaration rules: comparison table above and SKILL.md. Wire JSON and `FunctionResponse.scheduling`: [protocol.md](protocol.md#tools-on-the-wire). Python `FunctionDeclaration(..., behavior="NON_BLOCKING")`: SKILL.md.

## thinkingConfig

SDK `LiveConnectConfig` with `thinking_config=types.ThinkingConfig(thinking_level="low")`: SKILL.md. Raw JSON nesting: [protocol.md](protocol.md#setup-json).

Casing: SDK examples use `"low"` / `"medium"` / `"high"`; thinking-page raw JSON uses `"LOW"`. Do not send `MINIMAL` / `minimal`. `gemini-3.8-live`: **omit** `thinking_config` / `thinkingConfig` entirely.
