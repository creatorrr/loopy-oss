# Live Interactions wire guide

Source: [Live Interactions](https://aistudio.google.com/docs/live-api/live-interactions)
and [direct WebSocket requirements](https://aistudio.google.com/docs/live-api/duplex#websocket-keepalive).

## WebSocket sequence

1. POST JSON to `https://generativelanguage.googleapis.com/v1beta/interactions`.
   Set `model`, `store: false`, `system_instruction`, tools and generation settings.
   Omit input for an empty session. To seed history include `input` and `input_mode: "silent"`.
   Use the `x-goog-api-key` header server-side for both requests.
2. Open `wss://generativelanguage.googleapis.com/v1beta/interactions/live`.
   Send `{"event_type":"interaction.connect","id":"<created id>"}`. Wait for
   `interaction.connected` before sending media. Loopy wraps these steps in LiveSocket.
3. Send base64 little-endian PCM16 mono at 16 kHz in `input.audio.append`.
   During gaps send zero PCM every 100–500 ms (3,200 bytes per 100 ms).
   Never send `input.audio.stop` mid-call. Send fresh base64 JPEGs in
   `input.video.append` with `mime_type: "image/jpeg"` at most once a second.
4. Decode `output.audio.append` at 24 kHz, PCM16 mono. Audio can arrive seconds
   ahead of playback. Measure total queued sound including device buffers.
   Target about 250 ms lead and enable echo cancellation or use headphones.
5. End with `interaction.complete`. Silence and detaching are poor substitutes for
   completion. See [continuity](continuity.md) for periodic reconnects.

## Bounded Python example

Run from Loopy's virtual environment with GEMINI_API_KEY set. This makes a paid
or quota-consuming request. It sends synthetic silence only, asks for a greeting
and prints final transcript fragments. No microphone, camera or speaker is opened.

```python
import asyncio
import base64
import json
import os

from loopy.providers.duplex import DUPLEX_MODEL, LiveSocket


async def example():
    socket = LiveSocket(os.environ["GEMINI_API_KEY"])
    silence = base64.b64encode(bytes(3200)).decode()
    async def send_audio():
        for _ in range(60):
            await socket.send(json.dumps({"event_type": "input.audio.append", "data": silence}))
            await asyncio.sleep(.1)
    try:
        await socket.create({
            "model": DUPLEX_MODEL, "store": False,
            "system_instruction": "Greet first with a brief hello.",
            "generation_config": {"thinking_level": "low",
                                  "audio_config": {"input_stream": "audio/pcm;rate=16000"}},
        })
        async with asyncio.TaskGroup() as group:
            sender = group.create_task(send_audio())
            while not sender.done():
                try:
                    event = json.loads(await asyncio.wait_for(socket.recv(), .25))
                except TimeoutError:
                    continue
                kind = event["event_type"]
                if kind == "output.transcript.delta" and event.get("transcription_type") != "interim":
                    print(event.get("text", ""), end="", flush=True)
                if kind in ("error", "interaction.completed", "interaction.requires_reconnection"):
                    sender.cancel()
                    break
    finally:
        await socket.close()


asyncio.run(example())
```

The example ends on drain. A long-running client must reconnect. SDK users should
check the currently supported Google GenAI version (the guides specify 3.11.0+
for typed Live Interactions) and explicitly use v1beta.
