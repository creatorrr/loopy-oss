# Gemini Robotics ER streaming probes, 2026-09-24

The scripts behind the probe table in
[the multimodal fusion plan](../multimodal-fusion-plan.md). Kept as evidence,
not maintained code: they were run once from `/tmp/er` with absolute paths,
and each file opts out of lint.

Inputs were synthetic only: OpenAI stock-voice speech (`tts.py`, `tts2.py`),
three generated desk scenes (`scenes.py`, gpt-image-1), and one Pollen
documentation photo. No household audio or camera frames. The generated
images and speech clips are not committed; the generators are.

To rerun, copy the files to `/tmp/er`, run `tts.py`, `tts2.py` and
`scenes.py` from the repository's `.venv`, then any probe. They load
`GEMINI_API_KEY` and `OPENAI_API_KEY` through `load_dotenv`.

| Script | What it measured |
|---|---|
| `probe.py` | Setup, one frame, first tool calls |
| `probe2.py` | Pointing accuracy, heartbeat abstention, thinking levels |
| `audio_probe.py` | Speech-opened turns, knocks, unaddressed chatter, heartbeat double-firing |
| `hear.py`, `vadturn.py` | What audio reaches the model; knocks never do |
| `av_probe.py` | Speech plus changing frames; look-at hits against hand-marked boxes |
| `av_hb.py`, `vis_hb.py` | The official heartbeat pattern with and without speech |
| `av_hb_fast.py`, `vis_hb_fast.py` | Heartbeat after every turn at most once a second |
| `doa_probe.py` | A direction and speaker note folded into a speech turn; manual activity turns |
