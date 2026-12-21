# ruff: noqa
import numpy as np, soxr
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv("/home/diwank/github.com/creatorrr/reachy/.env"); c = OpenAI()
for k, t in {"mug": "Loopy, look at the mug.", "write": "Hey Loopy, which one of these would you write in?",
             "hi": "Hi Loopy! Over here!", "check": "Check this out!", "where": "Wait, where did it go?"}.items():
    pcm = c.audio.speech.create(model="gpt-4o-mini-tts", voice="alloy", input=t, response_format="pcm").read()
    np.save(f"/tmp/er/clips/{k}.npy", soxr.resample(np.frombuffer(pcm, np.int16).astype(np.float32)/32768, 24000, 16000)); print(k)
