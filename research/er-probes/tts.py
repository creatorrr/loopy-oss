# ruff: noqa
import os, numpy as np, soxr
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv("/home/diwank/github.com/creatorrr/reachy/.env")
c = OpenAI()
LINES = {
 "look": "Hey Loopy, look at what I'm holding.",
 "nod": "Can you nod if you can hear me?",
 "doubt": "Hmm. I'm honestly not sure this is going to work.",
 "aside": "And then she told me the meeting got moved to Thursday, which, whatever.",
 "joke": "Ha! It just peeled right off. That was way easier than I expected!",
}
os.makedirs("/tmp/er/clips", exist_ok=True)
for k, t in LINES.items():
    pcm = c.audio.speech.create(model="gpt-4o-mini-tts", voice="alloy", input=t, response_format="pcm").read()
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    y = soxr.resample(x, 24000, 16000)
    np.save(f"/tmp/er/clips/{k}.npy", y); print(k, f"{len(y)/16000:.2f}s")
# synthetic knocks: three damped 180 Hz thumps
sr = 16000; t = np.arange(int(.12*sr))/sr
thump = np.sin(2*np.pi*180*t) * np.exp(-t*40) * .8
k = np.zeros(int(1.2*sr), np.float32)
for s in (0, .3, .6): k[int(s*sr):int(s*sr)+len(thump)] += thump
np.save("/tmp/er/clips/knock.npy", k); print("knock 1.20s")
