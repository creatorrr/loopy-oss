# ruff: noqa
import base64, io, os
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv("/home/diwank/github.com/creatorrr/reachy/.env")
c = OpenAI(); os.makedirs("/tmp/er/scenes", exist_ok=True)
BASE = ("Photo from a small tabletop robot's head camera, eye level just above a wooden desk, wide angle, "
        "natural indoor light. A home office wall and window in the background.")
S = {
 "desk": BASE + " On the desk: a red ceramic mug on the left, a closed blue notebook on the right, a small potted succulent at the back centre. No people.",
 "banana": BASE + " Same desk with a red mug on the left and a blue notebook on the right. A person's hand enters from the right and holds a yellow banana up in the centre of the frame, close to the camera. Only the hand and forearm visible.",
 "person": BASE + " Same desk with a red mug on the left and a blue notebook on the right. A person sits behind the desk on the left side, face visible, waving at the camera with their right hand.",
}
for k, prompt in S.items():
    r = c.images.generate(model="gpt-image-1", prompt=prompt, size="1536x1024", quality="medium")
    open(f"/tmp/er/scenes/{k}.png", "wb").write(base64.b64decode(r.data[0].b64_json)); print(k, "ok")
