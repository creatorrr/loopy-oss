"""Contact sheet of spectrograms, so the scores can be checked by eye.

  python sheet.py library/manifest.json checks/sheet.png

One tile per emoji (take 1): 0 to 8 kHz upward, time left to right on a common
1.4 s axis, so lengths, rhythms and pitch contours are comparable across tiles.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

W, H, SPAN = 300, 150, 1.4


def tile(wav, label):
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-lavfi",
                        f"apad=whole_dur={SPAN},atrim=0:{SPAN},aresample=16000,"
                        f"showspectrumpic=s={W}x{H}:legend=0:scale=log:fscale=lin:color=viridis", tmp.name], check=True)
        img = Image.open(tmp.name).convert("RGB").copy()
    ImageDraw.Draw(img).text((4, 2), label, fill="white")
    return img


def main(manifest, out):
    items = json.loads(Path(manifest).read_text())
    base = Path(manifest).parent
    sheet = Image.new("RGB", (W * 4, H * ((len(items) + 3) // 4)))
    for i, e in enumerate(items):
        sheet.paste(tile(base / e["takes"][0]["wav"], f"{e['primary']}: {e['name']}"), (W * (i % 4), H * (i // 4)))
    sheet.save(out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
